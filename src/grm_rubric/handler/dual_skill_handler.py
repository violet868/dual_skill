import os
import threading
import json
import random
import copy
import uuid
import hashlib
import re
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

from grm_rubric.registry import HANDLER_REGISTRY


@HANDLER_REGISTRY.register("dual_skill_handler")
class DualSkillHandler:

    def __init__(self, args, pipeline2output_maps):
        
        self.handlers2func = {
            "gen_shared_rubric": self.gen_shared_rubric_handler,
            "gen_skill": self.gen_skill_handler,
            "merge_rubric": self.merge_rubric_handler,
            "mine_wrong_direct_judge": self.mine_wrong_direct_judge_handler,
            "select_reward_skill": self.select_reward_skill_handler,
            "judge_with_reward_skill": self.judge_with_reward_skill_handler,
            "select_rubric_for_eval": self.select_rubric_for_eval_handler,
            "judge_with_selected_rubric": self.judge_with_selected_rubric_handler,
        }
        self.handlers2file = {}

        self.output_dir = args.inference.output_dir
        self.pipeline2output_maps = pipeline2output_maps
        self.skill_store_dir = self._get_skill_store_dir(args)
        self._init_file()
        self.lock = threading.Lock()
        self._sync_existing_gen_skill_stats()
        
        
    def _init_file(self):
        
        os.makedirs(self.output_dir, exist_ok=True)
        for k, v in self.pipeline2output_maps.items():
            assert k in self.handlers2func.keys()  or "merge_rubric" in k
            self.handlers2file[k] = os.path.join(self.output_dir, v)
        print(f"[GrmHandler]: {self.handlers2file}")
    
    def get_output_file(self, manner):
        return self.handlers2file[manner]

    def run(self, pipeline, results, **args):
        
        assert pipeline in self.handlers2func.keys()

        if 'output_file' in args:
            output_file = args["output_file"]
            args.pop("output_file", None)
        else:
            output_file = self.handlers2file[pipeline]
        # print(f"==> save file {output_file}")

        self.handlers2func[pipeline](output_file, results, **args)

    def gen_shared_rubric_handler(self, output_file, batch_dataset, **args):
        
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    try:
                        fw.write(data.dumps_gen_shared_rubric() + "\n")
                    except Exception as e:
                        print(f"[Error] gen_shared_rubric_handler ->{e}")


    def merge_rubric_handler(self, output_file, batch_dataset, **args):
        
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    try:
                        fw.write(data.dumps_merge_rubric() + "\n")
                    except Exception as e:
                        print(f"[Error] gen_merge_rubric_handler ->{e}")

    def gen_skill_handler(self, output_file, batch_dataset, **args):
        with self.lock:
            # gen_skill.jsonl 是统计的主依据；写完主结果后，再从它重建 skill_store 统计。
            with self._skill_store_file_lock():
                with open(output_file, 'a') as fw:
                    for data in batch_dataset:
                        try:
                            fw.write(data.dumps_gen_skill() + "\n")
                        except Exception as e:
                            print(f"[Error] gen_skill_handler ->{e}")
                self._sync_skill_store_stats_from_gen_skill(output_file)

    def select_reward_skill_handler(self, output_file, batch_dataset, **args):
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    try:
                        fw.write(data.dumps_select_reward_skill() + "\n")
                    except Exception as e:
                        print(f"[Error] select_reward_skill_handler ->{e}")

    def mine_wrong_direct_judge_handler(self, output_file, batch_dataset, **args):
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    try:
                        fw.write(data.dumps_direct_judge() + "\n")
                    except Exception as e:
                        print(f"[Error] mine_wrong_direct_judge_handler ->{e}")

    def judge_with_reward_skill_handler(self, output_file, batch_dataset, **args):
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    try:
                        fw.write(data.dumps_judge_with_reward_skill() + "\n")
                    except Exception as e:
                        print(f"[Error] judge_with_reward_skill_handler ->{e}")

    def select_rubric_for_eval_handler(self, output_file, batch_dataset, **args):
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    try:
                        fw.write(data.dumps_select_rubric_eval() + "\n")
                    except Exception as e:
                        print(f"[Error] select_rubric_for_eval_handler ->{e}")

    def judge_with_selected_rubric_handler(self, output_file, batch_dataset, **args):
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    try:
                        fw.write(data.dumps_judge_with_selected_rubric() + "\n")
                    except Exception as e:
                        print(f"[Error] judge_with_selected_rubric_handler ->{e}")

    @staticmethod
    def _get_skill_store_dir(args):
        inference = getattr(args, "inference", None)
        core = getattr(inference, "core", None)
        skill_store_dir = None
        if core is not None:
            if hasattr(core, "get"):
                skill_store_dir = core.get("skill_store_dir", None)
            else:
                skill_store_dir = getattr(core, "skill_store_dir", None)
        return Path(skill_store_dir) if skill_store_dir else None

    def _sync_existing_gen_skill_stats(self):
        if self.skill_store_dir is None:
            return
        output_file = self.handlers2file.get("gen_skill")
        if not output_file or not os.path.exists(output_file):
            return
        with self._skill_store_file_lock():
            self._sync_skill_store_stats_from_gen_skill(output_file)

    @contextmanager
    def _skill_store_file_lock(self):
        if self.skill_store_dir is None or fcntl is None:
            yield
            return

        self.skill_store_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.skill_store_dir / ".skill_store.lock"
        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _sync_skill_store_stats_from_gen_skill(self, output_file):
        if self.skill_store_dir is None or not os.path.exists(output_file):
            return

        rubric_stats = {}
        skill_update_counts = {}
        run_stats = {
            "accepted_count": 0,
            "validation_failed_count": 0,
            "reward_judge_incorrect_count": 0,
            "policy_response_reward_gate_failed_count": 0,
            "api_content_filter_count": 0,
            "api_content_filter_by_stage": {},
        }

        with open(output_file, "r") as fin:
            for line in fin:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue

                merged_rubric = item.get("merged_rubric", "")
                for criterion in self._split_rubric_items(merged_rubric):
                    self._ensure_rubric_stat_item(rubric_stats, criterion)

                for payload in self._iter_final_payloads(item):
                    if payload.get("status") == "accepted":
                        run_stats["accepted_count"] += 1
                    elif payload.get("reason") == "dual_skill_validation_failed":
                        run_stats["validation_failed_count"] += 1
                    elif payload.get("reason") == "reward_judge_incorrect":
                        run_stats["reward_judge_incorrect_count"] += 1
                    elif payload.get("reason") == "policy_response_reward_gate_failed":
                        run_stats["policy_response_reward_gate_failed_count"] += 1
                    elif payload.get("reason") == "api_content_filter":
                        run_stats["api_content_filter_count"] += 1
                        stage = payload.get("api_error_stage", "") or "unknown"
                        run_stats["api_content_filter_by_stage"][stage] = (
                            int(run_stats["api_content_filter_by_stage"].get(stage, 0)) + 1
                        )

                    criterion = payload.get("criterion", "")
                    if not criterion:
                        continue

                    stat_item = self._ensure_rubric_stat_item(rubric_stats, criterion)
                    stat_item["selected_count"] = int(stat_item.get("selected_count", 0)) + 1

                    if payload.get("status") == "accepted":
                        stat_item["success_count"] = int(stat_item.get("success_count", 0)) + 1
                        self._count_skill_update(skill_update_counts, payload, "policy", criterion)
                        self._count_skill_update(skill_update_counts, payload, "reward", criterion)
                    elif payload.get("reason") == "dual_skill_validation_failed":
                        stat_item["validation_failed_count"] = int(stat_item.get("validation_failed_count", 0)) + 1
                    elif payload.get("reason") == "reward_judge_incorrect":
                        stat_item["reward_judge_incorrect_count"] = int(stat_item.get("reward_judge_incorrect_count", 0)) + 1
                    elif payload.get("reason") == "policy_response_reward_gate_failed":
                        stat_item["policy_response_reward_gate_failed_count"] = int(stat_item.get("policy_response_reward_gate_failed_count", 0)) + 1
                    elif payload.get("reason") == "api_content_filter":
                        stat_item["content_filter_count"] = int(stat_item.get("content_filter_count", 0)) + 1

        self._write_json_atomic(self.skill_store_dir / "rubric_stats.json", rubric_stats)
        self._write_json_atomic(self.skill_store_dir / "skill_update_counts.json", skill_update_counts)
        self._write_json_atomic(self.skill_store_dir / "gen_skill_status_counts.json", run_stats)

    @staticmethod
    def _iter_final_payloads(item):
        responses = item.get("llm_response", [])
        if isinstance(responses, str):
            responses = [responses]
        if not isinstance(responses, list):
            return

        for response in responses:
            if isinstance(response, dict):
                yield response
                continue
            if not isinstance(response, str):
                continue
            try:
                payload = json.loads(response)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                yield payload

    def _count_skill_update(self, counts, payload, skill_type, criterion):
        file_path = payload.get(f"{skill_type}_skill_file_path", "")
        if not file_path:
            return

        rel_path = self._relative_skill_path(file_path)
        item = counts.get(rel_path, {})
        if not isinstance(item, dict):
            item = {"count": int(item)}

        item["count"] = int(item.get("count", 0)) + 1
        item["skill_type"] = skill_type
        item["criterion"] = criterion
        counts[rel_path] = item

    def _relative_skill_path(self, file_path):
        path = Path(file_path)
        try:
            return str(path.relative_to(self.skill_store_dir))
        except ValueError:
            return str(path)

    @classmethod
    def _ensure_rubric_stat_item(cls, stats, criterion):
        key = cls._rubric_stats_key(criterion)
        item = stats.get(key)
        if not isinstance(item, dict):
            item = {}

        item.setdefault("criterion", criterion)
        item.setdefault("selected_count", 0)
        item.setdefault("validation_failed_count", 0)
        item.setdefault("reward_judge_incorrect_count", 0)
        item.setdefault("policy_response_reward_gate_failed_count", 0)
        item.setdefault("success_count", 0)
        item.setdefault("content_filter_count", 0)
        stats[key] = item
        return item

    @classmethod
    def _rubric_stats_key(cls, criterion):
        slug = cls._criterion_slug(criterion)
        digest = hashlib.md5(criterion.encode("utf-8")).hexdigest()[:10]
        return f"{slug}-{digest}"

    @staticmethod
    def _criterion_slug(criterion):
        first_line = criterion.strip().splitlines()[0] if criterion.strip() else "criterion"
        first_line = re.sub(r"^\s*\d+[\.\)]\s*", "", first_line)
        first_line = first_line.split(":", 1)[0].strip() or "criterion"
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", first_line).strip("_").lower()
        return slug[:80] or "criterion"

    @staticmethod
    def _split_rubric_items(rubric):
        if not rubric:
            return []
        return [
            DualSkillHandler._strip_rubric_number(line.strip())
            for line in rubric.splitlines()
            if line.strip()
        ]

    @staticmethod
    def _strip_rubric_number(text):
        return re.sub(r"^\s*\d+[\.\)]\s*", "", text).strip()

    @staticmethod
    def _write_json_atomic(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)

    def gen_merge_input(self, input_file, output_file, turn, is_judge_file = False):
        lines = []
        with open(input_file, "r") as fin:
            lines = fin.readlines()

        if len(lines) == 1:
            return True
        
        item_list = []
        for line in lines:
            item = json.loads(line)

            new_item = {
                "id": item["paired_data"]["id"] if "paired_data" in item else item["id"],
                "rubric": item["rubric"],
                "source": item["source"],
            }
            item_list.append(new_item)

        random.shuffle(item_list)
        ### 得到第几轮
        count = 0
        with open(output_file, "w") as fout:
            for i in range(0, len(item_list) - 1, 2):    
                new_item = {
                    "id": str(turn) + "_" + str(count),
                    "data_1": item_list[i],
                    "data_2": item_list[i + 1],
                    "source": [item_list[i]["id"], item_list[i+1]["id"]],
                    "modality": "language",
                }
                count += 1
                fout.write(json.dumps(new_item) + "\n")
        
        return False

    @staticmethod
    def compare_prediction(pred, answer):
        if pred == "A" and answer == 0:
            return True
        if pred == "B" and answer == 1:
            return True
        if pred == "C" and answer == 2:
            return True
        return False

    def extract_wrong_direct_judge_samples(self, judge_output_file, wrong_output_file, stats_output_file=None):
        wrong_output_file = Path(wrong_output_file)
        wrong_output_file.parent.mkdir(parents=True, exist_ok=True)

        total = 0
        wrong = 0
        parse_error = 0
        suffix_stats = {}

        with open(judge_output_file, "r", encoding="utf-8") as fin, open(wrong_output_file, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue

                total += 1
                item = json.loads(line)
                judge_list = item.get("judge_list", [])
                pred = judge_list[0] if judge_list else None
                answer = item.get("answer", None)
                paired_data = item.get("paired_data", {})
                suffix = paired_data.get("suffix", "unknown")

                suffix_item = suffix_stats.setdefault(
                    suffix,
                    {"total": 0, "wrong": 0, "parse_error": 0},
                )
                suffix_item["total"] += 1

                if pred not in ("A", "B", "C"):
                    parse_error += 1
                    suffix_item["parse_error"] += 1
                    continue

                if self.compare_prediction(pred, answer):
                    continue

                wrong += 1
                suffix_item["wrong"] += 1

                output_item = {
                    "id": paired_data["id"],
                    "suffix": suffix,
                    "modality": "language",
                    "query": paired_data["query"]["text_content"],
                    "chosen": paired_data["chosen"]["text_content"],
                    "rejected": paired_data["rejected"]["text_content"],
                    "judge_pred": pred,
                    "judge_answer": answer,
                    "judge_output": item.get("llm_response", [""])[0] if item.get("llm_response") else "",
                }
                fout.write(json.dumps(output_item, ensure_ascii=False) + "\n")

        stats = {
            "total": total,
            "wrong": wrong,
            "parse_error": parse_error,
            "wrong_rate": (wrong / total) if total else 0.0,
            "suffix_stats": suffix_stats,
        }
        if stats_output_file:
            self._write_json_atomic(Path(stats_output_file), stats)
        return stats
