import hashlib
import json
import random
import re
import threading
from difflib import SequenceMatcher
from pathlib import Path

from grm_rubric.interaction.base import BaseInteraction, InteractionDecision
from grm_rubric.registry import INTERACTION_REGISTRY
from grm_rubric.prompt.dual_skill_prompt import *
from grm_rubric.utils import comparison, extract_predict


def _get_arg(args, key, default=None):
    if args is None:
        return default
    if hasattr(args, "get"):
        value = args.get(key, default)
        return default if value is None else value
    return getattr(args, key, default)

def _as_bool(value):
    if isinstance(value, str):
        return value.lower() in ("1", "true", "yes", "y", "on")
    return bool(value)

@INTERACTION_REGISTRY.register("dual_skill_generation")
class DualSkillGenerationInteraction(BaseInteraction):
    """Multi-turn interaction for generating policy and reward skills.

    The actor performs one model call per turn. This class parses the current
    turn, stores intermediate state, and writes the next user instruction.
    """

    _LOCKS_GUARD = threading.Lock()
    _FILE_LOCKS = {}
    _UPDATE_COUNTS_LOCK = threading.Lock()
    _RUBRIC_STATS_LOCK = threading.Lock()
    _JSON_CACHE = {}

    def __init__(self, args=None):
        super().__init__(args=args)
        skill_store_dir = _get_arg(args, "skill_store_dir", None)
        self.skill_store_dir = Path(skill_store_dir) if skill_store_dir else None
        self.use_policy_response_reward_gate = _as_bool(
            _get_arg(args, "use_policy_response_reward_gate", False)
        )
        self.reward_gate_margin = float(_get_arg(args, "reward_gate_margin", 0.0))
        # 默认保留原逻辑：policy skill response 和原始 rejected 做最终验证。
        # 打开开关后，改成和不用 policy skill 的模型生成结果做比较。
        self.compare_policy_skill_against_baseline_response = _as_bool(
            _get_arg(args, "compare_policy_skill_against_baseline_response", False)
        )

    def start(self, data, messages):
        # self._append_to_last_user(
        #     messages,
        #     (
        #         "\n\n现在执行多轮 skill 生成任务的第 1 步：selection rubric。"
        #         "请根据原始 query，从 merged rubric/候选 rubric 中选择一个最适合作为"
        #         " policy 和 reward 共同指引的 criterion。"
        #         "请输出：criterion 原文、选择原因、它如何同时约束 policy 生成和 reward 判断。"
        #     ),
        # )
        return {}

    def step(self, data, messages, response, turn, state):
        state.setdefault("turn_outputs", {})[turn] = response
        stage = state.get("stage", "select_rubric")

        if stage == "select_rubric":

            if not hasattr(data, "merged_rubric"):
                raise ValueError("Merged rubric is required in data for criterion selection.")

            selected_criterion, mapping_info = self._map_selected_criterion(
                response,
                data.merged_rubric,
            )
            state["selected_criterion_raw"] = response
            state["selected_criterion"] = selected_criterion
            state["selected_criterion_mapping"] = mapping_info
            state["stage"] = "policy_response_generation"
            data.mapping_info = mapping_info
            # 统计文件由 handler 在 gen_skill.jsonl 写入后统一重建，避免 Ctrl+C 时统计早于主结果文件。
            # self._increment_rubric_stat(selected_criterion, "selected_count", data.merged_rubric)
            return InteractionDecision(
                stop=False,
                next_user_message=build_gen_policy_trajectory_prompt_v0(data.query['text_content'], selected_criterion),
                state=state,
                extra={"stage": "policy_trajectory_generation"},
            )

        if stage == "policy_response_generation":
            state["policy_trajectory"] = response
            if self.use_policy_response_reward_gate:
                state["stage"] = "policy_response_reward_gate"
                return InteractionDecision(
                    stop=False,
                    next_action="reward_gate",
                    reward_request={
                        "query": data.query['text_content'],
                        "response_a": response,
                        "response_b": data.paired_data.rejected['text_content'],
                    },
                    state=state,
                    extra={"stage": "policy_response_reward_gate"},
                )

            state["stage"] = "policy_skill_extraction"
            return InteractionDecision(
                stop=False,
                next_user_message=build_extract_policy_skill_prompt_v0(data.query['text_content'], state["selected_criterion"], response),
                state=state,
                extra={"stage": "policy_skill_extraction"},
            )

        if stage == "policy_response_reward_gate":
            reward_result = self._parse_reward_result(response)
            state["policy_response_reward_gate"] = reward_result

            score_a = float(reward_result.get("score_a", 0.0))
            score_b = float(reward_result.get("score_b", 0.0))
            passed = score_a > score_b + self.reward_gate_margin
            state["policy_response_reward_gate"]["passed"] = passed
            state["policy_response_reward_gate"]["margin"] = self.reward_gate_margin

            if not passed:
                final_response = self._format_rejected_result(state, reason="policy_response_reward_gate_failed")
                return InteractionDecision(
                    stop=True,
                    final_response=final_response,
                    state=state,
                    extra={"stage": "stop_policy_response_reward_gate_failed"},
                )

            state["stage"] = "policy_skill_extraction"
            return InteractionDecision(
                stop=False,
                next_user_message=build_extract_policy_skill_prompt_v0(
                    data.query['text_content'],
                    state["selected_criterion"],
                    state["policy_trajectory"],
                ),
                state=state,
                extra={"stage": "policy_skill_extraction"},
            )

        if stage == "policy_skill_extraction":
            state["policy_skill"] = response
            state["stage"] = "policy_skill_response_generation"
            return InteractionDecision(
                stop=False,
                next_user_message=build_gen_policy_response_with_skill_prompt_v0(
                    data.query['text_content'],
                    response,
                ),
                state=state,
                extra={"stage": "policy_skill_response_generation"},
            )

        if stage == "policy_skill_response_generation":
            state["policy_skill_response"] = response
            state["stage"] = "reward_trajectory_generation"
            return InteractionDecision(
                stop=False,
                next_user_message=build_gen_reward_trajectory_prompt_v0(
                    data.query['text_content'],
                    state["selected_criterion"],
                    data.response_1['text_content'],
                    data.response_2['text_content'],
                ),
                state=state,
                extra={
                    "stage": "reward_trajectory_generation",
                    "query": data.query['text_content'],
                    "selected_criterion": state["selected_criterion"],
                    "chosen_response": data.paired_data.chosen['text_content'],
                    "rejected_response": data.paired_data.rejected['text_content'],
                    "answer": data.answer,
                },
            )

        if stage == "reward_trajectory_generation":
            state["reward_trajectory"] = response
            pred = extract_predict(response)
            correct, _ = comparison(pred, data.answer)
            state["reward_trajectory_pred"] = pred
            state["reward_trajectory_correct"] = correct

            if not correct:
                final_response = self._format_rejected_result(state, reason="reward_judge_incorrect")
                return InteractionDecision(
                    stop=True,
                    final_response=final_response,
                    state=state,
                    extra={"stage": "stop_reward_judge_incorrect"},
                )

            state["stage"] = "reward_skill_generation"
            return InteractionDecision(
                stop=False,
                next_user_message=build_extract_reward_skill_prompt_v0(
                    data.query['text_content'],
                    state["selected_criterion"],
                    data.response_1['text_content'],
                    data.response_2['text_content'],
                    response,
                ),
                state=state,
                extra={"stage": "reward_skill_generation"},
            )

        if stage == "reward_skill_generation":
            state["reward_skill"] = response
            if self.compare_policy_skill_against_baseline_response:
                validation_reference_response = state.get("policy_trajectory", "")
                validation_reference_type = "baseline_policy_response"
            else:
                validation_reference_response = data.paired_data.rejected['text_content']
                validation_reference_type = "rejected_response"

            validation_response_1, validation_response_2, validation_answer = self._build_validation_pair(
                state["policy_skill_response"],
                validation_reference_response,
            )
            state["validation_answer"] = validation_answer
            state["validation_response_1"] = validation_response_1
            state["validation_response_2"] = validation_response_2
            state["validation_reference_response"] = validation_reference_response
            state["validation_reference_type"] = validation_reference_type
            state["stage"] = "dual_skill_validation"
            return InteractionDecision(
                stop=False,
                next_user_message=build_dual_skill_validation_prompt_v0(
                    data.query['text_content'],
                    response,
                    validation_response_1,
                    validation_response_2,
                ),
                state=state,
                extra={
                    "stage": "dual_skill_validation",
                    "validation_answer": validation_answer,
                    "policy_skill_response": state["policy_skill_response"],
                    "validation_reference_type": validation_reference_type,
                    "validation_reference_response": validation_reference_response,
                },
            )

        if stage == "dual_skill_validation":
            state["validation"] = response
            pred = extract_predict(response)
            correct, _ = comparison(pred, state["validation_answer"])
            state["validation_pred"] = pred
            state["validation_correct"] = correct

            if not correct:
                # 统计文件由 handler 在 gen_skill.jsonl 写入后统一重建，避免 Ctrl+C 时统计早于主结果文件。
                # self._increment_rubric_stat(state["selected_criterion"], "validation_failed_count")
                final_response = self._format_rejected_result(state, reason="dual_skill_validation_failed")
                return InteractionDecision(
                    stop=True,
                    final_response=final_response,
                    state=state,
                    extra={"stage": "stop_validation_failed"},
                )

            existing_policy_skill_markdown, policy_skill_file_path = self._read_skill_file(state["selected_criterion"], "policy")
            existing_policy_skill = self._extract_existing_skill_for_update(
                existing_policy_skill_markdown,
                "policy",
            )
            state["existing_policy_skill_markdown"] = existing_policy_skill_markdown
            state["existing_policy_skill"] = existing_policy_skill
            state["policy_skill_file_path"] = policy_skill_file_path
            state["stage"] = "update_policy_skill"
            return InteractionDecision(
                stop=False,
                next_user_message=build_update_policy_skill_prompt_v0(
                    state["selected_criterion"],
                    existing_policy_skill,
                    state["policy_skill"],
                ),
                state=state,
                extra={"stage": "update_policy_skill"},
            )

        if stage == "update_policy_skill":
            state["updated_policy_skill"] = response
            existing_reward_skill_markdown, reward_skill_file_path = self._read_skill_file(state["selected_criterion"], "reward")
            existing_reward_skill = self._extract_existing_skill_for_update(
                existing_reward_skill_markdown,
                "reward",
            )
            state["existing_reward_skill_markdown"] = existing_reward_skill_markdown
            state["existing_reward_skill"] = existing_reward_skill
            state["reward_skill_file_path"] = reward_skill_file_path
            state["stage"] = "update_reward_skill"
            return InteractionDecision(
                stop=False,
                next_user_message=build_update_reward_skill_prompt_v0(
                    state["selected_criterion"],
                    existing_reward_skill,
                    state["reward_skill"],
                ),
                state=state,
                extra={"stage": "update_reward_skill"},
            )

        if stage != "update_reward_skill":
            final_response = self._format_rejected_result(state, reason=f"unexpected_stage_{stage}")
            return InteractionDecision(
                stop=True,
                final_response=final_response,
                state=state,
                extra={"stage": "stop_unexpected_stage"},
            )

        state["updated_reward_skill"] = response
        policy_skill_markdown = self._format_single_skill_markdown(
            state,
            skill_type="policy",
            skill_content=state["updated_policy_skill"],
        )
        reward_skill_markdown = self._format_single_skill_markdown(
            state,
            skill_type="reward",
            skill_content=state["updated_reward_skill"],
        )
        policy_skill_file_path = self._write_skill_file(
            state.get("selected_criterion", ""),
            "policy",
            policy_skill_markdown,
        )
        reward_skill_file_path = self._write_skill_file(
            state.get("selected_criterion", ""),
            "reward",
            reward_skill_markdown,
        )
        state["policy_skill_file_path"] = policy_skill_file_path
        state["reward_skill_file_path"] = reward_skill_file_path
        # 统计文件由 handler 在 gen_skill.jsonl 写入后统一重建，避免 Ctrl+C 时统计早于主结果文件。
        # self._increment_rubric_stat(state.get("selected_criterion", ""), "success_count")
        state["updated_skills"] = self._format_accepted_result(state)
        return InteractionDecision(
            stop=True,
            final_response=state["updated_skills"],
            state=state,
            extra={
                "stage": "done",
                "policy_skill_file_path": policy_skill_file_path,
                "reward_skill_file_path": reward_skill_file_path,
            },
        )

    def finalize(self, data, messages, trace, state):
        return state.get("updated_skills") or self._format_rejected_result(state, reason="max_turns_reached")

    def handle_exception(self, data, messages, trace, state, error, turn):
        if self._is_content_filter_error(error):
            state["api_error_message"] = str(error)
            state["api_error_stage"] = state.get("stage", "select_rubric")
            state["api_error_turn"] = turn
            return InteractionDecision(
                stop=True,
                final_response=self._format_rejected_result(state, reason="api_content_filter"),
                state=state,
                extra={"stage": "stop_api_content_filter"},
            )
        raise error

    @staticmethod
    def _judge_is_correct(text):
        match = re.search(r"JUDGE_CORRECT\s*:\s*(yes|no)", text, re.IGNORECASE)
        return bool(match and match.group(1).lower() == "yes")

    @staticmethod
    def _skill_is_valid(text):
        match = re.search(r"SKILL_VALID\s*:\s*(yes|no)", text, re.IGNORECASE)
        return bool(match and match.group(1).lower() == "yes")

    @staticmethod
    def _parse_reward_result(text):
        try:
            result = json.loads(text)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
        return {"score_a": 0.0, "score_b": 0.0, "prefer_a": False, "raw": text}

    @staticmethod
    def _build_validation_pair(policy_skill_response, rejected_response):
        if random.random() < 0.5:
            return policy_skill_response, rejected_response, 0
        return rejected_response, policy_skill_response, 1

    @staticmethod
    def _format_rejected_result(state, reason):
        return json.dumps(
            {
                "status": "rejected",
                "reason": reason,
                "api_error_message": state.get("api_error_message", ""),
                "api_error_stage": state.get("api_error_stage", ""),
                "api_error_turn": state.get("api_error_turn", None),
                "criterion": state.get("selected_criterion", ""),
                "criterion_raw": state.get("selected_criterion_raw", ""),
                "criterion_mapping": state.get("selected_criterion_mapping", {}),
                "policy_skill": state.get("policy_skill", ""),
                "policy_skill_response": state.get("policy_skill_response", ""),
                "reward_skill": state.get("reward_skill", ""),
                "validation_summary": state.get("validation", ""),
                "validation_pred": state.get("validation_pred", ""),
                "validation_correct": state.get("validation_correct", None),
                "validation_answer": state.get("validation_answer", None),
                "validation_reference_type": state.get("validation_reference_type", ""),
                "validation_reference_response": state.get("validation_reference_response", ""),
                "reward_trajectory_pred": state.get("reward_trajectory_pred", ""),
                "reward_trajectory_correct": state.get("reward_trajectory_correct", None),
                "policy_response_reward_gate": state.get("policy_response_reward_gate", {}),
                "policy_skill_file_path": state.get("policy_skill_file_path", ""),
                "reward_skill_file_path": state.get("reward_skill_file_path", ""),
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _is_content_filter_error(error):
        text = str(error).lower()
        return "content_filter" in text or "content management policy" in text

    def _read_skill_file(self, criterion, skill_type):
        skill_file_path = self._skill_file_path(criterion, skill_type)
        if skill_file_path is None or not skill_file_path.exists():
            return "", str(skill_file_path) if skill_file_path else ""
        lock = self._get_file_lock(skill_file_path)
        with lock:
            if not skill_file_path.exists():
                return "", str(skill_file_path)
            return skill_file_path.read_text(encoding="utf-8"), str(skill_file_path)

    def _write_skill_file(self, criterion, skill_type, markdown):
        skill_file_path = self._skill_file_path(criterion, skill_type)
        if skill_file_path is None:
            return ""

        lock = self._get_file_lock(skill_file_path)
        with lock:
            skill_file_path.parent.mkdir(parents=True, exist_ok=True)
            skill_file_path.write_text(markdown.rstrip() + "\n", encoding="utf-8")
            # skill_update_counts.json 也由 handler 按 gen_skill.jsonl 重建，和主结果文件保持一致。
            # self._increment_skill_update_count(skill_file_path, criterion, skill_type)
        return str(skill_file_path)

    def _increment_skill_update_count(self, skill_file_path, criterion, skill_type):
        if self.skill_store_dir is None:
            return

        counts_path = self.skill_store_dir / "skill_update_counts.json"
        rel_path = str(skill_file_path.relative_to(self.skill_store_dir))

        with self._UPDATE_COUNTS_LOCK:
            # 断电重续：每次统计前先读取已有文件，在旧计数基础上累加。
            counts = self._read_json_dict(counts_path)

            item = counts.get(rel_path, {})
            if not isinstance(item, dict):
                item = {"count": int(item)}

            item["count"] = int(item.get("count", 0)) + 1
            item["skill_type"] = skill_type
            item["criterion"] = criterion
            counts[rel_path] = item

            self._write_json_dict(counts_path, counts)

    def _increment_rubric_stat(self, criterion, field, merged_rubric=None):
        if self.skill_store_dir is None or not criterion:
            return

        stats_path = self.skill_store_dir / "rubric_stats.json"

        with self._RUBRIC_STATS_LOCK:
            # 断电重续：每次统计前先读取已有文件，在旧计数基础上累加。
            stats = self._read_json_dict(stats_path)

            for item in self._split_rubric_items(merged_rubric or ""):
                self._ensure_rubric_stat_item(stats, item)

            key = self._rubric_stats_key(criterion)
            item = self._ensure_rubric_stat_item(stats, criterion, key=key)
            item[field] = int(item.get(field, 0)) + 1

            self._write_json_dict(stats_path, stats)

    @staticmethod
    def _read_json_dict(path):
        key = str(path)
        if key in DualSkillGenerationInteraction._JSON_CACHE:
            return DualSkillGenerationInteraction._JSON_CACHE[key]

        if not path.exists():
            DualSkillGenerationInteraction._JSON_CACHE[key] = {}
            return DualSkillGenerationInteraction._JSON_CACHE[key]

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except json.JSONDecodeError:
            data = {}

        DualSkillGenerationInteraction._JSON_CACHE[key] = data
        return data

    @staticmethod
    def _write_json_dict(path, data):
        DualSkillGenerationInteraction._JSON_CACHE[str(path)] = data
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def _ensure_rubric_stat_item(cls, stats, criterion, key=None):
        key = key or cls._rubric_stats_key(criterion)
        item = stats.get(key)
        if not isinstance(item, dict):
            item = {}

        item.setdefault("criterion", criterion)
        item.setdefault("selected_count", 0)
        item.setdefault("validation_failed_count", 0)
        item.setdefault("success_count", 0)
        stats[key] = item
        return item

    @staticmethod
    def _extract_existing_skill_for_update(markdown, skill_type):
        """Return only the stored skill section for update prompts.

        Skill files keep wrapper sections such as Criterion and Last Accepted
        Validation for humans. The update model should only see the previous
        skill itself, otherwise it may merge validation traces into the skill.
        """
        if not markdown:
            return ""

        lines = markdown.splitlines()
        start = None
        expected_headings = {
            "policy": {"# policy skill", "# skill"},
            "reward": {"# reward skill"},
        }.get(skill_type, set())

        for index, line in enumerate(lines):
            if line.strip().lower() in expected_headings:
                start = index
                break

        if start is None:
            return markdown.strip()

        end = len(lines)
        for index in range(start + 1, len(lines)):
            if lines[index].strip().lower() == "# last accepted validation":
                end = index
                break

        return "\n".join(lines[start:end]).strip()

    @staticmethod
    def _format_single_skill_markdown(state, skill_type, skill_content):
        return (
            "# Criterion\n"
            f"{state.get('selected_criterion', '').strip()}\n\n"
            f"{skill_content.strip()}\n\n"
            "# Last Accepted Validation\n"
            f"{state.get('validation', '').strip()}"
        )

    @staticmethod
    def _format_accepted_result(state):
        return json.dumps(
            {
                "status": "accepted",
                "criterion": state.get("selected_criterion", ""),
                "criterion_raw": state.get("selected_criterion_raw", ""),
                "criterion_mapping": state.get("selected_criterion_mapping", {}),
                "policy_skill_file_path": state.get("policy_skill_file_path", ""),
                "reward_skill_file_path": state.get("reward_skill_file_path", ""),
                "policy_skill": state.get("updated_policy_skill", ""),
                "policy_skill_response": state.get("policy_skill_response", ""),
                "reward_skill": state.get("updated_reward_skill", ""),
                "validation_summary": state.get("validation", ""),
                "validation_pred": state.get("validation_pred", ""),
                "validation_correct": state.get("validation_correct", None),
                "validation_answer": state.get("validation_answer", None),
                "validation_reference_type": state.get("validation_reference_type", ""),
                "validation_reference_response": state.get("validation_reference_response", ""),
                "reward_trajectory_pred": state.get("reward_trajectory_pred", ""),
                "reward_trajectory_correct": state.get("reward_trajectory_correct", None),
                "policy_response_reward_gate": state.get("policy_response_reward_gate", {}),
            },
            ensure_ascii=False,
        )

    def _skill_file_path(self, criterion, skill_type):
        if self.skill_store_dir is None:
            return None
        slug = self._criterion_slug(criterion)
        digest = hashlib.md5(criterion.encode("utf-8")).hexdigest()[:10]
        return self.skill_store_dir / skill_type / f"{slug}-{digest}.md"

    @classmethod
    def _rubric_stats_key(cls, criterion):
        slug = cls._criterion_slug(criterion)
        digest = hashlib.md5(criterion.encode("utf-8")).hexdigest()[:10]
        return f"{slug}-{digest}"

    @classmethod
    def _get_file_lock(cls, path):
        # 多个样本可能选中同一个 criterion，这里保护同进程内的 md 写入。
        key = str(path)
        with cls._LOCKS_GUARD:
            if key not in cls._FILE_LOCKS:
                cls._FILE_LOCKS[key] = threading.Lock()
            return cls._FILE_LOCKS[key]

    @staticmethod
    def _criterion_slug(criterion):
        first_line = criterion.strip().splitlines()[0] if criterion.strip() else "criterion"
        first_line = re.sub(r"^\s*\d+[\.\)]\s*", "", first_line)
        first_line = first_line.split(":", 1)[0].strip() or "criterion"
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", first_line).strip("_").lower()
        return slug[:80] or "criterion"

    @classmethod
    def _map_selected_criterion(cls, selected_text, merged_rubric):
        candidates = cls._split_rubric_items(merged_rubric)
        if not candidates:
            return selected_text, {
                "mapped": False,
                "reason": "empty_merged_rubric",
                "score": 0.0,
            }

        selected_norm = cls._normalize_criterion_text(selected_text)

        best_item = candidates[0]
        best_score = -1.0
        best_index = 0
        for index, item in enumerate(candidates):
            item_norm = cls._normalize_criterion_text(item)
            score = SequenceMatcher(None, selected_norm, item_norm).ratio()
            if score > best_score:
                best_score = score
                best_item = item
                best_index = index

        return best_item, {
            "mapped": True,
            "score": best_score,
            "candidate_index": best_index,
            "candidate": best_item,
            "raw": selected_text,
        }

    @staticmethod
    def _split_rubric_items(rubric):
        if not rubric:
            return []

        return [
            DualSkillGenerationInteraction._strip_rubric_number(line.strip())
            for line in rubric.splitlines()
            if line.strip()
        ]

    @staticmethod
    def _strip_rubric_number(text):
        return re.sub(r"^\s*\d+[\.\)]\s*", "", text).strip()

    @staticmethod
    def _normalize_criterion_text(text):
        text = DualSkillGenerationInteraction._strip_rubric_number(text).lower()
        text = re.sub(r"[*_`#>\[\]{}()]", " ", text)
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _append_to_last_user(messages, extra_content):
        if messages and messages[-1].get("role") == "user":
            messages[-1]["content"] = f"{messages[-1].get('content', '')}{extra_content}"
            return
        messages.append({"role": "user", "content": extra_content})
