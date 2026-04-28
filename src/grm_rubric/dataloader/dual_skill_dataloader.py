### 不仅dataloader， 还定义tra 的数据结构 以及 操作
import os
import json
import re
from pathlib import Path
from difflib import SequenceMatcher

import uuid

from grm_rubric.registry import DATALOADER_REGISTRY
from grm_rubric.dataloader.base_loader import BaseLoader
from grm_rubric.dataloader.data import PairedData
from grm_rubric.dataloader.traj_data import Traj
from grm_rubric.prompt.dual_skill_prompt import *
from grm_rubric.utils import extract_rubric
from grm_rubric.utils import extract_predict, extract_decision

class DualSkillTraj(Traj):

    def __init__(self, pass_n=1, prompt_temp="", modality=""):
        super().__init__()

        self.prompt_temp = prompt_temp
        self.modality = modality
        self.pass_n = pass_n ###pass@n
        self.judge_list = []  ### 保存pass@n 结果
        self.traj = []
        self.rubric = ""
        self.merged_rubirc = ""
        self.source = []
        self.skill_candidates = []
        self.selected_skill = {}
        self.selected_skill_parse_error = False
        self.merged_rubric = ""
        self.selected_criterion = ""
        self.selected_criterion_mapping = {}
        self.selected_criterion_parse_error = False

    def build_gen_shared_rubric_prompt(self, query, chosen, rejected):

        if self.prompt_temp == "dual_skill_v0":
            return build_gen_shared_rubric_prompt_v0(query, chosen, rejected)
        else:
            raise Exception(f"Not Support {self.prompt_temp}...")

    def load_gen_shared_rubric_conversation(self):

        prompt = self.build_gen_shared_rubric_prompt(query=self.query['text_content'], chosen=self.response_1['text_content'], rejected=self.response_2['text_content'])
        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_grm_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_gen_shared_rubric(self):

        for i in range(self.pass_n):
            parsed_rubric = extract_rubric(self.llm_response[i])
            self.rubric = parsed_rubric
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_grm Not Support Modality {self.modality}")

            self.conversations[i].append(conversation)
            
        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)

    def build_merge_rubric_prompt(self, rubric_a, rubric_b):

        if self.prompt_temp == "dual_skill_v0":
            return build_merge_rubric_prompt_v0(rubric_a, rubric_b)
        else:
            raise Exception(f"Not Support {self.prompt_temp}...")

    def load_merge_rubric_conversation(self):

        prompt = self.build_merge_rubric_prompt(rubric_a= self.data_1["rubric"], rubric_b= self.data_2["rubric"])
        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_merge_rubric_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_merge_rubric(self):

        for i in range(self.pass_n):
            parsed_rubric = extract_rubric(self.llm_response[i])
            self.rubric = parsed_rubric
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_merge_rubric Not Support Modality {self.modality}")

            self.conversations[i].append(conversation)
            
        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)
    
    def build_select_rubric_prompt(self, query, merged_rubric):

        if self.prompt_temp == "dual_skill_v0" or self.prompt_temp == "merged_rubric_eval_v0":
            return build_select_rubric_prompt_v0(query, merged_rubric)
        else:
            raise Exception(f"Not Support {self.prompt_temp}...")

    def load_gen_skill_conversation(self):

        prompt = self.build_select_rubric_prompt(query=self.query['text_content'], merged_rubric=self.merged_rubric)
        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_gen_skill_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_gen_skill(self):

        # import pdb; pdb.set_trace() ## 看一下输出轨迹
        for i in range(self.pass_n):
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_gen_skill Not Support Modality {self.modality}")

            self.conversations[i].append(conversation)

        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)

    def build_select_reward_skill_prompt(self, query, skill_cards):
        if self.prompt_temp == "reward_skill_eval_v0":
            return build_select_reward_skill_prompt_v0(query, skill_cards)
        if self.prompt_temp == "reward_skill_eval_v1":
            return build_select_reward_skill_prompt_v1(query, skill_cards)
        raise Exception(f"Not Support {self.prompt_temp}...")

    def load_select_reward_skill_conversation(self):
        skill_cards = []
        for item in self.skill_candidates:
            skill_cards.append(
                f"{item['skill_id']}\n"
                f"- Skill Name: {item['skill_name']}\n"
                f"- When to Apply: {item['when_to_apply']}"
            )

        prompt = self.build_select_reward_skill_prompt(
            query=self.query['text_content'],
            skill_cards="\n\n".join(skill_cards),
        )
        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_select_reward_skill_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_select_reward_skill(self):
        assert self.pass_n == 1

        for i in range(self.pass_n):
            selected_skill, parse_error = self._parse_selected_skill_response(
                self.llm_response[i],
                self.skill_candidates,
            )
            self.selected_skill = selected_skill
            self.selected_skill_parse_error = parse_error
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_select_reward_skill Not Support Modality {self.modality}")
            self.conversations[i].append(conversation)

        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)

    def load_select_rubric_eval_conversation(self):
        prompt = self.build_select_rubric_prompt(
            query=self.query['text_content'],
            merged_rubric=self.merged_rubric,
        )
        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_select_rubric_eval_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_select_rubric_eval(self):
        assert self.pass_n == 1

        for i in range(self.pass_n):
            selected_criterion, mapping_info, parse_error = self._map_selected_criterion(
                self.llm_response[i],
                self.merged_rubric,
            )
            self.selected_criterion = selected_criterion
            self.selected_criterion_mapping = mapping_info
            self.selected_criterion_parse_error = parse_error
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_select_rubric_eval Not Support Modality {self.modality}")
            self.conversations[i].append(conversation)

        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)

    def build_judge_with_reward_skill_prompt(self, query, response_1, response_2, skill):
        if self.prompt_temp == "reward_skill_eval_v0":
            return build_dual_skill_validation_prompt_v0(query, skill, response_1, response_2)
        if self.prompt_temp == "reward_skill_eval_v1":
            return build_dual_skill_validation_prompt_v1(query, skill, response_1, response_2)
        raise Exception(f"Not Support {self.prompt_temp}...")

    def build_direct_judge_prompt(self, query, response_1, response_2):
        if self.prompt_temp == "skill_source_direct_judge_v0":
            return build_skill_source_direct_judge_prompt_v0(query, response_1, response_2)
        raise Exception(f"Not Support {self.prompt_temp}...")

    def load_judge_with_reward_skill_conversation(self):
        assert self.selected_skill and self.selected_skill.get("skill_markdown")
        prompt = self.build_judge_with_reward_skill_prompt(
            query=self.query['text_content'],
            response_1=self.response_1['text_content'],
            response_2=self.response_2['text_content'],
            skill=self.selected_skill["skill_markdown"],
        )
        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_judge_with_reward_skill_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_judge_with_reward_skill(self):
        for i in range(self.pass_n):
            parsed_result = extract_predict(self.llm_response[i])
            self.judge_list.append(parsed_result)
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_judge_with_reward_skill Not Support Modality {self.modality}")
            self.conversations[i].append(conversation)

        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)

    def load_direct_judge_conversation(self):
        prompt = self.build_direct_judge_prompt(
            query=self.query['text_content'],
            response_1=self.response_1['text_content'],
            response_2=self.response_2['text_content'],
        )
        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_direct_judge_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_direct_judge(self):
        for i in range(self.pass_n):
            parsed_result = extract_predict(self.llm_response[i])
            self.judge_list.append(parsed_result)
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_direct_judge Not Support Modality {self.modality}")
            self.conversations[i].append(conversation)

        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)

    def load_judge_with_selected_rubric_conversation(self):
        assert self.selected_criterion
        prompt = build_gen_reward_trajectory_prompt_v0(
            self.query['text_content'],
            self.selected_criterion,
            self.response_1['text_content'],
            self.response_2['text_content'],
        )
        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_judge_with_selected_rubric_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_judge_with_selected_rubric(self):
        for i in range(self.pass_n):
            parsed_result = extract_predict(self.llm_response[i])
            self.judge_list.append(parsed_result)
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_judge_with_selected_rubric Not Support Modality {self.modality}")
            self.conversations[i].append(conversation)

        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)

    @staticmethod
    def _parse_selected_skill_response(response, skill_candidates):
        if not skill_candidates:
            return {}, True

        match = re.search(r"\[\[\s*(skill_\d+)\s*\]\]", response, re.IGNORECASE)
        if match:
            target = match.group(1).lower()
            for item in skill_candidates:
                if item["skill_id"].lower() == target:
                    return item, False

        response_lower = response.lower()
        for item in skill_candidates:
            if item["skill_name"].strip() and item["skill_name"].lower() in response_lower:
                return item, False

        return skill_candidates[0], True

    @staticmethod
    def _strip_rubric_number(text):
        return re.sub(r"^\s*\d+[\.\)]\s*", "", text).strip()

    @classmethod
    def _normalize_criterion_text(cls, text):
        text = cls._strip_rubric_number(text).lower()
        text = re.sub(r"[*_`#>\[\]{}()]", " ", text)
        text = re.sub(r"[^a-z0-9]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def _split_rubric_items(cls, rubric):
        if not rubric:
            return []
        return [
            cls._strip_rubric_number(line.strip())
            for line in rubric.splitlines()
            if line.strip()
        ]

    @classmethod
    def _map_selected_criterion(cls, selected_text, merged_rubric):
        candidates = cls._split_rubric_items(merged_rubric)
        if not candidates:
            return "", {"mapped": False, "reason": "empty_merged_rubric"}, True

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

        parse_error = best_score < 0.55
        return best_item, {
            "mapped": True,
            "score": best_score,
            "candidate_index": best_index,
            "candidate": best_item,
            "raw": selected_text,
        }, parse_error


@DATALOADER_REGISTRY.register("dual_skill_dataloader")
class DualSkillDataLoader(BaseLoader):
    
    def __init__(self, args):
        super().__init__(args)

        self.dataset_file = self.args['dataset_file']
        self.prompt_temp = self.args['prompt_temp']
        self.args = args

    def load_iter(self, manner, **kwargs):
        if manner == "gen_shared_rubric":
            return self.load_gen_shared_rubric(pass_n=kwargs["pass_n"], recover_file=kwargs["recover_file"], modality=kwargs["modality"]) 
        elif manner == "gen_skill":
            return self.load_gen_skill(pass_n=kwargs["pass_n"], recover_file=kwargs["recover_file"], modality=kwargs["modality"])
        elif manner == "mine_wrong_direct_judge":
            return self.load_direct_judge(pass_n=kwargs["pass_n"], recover_file=kwargs["recover_file"], modality=kwargs["modality"])
        elif manner == "select_reward_skill":
            return self.load_select_reward_skill(pass_n=kwargs["pass_n"], recover_file=kwargs["recover_file"], modality=kwargs["modality"])
        elif manner == "judge_with_reward_skill":
            return self.load_judge_with_reward_skill(pass_n=kwargs["pass_n"], input_file=kwargs["input_file"], recover_file=kwargs["recover_file"], modality=kwargs["modality"])
        elif manner == "select_rubric_for_eval":
            return self.load_select_rubric_for_eval(pass_n=kwargs["pass_n"], recover_file=kwargs["recover_file"], modality=kwargs["modality"])
        elif manner == "judge_with_selected_rubric":
            return self.load_judge_with_selected_rubric(pass_n=kwargs["pass_n"], input_file=kwargs["input_file"], recover_file=kwargs["recover_file"], modality=kwargs["modality"])
        elif manner == "merge_rubric":
            return self.load_merge_rubric(pass_n=kwargs["pass_n"], input_file= kwargs["input_file"], recover_file=kwargs["recover_file"],modality=kwargs["modality"])
        else:
            return None

    def _recover(self, recover_file:str):

        skip_id = set()
        if not os.path.exists(recover_file):
            print("[info] have not generated anything yet.")
            return skip_id

        for line in open(recover_file).readlines():
            json_item = json.loads(line)
            if "paired_data" not in json_item:
                skip_id.add(json_item["id"])
                continue
            skip_id.add(json_item['paired_data']['id'])
        
        return skip_id

    def load_input_dataiter(self):

        with open(self.dataset_file, 'r') as f:
            for line in f:
                yield json.loads(line)

    def _load_reward_skill_candidates(self):
        if "skill_dir" not in self.args:
            raise ValueError("reward skill evaluation requires data.skill_dir")

        skill_dir = Path(self.args["skill_dir"])
        if not skill_dir.exists():
            raise FileNotFoundError(f"Skill directory does not exist: {skill_dir}")

        candidates = []
        for index, path in enumerate(sorted(skill_dir.glob("*.md")), start=1):
            markdown = path.read_text(encoding="utf-8")
            skill_markdown = self._extract_skill_section(markdown)
            skill_name = self._extract_markdown_section(skill_markdown, "Skill Name")
            when_to_apply = self._extract_markdown_section(skill_markdown, "When to Apply")
            candidates.append(
                {
                    "skill_id": f"skill_{index}",
                    "skill_name": skill_name or path.stem,
                    "when_to_apply": when_to_apply or "No When to Apply section found.",
                    "skill_markdown": skill_markdown.strip(),
                    "skill_path": str(path),
                }
            )

        if not candidates:
            raise ValueError(f"No reward skill markdown files found under {skill_dir}")
        return candidates

    def _load_merged_rubric(self):
        if "merged_rubric_file" not in self.args:
            raise ValueError("merged rubric evaluation requires data.merged_rubric_file")

        rubric_file = Path(self.args["merged_rubric_file"])
        if not rubric_file.exists():
            raise FileNotFoundError(f"Merged rubric file does not exist: {rubric_file}")

        with rubric_file.open(encoding="utf-8") as fin:
            lines = [line for line in fin.readlines() if line.strip()]
        if len(lines) != 1:
            raise ValueError(f"Expected exactly one merged rubric line in {rubric_file}, got {len(lines)}")

        json_item = json.loads(lines[0])
        if "rubric" not in json_item:
            raise ValueError(f"'rubric' field not found in {rubric_file}")
        return json_item["rubric"]

    @staticmethod
    def _extract_markdown_section(markdown, heading):
        pattern = re.compile(
            rf"^##\s+{re.escape(heading)}\s*$\n(.*?)(?=^##\s+|\Z)",
            re.MULTILINE | re.DOTALL,
        )
        match = pattern.search(markdown)
        if not match:
            return ""
        return match.group(1).strip()

    @staticmethod
    def _extract_skill_section(markdown):
        lines = markdown.splitlines()
        start = None
        for index, line in enumerate(lines):
            if line.strip().lower() == "# reward skill":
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
    
    def load_gen_shared_rubric(self, pass_n, recover_file, modality) -> Traj:

        skip_id = self._recover(recover_file)

        for json_item in self.load_input_dataiter():
            if json_item['id'] in skip_id:
                continue

            assert 'modality' in json_item

            if json_item['modality'] == "language":

                p_data = PairedData(dict(
                    id=json_item['id'],
                    suffix=json_item['suffix'],
                    query={"text_content": json_item['query']}, 
                    chosen={"text_content": json_item['chosen']}, 
                    rejected={"text_content": json_item['rejected']}
                ))
            else:
                raise Exception(f"We are not support {json_item['modality']}")

            t_data = DualSkillTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)

            t_data.loads({"paired_data": p_data, "answer": 0}, shuffle=False)

            t_data.load_gen_shared_rubric_conversation()
            yield t_data

    def load_merge_rubric(self, pass_n, input_file, recover_file, modality) -> Traj:
        
        skip_id = self._recover(recover_file)

        with open(input_file, "r") as fin:
            # import pdb; pdb.set_trace()
            for line in fin:
                json_item = json.loads(line)

                if json_item['id'] in skip_id:
                    continue

                t_data = DualSkillTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)

                p_data = PairedData(dict(
                    id=json_item["id"],
                    suffix="None",
                    query="", 
                    chosen="", 
                    rejected=""
                ))

                t_data.loads({
                    "paired_data": p_data,
                    "data_1": json_item["data_1"],
                    "data_2": json_item["data_2"],
                    "source": json_item["source"],
                    "answer": 0,
                }, shuffle=False)

                # t_data.loads({"paired_data": p_data}, shuffle=True)
                t_data.load_merge_rubric_conversation()
                yield t_data

    def load_select_reward_skill(self, pass_n, recover_file, modality) -> Traj:

        skip_id = self._recover(recover_file)
        skill_candidates = self._load_reward_skill_candidates()

        for json_item in self.load_input_dataiter():
            if json_item['id'] in skip_id:
                continue

            assert 'modality' in json_item

            if json_item['modality'] == "language":
                p_data = PairedData(dict(
                    id=json_item['id'],
                    suffix=json_item['suffix'],
                    query={"text_content": json_item['query']},
                    chosen={"text_content": json_item['chosen']},
                    rejected={"text_content": json_item['rejected']}
                ))
            else:
                raise Exception(f"We are not support {json_item['modality']}")

            t_data = DualSkillTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)
            t_data.loads({"paired_data": p_data, "skill_candidates": skill_candidates, "answer": 0}, shuffle=False)
            t_data.load_select_reward_skill_conversation()
            yield t_data

    def load_judge_with_reward_skill(self, pass_n, input_file, recover_file, modality) -> Traj:

        skip_id = self._recover(recover_file)

        with open(input_file, "r") as fin:
            for line in fin:
                json_item = json.loads(line)

                if json_item["paired_data"]['id'] in skip_id:
                    continue

                t_data = DualSkillTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)
                p_data = PairedData(json_item['paired_data'])
                t_data.loads({"paired_data": p_data, "selected_skill": json_item["selected_skill"]}, shuffle=True)
                t_data.load_judge_with_reward_skill_conversation()
                yield t_data

    def load_select_rubric_for_eval(self, pass_n, recover_file, modality) -> Traj:

        skip_id = self._recover(recover_file)
        merged_rubric = self._load_merged_rubric()

        for json_item in self.load_input_dataiter():
            if json_item['id'] in skip_id:
                continue

            assert 'modality' in json_item

            if json_item['modality'] == "language":
                p_data = PairedData(dict(
                    id=json_item['id'],
                    suffix=json_item['suffix'],
                    query={"text_content": json_item['query']},
                    chosen={"text_content": json_item['chosen']},
                    rejected={"text_content": json_item['rejected']}
                ))
            else:
                raise Exception(f"We are not support {json_item['modality']}")

            t_data = DualSkillTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)
            t_data.loads({"paired_data": p_data, "merged_rubric": merged_rubric, "answer": 0}, shuffle=False)
            t_data.load_select_rubric_eval_conversation()
            yield t_data

    def load_judge_with_selected_rubric(self, pass_n, input_file, recover_file, modality) -> Traj:

        skip_id = self._recover(recover_file)

        with open(input_file, "r") as fin:
            for line in fin:
                json_item = json.loads(line)

                if json_item["paired_data"]['id'] in skip_id:
                    continue

                t_data = DualSkillTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)
                p_data = PairedData(json_item['paired_data'])
                t_data.loads({
                    "paired_data": p_data,
                    "selected_criterion": json_item["selected_criterion"],
                    "selected_criterion_mapping": json_item.get("selected_criterion_mapping", {}),
                    "selected_criterion_parse_error": json_item.get("selected_criterion_parse_error", False),
                }, shuffle=True)
                t_data.load_judge_with_selected_rubric_conversation()
                yield t_data

    def load_gen_skill(self, pass_n, recover_file, modality) -> Traj:

        if "merged_rubric_file" not in self.args:
            raise ValueError("gen_skill requires data.merged_rubric_file")

        with open(self.args.merged_rubric_file, "r") as fin:
            lines = fin.readlines()
            assert len(lines) == 1

        json_item = json.loads(lines[0])
        merged_rubric = json_item["rubric"]

        skip_id = self._recover(recover_file)

        for json_item in self.load_input_dataiter():
            if json_item['id'] in skip_id:
                continue

            assert 'modality' in json_item

            if json_item['modality'] == "language":
                p_data = PairedData(dict(
                    id=json_item['id'],
                    suffix=json_item['suffix'],
                    query={"text_content": json_item['query']},
                    chosen={"text_content": json_item['chosen']},
                    rejected={"text_content": json_item['rejected']}
                ))
            else:
                raise Exception(f"We are not support {json_item['modality']}")

            t_data = DualSkillTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)
            t_data.loads({"paired_data": p_data, "merged_rubric": merged_rubric}, shuffle=True)
            t_data.load_gen_skill_conversation()
            yield t_data

    def load_direct_judge(self, pass_n, recover_file, modality) -> Traj:

        skip_id = self._recover(recover_file)

        for json_item in self.load_input_dataiter():
            if json_item['id'] in skip_id:
                continue

            assert 'modality' in json_item

            if json_item['modality'] == "language":
                p_data = PairedData(dict(
                    id=json_item['id'],
                    suffix=json_item['suffix'],
                    query={"text_content": json_item['query']},
                    chosen={"text_content": json_item['chosen']},
                    rejected={"text_content": json_item['rejected']}
                ))
            else:
                raise Exception(f"We are not support {json_item['modality']}")

            t_data = DualSkillTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)
            # 这里使用随机打乱，answer 会同步记录，后面可以直接据此筛模型判错的数据。
            t_data.loads({"paired_data": p_data}, shuffle=True)
            t_data.load_direct_judge_conversation()
            yield t_data
