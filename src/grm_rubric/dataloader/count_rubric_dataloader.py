### 不仅dataloader， 还定义tra 的数据结构 以及 操作
import os
import json
import re
import uuid
import random
from tqdm import tqdm

from grm_rubric.registry import DATALOADER_REGISTRY
from grm_rubric.dataloader.base_loader import BaseLoader
from grm_rubric.dataloader.data import PairedData
from grm_rubric.dataloader.traj_data import Traj
from grm_rubric.prompt.grm_rubric_prompt import *
# from grm_rubric.prompt.gen_data_prompt import *
from grm_rubric.prompt.count_rubric_prompt import *
from grm_rubric.utils import extract_rubric
from grm_rubric.utils import extract_openrubric_predict, extract_predict
from grm_rubric.utils import extract_rubric_short

class CountRubricTraj(Traj):

    def __init__(self, pass_n=1, prompt_temp="", modality=""):
        super().__init__()

        self.prompt_temp = prompt_temp
        self.modality = modality
        self.pass_n = pass_n ###pass@n
        self.judge_list = []  ### 保存pass@n 结果
        self.rubric_list = []
        self.select_rubric_list = []
        self.select_rubric_str = ""
        self.merged_rubric_str = ""
        self.merged_rubric_list = []
        self.golden_rubric = ""
        self.short_rubric = ""
        self.rubric = ""
        self.right_rubric_data = dict()
        self.right_rubric_data_list = []
        self.icl_data = dict() ### for rubric_based_icl_judge

    def build_rubric_select_prompt(self, query, merged_rubric_str, response_1, response_2):

        return rubric_select_prompt(query, merged_rubric_str, response_1, response_2)

    def load_rubric_select_conversation(self):

        prompt = self.build_rubric_select_prompt(query=self.query['text_content'], merged_rubric_str=self.merged_rubric_str ,response_1=self.response_1['text_content'], response_2=self.response_2['text_content'])

        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_grm_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_rubric_select(self):

        for i in range(self.pass_n):

            parsed_rubric = extract_rubric(self.llm_response[i])
            self.select_rubric_str = parsed_rubric
            
            lines = parsed_rubric.split("\n")
            self.select_rubric_list = [re.sub(r"^\d+\.\s*", "", line).strip() for line in lines if line.strip()]
            assert "" not in self.merged_rubric_list
            assert all(':' in r for r in self.merged_rubric_list), "Some rubrics are missing ':'"
            
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_grm Not Support Modality {self.modality}")

            self.conversations[i].append(conversation)
            
        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)

    def build_n_rubric_judge_prompt(self, query, select_rubric, response_1, response_2):

        return n_rubric_judge_prompt(query, select_rubric, response_1, response_2)
    
    def load_n_rubric_judge_conversation(self):

        for i in range(len(self.select_rubric_list)):

            prompt = self.build_n_rubric_judge_prompt(query=self.query['text_content'], select_rubric=self.select_rubric_list[i] ,response_1=self.response_1['text_content'], response_2=self.response_2['text_content'])

            if self.modality == "language":
                conversation = [{'role': 'user', 'content': prompt}]
            else:
                raise Exception(f"Function load_rubric_judge_conversation Not Support Modality {self.modality}")
        
            self.conversations.append(conversation)

    def dumps_n_rubric_judge(self):

        for i in range(len(self.select_rubric_list)):

            parsed_result = extract_predict(self.llm_response[i])
            self.judge_list.append(parsed_result)
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_grm Not Support Modality {self.modality}")

            self.conversations[i].append(conversation)
            
        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)

    def build_rubric_judge_prompt(self, query, select_rubric, response_1, response_2):

        return rubric_judge_prompt_v0(query, select_rubric, response_1, response_2)

    def load_rubric_judge_conversation(self):

        prompt = self.build_rubric_judge_prompt(query=self.query['text_content'], select_rubric="\n".join(self.select_rubric_list) ,response_1=self.response_1['text_content'], response_2=self.response_2['text_content'])

        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_grm_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)


    def dumps_rubric_judge(self):

        for i in range(self.pass_n):

            parsed_result = extract_predict(self.llm_response[i])
            self.judge_list.append(parsed_result)
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_grm Not Support Modality {self.modality}")

            self.conversations[i].append(conversation)
            
        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)



    def build_icl_rubric_judge_prompt(self, example_context ,query, rubric, response_1, response_2):

        return icl_rubric_judge_prompt(example_context, query, rubric, response_1, response_2)

    def load_icl_rubric_judge_conversation(self):

        prompt = self.build_icl_rubric_judge_prompt(example_context=build_example_context_with_rubric(self.right_rubric_data),query=self.query['text_content'], rubric=self.rubric, response_1=self.response_1['text_content'], response_2=self.response_2['text_content'])

        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_icl_rubric_judge_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_icl_rubric_judge(self):

        for i in range(self.pass_n):

            parsed_result = extract_predict(self.llm_response[i])
            self.judge_list.append(parsed_result)
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_icl_rubric_judge Not Support Modality {self.modality}")

            self.conversations[i].append(conversation)
            
        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)


    def build_n_icl_rubric_judge_prompt(self, example_context ,query, select_rubric, response_1, response_2):

        return icl_rubric_judge_prompt(example_context, query, select_rubric, response_1, response_2)
    
    def load_n_icl_rubric_judge_conversation(self):

        for i in range(len(self.select_rubric_list)):

            prompt = self.build_n_icl_rubric_judge_prompt(example_context=build_example_context_with_rubric(self.right_rubric_data_list[i]), query=self.query['text_content'], select_rubric=self.select_rubric_list[i] ,response_1=self.response_1['text_content'], response_2=self.response_2['text_content'])

            if self.modality == "language":
                conversation = [{'role': 'user', 'content': prompt}]
            else:
                raise Exception(f"Function load_n_icl_rubric_judge_conversation Not Support Modality {self.modality}")
        
            self.conversations.append(conversation)

    def dumps_n_icl_rubric_judge(self):

        for i in range(len(self.select_rubric_list)):

            parsed_result = extract_predict(self.llm_response[i])
            self.judge_list.append(parsed_result)
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_grm Not Support Modality {self.modality}")

            self.conversations[i].append(conversation)
            
        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)


    def build_rubric_based_select_icl_judge_prompt(self, example_context ,query, response_1, response_2):

        return build_pairwise_judge_prompt_fennec_v0_icl(example_context, query, response_1, response_2)

    def load_rubric_based_select_icl_judge_conversation(self):

        for i in range(self.pass_n):

            prompt = self.build_rubric_based_select_icl_judge_prompt(example_context=build_example_context(self.icl_data), query=self.query['text_content'] ,response_1=self.response_1['text_content'], response_2=self.response_2['text_content'])

            if self.modality == "language":
                conversation = [{'role': 'user', 'content': prompt}]
            else:
                raise Exception(f"Function load_rubric_based_select_icl_judge_conversation Not Support Modality {self.modality}")
        
            self.conversations.append(conversation)

    def dumps_rubric_based_select_icl_judge(self):

        for i in range(self.pass_n):

            parsed_result = extract_predict(self.llm_response[i])
            self.judge_list.append(parsed_result)
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_rubric_based_select_icl_judgeNot Support Modality {self.modality}")

            self.conversations[i].append(conversation)
        self.icl_data["short_rubric_set"] = list(self.icl_data["short_rubric_set"])
        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)

@DATALOADER_REGISTRY.register("count_rubric_dataloader")
class CountRubricDataLoader(BaseLoader):
    
    def __init__(self, args):
        super().__init__(args)

        self.dataset_file = self.args['dataset_file']
        self.prompt_temp = self.args['prompt_temp']
        self.args = args

    # def load_iter(self, pipeline, pass_n, recover_file, modality):
    #     if pipeline == "grm":
    #         return self.load_grm(pass_n=pass_n, recover_file=recover_file, modality=modality)   
    #     else:
    #         return None
    def load_iter(self, manner, **kwargs):
        if manner == "rubric_select":
            return self.load_rubric_select(pass_n=kwargs["pass_n"], recover_file=kwargs["recover_file"], modality=kwargs["modality"])   
        elif manner == "n_rubric_judge":
            return self.load_n_rubric_judge(pass_n=kwargs["pass_n"], input_file= kwargs["input_file"], recover_file=kwargs["recover_file"],modality=kwargs["modality"])
        elif manner == "rubric_judge":
            return self.load_rubric_judge(pass_n=kwargs["pass_n"], input_file= kwargs["input_file"], recover_file=kwargs["recover_file"],modality=kwargs["modality"])
        elif manner == "icl_rubric_judge":
            return self.load_icl_rubric_judge(pass_n=kwargs["pass_n"], input_file= kwargs["input_file"], recover_file=kwargs["recover_file"], same_right_rubric_data=kwargs["same_right_rubric_data"],random_right_rubric_data=kwargs["random_right_rubric_data"],modality=kwargs["modality"])
        elif manner == "n_icl_rubric_judge":
            return self.load_n_icl_rubric_judge(pass_n=kwargs["pass_n"], input_file= kwargs["input_file"], recover_file=kwargs["recover_file"], rubric2rightlist=kwargs["rubric2rightlist"],random_right_rubric_data=kwargs["random_right_rubric_data"],modality=kwargs["modality"])
        elif manner == "rubric_based_select_icl_judge":
            return self.load_rubric_based_select_icl_judge(pass_n=kwargs["pass_n"], input_file= kwargs["input_file"], recover_file=kwargs["recover_file"], rubric_based_icl_list=kwargs["rubric_based_icl_list"] ,modality=kwargs["modality"])
        else:
            return None

    def _recover(self, recover_file:str):
        
        skip_id = set()
        if not os.path.exists(recover_file):
            print("[info] have not generated anything yet.")
            return skip_id

        for line in open(recover_file).readlines():
            json_item = json.loads(line)
            skip_id.add(json_item['paired_data']['id'])
        
        return skip_id

    def load_input_dataiter(self):

        with open(self.dataset_file, 'r') as f:
            for line in f:
                yield json.loads(line)
    
    def load_rubric_select(self, pass_n, recover_file, modality) -> Traj:

        assert "merged_rubric_file" in self.args

        with open(self.args.merged_rubric_file, "r") as fin:
            lines = fin.readlines()
            assert len(lines) == 1
            item = json.loads(lines[0])
            merged_rubric_str = item["rubric_list"][0]
            assert merged_rubric_str != ""

        lines = merged_rubric_str.split("\n")
        merged_rubric_list = [re.sub(r"^\d+\.\s*", "", line).strip() for line in lines if line.strip()]
        # import pdb; pdb.set_trace() ### 检查merged_rubric_list
        assert "" not in merged_rubric_list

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

            t_data = CountRubricTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)


            t_data.loads({
                "paired_data": p_data,
                "merged_rubric_str": merged_rubric_str,
                "merged_rubric_list": merged_rubric_list,
                "golden_rubric": json_item["golden_rubric"] if "golden_rubric" in json_item else ""
            }, shuffle=True)

            t_data.load_rubric_select_conversation()
            yield t_data

    def load_n_rubric_judge(self, pass_n, input_file, recover_file, modality) -> Traj:

        skip_id = self._recover(recover_file)

        with open(input_file, "r") as fin:

            for line in fin:

                json_item = json.loads(line)
                item_id = json_item.get('paired_data', {}).get('id') or json_item.get('id')
                if item_id in skip_id:
                    continue

                p_data = PairedData(json_item['paired_data'])

                t_data = CountRubricTraj(pass_n, self.prompt_temp, modality)

                t_data.loads({
                    "paired_data": p_data,
                    "merged_rubric_str": json_item["merged_rubric_str"],
                    "merged_rubric_list": json_item["merged_rubric_list"],
                    "select_rubric_str": json_item["select_rubric_str"],
                    "select_rubric_list": json_item["select_rubric_list"],
                    "golden_rubric": json_item['golden_rubric'],
                    "answer": json_item['answer'],
                }, shuffle=False)


                if "top_left_rubric_file" in self.args:
                    with open(self.args.top_left_rubric_file, "r") as fin_tl:
                        tl_lines = fin_tl.readlines()
                        assert len(tl_lines) == 1
                    tl_item = json.loads(tl_lines[0])

                    top_left_rubric_list = tl_item["top_left_rubric_list"]

                    t_data.select_rubric_list = list(set(t_data.select_rubric_list) | set(top_left_rubric_list))

                t_data.load_n_rubric_judge_conversation()
                yield t_data


    def load_rubric_judge(self, pass_n, input_file, recover_file, modality) -> Traj:

        skip_id = self._recover(recover_file)

        with open(input_file, "r") as fin:

            for line in fin:

                json_item = json.loads(line)
                item_id = json_item.get('paired_data', {}).get('id') or json_item.get('id')
                if item_id in skip_id:
                    continue

                p_data = PairedData(json_item['paired_data'])

                t_data = CountRubricTraj(pass_n, self.prompt_temp, modality)

                t_data.loads({
                    "paired_data": p_data,
                    "merged_rubric_str": json_item["merged_rubric_str"],
                    "merged_rubric_list": json_item["merged_rubric_list"],
                    "select_rubric_str": json_item["select_rubric_str"],
                    "select_rubric_list": json_item["select_rubric_list"],
                    "golden_rubric": json_item['golden_rubric'],
                    "answer": json_item['answer'],
                }, shuffle=False)

                if "top_left_rubric_file" in self.args:
                    with open(self.args.top_left_rubric_file, "r") as fin_tl:
                        tl_lines = fin_tl.readlines()
                        assert len(tl_lines) == 1
                    tl_item = json.loads(tl_lines[0])

                    top_left_rubric_list = tl_item["top_left_rubric_list"]

                    t_data.select_rubric_list = list(set(t_data.select_rubric_list) | set(top_left_rubric_list))

                t_data.load_rubric_judge_conversation()
                yield t_data

    def load_icl_rubric_judge(self, pass_n, input_file, recover_file, same_right_rubric_data, random_right_rubric_data, modality) -> Traj:

        skip_id = self._recover(recover_file)
        assert "same_rubric_icl" in self.args
        if self.args.same_rubric_icl:
            right_rubric_data = random.choice(same_right_rubric_data)
        else:
            right_rubric_data = random.choice(random_right_rubric_data)

        with open(input_file, "r") as fin:

            for line in fin:

                json_item = json.loads(line)

                if self.args.same_rubric_icl:
                    assert right_rubric_data["short_rubric"] == json_item["short_rubric"]
                
                item_id = json_item.get('paired_data', {}).get('id') or json_item.get('id')
                if item_id in skip_id:
                    continue

                p_data = PairedData(json_item['paired_data'])

                t_data = CountRubricTraj(pass_n, self.prompt_temp, modality)

                t_data.loads({
                    "paired_data": p_data,
                    "short_rubric": json_item["short_rubric"],
                    "rubric": json_item["rubric"],
                    "right_rubric_data": right_rubric_data,
                    "answer": json_item['answer'],
                }, shuffle=False)

                t_data.load_icl_rubric_judge_conversation()
                yield t_data


    def load_n_icl_rubric_judge(self, pass_n, input_file, recover_file, rubric2rightlist, random_right_rubric_data, modality ) -> Traj:

        skip_id = self._recover(recover_file)
        count = 0

        with open(input_file, "r") as fin:

            for line in fin:

                json_item = json.loads(line)
                item_id = json_item.get('paired_data', {}).get('id') or json_item.get('id')
                if item_id in skip_id:
                    continue

                p_data = PairedData(json_item['paired_data'])

                t_data = CountRubricTraj(pass_n, self.prompt_temp, modality)

                assert "same_rubric_icl" in self.args
                right_rubric_data_list = []
                select_rubric_list = json_item["select_rubric_list"]
                if self.args.same_rubric_icl:
                    for select_rubric in select_rubric_list:
                        select_short_rubric = extract_rubric_short(select_rubric)
                        if select_short_rubric not in rubric2rightlist:
                            print(f"select rubric not in merged rubric list {count}")
                            count += 1
                            right_rubric_data_list.append(random.choice(random_right_rubric_data))
                        else:
                            right_rubric_data_list.append(random.choice(rubric2rightlist[select_short_rubric]))
                else:
                    right_rubric_data_list = random.sample(random_right_rubric_data, len(select_rubric_list))

                t_data.loads({
                    "paired_data": p_data,
                    "merged_rubric_str": json_item["merged_rubric_str"],
                    "merged_rubric_list": json_item["merged_rubric_list"],
                    "select_rubric_str": json_item["select_rubric_str"],
                    "select_rubric_list": json_item["select_rubric_list"],
                    "golden_rubric": json_item['golden_rubric'],
                    "right_rubric_data_list": right_rubric_data_list,
                    "answer": json_item['answer'],
                }, shuffle=False)
                # if "top_left_rubric_file" in self.args:
                #     with open(self.args.top_left_rubric_file, "r") as fin_tl:
                #         tl_lines = fin_tl.readlines()
                #         assert len(tl_lines) == 1
                #     tl_item = json.loads(tl_lines[0])

                #     top_left_rubric_list = tl_item["top_left_rubric_list"]

                #     t_data.select_rubric_list = list(set(t_data.select_rubric_list) | set(top_left_rubric_list))

                t_data.load_n_icl_rubric_judge_conversation()
                yield t_data

    def find_best_match(self, select_rubric_list, rubric_based_icl_list, rubric_based_select):

        select_short_rubric_set = set([extract_rubric_short(rubric) for rubric in select_rubric_list])


        if not rubric_based_select:

            item = random.choice(rubric_based_icl_list)

            overlap = len(select_short_rubric_set & item["short_rubric_set"])
            item["match_per"] = overlap / len(select_short_rubric_set)
            return item


        best_full_match = None
        best_partial_match = None
        max_overlap = -1

        for item in rubric_based_icl_list:
            if select_short_rubric_set.issubset(item["short_rubric_set"]):
                item["match_per"] = 1.0
                return item

            overlap = len(select_short_rubric_set & item["short_rubric_set"])
            if overlap > max_overlap:
                max_overlap = overlap
                item["match_per"] = overlap / len(select_short_rubric_set)
                best_partial_match = item
        
        return best_partial_match

    def find_best_match(self, select_rubric_list, rubric_based_icl_list, rubric_based_select):

        select_short_rubric_set = set([extract_rubric_short(rubric) for rubric in select_rubric_list])


        if not rubric_based_select:

            item = random.choice(rubric_based_icl_list)

            overlap = len(select_short_rubric_set & item["short_rubric_set"])
            item["match_per"] = overlap / len(select_short_rubric_set | item["short_rubric_set"])
            return item

        max_match_per = -1
        best_partial_match = None

        for item in rubric_based_icl_list:

            overlap = len(select_short_rubric_set & item["short_rubric_set"])
            match_per =  overlap / len(select_short_rubric_set | item["short_rubric_set"])
            if match_per > max_match_per:
                max_match_per = match_per
                item["match_per"] = match_per
                best_partial_match = item
        if max_match_per == 0:
            print("1111111111")
        return best_partial_match

    def load_rubric_based_select_icl_judge(self, pass_n, input_file, recover_file, rubric_based_icl_list, modality) -> Traj:

        skip_id = self._recover(recover_file)

        t_data_list = []

        with open(input_file, "r") as fin:

            for line in tqdm(fin, desc="Building ICL data"):

                json_item = json.loads(line)
                
                item_id = json_item.get('paired_data', {}).get('id') or json_item.get('id')
                if item_id in skip_id:
                    continue

                p_data = PairedData(json_item['paired_data'])

                t_data = CountRubricTraj(pass_n, self.prompt_temp, modality)

                t_data.loads({
                    "paired_data": p_data,
                    "icl_data": self.find_best_match(json_item["select_rubric_list"], rubric_based_icl_list, self.args.rubric_based_select), 
                    "merged_rubric_str": json_item["merged_rubric_str"],
                    "merged_rubric_list": json_item["merged_rubric_list"],
                    "select_rubric_str": json_item["select_rubric_str"],
                    "select_rubric_list": json_item["select_rubric_list"],
                    "golden_rubric": json_item['golden_rubric'],
                    "answer": json_item['answer'],
                }, shuffle=False)

                t_data.load_rubric_based_select_icl_judge_conversation()

                t_data_list.append(t_data)

        for t_data in t_data_list:
            yield t_data
