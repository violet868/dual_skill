### 不仅dataloader， 还定义tra 的数据结构 以及 操作
import os
import json

import uuid

from grm_rubric.registry import DATALOADER_REGISTRY
from grm_rubric.dataloader.base_loader import BaseLoader
from grm_rubric.dataloader.data import PairedData
from grm_rubric.dataloader.traj_data import Traj
from grm_rubric.prompt.grm_rubric_prompt import *
from grm_rubric.prompt.gen_data_prompt import *
from grm_rubric.utils import extract_rubric
from grm_rubric.utils import extract_openrubric_predict, extract_predict


class GrmRubricTraj(Traj):

    def __init__(self, pass_n=1, prompt_temp="", modality=""):
        super().__init__()

        self.prompt_temp = prompt_temp
        self.modality = modality
        self.pass_n = pass_n ###pass@n
        self.judge_list = []  ### 保存pass@n 结果
        self.rubric_list = []
        self.golden_rubric = ""

    def build_rubric_gen_prompt(self, query, response_1, response_2):

        if self.prompt_temp == "open_rubric":
            return rubric_gen_prompt_openrubric(query)
        elif self.prompt_temp == "rubric_v0":
            return rubric_gen_prompt_v0(query)
        elif self.prompt_temp == "rubric_v1":
            return rubric_gen_prompt_v1(query, response_1, response_2)
        elif self.prompt_temp == "rubric_v0_contrast":
            return rubric_gen_prompt_contrast_v0(query, response_1, response_2)
        elif self.prompt_temp == "rubric_gen_prompt_simplied":
            return rubric_gen_prompt_simplied(query)
        elif self.prompt_temp == "fine_grained":
            return rubric_gen_prompt_fine_grained(query, response_1, response_2)
        elif self.prompt_temp == "rubric_v3":
            return rubric_gen_prompt_v3(query, response_1, response_2)    
        else:
            raise Exception(f"Not Support {self.prompt_temp}...")

    def load_rubric_gen_conversation(self):

        prompt = self.build_rubric_gen_prompt(query=self.query['text_content'], response_1=self.response_1['text_content'], response_2=self.response_2['text_content'])

        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_grm_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_rubric_gen(self):

        for i in range(self.pass_n):

            parsed_rubric = extract_rubric(self.llm_response[i])
            self.rubric_list.append(parsed_rubric)
            
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_grm Not Support Modality {self.modality}")

            self.conversations[i].append(conversation)
            
        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)

    def build_rubric_judge_prompt(self, query, rubric ,response_1, response_2):
        if self.prompt_temp == "open_rubric":
            return rubric_judge_prompt_openrubric(query,rubric ,response_1, response_2)
        elif  self.prompt_temp == "rubric_v0":
            return rubric_judge_prompt_v0(query,rubric, response_1, response_2)
        elif self.prompt_temp == "rubric_v1":
            return rubric_judge_prompt_v1(query, rubric, response_1, response_2)
        elif self.prompt_temp == "rubric_v0_contrast":
            return rubric_judge_prompt_v0(query, rubric, response_1, response_2)
        elif self.prompt_temp == "fine_grained":
            return rubric_judge_prompt_fine_grained(query, rubric, response_1, response_2)
        elif self.prompt_temp == "rubric_v3":
            return rubric_judge_prompt_v3(query, rubric, response_1, response_2)
        else:
            raise Exception(f"Not Support {self.prompt_temp}...")

    
    def load_rubric_judge_conversation(self):
        for i in range(self.pass_n):
            prompt = self.build_rubric_judge_prompt(query=self.query['text_content'], rubric=self.rubric_list[i] ,response_1=self.response_1['text_content'], response_2=self.response_2['text_content'])

            if self.modality == "language":
                conversation = [{'role': 'user', 'content': prompt}]
            else:
                raise Exception(f"Function load_rubric_judge_conversation Not Support Modality {self.modality}")
        
            self.conversations.append(conversation)

    def dumps_rubric_judge(self):

        for i in range(self.pass_n):
            if self.prompt_temp == "open_rubric":
                parsed_result = extract_openrubric_predict(self.llm_response[i])
            elif self.prompt_temp == "rubric_v0" or self.prompt_temp == "rubric_v0_contrast" or self.prompt_temp == "rubric_v1" or self.prompt_temp == "fine_grained" or self.prompt_temp == "rubric_v3":
                parsed_result = extract_predict(self.llm_response[i])
            else:
                raise Exception(f"Not Support {prompt_temp}...")

            self.judge_list.append(parsed_result)
            
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_grm Not Support Modality {self.modality}")

            self.conversations[i].append(conversation)
            
        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)




@DATALOADER_REGISTRY.register("grm_rubric_dataloader")
class GrmRubricDataLoader(BaseLoader):
    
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
        if manner == "rubric_gen":
            return self.load_rubric_gen(pass_n=kwargs["pass_n"], recover_file=kwargs["recover_file"], modality=kwargs["modality"])   
        elif manner == "rubric_judge":
            return self.load_rubric_judge(pass_n=kwargs["pass_n"], input_file= kwargs["input_file"], recover_file=kwargs["recover_file"],modality=kwargs["modality"])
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
    
    def load_rubric_gen(self, pass_n, recover_file, modality) -> Traj:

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

            t_data = GrmRubricTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)

            if "golden_rubric" in json_item:
                t_data.loads({"paired_data": p_data, "golden_rubric": json_item['golden_rubric']}, shuffle=True)
            else:
                t_data.loads({"paired_data": p_data}, shuffle=True)

            # t_data.loads({"paired_data": p_data}, shuffle=True)
            t_data.load_rubric_gen_conversation()
            yield t_data

    def load_rubric_judge(self, pass_n, input_file, recover_file, modality) -> Traj:

        skip_id = self._recover(recover_file)
        # import pdb; pdb.set_trace()
        
        with_gr = False
        if "with_gr" in self.args and self.args.with_gr == True:
            input_file = self.args.dataset_file
            with_gr = True


        with open(input_file, "r") as fin:

            for line in fin:

                json_item = json.loads(line)
                item_id = json_item.get('paired_data', {}).get('id') or json_item.get('id')
                if item_id in skip_id:
                    continue

                if with_gr == True:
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

                    t_data = GrmRubricTraj(pass_n, self.prompt_temp, modality)

                    t_data.loads({
                        "paired_data": p_data,
                        "rubric_list": [json_item['golden_rubric']],
                        "golden_rubric": json_item['golden_rubric'],
                    }, shuffle=True)

                else:
                    p_data = PairedData(json_item['paired_data'])

                    t_data = GrmRubricTraj(pass_n, self.prompt_temp, modality)

                    t_data.loads({
                        "paired_data": p_data,
                        "rubric_list": json_item["rubric_list"],
                        "golden_rubric": json_item['golden_rubric'],
                        "answer": json_item['answer'],
                    }, shuffle=False)

                t_data.load_rubric_judge_conversation()
                yield t_data