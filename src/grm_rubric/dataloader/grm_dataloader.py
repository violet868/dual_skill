### 不仅dataloader， 还定义tra 的数据结构 以及 操作
import os
import json

import uuid

from grm_rubric.registry import DATALOADER_REGISTRY
from grm_rubric.dataloader.base_loader import BaseLoader
from grm_rubric.dataloader.data import PairedData
from grm_rubric.dataloader.traj_data import Traj
from grm_rubric.prompt.grm_prompt import *
from grm_rubric.utils import extract_predict

class GrmTraj(Traj):

    def __init__(self, pass_n=1, prompt_temp="", modality=""):
        super().__init__()

        self.prompt_temp = prompt_temp
        self.modality = modality
        self.pass_n = pass_n ###pass@n
        self.judge_list = []  ### 保存pass@n 结果

    def build_grm_prompt(self, query, response_1, response_2):

        if self.prompt_temp == "fennec_v0":
            return build_pairwise_judge_prompt_fennec_v0(query, response_1, response_2)
        elif self.prompt_temp == "fennec_v1":
            return build_pairwise_judge_prompt_fennec_v1(query, response_1, response_2)
        elif self.prompt_temp == "direct_judge":
            return build_pairwise_judge_prompt_direct_judge(query, response_1, response_2)
        elif self.prompt_temp == "modified_direct_judge":
            return build_modified_direct_judge_prompt(query, response_1, response_2)
        else:
            raise Exception(f"Not Support {prompt_temp}...")

    def load_grm_conversation(self):

        prompt = self.build_grm_prompt(query=self.query['text_content'], response_1=self.response_1['text_content'], response_2=self.response_2['text_content'])

        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_grm_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_grm(self):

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



@DATALOADER_REGISTRY.register("grm_dataloader")
class GrmDataLoader(BaseLoader):
    
    def __init__(self, args):
        super().__init__(args)

        self.dataset_file = self.args['dataset_file']
        self.prompt_temp = self.args['prompt_temp']


    def load_iter(self, pipeline, **kwargs):
        if pipeline == "grm":
            return self.load_grm(pass_n=kwargs["pass_n"], recover_file=kwargs["recover_file"], modality=kwargs["modality"])   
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
    
    def load_grm(self, pass_n, recover_file, modality) -> Traj:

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

            t_data = GrmTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)

            # if "golden_rubric" in json_item:
            #     t_data.loads({"paired_data": p_data, "golden_rubric": json_item['golden_rubric']}, shuffle=True)
            # else:
            #     t_data.loads({"paired_data": p_data}, shuffle=True)

            t_data.loads({"paired_data": p_data}, shuffle=True)
            t_data.load_grm_conversation()
            yield t_data