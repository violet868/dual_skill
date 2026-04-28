### 不仅dataloader， 还定义tra 的数据结构 以及 操作
import os
import json

import uuid

from grm_rubric.registry import DATALOADER_REGISTRY
from grm_rubric.dataloader.base_loader import BaseLoader
from grm_rubric.dataloader.data import PairedData
from grm_rubric.dataloader.traj_data import Traj
from grm_rubric.prompt.gen_data_prompt import *
from grm_rubric.utils import extract_query

class GenDataTraj(Traj):

    def __init__(self, pass_n=1, prompt_temp="", modality=""):
        super().__init__()

        self.prompt_temp = prompt_temp
        self.modality = modality
        self.pass_n = pass_n ###pass@n
        self.query_list = []
        self.golden_rubric = ""

    def build_gen_query_prompt(self, rubric):

        if self.prompt_temp == "gen_query":
            return gen_query(rubric)
        else:
            raise Exception(f"Not Support {self.prompt_temp}...")

    def load_gen_query_conversation(self):

        assert self.golden_rubric != ""
        prompt = self.build_gen_query_prompt(rubric=self.golden_rubric)

        if self.modality == "language":
            conversation = [{'role': 'user', 'content': prompt}]
        else:
            raise Exception(f"Function load_grm_conversation Not Support Modality {self.modality}")

        for i in range(self.pass_n):
            self.conversations.append(conversation)

    def dumps_gen_query(self):

        for i in range(self.pass_n):

            parsed_query = extract_query(self.llm_response[i])
            self.query_list.append(parsed_query)
            
            if self.modality == "language":
                conversation = {'role': 'assistant', 'content': self.llm_response[i]}
            else:
                raise Exception(f"Function dumps_gen_query Not Support Modality {self.modality}")

            self.conversations[i].append(conversation)
            
        _dump_data = self.dumps()
        return json.dumps(_dump_data, ensure_ascii=False)




@DATALOADER_REGISTRY.register("gen_data_dataloader")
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
        if manner == "gen_query":
            return self.load_gen_query(pass_n=kwargs["pass_n"], recover_file=kwargs["recover_file"], modality=kwargs["modality"])   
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
    
    def load_gen_query(self, pass_n, recover_file, modality) -> Traj:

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

            t_data = GenDataTraj(pass_n=pass_n, prompt_temp=self.prompt_temp, modality=modality)

            if "golden_rubric" in json_item:
                t_data.loads({"paired_data": p_data, "golden_rubric": json_item['golden_rubric']}, shuffle=True)
            else:
                t_data.loads({"paired_data": p_data}, shuffle=True)

            # t_data.loads({"paired_data": p_data}, shuffle=True)
            t_data.load_gen_query_conversation()
            yield t_data
