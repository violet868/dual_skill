import os
import threading
from grm_rubric.registry import HANDLER_REGISTRY
import json


@HANDLER_REGISTRY.register("kt_merge_rubric_handler")
class KtMergeRubricHandler:

    def __init__(self, args, pipeline2output_maps):
        
        self.handlers2func = {
            "rubric_gen": self.rubric_gen_handler,
            "rubric_judge": self.rubric_judge_handler,
            "rubric_merge": self.rubric_merge_handler,
        }
        self.handlers2file = {}

        self.output_dir = args.inference.output_dir
        self.pipeline2output_maps = pipeline2output_maps
        self._init_file()
        self.lock = threading.Lock()
        
        
    def _init_file(self):
        
        os.makedirs(self.output_dir, exist_ok=True)
        for k, v in self.pipeline2output_maps.items():
            assert k in self.handlers2func.keys() or 'rubric_merge' in k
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

    def rubric_gen_handler(self, output_file, batch_dataset, **args):
        
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    try:
                        fw.write(data.dumps_rubric_gen() + "\n")
                    except Exception as e:
                        print(f"[Error] rubric_gen_handler ->{e}")


    def rubric_judge_handler(self, output_file, batch_dataset, **args):
        
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    # fw.write(data.dumps_rubric_judge() + "\n")

                    try:
                        fw.write(data.dumps_rubric_judge() + "\n")
                    except Exception as e:
                        print(f"[Error] rubric_judge_handler ->{e}")

    def rubric_merge_handler(self, output_file, batch_dataset, **args):
        
        # import pdb; pdb.set_trace()

        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    try:
                        fw.write(data.dumps_rubric_merge() + "\n")
                    except Exception as e:
                        print(f"[Error] rubric_merge_handler ->{e}")


    def comparison(self, pred, answer):
        
        correct = False
        if pred == 'A' and answer == 0:
            correct = True
        elif pred == 'B' and answer == 1:
            correct = True
        elif pred == 'C' and answer == 2:
            correct = True
        
        return correct, pred

    def gen_merge_input(self, input_file, output_file, turn, is_judge_file = False):
        results = []
        lines = []
        with open(input_file, "r") as fin:
            lines = fin.readlines()

        if len(lines) == 1:
            return True
        
        item_list = []
        for line in lines:
            item = json.loads(line)
            if is_judge_file:
                correct, pred = self.comparison(item["judge_list"][0], item["answer"])
                if not correct:
                    continue
                new_item = {
                    "id": item["paired_data"]["id"],
                    "rubric_list": item["rubric_list"],
                    # "query_list": [item["paired_data"]["query"]["text_content"]],
                }
                item_list.append(new_item)
            else:
                new_item = {
                    "id": item["paired_data"]["id"],
                    "rubric_list": item["rubric_list"],
                    # "query_list": item["query_list"],
                }
                item_list.append(new_item)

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