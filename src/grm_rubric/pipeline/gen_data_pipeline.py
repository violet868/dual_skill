import json
import os
import time

from grm_rubric.core.router import Router

from grm_rubric.registry import PIPELINE_REGISTRY
from grm_rubric.registry import DATALOADER_REGISTRY
from grm_rubric.registry import HANDLER_REGISTRY
from grm_rubric.registry import METRICS_REGISTRY


### 一个pipeline 对应一次loader，router inference 和 handle；
# 如果 一个任务 需要两种/两次pipeline， 则需要经过两次独立的pipeline，不在一个pipeline里面执行两次推理
@PIPELINE_REGISTRY.register("gen_data")
class RubricGrmPipeline:
    def __init__(self, args):
        
        self.args = args
        self.dataset_loader = DATALOADER_REGISTRY.build(args.data.dataset_loader, args=args.data)

        self.output_maps = {
            "gen_rubric": "gen_rubric.jsonl", 
            "gen_query": "gen_query.jsonl",
        }

        self.handler = HANDLER_REGISTRY.build(args.data.dataset_handler, args=args, pipeline2output_maps=self.output_maps)
        self.router = Router(args.inference.core, self.handler)
        self.metrics= METRICS_REGISTRY.build(args.inference.metrics, args=args)

    def gen_query(self):
        dataset_iter = self.dataset_loader.load_iter("gen_query", **{"pass_n": self.args.inference.pass_n, "recover_file": self.handler.get_output_file("gen_query"), "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps()["gen_query"]))
        else:
            self.router.init_inference_model()
            self.router.run(dataset_iter, "gen_query")  
        print("==>⏱️ gen_query pipe [gen data] done...")

    def run_pipe(self):

        if self.args.inference.manner == "gen_query":
            self.gen_query()
