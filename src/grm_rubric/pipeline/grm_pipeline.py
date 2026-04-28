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
@PIPELINE_REGISTRY.register("grm")
class GrmRewardPipeline:
    def __init__(self, args):
        
        self.args = args
        self.dataset_loader = DATALOADER_REGISTRY.build(args.data.dataset_loader, args=args.data)

        self.pipeline2output_maps = {
            args.inference.pipeline: args.inference.pipeline + ".jsonl",
        }

        self.handler = HANDLER_REGISTRY.build(args.data.dataset_handler, args=args, pipeline2output_maps=self.pipeline2output_maps)
        self.router = Router(args.inference.core, self.handler)
        self.metrics= METRICS_REGISTRY.build(args.inference.metrics, args=args)

    def run_pipe(self):

        if self.args.inference.pipeline != "grm":
            raise ValueError(f"pipeline: {self.args.inference.pipeline} is not supported")

        ###load data
        dataset_iter = self.dataset_loader.load_iter(self.args.inference.pipeline, **{"pass_n": self.args.inference.pass_n, "recover_file": self.handler.get_output_file(self.args.inference.pipeline), "modality": self.args.inference.core.inference_model_modality})
        
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.pipeline2output_maps()[args.inference.pipeline]))
        else:
            ### router and handler, router 类传入了对应handler
            self.router.init_inference_model()
            self.router.run(dataset_iter, self.args.inference.pipeline)   

        print(f"==>⏱️ grm pipe [Judge] done...")
        self.metrics.show_metrics(self.handler.get_output_file(self.args.inference.pipeline))
        
        print("show done...")