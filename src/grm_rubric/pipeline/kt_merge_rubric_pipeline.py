import json
import os
import time
from pathlib import Path

from grm_rubric.core.router import Router

from grm_rubric.registry import PIPELINE_REGISTRY
from grm_rubric.registry import DATALOADER_REGISTRY
from grm_rubric.registry import HANDLER_REGISTRY
from grm_rubric.registry import METRICS_REGISTRY


### 一个pipeline 对应一次loader，router inference 和 handle；
# 如果 一个任务 需要两种/两次pipeline， 则需要经过两次独立的pipeline，不在一个pipeline里面执行两次推理
@PIPELINE_REGISTRY.register("kt_merge_rubric")
class KtMergeRubricPipeline:
    def __init__(self, args):
        
        self.args = args
        self.dataset_loader = DATALOADER_REGISTRY.build(args.data.dataset_loader, args=args.data)

        self.output_maps = {
            "rubric_gen": "rubric_gen.jsonl",
            "rubric_judge": "rubric_judge.jsonl",
            "rubric_merge_input_0": "rubric_merge_input_0.jsonl",
        }
        self.handler = HANDLER_REGISTRY.build(args.data.dataset_handler, args=args, pipeline2output_maps=self.output_maps)
        self.router = Router(args.inference.core, self.handler)
        self.metrics= METRICS_REGISTRY.build(args.inference.metrics, args=args)

    def get_file_list(self, pattern):
        folder = Path(self.args.inference.output_dir)

        files = sorted(
            folder.glob(pattern),
            key=lambda x: int(x.stem.split("_")[-1])
        )

        file_names = [f.name for f in files]
        print("exit_file_names: ",file_names)
        # import pdb;pdb.set_trace()
        return file_names

    def rubric_gen(self):
        dataset_iter = self.dataset_loader.load_iter("rubric_gen", **{"pass_n": self.args.inference.pass_n, "recover_file": self.handler.get_output_file("rubric_gen"), "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps()["rubric_gen"]))
        else:
            ### router and handler, router 类传入了对应handler
            self.router.init_inference_model()
            self.router.run(dataset_iter, "rubric_gen")  
        print("==>⏱️ rubric_gen pipe [Judge] done...")

    def rubric_judge(self):
        dataset_iter = self.dataset_loader.load_iter("rubric_judge", **{"pass_n": self.args.inference.pass_n, "input_file": self.handler.get_output_file("rubric_gen") , "recover_file": self.handler.get_output_file("rubric_judge"), "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps()["rubric_judge"]))
        else:
            ### router and handler, router 类传入了对应handler
            self.router.init_inference_model()
            self.router.run(dataset_iter, "rubric_judge")  
        print("==>⏱️ rubric_judge pipe [Judge] done...")
        self.metrics.show_metrics(self.handler.get_output_file("rubric_judge"))
        print("show done...")

    def rubric_merge(self, max_input_file, max_output_file):
        dataset_iter = self.dataset_loader.load_iter("rubric_merge", **{"pass_n": self.args.inference.pass_n, "input_file": self.handler.get_output_file(max_input_file) , "recover_file": self.handler.get_output_file(max_output_file), "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps()[max_output_file]))
        else:
            ### router and handler, router 类传入了对应handler
            self.router.init_inference_model()
            self.router.run(dataset_iter, "rubric_merge", output_file=self.handler.get_output_file(max_output_file))  
        print("==>⏱️ rubric_merge pipe [Judge] done...")
        # self.metrics.show_metrics(self.handler.get_output_file("rubric_judge"))
        # print("show done...")

    def kt_merge_rubric(self):
        self.rubric_gen()
        self.rubric_judge()
        self.handler.gen_merge_input(input_file=self.handler.get_output_file("rubric_judge"), output_file=self.handler.get_output_file("rubric_merge_input_0"),  turn=0, is_judge_file=True)
        stop = False
        while not stop:
            ### 断点重续，找到现在第几轮了
            input_files = self.get_file_list("rubric_merge_input_*.jsonl")
            # import pdb;pdb.set_trace()
            max_input_file = max(
                input_files,
                key=lambda x: int(x.split("_")[-1].split(".")[0])
            )
            max_output_file = max_input_file.replace("input", "output")
            max_turn = int(max_input_file.split("_")[-1].split(".")[0])
            print("[info] max_input_file: ", max_input_file)
            print("[info] max_turn: ", max_turn)
            self.output_maps.update({
                max_input_file.replace(".jsonl", ""): max_input_file,
                max_output_file.replace(".jsonl", ""): max_output_file,
            })
            # import pdb; pdb.set_trace()
            self.handler = HANDLER_REGISTRY.build(self.args.data.dataset_handler, args=self.args, pipeline2output_maps=self.output_maps)
            print("[info] now running on turn: ", max_turn)
            self.rubric_merge(max_input_file.replace(".jsonl", ""), max_output_file.replace(".jsonl", ""))
            stop = self.handler.gen_merge_input(input_file=self.handler.get_output_file(max_output_file.replace(".jsonl", "")), output_file=os.path.join(self.args.inference.output_dir, "rubric_merge_input_" + str(max_turn + 1) + ".jsonl"),  turn=max_turn + 1, is_judge_file=False)
            print(f"[info] rubric_merge turn-{max_turn} done!")
        print("kt merge rubric done!!!")

    def run_pipe(self):

        if self.args.inference.manner == "rubric_gen":
            self.rubric_gen()
        elif self.args.inference.manner == "rubric_judge":
            self.rubric_judge()
        elif self.args.inference.manner == "rubric_merge":
            self.rubric_merge()
        elif self.args.inference.manner == "kt_merge_rubric":
            ### run_all
            self.kt_merge_rubric()
        else:
            raise ValueError(f"manner: {self.args.inference.manner} is not supported")