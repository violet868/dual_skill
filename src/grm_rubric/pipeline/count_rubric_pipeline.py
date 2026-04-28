import json
import os
import time
import copy


from grm_rubric.core.router import Router
from grm_rubric.registry import PIPELINE_REGISTRY
from grm_rubric.registry import DATALOADER_REGISTRY
from grm_rubric.registry import HANDLER_REGISTRY
from grm_rubric.registry import METRICS_REGISTRY
from grm_rubric.utils import comparison
from grm_rubric.utils import extract_rubric_short



### 一个pipeline 对应一次loader，router inference 和 handle；
# 如果 一个任务 需要两种/两次pipeline， 则需要经过两次独立的pipeline，不在一个pipeline里面执行两次推理
@PIPELINE_REGISTRY.register("count_rubric")
class CountRubricPipeline:
    def __init__(self, args):
        
        self.args = args
        self.dataset_loader = DATALOADER_REGISTRY.build(args.data.dataset_loader, args=args.data)

        self.output_maps = {
            "rubric_select": "rubric_select.jsonl",
            "n_rubric_judge": "n_rubric_judge.jsonl",
            "rubric_judge": "rubric_judge.jsonl",
            "icl_rubric_judge": "icl_rubric_judge.jsonl",
            "n_icl_rubric_judge": "n_icl_rubric_judge.jsonl",
            "rubric_based_select_icl_judge": "rubric_based_select_icl_judge.jsonl",
        }

        self.handler = HANDLER_REGISTRY.build(args.data.dataset_handler, args=args, pipeline2output_maps=self.output_maps)
        self.router = Router(args.inference.core, self.handler)
        self.metrics= METRICS_REGISTRY.build(args.inference.metrics, args=args)

    def rubric_select(self):
        dataset_iter = self.dataset_loader.load_iter("rubric_select", **{"pass_n": self.args.inference.pass_n, "recover_file": self.handler.get_output_file("rubric_select"), "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps()["rubric_select"]))
        else:
            ### router and handler, router 类传入了对应handler
            self.router.init_inference_model()
            self.router.run(dataset_iter, "rubric_select")  
        print("==>⏱️ rubric_select pipe [Judge] done...")

    def n_rubric_judge(self):
        dataset_iter = self.dataset_loader.load_iter("n_rubric_judge", **{"pass_n": self.args.inference.pass_n, "input_file": self.handler.get_output_file("rubric_select") , "recover_file": self.handler.get_output_file("n_rubric_judge"), "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps()["n_rubric_judge"]))
        else:
            ### router and handler, router 类传入了对应handler
            self.router.init_inference_model()
            self.router.run(dataset_iter, "n_rubric_judge")  
        print("==>⏱️ n_rubric_judge pipe [Judge] done...")
        self.metrics.show_metrics(self.handler.get_output_file("n_rubric_judge"))
        print("show done...")

        print("[info] count rubric ")
        self.handler.count_rubric(self.handler.get_output_file("n_rubric_judge"), self.args)
        print("[info] count rubric done...")


    def rubric_judge(self):
        dataset_iter = self.dataset_loader.load_iter("rubric_judge", **{"pass_n": self.args.inference.pass_n, "input_file": self.handler.get_output_file("rubric_select") , "recover_file": self.handler.get_output_file("rubric_judge"), "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps()["n_rubric_judge"]))
        else:
            ### router and handler, router 类传入了对应handler
            self.router.init_inference_model()
            self.router.run(dataset_iter, "rubric_judge")  
        print("==>⏱️ n_rubric_judge pipe [Judge] done...")
        self.metrics.show_metrics(self.handler.get_output_file("rubric_judge"))
        print("show done...")

    def icl_rubric_judge(self):
        
        print("[info] pre_icl_rubric_judge")
        pre_input_file = "/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/split_0/mr_from_split_0/qwen3-8b-thining-False-count_rubric-prompt-voting-tp0.0/n_rubric_judge.jsonl"
        pre_output_dir = "/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/icl_rubric_judge/split_0"

        rubric_set = self.handler.pre_icl_rubric_judge(pre_input_file, pre_output_dir)

        rubric_list = list(rubric_set)
        ### 加载其他rubric / same right rubric 的数据
        random_right_rubric_data = []
        for rubric in rubric_list:
            with open(os.path.join(pre_output_dir, rubric, "right.jsonl"), "r") as fin:
                for line in fin:
                    random_right_rubric_data.append(json.loads(line))

        for index, rubric in enumerate(rubric_list):
            same_right_rubric_data = []
            with open(os.path.join(pre_output_dir, rubric, "right.jsonl"), "r") as fin:
                for line in fin:
                    same_right_rubric_data.append(json.loads(line))

            ### 直接重新定义handler 来修改output，然后其他也从这个handler 里面拿outputfile
            print(f"[INFO] now {index} : {rubric}....")
            assert "same_rubric_icl" in self.args.data
            if self.args.data.same_rubric_icl:
                self.output_maps["icl_rubric_judge"] = os.path.join(rubric, "same_from_0" ,"icl_rubric_judge.jsonl")
                self.metrics.metrics_file = os.path.join(self.args.inference.output_dir, rubric, "same_from_0", "accuracy.jsonl")
            else:
                self.output_maps["icl_rubric_judge"] = os.path.join(rubric, "random_from_0" ,"icl_rubric_judge.jsonl")
                self.metrics.metrics_file = os.path.join(self.args.inference.output_dir, rubric, "random_from_0", "accuracy.jsonl")
            self.handler = HANDLER_REGISTRY.build(self.args.data.dataset_handler, args=self.args, pipeline2output_maps=self.output_maps)
            input_rubric_wrong_file = os.path.join(self.args.inference.output_dir, rubric, "wrong.jsonl")
            dataset_iter = self.dataset_loader.load_iter("icl_rubric_judge", **{"pass_n": self.args.inference.pass_n, "input_file": input_rubric_wrong_file, "recover_file": self.handler.get_output_file("icl_rubric_judge"), "same_right_rubric_data": same_right_rubric_data, "random_right_rubric_data": random_right_rubric_data, "modality": self.args.inference.core.inference_model_modality})

            if dataset_iter is None:
                #### [info]这里改，output_maps 没有icl_rubric_judge
                print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps()["icl_rubric_judge"]))
            else:
                self.router = Router(self.args.inference.core, self.handler)
                self.router.init_inference_model()
                self.router.run(dataset_iter, "icl_rubric_judge")
            print("==>⏱️ icl_rubric_judge pipe [Judge] done...")
            ### 改变metrics 的output dir，就可以控制accuracy 的输出
            self.metrics.eval_metrics = dict()
            self.metrics.show_metrics(self.handler.get_output_file("icl_rubric_judge"))
            print("show done...")

    def n_icl_rubric_judge(self):

        pre_input_file = "/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/split_0/mr_from_split_0/qwen3-8b-thining-False-count_rubric-prompt-voting-tp0.0/n_rubric_judge.jsonl"
        pre_output_dir = "/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/icl_rubric_judge/split_0"

        rubric_set = self.handler.pre_icl_rubric_judge(pre_input_file, pre_output_dir)

        rubric_list = list(rubric_set)
        ### 加载其他rubric / same right rubric 的数据
        random_right_rubric_data = []
        for rubric in rubric_list:
            with open(os.path.join(pre_output_dir, rubric, "right.jsonl"), "r") as fin:
                for line in fin:
                    random_right_rubric_data.append(json.loads(line))

        rubric2rightlist = dict()
        for index, rubric in enumerate(rubric_list):
            with open(os.path.join(pre_output_dir, rubric, "right.jsonl"), "r") as fin:
                for line in fin:
                    if rubric not in rubric2rightlist:
                        rubric2rightlist[rubric] = [json.loads(line)]
                    else:
                        rubric2rightlist[rubric].append(json.loads(line))

        assert "same_rubric_icl" in self.args.data
        if self.args.data.same_rubric_icl:
            self.output_maps["n_icl_rubric_judge"] = "n_icl_rubric_judge_same.jsonl"
        else:
            self.output_maps["n_icl_rubric_judge"] = "n_icl_rubric_judge_random.jsonl"

        self.handler = HANDLER_REGISTRY.build(self.args.data.dataset_handler, args=self.args, pipeline2output_maps=self.output_maps)
        self.router = Router(self.args.inference.core, self.handler)

        dataset_iter = self.dataset_loader.load_iter("n_icl_rubric_judge", **{"pass_n": self.args.inference.pass_n, "input_file": self.handler.get_output_file("rubric_select"), "recover_file": self.handler.get_output_file("n_icl_rubric_judge"), "rubric2rightlist": rubric2rightlist, "random_right_rubric_data": random_right_rubric_data, "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps["n_icl_rubric_judge"]))
        else:
            ### router and handler, router 类传入了对应handler
            self.router.init_inference_model()
            self.router.run(dataset_iter, "n_icl_rubric_judge")
        print("==>⏱️ n_icl_rubric_judge pipe [Judge] done...")
        self.metrics.show_metrics(self.handler.get_output_file("n_icl_rubric_judge"))
        print("show done...")

        print("[info] count rubric ")
        self.handler.count_rubric(self.handler.get_output_file("n_icl_rubric_judge"), self.args)
        print("[info] count rubric done...")

    def pro_rubric_based_icl(self, grm_judge_file, rubric_select_file):

        print("[INFO] pro_rubric_based_icl....")
        id2grm_judge = dict()
        id2rubric_select = dict()
        rubric_based_icl_list = []
        with open(grm_judge_file, "r") as fin:
            for line in fin:
                item = json.loads(line)
                id2grm_judge[item["paired_data"]["id"]] = item


        with open(rubric_select_file, "r") as fin:
            for line in fin:
                item = json.loads(line)
                id2rubric_select[item["paired_data"]["id"]] = item

        for key, item in id2rubric_select.items():
            assert key in id2rubric_select
            new_item={
                "paired_data": item["paired_data"],
                "answer": item["answer"],
                "judge_list": item["judge_list"],
                "icl_assistant_output": id2grm_judge[key]["llm_response"][0],
                "short_rubric_set": set([extract_rubric_short(rubric) for rubric in item["select_rubric_list"]]),
                "select_rubric_list": item["select_rubric_list"],
            }
            correct, _ = comparison(id2grm_judge[key]["judge_list"][0], id2grm_judge[key]["answer"])
            if correct:
                rubric_based_icl_list.append(new_item)
        
        return rubric_based_icl_list
                
    def rubric_based_select_icl_judge(self):

        if not self.args.data.rubric_based_select:
            self.output_maps["rubric_based_select_icl_judge"] = "rubric_based_select_icl_judge_random.jsonl"
            self.handler = HANDLER_REGISTRY.build(self.args.data.dataset_handler, args=self.args, pipeline2output_maps=self.output_maps)
            self.router = Router(self.args.inference.core, self.handler)

        grm_judge_file = "/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/grm/split_0/Qwen3-8B-thining-False-fennec_v0-prompt-pass_1-tp0.0/grm.jsonl"
        rubric_select_file = "/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/split_0/mr_from_split_0/qwen3-8b-thining-False-count_rubric-prompt-voting-tp0.0/rubric_select.jsonl"
        rubric_based_icl_list = self.pro_rubric_based_icl(grm_judge_file, rubric_select_file)
        dataset_iter = self.dataset_loader.load_iter("rubric_based_select_icl_judge", **{"pass_n": self.args.inference.pass_n, "input_file": self.args.data.benchmark_rubric_select_file ,"recover_file": self.handler.get_output_file("rubric_based_select_icl_judge"), "rubric_based_icl_list": rubric_based_icl_list, "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps["rubric_based_select_icl_judge"]))
        else:
            ### router and handler, router 类传入了对应handler
            self.router.init_inference_model()
            self.router.run(dataset_iter, "rubric_based_select_icl_judge")  
        print("==>⏱️ rubric_based_select_icl_judge pipe [Judge] done...")
        self.metrics.show_metrics(self.handler.get_output_file("rubric_based_select_icl_judge"))
        print("show done...")

    def run_pipe(self):

        if self.args.inference.manner == "rubric_select":
            self.rubric_select()
        elif self.args.inference.manner == "n_rubric_judge":
            self.n_rubric_judge()
        elif self.args.inference.manner == "rubric_judge":
            self.rubric_judge()
        elif self.args.inference.manner == "count_rubric":
            self.rubric_select()
            self.n_rubric_judge()
        elif self.args.inference.manner == "icl_rubric_judge":
            self.icl_rubric_judge()
        elif self.args.inference.manner == "n_icl_rubric_judge":
            self.n_icl_rubric_judge()
        elif self.args.inference.manner == "rubric_based_select_icl_judge":
            self.rubric_based_select_icl_judge()
        else:
            raise ValueError(f"manner: {self.args.inference.manner} is not supported")