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
@PIPELINE_REGISTRY.register("dual_skill")
class DualSkillPipeline:
    def __init__(self, args):
        
        self.args = args
        self.dataset_loader = DATALOADER_REGISTRY.build(args.data.dataset_loader, args=args.data)
        self.output_maps = {
            "gen_shared_rubric": "gen_shared_rubric.jsonl",
            "merge_rubric_input_0": "merge_rubric_input_0.jsonl",
            "gen_skill": "gen_skill.jsonl",
            "mine_wrong_direct_judge": "mine_wrong_direct_judge.jsonl",
            "select_reward_skill": "select_reward_skill.jsonl",
            "judge_with_reward_skill": "judge_with_reward_skill.jsonl",
            "select_rubric_for_eval": "select_rubric_for_eval.jsonl",
            "judge_with_selected_rubric": "judge_with_selected_rubric.jsonl",
        }
        self.handler = HANDLER_REGISTRY.build(args.data.dataset_handler, args=args, pipeline2output_maps=self.output_maps)
        self.router = Router(args.inference.core, self.handler)
        self.metrics= METRICS_REGISTRY.build(args.inference.metrics, args=args)

    @staticmethod
    def _get_arg_value(obj, key, default=None):
        if hasattr(obj, "get"):
            return obj.get(key, default)
        return getattr(obj, key, default)

    @staticmethod
    def _sorted_part_files(split_dir):
        return sorted(
            Path(split_dir).glob("part_*.jsonl"),
            key=lambda x: int(x.stem.split("_")[-1]),
        )

    def _prepare_direct_judge_dataset(self):
        split_dir = Path(self._get_arg_value(self.args.data, "split_dir"))
        num_parts = int(self._get_arg_value(self.args.data, "num_parts", 5))

        merged_dataset_file = self._get_arg_value(self.args.data, "merged_dataset_file", None)
        if merged_dataset_file is None:
            merged_dataset_file = split_dir.parent / f"{split_dir.name}_first_{num_parts}parts_merged.jsonl"
        else:
            merged_dataset_file = Path(merged_dataset_file)

        part_files = self._sorted_part_files(split_dir)[:num_parts]
        if len(part_files) < num_parts:
            raise ValueError(f"Expected at least {num_parts} part files under {split_dir}, found {len(part_files)}")

        merged_dataset_file.parent.mkdir(parents=True, exist_ok=True)

        total = 0
        with open(merged_dataset_file, "w", encoding="utf-8") as fout:
            for part_file in part_files:
                with open(part_file, "r", encoding="utf-8") as fin:
                    for line in fin:
                        if not line.strip():
                            continue
                        fout.write(line)
                        total += 1

        print(f"[info] merged {len(part_files)} part files into {merged_dataset_file}, total={total}")
        return merged_dataset_file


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

    
    def gen_shared_rubric(self):

        dataset_iter = self.dataset_loader.load_iter("gen_shared_rubric", **{"pass_n": self.args.inference.pass_n, "recover_file": self.handler.get_output_file("gen_shared_rubric"), "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps()["gen_shared_rubric"]))
        else:
            ### router and handler, router 类传入了对应handler
            self.router.init_inference_model()
            self.router.run(dataset_iter, "gen_shared_rubric")  
        print("==>⏱️ gen_shared_rubric pipe [Judge] done...")


    def merge_rubric(self, max_input_file, max_output_file):
        dataset_iter = self.dataset_loader.load_iter("merge_rubric", **{"pass_n": self.args.inference.pass_n, "input_file": self.handler.get_output_file(max_input_file) , "recover_file": self.handler.get_output_file(max_output_file), "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps()[max_output_file]))
        else:
            ### router and handler, router 类传入了对应handler
            self.router.init_inference_model()
            self.router.run(dataset_iter, "merge_rubric", output_file=self.handler.get_output_file(max_output_file))  
        print("==>⏱️ merge_rubric pipe [Judge] done...")


    def kt_merge_rubrics(self):

        self.handler.gen_merge_input(input_file=self.handler.get_output_file("gen_shared_rubric"), output_file=self.handler.get_output_file("merge_rubric_input_0"),  turn=0, is_judge_file=True)
        stop = False
        while not stop:
            ### 断点重续，找到现在第几轮了
            input_files = self.get_file_list("merge_rubric_input_*.jsonl")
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
            self.merge_rubric(max_input_file.replace(".jsonl", ""), max_output_file.replace(".jsonl", ""))
            stop = self.handler.gen_merge_input(input_file=self.handler.get_output_file(max_output_file.replace(".jsonl", "")), output_file=os.path.join(self.args.inference.output_dir, "merge_rubric_input_" + str(max_turn + 1) + ".jsonl"),  turn=max_turn + 1)
            print(f"[info] merge_rubric turn-{max_turn} done!")
        print("kt merge rubric done!!!")

    def gen_skill(self):
        dataset_iter = self.dataset_loader.load_iter("gen_skill", **{"pass_n": self.args.inference.pass_n, "recover_file": self.handler.get_output_file("gen_skill"), "modality": self.args.inference.core.inference_model_modality})
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip grm...".format(self.output_maps["gen_skill"]))
        else:
            self.router.init_inference_model()
            self.router.run(dataset_iter, "gen_skill")
        print("==>⏱️ gen_skill pipe done...")

    def mine_wrong_direct_judge(self):
        merged_dataset_file = self._prepare_direct_judge_dataset()
        self.dataset_loader.dataset_file = str(merged_dataset_file)

        dataset_iter = self.dataset_loader.load_iter(
            "mine_wrong_direct_judge",
            **{
                "pass_n": self.args.inference.pass_n,
                "recover_file": self.handler.get_output_file("mine_wrong_direct_judge"),
                "modality": self.args.inference.core.inference_model_modality,
            },
        )
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip mine_wrong_direct_judge...".format(self.output_maps["mine_wrong_direct_judge"]))
        else:
            self.router.init_inference_model()
            self.router.run(dataset_iter, "mine_wrong_direct_judge")

        print("==>⏱️ mine_wrong_direct_judge pipe [Judge] done...")
        judge_output_file = self.handler.get_output_file("mine_wrong_direct_judge")
        self.metrics.show_metrics(judge_output_file)

        split_dir = Path(self._get_arg_value(self.args.data, "split_dir"))
        num_parts = int(self._get_arg_value(self.args.data, "num_parts", 5))
        wrong_output_file = self._get_arg_value(self.args.data, "wrong_sample_file", None)
        if wrong_output_file is None:
            wrong_output_file = split_dir.parent / f"{split_dir.name}_first_{num_parts}parts_wrong_by_direct_judge.jsonl"
        stats_output_file = self._get_arg_value(self.args.data, "wrong_sample_stats_file", None)
        if stats_output_file is None:
            stats_output_file = split_dir.parent / f"{split_dir.name}_first_{num_parts}parts_wrong_by_direct_judge_stats.json"

        stats = self.handler.extract_wrong_direct_judge_samples(
            judge_output_file=judge_output_file,
            wrong_output_file=wrong_output_file,
            stats_output_file=stats_output_file,
        )
        print(f"[info] wrong samples saved to: {wrong_output_file}")
        print(f"[info] wrong sample stats: {json.dumps(stats, ensure_ascii=False)}")
        print("show done...")

    def select_reward_skill(self):
        dataset_iter = self.dataset_loader.load_iter(
            "select_reward_skill",
            **{
                "pass_n": self.args.inference.pass_n,
                "recover_file": self.handler.get_output_file("select_reward_skill"),
                "modality": self.args.inference.core.inference_model_modality,
            },
        )
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip select_reward_skill...".format(self.output_maps["select_reward_skill"]))
        else:
            self.router.init_inference_model()
            self.router.run(dataset_iter, "select_reward_skill")
        print("==>⏱️ select_reward_skill pipe done...")

    def judge_with_reward_skill(self):
        dataset_iter = self.dataset_loader.load_iter(
            "judge_with_reward_skill",
            **{
                "pass_n": self.args.inference.pass_n,
                "input_file": self.handler.get_output_file("select_reward_skill"),
                "recover_file": self.handler.get_output_file("judge_with_reward_skill"),
                "modality": self.args.inference.core.inference_model_modality,
            },
        )
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip judge_with_reward_skill...".format(self.output_maps["judge_with_reward_skill"]))
        else:
            self.router.init_inference_model()
            self.router.run(dataset_iter, "judge_with_reward_skill")
        print("==>⏱️ judge_with_reward_skill pipe [Judge] done...")
        self.metrics.show_metrics(self.handler.get_output_file("judge_with_reward_skill"))
        print("show done...")

    def select_rubric_for_eval(self):
        dataset_iter = self.dataset_loader.load_iter(
            "select_rubric_for_eval",
            **{
                "pass_n": self.args.inference.pass_n,
                "recover_file": self.handler.get_output_file("select_rubric_for_eval"),
                "modality": self.args.inference.core.inference_model_modality,
            },
        )
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip select_rubric_for_eval...".format(self.output_maps["select_rubric_for_eval"]))
        else:
            self.router.init_inference_model()
            self.router.run(dataset_iter, "select_rubric_for_eval")
        print("==>⏱️ select_rubric_for_eval pipe done...")

    def judge_with_selected_rubric(self):
        dataset_iter = self.dataset_loader.load_iter(
            "judge_with_selected_rubric",
            **{
                "pass_n": self.args.inference.pass_n,
                "input_file": self.handler.get_output_file("select_rubric_for_eval"),
                "recover_file": self.handler.get_output_file("judge_with_selected_rubric"),
                "modality": self.args.inference.core.inference_model_modality,
            },
        )
        if dataset_iter is None:
            print("==>😎 Found existing file: {}, Skip judge_with_selected_rubric...".format(self.output_maps["judge_with_selected_rubric"]))
        else:
            self.router.init_inference_model()
            self.router.run(dataset_iter, "judge_with_selected_rubric")
        print("==>⏱️ judge_with_selected_rubric pipe [Judge] done...")
        self.metrics.show_metrics(self.handler.get_output_file("judge_with_selected_rubric"))
        print("show done...")

    def run_pipe(self):
        if self.args.inference.manner == "gen_shared_rubric":
            self.gen_shared_rubric()
        elif self.args.inference.manner == "kt_merge_rubrics":
            self.kt_merge_rubrics()
        elif self.args.inference.manner == "gen_skill":
            self.gen_skill()
        elif self.args.inference.manner == "mine_wrong_direct_judge":
            self.mine_wrong_direct_judge()
        elif self.args.inference.manner == "select_reward_skill":
            self.select_reward_skill()
        elif self.args.inference.manner == "judge_with_reward_skill":
            self.judge_with_reward_skill()
        elif self.args.inference.manner == "select_rubric_for_eval":
            self.select_rubric_for_eval()
        elif self.args.inference.manner == "judge_with_selected_rubric":
            self.judge_with_selected_rubric()
        else:
            raise ValueError(f"manner: {self.args.inference.manner} is not supported")
