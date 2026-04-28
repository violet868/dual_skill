import os
import threading
from grm_rubric.registry import HANDLER_REGISTRY
from grm_rubric.utils import is_similar
from tqdm import tqdm
import json
import matplotlib.pyplot as plt
import re
import numpy as np
from grm_rubric.utils import extract_rubric_short
from grm_rubric.utils import comparison


def build_abbr(name):
    """
    自动生成缩写，比如：
    Final Answer Accuracy -> FAA
    Logical Flow -> LF
    """
    return name
    words = name.split()
    if len(words) == 1:
        return name[:3].upper()
    return "".join([w[0].upper() for w in words])


# def plot_rubric_scatter(merged_rubric2acc_fre, output_dir):

#     x = []  # fre
#     y = []  # acc
#     labels = []

#     data = []

#     # ===== 数据准备 =====
#     for rubric, stat in merged_rubric2acc_fre.items():
#         fre = stat["fre"]
#         acc = stat["acc"]

#         short_name = extract_rubric_short(rubric)
#         abbr = build_abbr(short_name)

#         x.append(fre)
#         y.append(acc)
#         labels.append(abbr)

#         data.append((abbr, acc, fre, stat["count"]))

#     # ===== 按 count 排序（给 bar 用）=====
#     data_sorted = sorted(data, key=lambda x: x[3], reverse=True)

#     abbrs = [d[0] for d in data_sorted]
#     accs = [d[1] for d in data_sorted]
#     fres = [d[2] for d in data_sorted]

#     # ===== 画图 =====
#     fig, axes = plt.subplots(1, 2, figsize=(16, 6))

#     # =======================
#     # 1️⃣ Scatter 图
#     # =======================
#     axes[0].scatter(x, y)

#     for i in range(len(labels)):
#         axes[0].text(x[i], y[i], labels[i], fontsize=8)

#     axes[0].set_xlabel("Frequency (fre)")
#     axes[0].set_ylabel("Accuracy (acc)")
#     axes[0].set_title("Rubric Distribution: Frequency vs Accuracy")
#     axes[0].grid(True)

#     # =======================
#     # 2️⃣ Bar 图
#     # =======================
#     bar_width = 0.35
#     index = np.arange(len(abbrs))

#     axes[1].bar(index - bar_width/2, accs, bar_width, label='Accuracy')
#     axes[1].bar(index + bar_width/2, fres, bar_width, label='Frequency')

#     axes[1].set_title('Accuracy and Frequency by Rubric (Sorted by Count)')
#     axes[1].set_xlabel('Rubric (Abbreviation)')
#     axes[1].set_ylabel('Score')

#     axes[1].set_xticks(index)
#     axes[1].set_xticklabels(abbrs, rotation=45, ha='right')

#     axes[1].legend()

#     # ===== 保存 =====
#     plt.tight_layout()
#     plt.savefig(os.path.join(output_dir, "rubric_analysis.png"), dpi=300, bbox_inches="tight")
#     plt.close()

def plot_rubric_scatter(merged_rubric2acc_fre, output_path):

    x = []  # fre
    y = []  # acc
    labels = []

    data = []

    # ===== 数据准备 =====
    for rubric, stat in merged_rubric2acc_fre.items():
        fre = stat["fre"]
        acc = stat["acc"]
        cnt = stat["count"]

        short_name = extract_rubric_short(rubric)
        abbr = build_abbr(short_name)

        x.append(fre)
        y.append(acc)
        labels.append(abbr)

        data.append((abbr, acc, fre, cnt))

    # ===== 排序 =====
    data_by_count = sorted(data, key=lambda x: x[3], reverse=True)
    data_by_acc = sorted(data, key=lambda x: x[1], reverse=True)

    # ===== 拆数据 =====
    def unpack(data_list):
        abbrs = [d[0] for d in data_list]
        accs = [d[1] for d in data_list]
        fres = [d[2] for d in data_list]
        return abbrs, accs, fres

    abbrs_c, accs_c, fres_c = unpack(data_by_count)
    abbrs_a, accs_a, fres_a = unpack(data_by_acc)

    # ===== 画图 =====
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))

    # =======================
    # 1️⃣ Scatter
    # =======================
    axes[0].scatter(x, y)

    for i in range(len(labels)):
        axes[0].text(x[i], y[i], labels[i], fontsize=8)

    axes[0].set_xlabel("Frequency (fre)")
    axes[0].set_ylabel("Accuracy (acc)")
    axes[0].set_title("Rubric Distribution: Frequency vs Accuracy")
    axes[0].grid(True)

    # （可选）划分象限 👉 强烈推荐
    axes[0].axhline(y=np.mean(y), linestyle='--')
    axes[0].axvline(x=np.mean(x), linestyle='--')

    # =======================
    # 2️⃣ Bar（按 count 排序）
    # =======================
    bar_width = 0.35
    index = np.arange(len(abbrs_c))

    axes[1].bar(index - bar_width/2, accs_c, bar_width, label='Accuracy')
    axes[1].bar(index + bar_width/2, fres_c, bar_width, label='Frequency')

    axes[1].set_title('Sorted by Count')
    axes[1].set_xticks(index)
    axes[1].set_xticklabels(abbrs_c, rotation=45, ha='right')
    axes[1].legend()

    # =======================
    # 3️⃣ Bar（按 acc 排序）🔥
    # =======================
    index2 = np.arange(len(abbrs_a))

    axes[2].bar(index2 - bar_width/2, accs_a, bar_width, label='Accuracy')
    axes[2].bar(index2 + bar_width/2, fres_a, bar_width, label='Frequency')

    axes[2].set_title('Sorted by Accuracy')
    axes[2].set_xticks(index2)
    axes[2].set_xticklabels(abbrs_a, rotation=45, ha='right')
    axes[2].legend()

    # ===== 保存 =====
    plt.tight_layout()
    plt.savefig(output_path,
                dpi=300, bbox_inches="tight")
    plt.close()


def find_top_left_quadrant(merged_rubric2acc_fre):
    # ===== 计算平均值 =====
    acc_list = [stat["acc"] for stat in merged_rubric2acc_fre.values()]
    fre_list = [stat["fre"] for stat in merged_rubric2acc_fre.values()]

    avg_acc = sum(acc_list) / len(acc_list)
    avg_fre = sum(fre_list) / len(fre_list)

    print(f"\n[Average] acc={avg_acc:.3f}, fre={avg_fre:.3f}")

    # ===== 筛选左上角 =====
    top_left = []

    for rubric, stat in merged_rubric2acc_fre.items():
        if stat["acc"] > avg_acc and stat["fre"] < avg_fre:
            top_left.append((rubric, stat))

    # ===== 按 acc 排序（高优先）=====
    top_left_sorted = sorted(
        top_left,
        key=lambda x: x[1]["acc"],
        reverse=True
    )

    print("\n[Top-Left Quadrant: High ACC & Low FRE]")
    for rubric, stat in top_left_sorted:
        print(f"{rubric:40} | acc={stat['acc']:.3f} | fre={stat['fre']:.3f} | count={stat['count']}")

    return top_left_sorted

@HANDLER_REGISTRY.register("count_rubric_handler")
class CountRubricHandler:

    def __init__(self, args, pipeline2output_maps):

        self.args = args
        
        self.handlers2func = {
            "rubric_select": self.rubric_select_handler,
            "n_rubric_judge": self.n_rubric_judge_handler,
            "rubric_judge": self.rubric_judge_handler,
            "icl_rubric_judge": self.icl_rubric_judge_handler,
            "n_icl_rubric_judge": self.n_icl_rubric_judge_handler,
            "rubric_based_select_icl_judge": self.rubric_based_select_icl_judge_handler,
        }
        self.handlers2file = {}
        self.output_dir = args.inference.output_dir
        self.pipeline2output_maps = pipeline2output_maps
        self._init_file()
        self.lock = threading.Lock()
        
        
    def _init_file(self):
        
        os.makedirs(self.output_dir, exist_ok=True)
        for k, v in self.pipeline2output_maps.items():
            assert k in self.handlers2func.keys()
            ### 加入select_rubric 加入top_left rubric 之后，输出文件要改名
            if "top_left_rubric_file" in self.args.data and k == "n_rubric_judge":
                self.handlers2file[k] = os.path.join(self.output_dir, "n_rubric_judge_with_top_left.jsonl")
            elif "top_left_rubric_file" in self.args.data and k == "rubric_judge":
                self.handlers2file[k] = os.path.join(self.output_dir, "rubric_judge_with_top_left.jsonl")
            else:
                self.handlers2file[k] = os.path.join(self.output_dir, v)
        print(f"[GrmHandler]: {self.handlers2file}")
    
    def get_output_file(self, manner):
        return self.handlers2file[manner]

    def run(self, pipeline, results, **args):
        
        assert pipeline in self.handlers2func.keys()
        output_file = self.handlers2file[pipeline]
        
        # print(f"==> save file {output_file}")
        self.handlers2func[pipeline](output_file, results, **args)

    def rubric_select_handler(self, output_file, batch_dataset, **args):
        
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    try:
                        fw.write(data.dumps_rubric_select() + "\n")
                    except Exception as e:
                        print(f"[Error] count_rubric_handler ->{e}")


    def n_rubric_judge_handler(self, output_file, batch_dataset, **args):
        
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    # fw.write(data.dumps_rubric_judge() + "\n")

                    try:
                        fw.write(data.dumps_n_rubric_judge() + "\n")
                    except Exception as e:
                        print(f"[Error] count_rubric_handler ->{e}")

    def rubric_judge_handler(self, output_file, batch_dataset, **args):
        
        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    # fw.write(data.dumps_rubric_judge() + "\n")

                    try:
                        fw.write(data.dumps_rubric_judge() + "\n")
                    except Exception as e:
                        print(f"[Error] count_rubric_handler ->{e}")

    def icl_rubric_judge_handler(self, output_file, batch_dataset, **args):
        
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    # fw.write(data.dumps_rubric_judge() + "\n")
                    try:
                        fw.write(data.dumps_icl_rubric_judge() + "\n")
                    except Exception as e:
                        print(f"[Error] count_rubric_handler ->{e}")

    def n_icl_rubric_judge_handler(self, output_file, batch_dataset, **args):
        
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    # fw.write(data.dumps_rubric_judge() + "\n")
                    try:
                        fw.write(data.dumps_n_icl_rubric_judge() + "\n")
                    except Exception as e:
                        print(f"[Error] count_rubric_handler ->{e}")

    def rubric_based_select_icl_judge_handler(self, output_file, batch_dataset, **args):
        
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        with self.lock:
            with open(output_file, 'a') as fw:
                for data in batch_dataset:
                    # fw.write(data.dumps_rubric_based_select_icl_judge() + "\n")
                    try:
                        fw.write(data.dumps_rubric_based_select_icl_judge() + "\n")
                    except Exception as e:
                        print(f"[Error] count_rubric_handler ->{e}")




    def tran_select_rubric2merged_rubric(self, select_rubric, merged_rubric_list):

        similar_rubric_list = []

        for merged_rubric in merged_rubric_list:
            if is_similar(select_rubric, merged_rubric):
                similar_rubric_list.append(merged_rubric)

        # if len(similar_rubric_list) != 1:
        #     print(len(similar_rubric_list))
        # import pdb; pdb.set_trace()
        assert len(similar_rubric_list) == 1

        return similar_rubric_list[0]

# extract_rubric_short
    def pre_icl_rubric_judge(self, input_file, output_dir):
        with open(input_file, "r") as fin:
            lines = fin.readlines()

        ### merge_rubric_list
        merge_rubric_set = set()
        merge_rubric_list = json.loads(lines[0])["merged_rubric_list"]
        for rubric in merge_rubric_list:
            merge_rubric_set.add(extract_rubric_short(rubric))
        
        ### 找出所有rubric 对应下面的case, 分为对和错
        rubric2rightlist = dict()
        rubric2wronglist = dict()
        rubric_set = set()
        for line in lines:
            item = json.loads(line)

            assert len(item["judge_list"]) == len(item["select_rubric_list"]) == len(item["conversations"])

            judge_list= item["judge_list"]
            select_rubric_list = item["select_rubric_list"]
            conversations = item["conversations"]

            for judge, rubric, conversation in zip(judge_list, select_rubric_list, conversations):

                short_rubric = extract_rubric_short(rubric)

                if short_rubric not in merge_rubric_set:
                    continue
                
                rubric_set.add(short_rubric)
                new_item = {
                    "short_rubric": short_rubric,
                    "rubric": rubric,
                    "paired_data": item["paired_data"],
                    "icl_conversation": conversation,
                    "modality": item["modality"],
                    "answer": item["answer"],
                    "judge": judge,
                }
                correct, _ = comparison(judge, item["answer"])
                if correct:
                    if short_rubric not in rubric2rightlist:
                        rubric2rightlist[short_rubric] = [new_item]
                    else:
                        rubric2rightlist[short_rubric].append(new_item)
                else:
                    if short_rubric not in rubric2wronglist:
                        rubric2wronglist[short_rubric] = [new_item]
                    else:
                        rubric2wronglist[short_rubric].append(new_item)

        for rubric, right_list in rubric2rightlist.items():
            data_file_right = os.path.join(output_dir, rubric, "right.jsonl")
            os.makedirs(os.path.dirname(data_file_right), exist_ok=True)
            with open(data_file_right, "w") as fout:
                for right_item in right_list:
                    fout.write(json.dumps(right_item) + "\n")

        for rubric, wrong_list in rubric2wronglist.items():
            data_file_wrong = os.path.join(output_dir, rubric, "wrong.jsonl")
            with open(data_file_wrong, "w") as fout:
                for wrong_item in wrong_list:
                    fout.write(json.dumps(wrong_item) + "\n")

        return rubric_set

    def count_rubric(self, input_file, args):

        error_count = 0
        merged_rubric2acc_fre = dict()

        item_sum = 0
        with open(input_file, "r") as fin:
            for line in tqdm(fin, desc="count_rubric"):
                item_sum += 1
                item = json.loads(line)
                judge_list = item["judge_list"]

                for judge, rubric in zip(item["judge_list"], item["select_rubric_list"]):
                    try:
                        similar_merged_rubric = self.tran_select_rubric2merged_rubric(rubric, item["merged_rubric_list"])
                        if similar_merged_rubric not in merged_rubric2acc_fre:
                            merged_rubric2acc_fre[similar_merged_rubric] = {"correct": 0, "count": 1}
                        else:
                            merged_rubric2acc_fre[similar_merged_rubric]["count"] += 1

                        correct, pred = comparison(judge, item["answer"])
                        if correct:
                            merged_rubric2acc_fre[similar_merged_rubric]["correct"] += 1
                    except AssertionError:
                        error_count += 1

        print("[info] error count: ", error_count)
        for merged_rubric in merged_rubric2acc_fre:
            merged_rubric2acc_fre[merged_rubric]["acc"] = merged_rubric2acc_fre[merged_rubric]["correct"] / merged_rubric2acc_fre[merged_rubric]["count"]
            merged_rubric2acc_fre[merged_rubric]["fre"] = merged_rubric2acc_fre[merged_rubric]["count"] / item_sum
        
        if "top_left_rubric_file" in args.data:
            img_suffix = "rubric_analysis_full_with_top_left.png"
            dict_suffix = "rubric_analysis_full_with_top_left.jsonl"
        elif "same_rubric_icl" in args.data and args.data.same_rubric_icl:
            img_suffix = "rubric_analysis_same_rubric_icl.png"
            dict_suffix = "rubric_analysis_same_rubric_icl.jsonl"
        elif "same_rubric_icl" in args.data and not args.data.same_rubric_icl:
            img_suffix = "rubric_analysis_random_rubric_icl.png"
            dict_suffix = "rubric_analysis_random_rubric_icl.jsonl"
        else:
            img_suffix = "rubric_analysis_full.png"
            dict_suffix = "rubric_analysis_full.jsonl"

        with open(os.path.join(self.output_dir, dict_suffix), "w") as fin:
            fin.write(json.dumps(merged_rubric2acc_fre) + "\n")

        output_img_path = os.path.join(self.output_dir, img_suffix)

        plot_rubric_scatter(merged_rubric2acc_fre, output_img_path)

        # top_left_rubric = find_top_left_quadrant(merged_rubric2acc_fre)

        # with open(os.path.join(self.output_dir, "top_left_rubric.jsonl"), "w") as fout:
        #     top_left_item = {
        #         "top_left_rubric_list": [x[0] for x in top_left_rubric]
        #     }
        #     fout.write(json.dumps(top_left_item) + "\n")