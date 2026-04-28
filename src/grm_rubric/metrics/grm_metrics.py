from datetime import datetime
import json
import os
import numpy as np

from grm_rubric.utils import extract_omni_answer
from grm_rubric.registry import METRICS_REGISTRY

@METRICS_REGISTRY.register("grm_metrics")
class GrmMetrics:

    def __init__(self, args):

        self.args = args
        
        self.metrics_cal = self.args.inference.metrics_cal
        self.eval_metrics = {}
        
        self.metrics_file = os.path.join(self.args.inference.metrics_dir, "accuracy.jsonl")


    def comparison(self, pred, answer):
        
        correct = False
        if pred == 'A' and answer == 0:
            correct = True
        elif pred == 'B' and answer == 1:
            correct = True
        elif pred == 'C' and answer == 2:
            correct = True
        
        return correct, pred


    def _voting(self, json_item, seq_len=-1):
        
        if seq_len > 0:
            _seq_len = seq_len
        else:
            _seq_len = len(json_item['judge_list'])

        _correct_count = 0
        activate_seq_len = 0
        pred = None
        for i in range(_seq_len):
            if "A" == json_item['judge_list'][i] or "B" == json_item['judge_list'][i]:
                _correct, pred = self.comparison(json_item['judge_list'][i], json_item['answer'])
                if _correct:
                    _correct_count += 1
                activate_seq_len += 1
        
        if _correct_count > activate_seq_len // 2:
            correct = True
        else:
            correct = False

        return correct, pred


    def _ranking(self, json_item):
        
        judge_score = []
        for p, m in zip(json_item["judge_list"], json_item["meta_score"]):
            judge_score.append({"pred": p, "meta_score":m})
        
        # import pdb; pdb.set_trace()
        judge_score_sorted = sorted(judge_score, key=lambda x: x["meta_score"], reverse=True)
        correct, pred = self.comparison(judge_score_sorted[0]['pred'], json_item['answer'])
        return correct, pred

    def _ranking_and_voting(self, json_item):
        
        judge_score = []
        for p, m in zip(json_item["judge_list"], json_item["meta_score"]):
            judge_score.append({"pred": p, "meta_score":m})

        judge_score_sorted = sorted(judge_score, key=lambda x: x["meta_score"], reverse=True)

        # seq_len = len(json_item['judge_list'])
        seq_len = 1
        _correct_count = 0
        for i in range(seq_len):
            _correct, pred = self.comparison(judge_score_sorted[i]['pred'], json_item['answer'])
            if _correct:
                _correct_count += 1
        
        if _correct_count > seq_len // 2:
            correct = True
        else:
            correct = False

        return correct, pred

    def _ranking_and_weight(self, json_item):
        
        judge_score = []
        for p, m in zip(json_item["judge_list"], json_item["meta_score"]):
            judge_score.append({"pred": p, "meta_score":m})

        judge_score_sorted = sorted(judge_score, key=lambda x: x["meta_score"], reverse=True)
        
        scores = [j['meta_score'] for j in judge_score_sorted]
        scores = np.array(scores, dtype=np.float64) / 1
        exp_scores = np.exp(scores - np.max(scores))
        softmax_probs = exp_scores / np.sum(exp_scores)
        softmax_list = softmax_probs.tolist()

        scores = 0
        scores_a = 0
        scores_b = 0
        for j, s in zip(judge_score_sorted, softmax_list):
            # import pdb; pdb.set_trace()
            # print(softmax_list)
            if j['pred'] == "A":
                scores_a += s
            else:
                scores_b += s
        
        print(scores_a, scores_b)
        if scores_a > scores_b:
            if json_item['answer'] == 0:
                return True, "A"
            else:
                return False, "A"
        else:
            if json_item['answer'] == 1:
                return True, "B"
            else:
                return False, "B"
        # return correct, pred
    
    def _load_metrics(self, output_file):
        
        for line in open(output_file).readlines():
            
            json_item = json.loads(line)
            suffix = json_item['paired_data']['suffix']
            _id = json_item['paired_data']['id']

            if suffix not in self.eval_metrics:
                self.eval_metrics[suffix] = {
                    "correct": 0,
                    "error": 0,
                    "count": 0,
                    "parse_error": 0
                }
            
            if suffix not in self.eval_metrics[suffix]:
                self.eval_metrics[suffix][_id] = {                        
                    "correct": 0,
                    "error": 0,
                    "count": 0,
                    "parse_error": 0
                }
            
            if self.metrics_cal == 'pass@1':
                correct, pred = self._voting(json_item, seq_len=1)
            elif self.metrics_cal == 'voting':
                correct, pred = self._voting(json_item)
            elif self.metrics_cal == 'ranking':
                correct, pred = self._ranking(json_item)
            else:
                raise Exception(f"No Support {self.metrics_cal}")
            # correct, pred = self._ranking_and_weight(json_item)

            self.eval_metrics[suffix]['count'] += 1
            self.eval_metrics[suffix][_id]["count"] += 1

            if correct:
                self.eval_metrics[suffix]['correct'] += 1
                self.eval_metrics[suffix][_id]["correct"] += 1
            elif pred:
                self.eval_metrics[suffix]['error'] += 1
                self.eval_metrics[suffix][_id]["error"] += 1
            
            if pred is None:
                self.eval_metrics[suffix]['parse_error'] += 1
                self.eval_metrics[suffix][_id]["parse_error"] += 1

    def show_metrics(self, output_file):
        
        self._load_metrics(output_file)

        new_eval_metrics = {}
        avg = []
        sum_right = 0
        sum_num = 0
        for suffix, values in self.eval_metrics.items():
            
            correct = 0
            count = 0
            for _suffix, v in values.items():
                if isinstance(v, dict):
                    if v['correct'] > 0:
                        correct += 1
                    count += 1

            sum_right += correct
            sum_num += count
            acc = correct / count
            
            new_eval_metrics[suffix] = {}
            new_eval_metrics[suffix]["accury"] = acc
            new_eval_metrics[suffix]["correct"] = correct
            new_eval_metrics[suffix]["count"] = count
            
            new_eval_metrics[suffix]["error"] = self.eval_metrics[suffix]['error']
            new_eval_metrics[suffix]["parse_error"] = self.eval_metrics[suffix]['parse_error']
            avg.append(acc)
            print(f"🎯 The {suffix}  Accuracy = {acc} / {count}")
        new_eval_metrics["acc_sum(avg)/len(avg)"] = sum(avg)/len(avg)
        new_eval_metrics["sum_right/sum_num"] = sum_right / sum_num
        print(f"🎯 The Avg sum(avg)/len(avg) Accuracy = {sum(avg)/len(avg)}")
        print(f"🎯 The Avg sum_right / sum_num  Accuracy = {sum_right / sum_num} / {sum_num}")
            
        with open(self.metrics_file, "a", encoding="utf-8") as fw:
            fw.write(json.dumps(new_eval_metrics, ensure_ascii=False) + "\n")
        
        print(f"📊 The Final Accuracy Results: {new_eval_metrics}")
