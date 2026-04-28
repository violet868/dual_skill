from transformers import AutoProcessor, AutoTokenizer, pipeline
from transformers.utils import cached_file
from safetensors import safe_open
from safetensors.torch import load_file
from trl import AutoModelForCausalLMWithValueHead
import ray
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSeq2SeqLM,
    AutoModelForTextToWaveform,
    AutoModelForVision2Seq,
    AutoProcessor,
    AutoTokenizer,
    Qwen2_5_VLConfig, 
    AutoModelForCausalLM,
    Qwen2_5_VLForConditionalGeneration,
    AutoModelForSequenceClassification
)
from transformers.utils import cached_file
import numpy as np
import random
from tqdm import tqdm

import re

# def strip_empty_think(s: str) -> str:
#     # 去掉完全空的 <think>...</think>
#     s = re.sub(r"<think>\s*</think>\n?", "", s)
#     return s

# # seed = 132
# # random.seed(seed)
# # np.random.seed(seed)
# # torch.manual_seed(seed)
# # torch.cuda.manual_seed_all(seed)
# # torch.backends.cudnn.deterministic = True
# # torch.backends.cudnn.benchmark = False
# V_HEAD_WEIGHTS_NAME = "value_head.bin"
# V_HEAD_SAFE_WEIGHTS_NAME = "value_head.safetensors"

# def load_valuehead_params(path_or_repo_id: str, model_args: "ModelArguments") -> dict[str, torch.Tensor]:
#     r"""Load value head parameters from Hugging Face Hub or local disk.

#     Returns: dict with keys `v_head.summary.weight` and `v_head.summary.bias`.
#     """
#     kwargs = {"path_or_repo_id": path_or_repo_id, "cache_dir": '', "token": ''}
#     err_text = ""

#     try:
#         from safetensors import safe_open

#         vhead_file = cached_file(filename=V_HEAD_SAFE_WEIGHTS_NAME, **kwargs)
#         with safe_open(vhead_file, framework="pt", device="cpu") as f:
#             return {key: f.get_tensor(key) for key in f.keys()}
#     except Exception as err:
#         err_text = str(err)

#     try:
#         vhead_file = cached_file(filename=V_HEAD_WEIGHTS_NAME, **kwargs)
#         return torch.load(vhead_file, map_location="cpu", weights_only=True)
#     except Exception as err:
#         err_text = str(err)

#     print(f"Provided path ({path_or_repo_id}) does not contain value head weights: {err_text}.")
#     print("Ignore the above message if you are not resuming the training of a value head model.")
#     return None

# @ray.remote(num_gpus=1)
# class ScalarLlamaRewardWorker:

#     async def __init__(self, args, actor_idx):

#         self.args = args
#         self.actor_idx = actor_idx
#         self.workers = args.workers

#         if hasattr(args, 'ranking_model'):
#             self.model_path = args.ranking_model
#         else:
#             raise Exception(f"Current Mode Not Support {args.ranking_model}")

#         self.device = "cuda"

#         # device_map = "auto"
#         model_args = {
#             'cache_dir':'',
#             'token':''
#         }

#         config = AutoConfig.from_pretrained(self.model_path)

#         self.model = AutoModelForCausalLM.from_pretrained(
#             self.model_path,
#             torch_dtype=torch.bfloat16,
#             device_map="auto",
#             # device_map={"": self.device},
#             trust_remote_code=True,
#         )

#         vhead_params = load_valuehead_params(self.model_path, model_args)


#         self.model = AutoModelForCausalLMWithValueHead.from_pretrained(self.model)
#         self.model = self.model.to(self.device)  # 确保整个模型在正确的设备上
#         self.model.eval()

#         if vhead_params is not None:
#             # load_state_dict 会自动把 cpu tensor 拷进 gpu 参数
#             vhead_params = {k: v.to(self.device) for k, v in vhead_params.items()}
#             # 这两项通常可忽略：missing 会包含 base model 的大量权重名（因为我们只加载 v_head 子集）
#             self.model.load_state_dict(vhead_params, strict=False)
#         # import pdb; pdb.set_trace()

#         self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)


#     def solve(self, values, attention_mask):
#         # 提取最后一个有效token位置的score
#         # last_token_indices = attention_mask.sum(dim=-1, keepdim=True) - 1
#         # scores = values.gather(dim=-1, index=last_token_indices)
#         # scores = scores.squeeze()  # 移除多余的维度
#         # 如果是只推理，直接用下面这句话也可以
#         scores = values[:, -1:] 
#         print(f"Scores: {scores}")
#         return scores
    
#     # def process_prompt(self, conversations):

#     #     con_lst = tokenizer.apply_chat_template(conversations, tokenize=False)
#     #     con_format_lst = []
#     #     for con in con_lst:
#     #         if self.tokenizer.bos_token is not None and con.startswith(self.tokenizer.bos_token):
#     #             con_format_lst.append(con[len(tokenizer.bos_token):])

#     #     con_tokenized_lst = self.tokenizer()

#     #     llm_inputs = []
#     #     for data in conversations:
#     #         conv1 = []

#     #     return llm_inputs
#     def get_one_score(self, conv1):
#         # print(conv1)
#         conv1_formatted = self.tokenizer.apply_chat_template(conv1, tokenize=False)
#         # import pdb; pdb.set_trace()
#         if self.tokenizer.bos_token is not None and conv1_formatted.startswith(self.tokenizer.bos_token):
#             conv1_formatted = conv1_formatted[len(self.tokenizer.bos_token):]

#         conv1_tokenized = self.tokenizer(conv1_formatted, return_tensors="pt").to(self.device)

#         with torch.no_grad():
#             output1 = self.model(
#                 **conv1_tokenized,
#                 output_hidden_states=True,
#                 return_dict=True,
#                 use_cache=False
#             )
#             values1 = output1[2] if len(output1) > 2 else output1.value_head
#             # import pdb; pdb.set_trace()
#             chosen_score = self.solve(values1, conv1_tokenized["attention_mask"])

#         return chosen_score.cpu().numpy().item()


#     def get_scores(self, conversations):
#         scores = []
#         for con in conversations:
#             scores.append(self.get_one_score(con))
#         return scores

#     def generate(self, batch_dataset):
        
#         conversations = []
#         id2out = {}
#         idx = 0
#         for data in batch_dataset:
#             for conv in data.conversations:
#                 conversations.append(conv)
#                 if data.id in id2out:
#                     id2out[data.id].append(idx)
#                 else:
#                     id2out[data.id] = [idx]
#                 idx += 1
#         # llm_inputs = self.get_points(conversations)
#         # pipe_kwargs = {
#         #     "return_all_scores": True,
#         #     "function_to_apply": "none",
#         #     "batch_size": 1
#         # }
#         # try:
#             # llm_outputs = self.llm(llm_inputs, **pipe_kwargs)
#         # print("[info]: conversations: ", conversations[0])
#         llm_outputs = self.get_scores(conversations)
#         # print("[info]: llm_outputs:", llm_outputs[0])

#         for data in batch_dataset:
#             response_list = []
#             for idx in id2out[data.id]:
#                 output = llm_outputs[idx]
#                 response_score = output
#                 response_list.append(response_score)
#             data.llm_response = response_list
#         # except Exception as e:
#         #     print("error: ", e)
#         #     for data in batch_dataset:
#         #         response_list = []
#         #         for idx in id2out[data.id]:
#         #             response_score = 0
#         #             response_list.append(response_score)
#         #         data.llm_response = response_list

#         return batch_dataset


@ray.remote
class ScalarSeqclsRewardWorker:

    def __init__(self, args, actor_idx):
        
        self.args = args
        self.actor_idx = actor_idx
        self.workers = args.workers


        if hasattr(args, 'ranking_model'):
            self.model_path = args.ranking_model
        else:
            raise Exception(f"Current Mode Not Support {args.ranking_model}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

        self.llm = AutoModelForSequenceClassification.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,  # 你环境如果警告就换 dtype=
        ).to("cuda").eval()

        # logging.getLogger().setLevel(logging.ERROR)
    
    def process_prompt(self, conversations):
        
        llm_inputs = [self.tokenizer.apply_chat_template(c, tokenize=False, enable_thinking=False) for c in conversations]
        
        # import pdb; pdb.set_trace()
        # llm_inputs = self.tokenizer.apply_chat_template(
        #     conversations,
        #     tokenize=False,
        #     # add_generation_prompt=True,
        # )
        return llm_inputs

    def _score_conversations(self, conversations):
        llm_inputs = self.process_prompt(conversations)
        batch = self.tokenizer(llm_inputs, return_tensors="pt", padding=True, truncation=True).to("cuda")
        with torch.no_grad():
            logits = self.llm(**batch).logits.squeeze(-1)
        return logits.detach().cpu().tolist()

    def score_response(self, query, response):
        conversation = [
            {"role": "user", "content": query},
            {"role": "assistant", "content": response},
        ]
        return float(self._score_conversations([conversation])[0])

    def score_pair(self, query, response_a, response_b):
        conversations = [
            [
                {"role": "user", "content": query},
                {"role": "assistant", "content": response_a},
            ],
            [
                {"role": "user", "content": query},
                {"role": "assistant", "content": response_b},
            ],
        ]
        score_a, score_b = self._score_conversations(conversations)
        score_a = float(score_a)
        score_b = float(score_b)
        return {
            "score_a": score_a,
            "score_b": score_b,
            "prefer_a": score_a > score_b,
        }

    def generate(self, batch_dataset):
        
        conversations = []
        id2out = {}
        idx = 0
        for data in batch_dataset:
            for conv in data.conversations:
                conversations.append(conv)
                if data.id in id2out:
                    id2out[data.id].append(idx)
                else:
                    id2out[data.id] = [idx]
                idx += 1
        llm_inputs = self.process_prompt(conversations)
        batch = self.tokenizer(llm_inputs, return_tensors="pt", padding=True, truncation=True).to("cuda")
        with torch.no_grad():
            logits = self.llm(**batch).logits.squeeze(-1)   # shape: (batch,)
        llm_outputs = logits.detach().cpu().tolist()
        # import pdb; pdb.set_trace()

        for data in batch_dataset:
            response_list = []
            for idx in id2out[data.id]:
                output = llm_outputs[idx]
                response_score = output
                response_list.append(response_score)
            data.llm_response = response_list

        return batch_dataset


@ray.remote
class ScalarRewardWorker:

    def __init__(self, args, actor_idx):
        
        self.args = args
        self.actor_idx = actor_idx
        self.workers = args.workers

        if hasattr(args, 'ranking_model'):
            self.model_path = args.ranking_model
        else:
            raise Exception(f"Current Mode Not Support {args.ranking_model}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.llm = pipeline(
            "sentiment-analysis",
            model=self.model_path,
            device="cuda",
            tokenizer=self.tokenizer
        )
        # logging.getLogger().setLevel(logging.ERROR)
    
    def process_prompt(self, conversations):
        llm_inputs = [
            self.tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                # add_generation_prompt=True,
            )
            for conversation in conversations
        ]
        return llm_inputs

    def _score_conversations(self, conversations):
        llm_inputs = self.process_prompt(conversations)
        pipe_kwargs = {
            "return_all_scores": True,
            "function_to_apply": "none",
            "batch_size": 1,
        }
        llm_outputs = self.llm(llm_inputs, **pipe_kwargs)
        return [float(output[0]["score"]) for output in llm_outputs]

    def score_response(self, query, response):
        conversation = [
            {"role": "user", "content": query},
            {"role": "assistant", "content": response},
        ]
        return self._score_conversations([conversation])[0]

    def score_pair(self, query, response_a, response_b):
        conversations = [
            [
                {"role": "user", "content": query},
                {"role": "assistant", "content": response_a},
            ],
            [
                {"role": "user", "content": query},
                {"role": "assistant", "content": response_b},
            ],
        ]
        score_a, score_b = self._score_conversations(conversations)
        return {
            "score_a": score_a,
            "score_b": score_b,
            "prefer_a": score_a > score_b,
        }

    def generate(self, batch_dataset):
        
        conversations = []
        id2out = {}
        idx = 0
        for data in batch_dataset:
            for conv in data.conversations:
                conversations.append(conv)
                if data.id in id2out:
                    id2out[data.id].append(idx)
                else:
                    id2out[data.id] = [idx]
                idx += 1
        llm_inputs = self.process_prompt(conversations)
        pipe_kwargs = {
            "return_all_scores": True,
            "function_to_apply": "none",
            "batch_size": 1
        }
        try:
            llm_outputs = self.llm(llm_inputs, **pipe_kwargs)
            for data in batch_dataset:
                response_list = []
                for idx in id2out[data.id]:
                    output = llm_outputs[idx]
                    response_score = output[0]['score']
                    response_list.append(response_score)
                data.llm_response = response_list
        except:
            for data in batch_dataset:
                response_list = []
                for idx in id2out[data.id]:
                    response_score = 0
                    response_list.append(response_score)
                data.llm_response = response_list

        return batch_dataset

@ray.remote(num_gpus=1)
class ScalarVisionRewardWorker:

    def __init__(self, args, actor_idx):
        
        self.args = args
        self.actor_idx = actor_idx
        self.workers = args.workers
        self.tensor_parallel = args.tensor_parallel

        if hasattr(args, 'ranking_model'):
            self.model_path = args.ranking_model
        else:
            raise Exception(f"Current Mode Not Support {args.ranking_model}")

        self.processor = AutoProcessor.from_pretrained(self.model_path)

        llm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        self.llm = AutoModelForCausalLMWithValueHead.from_pretrained(llm)

        vhead_file = cached_file(
            path_or_repo_id=self.model_path,
            filename="value_head.safetensors"
        )
        vhead_params = load_file(vhead_file, device="cuda")
        
        self.llm.load_state_dict(vhead_params, strict=False)
        self.llm.requires_grad_(False)
        self.llm.eval()
        logging.getLogger().setLevel(logging.ERROR)
    
    def process_prompt(self, conversations) -> list:
        llm_inputs = []
        for conv in conversations:
            assert isinstance(conv, list) and isinstance(conv[0], dict)
            text = self.processor.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=False
            )
            image_inputs, video_inputs = process_vision_info(conv)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")
            llm_inputs.append(inputs)
        return llm_inputs   


    def generate(self, batch_dataset):
        
        try:
            conversations = []
            id2out = {}
            idx = 0
            for data in batch_dataset:
                for conv in data.conversations:
                    conversations.append(conv)
                    if data.id in id2out:
                        id2out[data.id].append(idx)
                    else:
                        id2out[data.id] = [idx]
                    idx += 1
            
            llm_inputs = self.process_prompt(conversations)
            llm_outputs = []
            # import pdb; pdb.set_trace()
            for inputs in tqdm(llm_inputs, desc= f"[actor@{self.actor_idx}] scoring."):
                values = self.llm(**inputs, return_dict=True, use_cache=False)[-1]
                scores = values.gather(
                    dim=-1, index=(inputs["attention_mask"].sum(dim=-1, keepdim=True) - 1)
                )
                score = scores[0].item()
                llm_outputs.append(score)

            for data in batch_dataset:
                response_list = []
                for idx in id2out[data.id]:
                    response_score = llm_outputs[idx]
                    response_list.append(response_score)
                data.llm_response = response_list
            return batch_dataset
        except Exception as e:
            return batch_dataset





@ray.remote(num_gpus=1)
class ScalarLlamaRewardWorker:

    def __init__(self, args, actor_idx):
        
        self.args = args
        self.actor_idx = actor_idx
        self.workers = args.workers
        self.tensor_parallel = args.tensor_parallel

        if hasattr(args, 'ranking_model'):
            self.model_path = args.ranking_model
        else:
            raise Exception(f"Current Mode Not Support {args.ranking_model}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)

        llm = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        self.llm = AutoModelForCausalLMWithValueHead.from_pretrained(llm)

        vhead_file = cached_file(
            path_or_repo_id=self.model_path,
            filename="value_head.safetensors"
        )
        vhead_params = load_file(vhead_file, device="cuda")
        
        self.llm.load_state_dict(vhead_params, strict=False)
        self.llm.requires_grad_(False)
        self.llm.eval()
        # logging.getLogger().setLevel(logging.ERROR)
    
    def process_prompt(self, conversations) -> list:
        llm_inputs = []
        for conv in conversations:
            assert isinstance(conv, list) and isinstance(conv[0], dict)
            text = self.tokenizer.apply_chat_template(conv, tokenize=False)
            inputs = self.tokenizer(
                text=text,
                padding=False,
                truncation=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")
            llm_inputs.append(inputs)
        return llm_inputs   


    def generate(self, batch_dataset):
        
        conversations = []
        id2out = {}
        idx = 0
        for data in batch_dataset:
            for conv in data.conversations:
                conversations.append(conv)
                if data.id in id2out:
                    id2out[data.id].append(idx)
                else:
                    id2out[data.id] = [idx]
                idx += 1
        
        llm_inputs = self.process_prompt(conversations)
        llm_outputs = []
        # import pdb; pdb.set_trace()
        with torch.no_grad():
            for inputs in tqdm(llm_inputs, desc= f"[actor@{self.actor_idx}] scoring."):
                values = self.llm(**inputs, return_dict=True, use_cache=False)[-1]
                scores = values.gather(
                    dim=-1, index=(inputs["attention_mask"].sum(dim=-1, keepdim=True) - 1)
                )
                score = scores[0].item()
                llm_outputs.append(score)
                # import pdb; pdb.set_trace()

        for data in batch_dataset:
            response_list = []
            for idx in id2out[data.id]:
                response_score = llm_outputs[idx]
                response_list.append(response_score)
            data.llm_response = response_list
        return batch_dataset
