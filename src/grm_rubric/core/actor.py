import asyncio
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib import error, request

try:
    import aiohttp
except ImportError:
    aiohttp = None

try:
    from vllm import LLM
    from vllm.sampling_params import SamplingParams
except ImportError:
    LLM = None
    SamplingParams = None

try:
    from transformers import AutoProcessor, AutoTokenizer, pipeline
except ImportError:
    AutoProcessor = None
    AutoTokenizer = None
    pipeline = None

try:
    import ray
except ImportError:
    ray = None
# from transformers import AutoProcessor, AutoTokenizer, pipeline, Qwen2_5_VLForConditionalGeneration
# from qwen_vl_utils import process_vision_info
# from qwen_omni_utils import process_mm_info


def _get_arg(args, key, default=None):
    if hasattr(args, "get"):
        value = args.get(key, default)
        return default if value is None else value
    return getattr(args, key, default)


def _to_plain(value):
    if value is None:
        return None
    if hasattr(value, "items"):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    return value


def _ray_remote(cls):
    # Ray 不是 API 模式的必需依赖；缺少 Ray 时仍允许导入 API worker。
    return ray.remote(cls) if ray is not None else cls


class LanguageAPIAsyncSession:
    def __init__(self, api_worker):
        self.api_worker = api_worker
        self.session = None
        self.semaphore = None

    async def __aenter__(self):
        if aiohttp is None:
            raise ImportError("API async backend requires aiohttp to be installed.")
        timeout = aiohttp.ClientTimeout(total=self.api_worker.timeout)
        connector = aiohttp.TCPConnector(limit=self.api_worker.request_workers)
        self.session = aiohttp.ClientSession(timeout=timeout, connector=connector)
        self.semaphore = asyncio.Semaphore(self.api_worker.request_workers)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.session.close()

    async def infer_one(self, messages):
        return await self.api_worker._chat_completion_async(
            self.session,
            self.semaphore,
            messages,
        )


class BaseVLLM:

    def __init__(self, args, actor_idx, model_path):
        
        self.args = args
        self.actor_idx = actor_idx
        self.workers = args.workers
        self.tensor_parallel = args.tensor_parallel
        self.model_path = model_path
        self.qwen_think = _get_arg(args, "qwen_think", False)
        
        self._init()
        logging.getLogger().setLevel(logging.ERROR)
    
    def _init(self):
        pass

    def generate(self, batch_dataset):
        conversations = []
        id2out = {}
        idx = 0
        # try:
        for data in batch_dataset:
            
            id2out.setdefault(data.id, [])
            for conv in data.conversations:
                conversations.append(conv)
                if data.id in id2out:
                    id2out[data.id].append(idx)
                else:
                    id2out[data.id] = [idx]
                idx += 1
        
        llm_inputs = self.process_prompt(conversations)
        if not conversations:
            return batch_dataset
        
        llm_outputs = self.llm.generate(llm_inputs, sampling_params=self.sp)
        for data in batch_dataset:
            response_list = []
            for idx in id2out[data.id]:
                response = llm_outputs[idx].outputs[0].text
                response_list.append(response)
            data.llm_response = response_list
        
        # except Exception as e:
        #     print(e)
        #     return batch_dataset
        return batch_dataset

    def infer_one(self, messages):
        # vLLM 一轮推理接口；多轮 AgentLoop 每一轮只调用这一条 conversation。
        llm_inputs = self.process_prompt([messages])
        llm_outputs = self.llm.generate(llm_inputs, sampling_params=self.sp)
        return llm_outputs[0].outputs[0].text


@_ray_remote
class LanguageVLLM(BaseVLLM):

    def __init__(self, args, actor_idx, model_path):
        
        self.args = args
        self.actor_idx = actor_idx
        self.workers = args.workers
        self.tensor_parallel = args.tensor_parallel
        self.model_path = model_path
        self.qwen_think = args.qwen_think

        self._init()
    
    def _init(self):

        if LLM is None or SamplingParams is None or AutoTokenizer is None:
            raise ImportError("vLLM backend requires vllm and transformers to be installed.")

        self.processor = AutoTokenizer.from_pretrained(self.model_path)
        self.sp = SamplingParams(
            n=1,
            temperature=self.args.temperature,
            top_p=self.args.top_p,
            max_tokens=self.args.max_tokens
        )
        if hasattr(self.args, "top_k"):
            self.sp = SamplingParams(
                n=1,
                temperature=self.args.temperature,
                top_p=self.args.top_p,
                top_k=self.args.top_k,
                max_tokens=self.args.max_tokens
            )
        else:
            self.sp = SamplingParams(
                n=1,
                temperature=self.args.temperature,
                top_p=self.args.top_p,
                max_tokens=self.args.max_tokens
            )
            
        # import pdb; pdb.set_trace()
        if hasattr(self.args, "max_model_len"):
            self.llm = LLM(
                model=self.model_path,
                dtype="auto",
                max_num_seqs=64,
                max_model_len=self.args.max_model_len,
                tensor_parallel_size=self.tensor_parallel
            )
        else:
            self.llm = LLM(
                model=self.model_path,
                dtype="auto",
                max_num_seqs=64,
                max_model_len=32768,
                tensor_parallel_size=self.tensor_parallel
            )
    
    def process_prompt(self, conversations):

        print(f"[DEBUG]: inference use LanguageVLLM")
        llm_inputs = self.processor.apply_chat_template(
            conversations,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.qwen_think
        )
        return llm_inputs


class LanguageAPI:
    def __init__(self, args, actor_idx, model_path):
        self.args = args
        self.actor_idx = actor_idx
        self.model_path = _get_arg(args, "api_model", None) or model_path
        self.temperature = _get_arg(args, "temperature", 0.7)
        self.top_p = _get_arg(args, "top_p", 1.0)
        self.max_tokens = _get_arg(args, "max_tokens", 16384)
        self.sampling_n = _get_arg(args, "sampling_n", 1)
        self.timeout = int(_get_arg(args, "api_timeout", 120))
        self.max_retries = int(_get_arg(args, "api_max_retries", 3))
        self.retry_interval = float(_get_arg(args, "api_retry_interval", 2.0))
        self.request_workers = max(1, int(_get_arg(args, "api_request_workers", 1)))
        self.api_extra_body = _to_plain(_get_arg(args, "api_extra_body", None)) or {}

        base_url = (
            _get_arg(args, "api_base_url", None)
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENAI_API_BASE")
            or "https://api.openai.com/v1"
        )
        base_url = base_url.rstrip("/")
        if base_url.endswith("/chat/completions"):
            self.chat_url = base_url
        else:
            self.chat_url = f"{base_url}/chat/completions"

        api_key_env = _get_arg(args, "api_key_env", "OPENAI_API_KEY")
        self.api_key = _get_arg(args, "api_key", None) or os.environ.get(api_key_env)
        self.organization = _get_arg(args, "api_organization", None)

        print(f"[DEBUG]: inference use LanguageAPI, model={self.model_path}, url={self.chat_url}")

    def generate(self, batch_dataset):
        # 保持和 vLLM worker 一样的输入输出协议：读 data.conversations，写 data.llm_response。
        conversations = []
        id2out = {}
        idx = 0

        for data in batch_dataset:
            id2out.setdefault(data.id, [])
            for conv in data.conversations:
                conversations.append(conv)
                id2out[data.id].append(idx)
                idx += 1

        if not conversations:
            return batch_dataset

        # 原来的同步线程池实现保留如下；现在改为 aiohttp 异步请求。
        # if self.request_workers == 1 or len(conversations) == 1:
        #     responses = [self._chat_completion(conv) for conv in conversations]
        # else:
        #     responses = [None] * len(conversations)
        #     with ThreadPoolExecutor(max_workers=self.request_workers) as executor:
        #         future_map = {
        #             executor.submit(self._chat_completion, conv): i
        #             for i, conv in enumerate(conversations)
        #         }
        #         for fut in as_completed(future_map):
        #             responses[future_map[fut]] = fut.result()
        responses = self._run_async_chat_completions(conversations)

        for data in batch_dataset:
            data.llm_response = [responses[i] for i in id2out[data.id]]

        return batch_dataset

    async def infer_one(self, messages):
        # API 一轮推理接口；AgentLoop 会并发调用这个方法处理 batch 内不同样本。
        if aiohttp is None:
            raise ImportError("API async backend requires aiohttp to be installed.")

        timeout = aiohttp.ClientTimeout(total=self.timeout)
        connector = aiohttp.TCPConnector(limit=1)
        semaphore = asyncio.Semaphore(1)
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            return await self._chat_completion_async(session, semaphore, messages)

    def async_session(self):
        return LanguageAPIAsyncSession(self)

    def _run_async_chat_completions(self, conversations):
        # 对外仍是同步 generate；内部每个 batch 用 asyncio/aiohttp 并发请求。
        if aiohttp is None:
            raise ImportError("API async backend requires aiohttp to be installed.")
        return asyncio.run(self._chat_completions_async(conversations))

    async def _chat_completions_async(self, conversations):
        # api_request_workers 控制单个 LanguageAPI worker 内部的请求并发数。
        semaphore = asyncio.Semaphore(self.request_workers)
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        connector = aiohttp.TCPConnector(limit=self.request_workers)
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            tasks = [
                self._chat_completion_async(session, semaphore, conv)
                for conv in conversations
            ]
            return await asyncio.gather(*tasks)

    async def _chat_completion_async(self, session, semaphore, conversation):
        # 使用 OpenAI-compatible Chat Completions 格式，方便接 OpenAI、DashScope 或 vLLM server。
        payload = {
            "model": self.model_path,
            "messages": conversation,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "n": self.sampling_n,
        }
        payload.update(self.api_extra_body)
        payload = {k: v for k, v in payload.items() if v is not None}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.organization:
            headers["OpenAI-Organization"] = self.organization

        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                async with semaphore:
                    async with session.post(self.chat_url, json=payload, headers=headers) as resp:
                        text = await resp.text()
                        if resp.status == 200:
                            return self._extract_content(json.loads(text))

                        last_error = RuntimeError(f"API request failed with HTTP {resp.status}: {text}")
                        if resp.status not in {408, 409, 429, 500, 502, 503, 504}:
                            break
            except Exception as exc:
                last_error = exc

            if attempt < self.max_retries:
                await asyncio.sleep(self.retry_interval * (2 ** attempt))

        raise last_error

    # def _chat_completion(self, conversation):
    #     # 同步请求版本保留给调试/回退；当前 generate 默认走 _chat_completion_async。
    #     # 使用 OpenAI-compatible Chat Completions 格式，方便接 OpenAI、DashScope 或 vLLM server。
    #     payload = {
    #         "model": self.model_path,
    #         "messages": conversation,
    #         "temperature": self.temperature,
    #         "top_p": self.top_p,
    #         "max_tokens": self.max_tokens,
    #         "n": self.sampling_n,
    #     }
    #     payload.update(self.api_extra_body)
    #     payload = {k: v for k, v in payload.items() if v is not None}

    #     headers = {"Content-Type": "application/json"}
    #     if self.api_key:
    #         headers["Authorization"] = f"Bearer {self.api_key}"
    #     if self.organization:
    #         headers["OpenAI-Organization"] = self.organization

    #     data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    #     last_error = None
    #     for attempt in range(self.max_retries + 1):
    #         try:
    #             req = request.Request(self.chat_url, data=data, headers=headers, method="POST")
    #             with request.urlopen(req, timeout=self.timeout) as resp:
    #                 body = resp.read().decode("utf-8")
    #             return self._extract_content(json.loads(body))
    #         except error.HTTPError as exc:
    #             body = exc.read().decode("utf-8", errors="replace")
    #             last_error = RuntimeError(f"API request failed with HTTP {exc.code}: {body}")
    #             if exc.code not in {408, 409, 429, 500, 502, 503, 504}:
    #                 break
    #         except Exception as exc:
    #             last_error = exc

    #         if attempt < self.max_retries:
    #             time.sleep(self.retry_interval * (2 ** attempt))

    #     raise last_error

    @staticmethod
    def _extract_content(response):
        choices = response.get("choices") or []
        if not choices:
            raise RuntimeError(f"API response has no choices: {response}")

        choice = choices[0]
        message = choice.get("message")
        if message is not None:
            content = message.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                chunks = []
                for item in content:
                    if isinstance(item, dict):
                        chunks.append(item.get("text") or item.get("content") or "")
                    elif isinstance(item, str):
                        chunks.append(item)
                return "".join(chunks)

        if "text" in choice:
            return choice["text"]

        raise RuntimeError(f"Cannot parse API response content: {response}")


# @ray.remote
# class VisionVLLM(BaseVLLM):

#     async def __init__(self, args, actor_idx, model_path):
        
#         self.args = args
#         self.actor_idx = actor_idx
#         self.workers = args.workers
#         self.tensor_parallel = args.tensor_parallel
#         # self.tensor_parallel = 2
#         self.model_path = model_path

#         self._init()

#     def _init(self):

#         self.processor = AutoProcessor.from_pretrained(self.model_path)
#         self.sp = SamplingParams(
#             n=1,
#             temperature=self.args.temperature,
#             top_p=self.args.top_p,
#             repetition_penalty=1.2,
#             max_tokens=8192
#         )
        
#         self.llm = LLM(
#             model=self.model_path, 
#             dtype="auto",
#             max_num_seqs=64,
#             max_model_len=32768,
#             tensor_parallel_size=self.tensor_parallel,
#             limit_mm_per_prompt={"video": 2, "image": 4},
#         )

#         logging.getLogger().setLevel(logging.ERROR)
    
#     def process_prompt(self, conversations):            
        
#         prompts = self.processor.apply_chat_template(
#             conversations,
#             tokenize=False,
#             add_generation_prompt=True,
#         )
#         llm_inputs = []
        
#         for prompt, conversation in zip(prompts, conversations):
            
#             image_inputs, video_inputs, video_kwargs = process_vision_info(conversation, return_video_kwargs=True, return_video_metadata=True)

#             mm_data = {}
#             if image_inputs is not None:
#                 mm_data["image"] = image_inputs
#             if video_inputs is not None:
#                 mm_data["video"] = video_inputs
            
#             llm_input = {
#                 "prompt": prompt,
#                 "multi_modal_data": mm_data,
#                 "mm_processor_kwargs": video_kwargs,
#             }

#             llm_inputs.append(llm_input)
            
#         return llm_inputs


# @ray.remote
# class OmniVLLM(BaseVLLM):
    
#     async def __init__(self, args, actor_idx, model_path):
        
#         self.args = args
#         self.actor_idx = actor_idx
#         self.workers = args.workers
#         self.tensor_parallel = args.tensor_parallel
#         self.model_path = model_path

#         self._init()
    
#     def _init(self):

#         self.processor = AutoProcessor.from_pretrained(self.model_path)
#         self.sp = SamplingParams(
#             n=1,
#             temperature=self.args.temperature,
#             top_p=self.args.top_p,
#             repetition_penalty=1.2,
#             max_tokens=8192
#         )
        
#         self.llm = LLM(
#             model=self.model_path, 
#             dtype="auto",
#             max_num_seqs=64,
#             max_model_len=32768,
#             tensor_parallel_size=self.tensor_parallel,
#             limit_mm_per_prompt={"video": 4, "audio": 4, "image": 4},
#         )
    
#     def process_prompt(self, conversations):
    
#         prompts = self.processor.apply_chat_template(
#             conversations,
#             tokenize=False,
#             add_generation_prompt=True
#         )
#         llm_inputs = []
#         for prompt, conversation in zip(prompts, conversations):
#             audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
#             multi_modal_data = {}
#             if audios is not None:
#                 multi_modal_data['audio'] = audios
#             if images is not None:
#                 multi_modal_data['image'] = images
#             if videos is not None:
#                 multi_modal_data['video'] = videos
            
#             if multi_modal_data:
#                 llm_input = dict(
#                     prompt=prompt,
#                     multi_modal_data=multi_modal_data
#                 )
#             else:
#                 llm_input = dict(
#                     prompt=prompt,
#                 )
#             llm_inputs.append(llm_input)
#         return llm_inputs
