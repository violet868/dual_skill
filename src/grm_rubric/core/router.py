from .actor import LanguageAPI, LanguageVLLM
from grm_rubric.agent_loop.multi_turn import build_agent_loop

import asyncio
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from tqdm import tqdm
import itertools
import math
import os
import threading

try:
    import ray
except ImportError:
    ray = None


class RayActorClient:
    """Async adapter for calling one-turn methods on a Ray actor."""

    def __init__(self, actor):
        self.actor = actor

    async def infer_one(self, messages):
        obj_ref = self.actor.infer_one.remote(messages)
        return await asyncio.to_thread(ray.get, obj_ref)


class RayRewardClientPool:
    """Shared async client for a pool of Ray reward-model actors."""

    def __init__(self, reward_workers):
        if not reward_workers:
            raise RuntimeError("Reward gate is enabled, but no reward workers were initialized.")
        self.reward_workers = list(reward_workers)
        self._idx = 0
        self._lock = threading.Lock()

    def _pick_worker(self):
        with self._lock:
            worker = self.reward_workers[self._idx % len(self.reward_workers)]
            self._idx += 1
            return worker

    async def score_pair(self, query, response_a, response_b):
        worker = self._pick_worker()
        obj_ref = worker.score_pair.remote(query, response_a, response_b)
        return await asyncio.to_thread(ray.get, obj_ref)


def _as_bool(value):
    if isinstance(value, str):
        return value.lower() in ("1", "true", "yes", "y", "on")
    return bool(value)


class Router:

    """
        Router
    """

    def __init__(self, args, handler):

        self.args = args
        self.backend = self.args.get("backend", "vllm")
        self.use_api = self.backend == "api" or self.args.get("use_api", False)
        self.agent_loop = build_agent_loop(self.args)
        self.use_policy_response_reward_gate = _as_bool(
            self.args.get("use_policy_response_reward_gate", False)
        )

        # API 模式不占用本地 GPU，workers 直接表示并发 API worker 数。
        requested_workers = max(1, int(self.args.workers))
        if self.use_api:
            self.workers = requested_workers
        else:
            cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if cuda_visible:
                gpu_count = len([x for x in cuda_visible.split(",") if x.strip() != ""])
                self.workers = min(gpu_count, requested_workers)
            else:
                self.workers = requested_workers

        self.tensor_parallel = self.args.tensor_parallel
        self.batch_size = self.args.batch_size
        self.reward_workers_count = max(
            1,
            int(self.args.get("reward_workers", self.args.get("ranking_workers", 1))),
        )
        self.reward_num_gpus = float(self.args.get("reward_num_gpus", 1))
        self.reward_ray_address = self.args.get("reward_ray_address", None)
        
        self.inference_model = self.args.get("inference_model", None)
        self.refinement_model = self.args.get("refinement_model", None)
        self.ranking_model = self.args.get("ranking_model", None)
        
        self.inference_model_modality = self.args.get("inference_model_modality", None)
        self.refinement_model_modality = self.args.get("refinement_model_modality", None)
        self.ranking_model_modality = self.args.get("ranking_model_modality", None)
        self.train_model = self.args.get("train_model", None)

        self.llm_workers = []
        self.reward_workers = []
        self._handler = handler

        self._init_inf = True
        self._init_ref = True
        self._init_rnk = True
        self._init_reward = True

    def get_global_size(self):
        return self.batch_size * self.workers

    def init_ray_if_needed(self, **kwargs):

        if ray is None:
            raise ImportError("Ray is required by the vLLM backend. Set inference.core.backend=api to use API inference.")

        if not ray.is_initialized():
            print("[INFO] Ray not initialized. Initializing now...")
            ray.init(**kwargs)
        else:
            print("[INFO] Ray already initialized. Skipping ray.init().")

    def init_model(self, model_modality, model_path):

        if self.use_api:
            # API worker 是本地对象，不通过 Ray remote actor 启动。
            if model_modality != "language":
                raise Exception("API backend currently supports language model only.")
            self.llm_workers = [
                LanguageAPI(self.args, actor_idx, model_path)
                for actor_idx in range(self.workers)
            ]
            return
        
        self.init_ray_if_needed(address="auto", ignore_reinit_error=True)
        if model_modality == "language":
            core = LanguageVLLM
        elif model_modality == "vision":
            core = VisionVLLM
        elif model_modality == "omni":
            core = OmniVLLM
        else:
            raise Exception("Not support this model_modality..")
        
        del self.llm_workers
        self.llm_workers = []
        for actor_idx in range(self.workers):
            gpu_core = core.options(num_gpus=self.tensor_parallel)
            self.llm_workers.append(gpu_core.remote(self.args, actor_idx, model_path))

    def init_refinement_model(self):
        if self._init_ref:
            self.init_model(self.refinement_model_modality, self.refinement_model)
            self._init_ref = False

    def init_inference_model(self):
        if self._init_inf:
            self.init_model(self.inference_model_modality, self.inference_model)
            self._init_inf = False

    def init_ranking_model(self):
        
        if self._init_rnk:
            self.init_ray_if_needed(address="auto", ignore_reinit_error=True)
            from .reward import (
                ScalarLlamaRewardWorker,
                ScalarRewardWorker,
                ScalarSeqclsRewardWorker,
                ScalarVisionRewardWorker,
            )

            if self.ranking_model_modality == "language":
                if self.train_model == "llama":
                    core = ScalarLlamaRewardWorker
                elif self.train_model == "seqcls":
                    core = ScalarSeqclsRewardWorker
                else:
                    core = ScalarRewardWorker
                
            elif self.ranking_model_modality == "vision":
                core = ScalarVisionRewardWorker
            else:
                raise Exception("Not support this model_modality..")
            
            del self.llm_workers
            self.llm_workers = []
            for actor_idx in range(self.workers):
                gpu_core = core.options(num_gpus=self.tensor_parallel)
                self.llm_workers.append(gpu_core.remote(self.args, actor_idx))
            self._init_rnk = False

    def init_reward_model(self):
        if not self.use_policy_response_reward_gate:
            return
        if not self.ranking_model:
            raise ValueError("Reward gate requires inference.core.ranking_model.")
        if not self.ranking_model_modality:
            raise ValueError("Reward gate requires inference.core.ranking_model_modality.")

        if self._init_reward:
            self.init_ray_if_needed(address=self.reward_ray_address or "auto", ignore_reinit_error=True)
            from .reward import ScalarRewardWorker, ScalarSeqclsRewardWorker, ScalarVisionRewardWorker

            if self.ranking_model_modality == "language":
                if self.train_model == "seqcls":
                    core = ScalarSeqclsRewardWorker
                else:
                    core = ScalarRewardWorker
            elif self.ranking_model_modality == "vision":
                core = ScalarVisionRewardWorker
            else:
                raise Exception("Not support this ranking_model_modality.")

            self.reward_workers = []
            for actor_idx in range(self.reward_workers_count):
                reward_core = core.options(num_gpus=self.reward_num_gpus)
                self.reward_workers.append(reward_core.remote(self.args, actor_idx))
            self._init_reward = False

    def run(self, dataset_iter, manner, **args):

        if self.agent_loop is not None:
            self._run_agent_loop(dataset_iter, manner, **args)
            return

        if self.use_api:
            # 对外仍然调用 run；这里按 backend 自动切到 API 执行路径。
            self._run_api(dataset_iter, manner, **args)
            return

        if "total" in args:
            total = args["total"]
        else:
            total = None
        
        pending = []
        workers = list(self.llm_workers)
        
        for worker in workers:
            batch_dataset = list(itertools.islice(dataset_iter, self.batch_size))
            if not batch_dataset:
                break
            fut = worker.generate.remote(batch_dataset)
            pending.append((worker, fut))

        pbar = tqdm(total=total, desc="Router Processed Prompts")

        while pending:

            future_list = [f for (_, f) in pending]
            done, _ = ray.wait(future_list, num_returns=1)

            finished_items = []
            for (worker, fut) in pending:
                if fut in done:
                    finished_items.append((worker, fut))
            
            for item in finished_items:
                pending.remove(item)
            
            for worker, fut in finished_items:
                results = ray.get(fut)
                
                # post-process LLM response
                self._handler.run(manner, results, **args)
                pbar.update(len(results))

                batch_dataset = list(itertools.islice(dataset_iter, self.batch_size))
                if batch_dataset:
                    new_fut = worker.generate.remote(batch_dataset)
                    pending.append((worker, new_fut))

        pbar.close()

    def _run_agent_loop(self, dataset_iter, manner, **args):
        if "total" in args:
            total = args["total"]
        else:
            total = None

        workers = list(self.llm_workers)
        if not workers:
            raise RuntimeError("No workers initialized. Call init_inference_model() before run().")
        reward_client = None
        if self.use_policy_response_reward_gate:
            self.init_reward_model()
            reward_client = RayRewardClientPool(self.reward_workers)

        pbar = tqdm(total=total, desc="Router Processed Prompts")
        pending = []

        with ThreadPoolExecutor(max_workers=len(workers)) as executor:
            for worker in workers:
                batch_dataset = list(itertools.islice(dataset_iter, self.batch_size))
                if not batch_dataset:
                    break
                actor = worker if self.use_api else RayActorClient(worker)
                fut = executor.submit(self.agent_loop.run_batch, actor, batch_dataset, reward_client)
                pending.append((worker, fut))

            while pending:
                done, _ = wait([f for (_, f) in pending], return_when=FIRST_COMPLETED)

                finished_items = []
                for worker, fut in pending:
                    if fut in done:
                        finished_items.append((worker, fut))

                for item in finished_items:
                    pending.remove(item)

                for worker, fut in finished_items:
                    results = fut.result()
                    self._handler.run(manner, results, **args)
                    pbar.update(len(results))

                    batch_dataset = list(itertools.islice(dataset_iter, self.batch_size))
                    if batch_dataset:
                        actor = worker if self.use_api else RayActorClient(worker)
                        new_fut = executor.submit(self.agent_loop.run_batch, actor, batch_dataset, reward_client)
                        pending.append((worker, new_fut))

        pbar.close()

    def _run_api(self, dataset_iter, manner, **args):
        if "total" in args:
            total = args["total"]
        else:
            total = None

        pending = []
        workers = list(self.llm_workers)
        if not workers:
            raise RuntimeError("No API workers initialized. Call init_inference_model() before run().")

        # 即使没有 total，也显示已处理数量，方便 API 长任务观察进度。
        pbar = tqdm(total=total, desc="Router Processed Prompts")

        # 不同样本之间并发；同一样本内部的多步交互后续可在 worker 里顺序执行。
        with ThreadPoolExecutor(max_workers=len(workers)) as executor:
            for worker in workers:
                batch_dataset = list(itertools.islice(dataset_iter, self.batch_size))
                if not batch_dataset:
                    break
                fut = executor.submit(worker.generate, batch_dataset)
                pending.append((worker, fut))

            while pending:
                done, _ = wait([f for (_, f) in pending], return_when=FIRST_COMPLETED)

                finished_items = []
                for worker, fut in pending:
                    if fut in done:
                        finished_items.append((worker, fut))

                for item in finished_items:
                    pending.remove(item)

                for worker, fut in finished_items:
                    results = fut.result()
                    self._handler.run(manner, results, **args)
                    pbar.update(len(results))

                    batch_dataset = list(itertools.islice(dataset_iter, self.batch_size))
                    if batch_dataset:
                        new_fut = executor.submit(worker.generate, batch_dataset)
                        pending.append((worker, new_fut))

        pbar.close()

    # def run_loop(self, dataset_list, action_type, finalize=False, total=None):
        
    #     results_list = []
    #     pending = []
    #     workers = list(self.llm_workers)
    #     batches = [
    #         dataset_list[i:i+self.batch_size] 
    #         for i in range(0, len(dataset_list), self.batch_size)
    #     ]
    #     for i, batch_dataset in enumerate(batches):
    #         worker = workers[i % len(workers)]
    #         fut = worker.generate.remote(batch_dataset)
    #         pending.append((worker, fut))
        
    #     pbar = tqdm(total=total, desc="Router Processed Prompts") if total else None

    #     while pending:
    #         future_list = [f for (_, f) in pending]
    #         done, _ = ray.wait(future_list, num_returns=1)

    #         finished_items = [(w, f) for (w, f) in pending if f in done]
    #         for item in finished_items:
    #             pending.remove(item)

    #         for worker, fut in finished_items:
    #             results = ray.get(fut)

    #             self._handler.run(action_type, results, **{"finalize": finalize})
                
    #             results_list.extend(results)
    #             if pbar:
    #                 pbar.update(len(results))

    #     if pbar:
    #         pbar.close()
        
    #     return results_list
