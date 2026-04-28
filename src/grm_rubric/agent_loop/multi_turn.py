import asyncio
import json
import time
from copy import deepcopy

from grm_rubric.registry import AGENT_LOOP_REGISTRY, INTERACTION_REGISTRY


def _get_arg(args, key, default=None):
    if hasattr(args, "get"):
        value = args.get(key, default)
        return default if value is None else value
    return getattr(args, key, default)


@AGENT_LOOP_REGISTRY.register("multi_turn")
class MultiTurnAgentLoop:
    """Run batch samples concurrently; keep turns within one sample sequential."""

    def __init__(self, args):
        self.args = args
        self.max_turns = max(1, int(_get_arg(args, "max_turns", 3)))
        self.concurrency = max(1, int(_get_arg(args, "agent_loop_concurrency", 8)))
        interaction_name = _get_arg(args, "interaction_name", "skill_generation")
        self.interaction = INTERACTION_REGISTRY.build(interaction_name, args=args)

    def run_batch(self, actor, batch_dataset, reward_client=None):
        """Sync entry used by Router worker threads."""
        return asyncio.run(self._run_batch_async(actor, batch_dataset, reward_client=reward_client))

    async def _run_batch_async(self, actor, batch_dataset, reward_client=None):
        if hasattr(actor, "async_session"):
            async with actor.async_session() as session_actor:
                return await self._run_batch_async_with_actor(
                    session_actor,
                    batch_dataset,
                    reward_client=reward_client,
                )
        return await self._run_batch_async_with_actor(
            actor,
            batch_dataset,
            reward_client=reward_client,
        )

    async def _run_batch_async_with_actor(self, actor, batch_dataset, reward_client=None):
        semaphore = asyncio.Semaphore(self.concurrency)

        async def run_one(data):
            async with semaphore:
                return await self._run_data(actor, data, reward_client=reward_client)

        tasks = [run_one(data) for data in batch_dataset]
        return await asyncio.gather(*tasks)

    async def _run_data(self, actor, data, reward_client=None):
        final_responses = []
        trace_list = []

        for conversation in data.conversations:
            final_response, trace = await self._run_conversation(
                actor,
                data,
                conversation,
                reward_client=reward_client,
            )
            final_responses.append(final_response)
            trace_list.append(trace)

        # Existing handlers read llm_response. Trace is optional debug data written by Traj.dumps().
        data.llm_response = final_responses
        data.interaction_trace = trace_list
        return data

    async def _run_conversation(self, actor, data, conversation, reward_client=None):
        messages = deepcopy(conversation)
        state = self.interaction.start(data, messages)
        trace = []
        final_response = ""
        next_action = "model"
        reward_request = {}

        for turn in range(1, self.max_turns + 1):
            current_stage = state.get("stage", "select_rubric")
            turn_started_at = time.time()
            turn_started_perf = time.perf_counter()

            if next_action == "reward_gate":
                if reward_client is None:
                    raise RuntimeError("Reward gate is enabled, but no reward_client was provided.")
                reward_result = await reward_client.score_pair(**reward_request)
                response = json.dumps(reward_result, ensure_ascii=False)
                decision = self.interaction.step(data, messages, response, turn, state)
                state = decision.state or state

                trace.append(
                    {
                        "turn": turn,
                        "stage": current_stage,
                        "action": next_action,
                        # "messages": deepcopy(messages),
                        "response": response,
                        "next_stage": decision.state.get("stage") if decision.state else None,
                        "transition_extra": decision.extra or {},
                        "duration_sec": round(time.perf_counter() - turn_started_perf, 4),
                        "started_at": turn_started_at,
                    }
                )
            else:
                try:
                    response = await actor.infer_one(messages)
                    decision = self.interaction.step(data, messages, response, turn, state)
                    state = decision.state or state
                except Exception as exc:
                    decision = self.interaction.handle_exception(
                        data,
                        messages,
                        trace,
                        state,
                        exc,
                        turn,
                    )
                    state = decision.state or state
                    response = str(exc)

                trace.append(
                    {
                        "turn": turn,
                        "stage": current_stage,
                        "action": next_action,
                        "messages": deepcopy(messages),
                        "response": response,
                        "next_stage": decision.state.get("stage") if decision.state else None,
                        "transition_extra": decision.extra or {},
                        "duration_sec": round(time.perf_counter() - turn_started_perf, 4),
                        "started_at": turn_started_at,
                    }
                )

            state = decision.state or state

            if decision.stop:
                final_response = decision.final_response or ""
                break

            if decision.next_action == "reward_gate":
                next_action = "reward_gate"
                reward_request = decision.reward_request or {}
                continue

            if decision.next_user_message:
                next_action = "model"
                reward_request = {}
                messages = [{"role": "user", "content": decision.next_user_message}]
                continue

            final_response = decision.final_response or ""
            if not final_response and trace:
                last_trace = trace[-1]
                final_response = last_trace.get("response") or ""
                break
        else:
            final_response = self.interaction.finalize(data, messages, trace, state)

        return final_response, trace


def build_agent_loop(args):
    name = _get_arg(args, "agent_loop", None)
    if name in (None, "", "none", "null"):
        return None
    return AGENT_LOOP_REGISTRY.build(name, args=args)
