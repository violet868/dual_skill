from dataclasses import dataclass, field
from typing import Any


@dataclass
class InteractionDecision:
    stop: bool
    next_action: str = "model"
    next_user_message: str | None = None
    reward_request: dict[str, Any] = field(default_factory=dict)
    final_response: str | None = None
    state: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


class BaseInteraction:
    """Task-specific logic between model turns."""

    def __init__(self, args=None):
        self.args = args

    def start(self, data, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Create per-sample state before the first model turn."""
        return {}

    def step(
        self,
        data,
        messages: list[dict[str, Any]],
        response: str,
        turn: int,
        state: dict[str, Any],
    ) -> InteractionDecision:
        """Parse one model response and decide the next user message."""
        return InteractionDecision(stop=True, final_response=response, state=state)

    def finalize(
        self,
        data,
        messages: list[dict[str, Any]],
        trace: list[dict[str, Any]],
        state: dict[str, Any],
    ) -> str:
        """Choose a final response when max turns are reached."""
        if not trace:
            return ""
        return trace[-1]["response"]

    def handle_exception(
        self,
        data,
        messages: list[dict[str, Any]],
        trace: list[dict[str, Any]],
        state: dict[str, Any],
        error: Exception,
        turn: int,
    ) -> InteractionDecision:
        """Optionally convert a runtime error into a final sample result."""
        raise error
