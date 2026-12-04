"""A scripted chat model for OFFLINE tests of tools and control logic.

Results produced with this model are simulated and are never reported as model results.
"""
from __future__ import annotations

import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def call(name: str, **args) -> dict:
    return {"name": name, "args": args, "id": "call_" + uuid.uuid4().hex[:8], "type": "tool_call"}


class ScriptedModel(BaseChatModel):
    """Returns the scripted AIMessages in order. Each step is a list of tool calls or a string."""
    script: list[Any]
    i: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        step = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        if isinstance(step, str):
            msg = AIMessage(content=step)
        else:
            msg = AIMessage(content="", tool_calls=[dict(c, id="call_" + uuid.uuid4().hex[:8]) for c in step])
        msg.usage_metadata = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
        return ChatResult(generations=[ChatGeneration(message=msg)])
