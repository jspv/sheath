"""StubChatClient: a deterministic chat client for testing the agent loop without an API.

Drive it with a script of `tool_call(...)` / `text(...)` steps; each model turn pops the
next step. A tool_call step makes the agent invoke that tool; a text step ends the run. A step
may also be a list of them, answered as one message (text beside a tool call, as a provider's
turn often has), or a callable taking that turn's messages and returning the Content to answer
with, e.g. to echo the tool results the model was given.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Union

from agent_framework import (
    BaseChatClient,
    ChatMiddlewareLayer,
    ChatResponse,
    ChatResponseUpdate,
    FunctionInvocationLayer,
    Message,
)
from agent_framework._types import Content


def tool_call(name: str, arguments: dict[str, Any] | None = None, call_id: str = "c") -> Content:
    return Content("function_call", call_id=call_id, name=name, arguments=arguments or {})


def text(value: str) -> Content:
    return Content("text", text=value)


class StubChatClient(FunctionInvocationLayer, ChatMiddlewareLayer, BaseChatClient):
    """Returns scripted responses, one per model turn.

    Layered like the framework's real clients (function invocation over chat middleware), so
    chat middleware an agent wires (message injection among it) runs around each model call."""

    def __init__(self, script: list[Union[Content, list[Content],
                                          Callable[[list[Message]], Content]]]) -> None:
        super().__init__()
        self._script = list(script)
        self._turn = 0

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        # Plain (non-async) method per the BaseChatClient contract: return an awaitable ChatResponse
        # when stream=False, or a ResponseStream when stream=True (the AG-UI path uses streaming).
        step = self._script[min(self._turn, len(self._script) - 1)]
        self._turn += 1
        if callable(step):
            step = step(list(messages))
        contents = list(step) if isinstance(step, (list, tuple)) else [step]
        if stream:
            async def _updates():
                yield ChatResponseUpdate(role="assistant", contents=contents)

            return self._build_response_stream(_updates())

        async def _response() -> ChatResponse:
            return ChatResponse(messages=Message(role="assistant", contents=contents))

        return _response()


@dataclass(frozen=True)
class RecordedTool:
    """One tool as a request carried it: its name, model-facing description, the JSON Schema
    of its parameters (``json.dumps(..., sort_keys=True, indent=1)``, taken when the request
    arrived; ``None`` for a tool with no schema), and the tool object itself."""

    name: str
    description: str
    parameters: str | None
    tool: Any = field(compare=False, repr=False)


def _snapshot(tool: Any) -> RecordedTool:
    # The framework caches a function tool's schema and a provider client may edit that dict
    # in place later (adding additionalProperties, say): serialize a copy now.
    schema = getattr(tool, "parameters", None)
    params = (json.dumps(copy.deepcopy(schema()), sort_keys=True, indent=1)
              if callable(schema) else None)
    return RecordedTool(str(getattr(tool, "name", "") or ""),
                        str(getattr(tool, "description", "") or ""), params, tool)


@dataclass
class RecordedRequest:
    """What one model call was given: instructions (option plus system messages), tool
    descriptions by name, the messages, and each tool in the order sent (``tool_list``)."""

    instructions: str
    tools: dict[str, str]
    messages: list = field(default_factory=list)
    tool_list: tuple[RecordedTool, ...] = ()


def record_request(messages: Any, options: Any) -> RecordedRequest:
    """The ``RecordedRequest`` of one model call given ``messages`` and ``options`` (as a
    chat client, or a chat middleware's context, holds them); nothing in them is changed."""
    options = options or {}
    sent = tuple(_snapshot(t) for t in options.get("tools") or [])
    seen = [str(options.get("instructions") or "")]
    seen += [m.text for m in messages if m.role == "system"]
    tools = {t.name: t.description for t in sent}
    return RecordedRequest("\n".join(seen), tools, list(messages), sent)


class RecordingChatClient(StubChatClient):
    """A ``StubChatClient`` that records every request it receives in ``requests``."""

    def __init__(self, script: list[Union[Content, list[Content],
                                          Callable[[list[Message]], Content]]]) -> None:
        super().__init__(script)
        self.requests: list[RecordedRequest] = []

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        self.requests.append(record_request(messages, options))
        return super()._inner_get_response(messages=messages, stream=stream, options=options,
                                           **kwargs)
