"""The CopilotKit example's backend with a scripted model, for ``run.mjs`` and ``browser.mjs``.

The last user message decides the answer, so the checks do not depend on each other. Listens on
127.0.0.1, on the port in ``PORT``. ``GET /ran`` returns the names ``delete_report`` was called
with.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import tempfile
from collections import Counter
from pathlib import Path

import uvicorn
from agent_framework import ChatResponse, ChatResponseUpdate, Message, tool

from sheath import SandboxConfig, Sheath, SheathConfig, report_progress
from sheath.testing import StubChatClient, text, tool_call

_SERVER = Path(__file__).parents[3] / "examples" / "copilotkit" / "backend" / "server.py"

ran: list[str] = []


@tool(approval_mode="always_require")
def delete_report(name: str) -> str:
    """Delete a report."""
    ran.append(name)
    return f"deleted {name}"


def count_rows() -> str:
    """Count the rows, reporting progress."""
    report_progress("counting rows", current=1, total=2, tool="count_rows")
    return "2 rows"


def _check_calls_and_results(messages: list[Message]) -> None:
    """Refuse what a real provider refuses: a call without its one result, or before it."""
    waiting: Counter[str] = Counter()
    for content in (c for m in messages for c in m.contents):
        if content.type == "function_call":
            waiting[content.call_id] += 1
        elif content.type == "function_result":
            if not waiting[content.call_id]:
                raise ValueError(f"result of {content.call_id} without its call before it")
            waiting[content.call_id] -= 1
    if missing := sorted(+waiting):
        raise ValueError(f"no tool output found for {missing}")


def _answer(messages: list[Message]) -> tuple[list, float]:
    """The pieces to stream and the pause after each, in seconds."""
    _check_calls_and_results(messages)
    last = max(i for i, m in enumerate(messages) if m.role == "user")
    asked = messages[last].text
    results = [str(c.result) for m in messages[last:] for c in m.contents
               if c.type == "function_result"]
    if results:
        return [text(f"The tool said: {'; '.join(results)}")], 0
    word, _, rest = asked.partition(" ")
    # A new id for every call, as a provider gives.
    call_id = f"call_{os.urandom(6).hex()}"
    match word:
        case "delete":
            return [tool_call("delete_report", {"name": rest}, call_id)], 0
        case "notes":   # one call for each word
            return [tool_call("save_note", {"text": note}, f"{call_id}_{note}")
                    for note in rest.split()], 0
        case "hidden":   # characters that show as nothing, as a space, or reorder the text
            hidden = ("a\u202e\u2066\u200b\u2028\x85\u3164\ufe0f\xa0\u2800\U000e0041\U00016fe4"
                      "\U0001d159\ufffc" + " " * 9 + "end")
            return [tool_call("save_note", {"text": hidden, "big": 12345678901234567890,
                                            "huge": float("inf"), "huger": "1e400"},
                              call_id)], 0
        case "title":
            return [tool_call("get_page_title", {"page": "Sales"}, call_id)], 0
        case "count":
            return [tool_call("count_rows", {}, call_id)], 0
        case "history":
            earlier = [f"{m.role}: {m.text}" for m in messages[:last] if m.role != "system"]
            return [text(" | ".join(earlier))], 0
        case "slow":
            return [text("tick ")] * 600, 0.1
    return [text("one "), text("two "), text("three")], 0


class ScriptedClient(StubChatClient):
    def __init__(self) -> None:
        super().__init__([])

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        async def updates():
            pieces, pause = _answer(list(messages))
            for piece in pieces:
                yield ChatResponseUpdate(role="assistant", contents=[piece])
                await asyncio.sleep(pause)

        async def whole():
            pieces, _ = _answer(list(messages))
            return ChatResponse(messages=Message(role="assistant", contents=pieces))

        return self._build_response_stream(updates()) if stream else whole()


def _example_server():
    spec = importlib.util.spec_from_file_location("copilotkit_example_server", _SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        config = SheathConfig(root_dir=Path(root), sandbox=SandboxConfig(backend="local"))
        sheath = Sheath(config, client=ScriptedClient(), bundles=())
        server = _example_server()
        app = server.create_app(
            sheath, tools=lambda: [delete_report, count_rows, server.save_note])

        @app.get("/ran")
        def get_ran() -> list[str]:
            return ran

        uvicorn.run(app, host="127.0.0.1", port=int(os.environ["PORT"]), log_level="warning",
                    timeout_graceful_shutdown=2)
