"""The CopilotKit example's backend (``examples/copilotkit/backend``), without a browser or Node.
``tests/integration/copilotkit`` drives the same backend through the real CopilotKit runtime."""

import asyncio
import importlib.util
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from agent_framework import MCPStdioTool

from sheath import Sheath, SheathConfig
from sheath.testing import StubChatClient, text, tool_call

BACKEND = Path(__file__).parents[1] / "examples" / "copilotkit" / "backend"


@pytest.fixture
def server(monkeypatch):
    """The example's ``server`` module, imported with no OpenAI key set."""
    pytest.importorskip("agent_framework_ag_ui", reason="needs the agui extra")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    spec = importlib.util.spec_from_file_location("copilotkit_example_server", BACKEND / "server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_example_mcp_server_starts_and_answers(tmp_path):
    sales = MCPStdioTool(name="sales", command=sys.executable, args=[str(BACKEND / "mcp_server.py")])
    client = StubChatClient([tool_call("sales_rows", {"region": "EU"}), text("done")])
    result = Sheath(SheathConfig(root_dir=tmp_path), client=client, tools=[sales]).solve("go", keep=True)

    [handle] = result.handles.values()
    assert handle["source"] == "tool:sales_rows"
    returned = json.loads((result.session_dir / handle["path"]).read_text())
    assert len(returned["result"]) == 365      # MCP puts a returned list under "result"


@asynccontextmanager
async def serving(server, sheath, tools=()):
    """An ``ask`` that sends the example's app one request on thread ``t1``, and returns the
    events it streams."""
    app = server.create_app(sheath, tools=lambda: list(tools))

    async def ask(messages, **more):
        request = {"threadId": "t1", "runId": "r1", "state": {}, "tools": [], "context": [],
                   "forwardedProps": {}, "messages": messages, **more}
        response = await http.post("/agent", json=request)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        return [json.loads(line.removeprefix("data: "))
                for line in response.text.splitlines() if line.startswith("data: ")]

    # The app closes its conversations when it shuts down.
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
            yield ask


def text_of(events):
    assert events[-1]["type"] == "RUN_FINISHED"
    return "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")


def test_the_example_backend_streams_a_turn(server, tmp_path):
    sheath = Sheath(SheathConfig(root_dir=tmp_path), client=StubChatClient([text("EU sold well")]))

    async def main():
        async with serving(server, sheath) as ask:
            return await ask([{"id": "u1", "role": "user", "content": "hi"}])

    assert text_of(asyncio.run(main())) == "EU sold well"


def test_save_note_waits_for_the_users_answer(server, tmp_path, monkeypatch):
    notes = tmp_path / "sessions" / "notes.txt"
    monkeypatch.setattr(server, "_SESSIONS", notes.parent)
    client = StubChatClient([tool_call("save_note", {"text": "first é"}, "call_1"), text("done"),
                             tool_call("save_note", {"text": "second"}, "call_2"), text("done"),
                             tool_call("save_note", {"text": "../third"}, "call_3"), text("done")])
    sheath = Sheath(SheathConfig(root_dir=tmp_path / "root"), client=client)

    async def main():
        async with serving(server, sheath, [server.save_note]) as ask:
            saved = []
            for number, approved in enumerate([True, False, True]):
                user = {"id": f"u{number}", "role": "user", "content": "note it"}
                asked = await ask([user])
                [pending] = asked[-1]["outcome"]["interrupts"]
                saved.append(notes.read_text("utf-8") if notes.exists() else None)
                answer = {"interruptId": pending["id"], "status": "resolved",
                          "payload": {"approved": approved}}
                snapshots = [e["messages"] for e in asked if e["type"] == "MESSAGES_SNAPSHOT"]
                assert text_of(await ask(snapshots[-1], resume=[answer])) == "done"
                saved.append(notes.read_text("utf-8"))
            return saved

    saved = asyncio.run(main())
    assert saved == [None, "first é\n", "first é\n", "first é\n", "first é\n",
                     "first é\n../third\n"]
    assert [p.name for p in notes.parent.iterdir()] == ["notes.txt"]


def test_the_example_app_is_ready_for_uvicorn(server):
    assert "/agent" in [route.path for route in server.app.routes]
