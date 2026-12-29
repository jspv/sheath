"""The CopilotKit example's backend (``examples/copilotkit/backend``), without a browser or Node.
``tests/integration/copilotkit`` drives the same backend through the real CopilotKit runtime."""

import asyncio
import importlib.util
import json
import sys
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


def test_the_example_backend_streams_a_turn(server, tmp_path):
    sheath = Sheath(SheathConfig(root_dir=tmp_path), client=StubChatClient([text("EU sold well")]))
    app = server.create_app(sheath, tools=lambda: [])
    request = {"threadId": "t1", "runId": "r1", "state": {}, "tools": [], "context": [],
               "forwardedProps": {}, "messages": [{"id": "u1", "role": "user", "content": "hi"}]}

    async def main():
        # The app closes its conversations when it shuts down.
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as http:
                return await http.post("/agent", json=request)

    response = asyncio.run(main())
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line.removeprefix("data: "))
              for line in response.text.splitlines() if line.startswith("data: ")]
    assert "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT") == "EU sold well"
    assert events[-1]["type"] == "RUN_FINISHED"


def test_the_example_app_is_ready_for_uvicorn(server):
    assert "/agent" in [route.path for route in server.app.routes]
