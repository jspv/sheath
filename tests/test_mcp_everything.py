"""The official MCP test server, over stdio and over streamable HTTP.

It is a Node package, installed with ``npm ci --ignore-scripts`` in tests/integration/mcp.
Without it these tests skip, or fail where SHEATH_REQUIRE_INTEGRATION=1."""
import json
from pathlib import Path

import pytest
from agent_framework import MCPStdioTool, MCPStreamableHTTPTool

from integration import require
from mcp_helpers import check_failed_call, loopback_server, run_tool, tool_results, transcript
from sheath.testing import text, tool_call

_HERE = Path(__file__).parent / "integration" / "mcp"
_SERVER = _HERE / "node_modules/@modelcontextprotocol/server-everything/dist/index.js"


@pytest.fixture(params=["stdio", "http"])
def everything(request):
    """An MCPTool for the server, not yet connected."""
    require.integration("the MCP test server", (_HERE / "node_modules").is_dir(),
                        "run `npm ci --ignore-scripts` in tests/integration/mcp")
    if request.param == "stdio":
        yield MCPStdioTool(name="everything", command="node", args=[str(_SERVER), "stdio"])
        return
    with loopback_server(["node", str(_HERE / "http.mjs")]) as (_, base):
        yield MCPStreamableHTTPTool(name="everything", url=f"{base}/mcp")


def _call(tmp_path, tool, name, arguments=None, **options):
    """(result, client) of a run that calls one tool and then stops."""
    return run_tool(tmp_path, tool, [tool_call(name, arguments), text("moving on")], **options)


def _done(result) -> None:
    assert (result.final_text, result.error) == ("moving on", None)


def test_text_comes_back(tmp_path, everything):
    result, client = _call(tmp_path, everything, "echo", {"message": "hello there"})
    _done(result)
    assert tool_results(client) == ["Echo: hello there"]


def test_structured_content_gives_the_model_the_value(tmp_path, everything):
    result, client = _call(tmp_path, everything, "get-structured-content", {"location": "Chicago"})
    _done(result)
    [seen] = tool_results(client)
    assert json.loads(seen) == {"temperature": 36, "conditions": "Light rain / drizzle",
                                "humidity": 82}


def test_an_image_reaches_the_model_as_an_image_not_as_text(tmp_path, everything):
    # The threshold is smaller than the image: an image is still handed on, not stored.
    result, client = _call(tmp_path, everything, "get-tiny-image", spill_threshold_bytes=1024)
    _done(result)
    assert result.handles == {}
    contents = [c for m in client.requests[-1].messages for c in m.contents]
    [answer] = [c for c in contents if c.type == "function_result"]
    [image] = [item for item in answer.items if item.type != "text"]
    assert image.media_type == "image/png"
    data = image.uri.removeprefix("data:image/png;base64,")
    assert len(data) > 1024
    [seen] = tool_results(client)
    assert "Here's the image you requested" in seen and "the MCP logo" in seen
    texts = [seen, *(item.text or "" for item in answer.items), *(c.text or "" for c in contents)]
    texts.append(transcript(result.session_dir))
    assert not any(data[:40] in written for written in texts)


def test_a_large_result_becomes_a_handle(tmp_path, everything):
    rows = " ".join(f"row-{n:05d}" for n in range(2000))
    result, client = _call(tmp_path, everything, "echo", {"message": rows},
                           spill_threshold_bytes=1024)
    _done(result)
    [(handle_id, handle)] = result.handles.items()
    assert handle["source"] == "tool:echo"
    assert (result.session_dir / handle["path"]).read_text() == f"Echo: {rows}"
    [seen] = tool_results(client)
    assert handle_id in seen and "row-01000" not in seen


def test_arguments_the_schema_refuses_are_a_tool_error(tmp_path, everything):
    result, client = _call(tmp_path, everything, "get-sum", {"a": 1})
    _done(result)
    # The framework checks the server's schema itself and never sends the call.
    assert tool_results(client) == ["Error: Argument parsing failed."]
    assert "Missing required argument(s) for 'get-sum': b" in transcript(result.session_dir)


def test_arguments_the_server_refuses_are_a_tool_error(tmp_path, everything):
    # The framework does not check a maximum, so this one reaches the server.
    result, client = _call(tmp_path, everything, "get-resource-links", {"count": 100})
    check_failed_call(result, client, reason="Invalid arguments for tool get-resource-links")


def test_a_long_operation_reports_progress(tmp_path, everything):
    events = []
    result, _ = _call(tmp_path, everything, "trigger-long-running-operation",
                      {"duration": 0.6, "steps": 3}, on_status=events.append)
    _done(result)
    progress = [(e.current, e.total) for e in events
                if e.tool == "trigger-long-running-operation" and e.current is not None]
    assert progress == [(1, 3), (2, 3), (3, 3)]
