"""MCP progressive disclosure: tools the model loads mid-run are wired like the visible ones."""
import asyncio
import sys
from pathlib import Path

import pytest
from agent_framework import MCPStdioTool

from sheath import Sheath, SheathConfig
from sheath.testing import StubChatClient, text, tool_call

# MAF flags the feature itself as experimental; that warning is expected here.
pytestmark = pytest.mark.filterwarnings("ignore:.*MCP progressive disclosure is experimental")

_FIXTURE = str(Path(__file__).parent / "fixtures" / "mcp_deferred_server.py")


class _RecordingClient(StubChatClient):
    """Stub that records the text of every message the model is sent."""

    def __init__(self, script):
        super().__init__(script)
        self.messages_seen: list[str] = []

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        self.messages_seen.append(" ".join(
            str(getattr(c, "result", None) or getattr(c, "text", None) or "")
            for m in messages for c in m.contents))
        return super()._inner_get_response(messages=messages, stream=stream, options=options, **kwargs)


def _deferred_mcp() -> MCPStdioTool:
    return MCPStdioTool(name="deferred", command=sys.executable, args=[_FIXTURE],
                        use_progressive_disclosure=True, always_load=["ping"])


def test_a_tool_loaded_mid_run_spills_to_a_handle(tmp_path):
    client = _RecordingClient([
        tool_call("load_tool", {"tool": "big"}, call_id="c1"),
        tool_call("big", {"n": 2000}, call_id="c2"),
        text("done"),
    ])
    h = Sheath(SheathConfig(root_dir=tmp_path / "r", spill_threshold_bytes=1024),
               client=client, tools=[_deferred_mcp()])
    result = h.solve("go", keep=True)

    assert result.final_text == "done"
    sources = [rec["source"] for rec in result.handles.values()]
    assert "tool:big" in sources
    transcript = client.messages_seen[-1]
    assert "row-01000" not in transcript          # the raw page never reached the model
    assert any(hid in transcript for hid in result.handles)   # its handle summary did


def test_a_tool_loaded_mid_run_reports_progress(tmp_path):
    events = []
    client = StubChatClient([
        tool_call("load_tool", {"tool": "slow"}, call_id="c1"),
        tool_call("slow", {"n": 3}, call_id="c2"),
        text("done"),
    ])
    h = Sheath(SheathConfig(root_dir=tmp_path / "r"), client=client,
               tools=[_deferred_mcp()], on_status=events.append)
    h.solve("go")

    progress = [e for e in events if e.tool == "slow" and e.current is not None]
    assert progress, f"no progress events captured; got {[(e.tool, e.message) for e in events]}"
    assert progress[-1].current == 3 and progress[-1].total == 3


def test_progressive_disclosure_without_the_seam_fails_closed():
    from sheath.session import _every_mcp_function

    class _NoSeam:   # a future MAF that renamed _filtered_functions
        name = "web"
        use_progressive_disclosure = True

    with pytest.raises(RuntimeError, match="MCP server 'web' .*spill parser"):
        _every_mcp_function(_NoSeam(), [])


def _spilled_turn(conv_turn_tools):
    """Script: load a deferred tool, call it with a large page, answer."""
    name, args = conv_turn_tools
    return [tool_call("load_tool", {"tool": name}, call_id="l"),
            tool_call(name, args, call_id="b"), text("done")]


def test_a_tool_loaded_after_a_reconnect_still_spills(tmp_path):
    mcp = _deferred_mcp()
    client = _RecordingClient([text("first"), *_spilled_turn(("big", {"n": 2000}))])
    h = Sheath(SheathConfig(root_dir=str(tmp_path), spill_threshold_bytes=1024),
               client=client, tools=[mcp])

    async def run():
        conv = await h.aopen("t1")
        await conv.aask("warm up")
        await mcp.connect(reset=True)        # what MAF does itself when the connection drops
        result = await conv.aask("go")
        await h.aclose_sessions()
        return result

    result = asyncio.run(run())
    assert "tool:big" in [rec["source"] for rec in result.handles.values()]
    assert "row-01000" not in client.messages_seen[-1]


def test_a_tool_the_server_adds_mid_session_spills(tmp_path):
    mcp = _deferred_mcp()
    client = _RecordingClient([tool_call("load_tool", {"tool": "enable_extra"}, call_id="l0"),
                               tool_call("enable_extra", {}, call_id="e"), text("enabled"),
                               *_spilled_turn(("extra", {"n": 2000}))])
    h = Sheath(SheathConfig(root_dir=str(tmp_path), spill_threshold_bytes=1024),
               client=client, tools=[mcp])

    async def run():
        conv = await h.aopen("t1")
        await conv.aask("enable it")
        await mcp.load_tools()               # the reload a tools/list_changed notification triggers
        result = await conv.aask("go")
        await h.aclose_sessions()
        return result

    result = asyncio.run(run())
    assert "tool:extra" in [rec["source"] for rec in result.handles.values()]
    assert "extra-01000" not in client.messages_seen[-1]


def test_progress_survives_a_reconnect(tmp_path):
    events = []
    mcp = MCPStdioTool(name="plain", command=sys.executable, args=[_FIXTURE])
    client = StubChatClient([text("first"), tool_call("slow", {"n": 3}, call_id="s"), text("done")])
    h = Sheath(SheathConfig(root_dir=str(tmp_path)), client=client, tools=[mcp])

    async def run():
        conv = await h.aopen("t1")
        conv.session.subscribe(events.append)
        await conv.aask("warm up")
        await mcp.connect(reset=True)
        await conv.aask("go")
        await h.aclose_sessions()

    asyncio.run(run())
    progress = [e for e in events if e.tool == "slow" and e.current is not None]
    assert progress, f"no progress after reconnect; got {[(e.tool, e.message) for e in events]}"


def test_attaching_a_tool_again_swaps_the_rewire_hook():
    from sheath.session import _rewire_after_reloads

    class _Tool:
        loads = 0

        async def load_tools(self):
            _Tool.loads += 1

    tool, ran = _Tool(), []
    _rewire_after_reloads(tool, lambda: ran.append("first session"))
    _rewire_after_reloads(tool, lambda: ran.append("second session"))
    asyncio.run(tool.load_tools())
    assert (_Tool.loads, ran) == (1, ["second session"])
