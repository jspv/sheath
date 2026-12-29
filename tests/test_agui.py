import asyncio
import importlib.util
import sys
import threading

import pytest

from sheath.agui import merge_status, status_to_agui
from sheath.status import StatusBus, StatusEvent

_HAS_AGUI = importlib.util.find_spec("ag_ui") is not None


def _tag(status_event):
    # a fake to_event mapper so the overlay is testable without ag_ui
    return ("status", status_event.message)


def test_merge_status_yields_source_events_in_order():
    bus = StatusBus()

    async def source():
        yield "A"
        yield "B"

    out = []

    async def run():
        async for ev in merge_status(source(), bus, to_event=_tag):
            out.append(ev)

    asyncio.run(run())
    assert [e for e in out if isinstance(e, str)] == ["A", "B"]


def test_merge_status_interleaves_bus_events():
    bus = StatusBus()

    async def source():
        bus.emit(StatusEvent(tool="t", message="mid-1"))
        yield "A"
        await asyncio.sleep(0)                      # let the scheduled put run
        bus.emit(StatusEvent(tool="t", message="mid-2"))
        yield "B"
        await asyncio.sleep(0)

    out = []

    async def run():
        async for ev in merge_status(source(), bus, to_event=_tag):
            out.append(ev)

    asyncio.run(run())
    statuses = [e for e in out if isinstance(e, tuple)]
    assert ("status", "mid-1") in statuses
    assert ("status", "mid-2") in statuses


def test_merge_status_handles_emit_from_worker_thread():
    bus = StatusBus()

    async def source():
        t = threading.Thread(target=lambda: bus.emit(StatusEvent(tool="bg", message="from-thread")))
        t.start()
        t.join()
        yield "X"
        await asyncio.sleep(0)

    out = []

    async def run():
        async for ev in merge_status(source(), bus, to_event=_tag):
            out.append(ev)

    asyncio.run(run())
    assert ("status", "from-thread") in out          # cross-thread marshaling worked


def test_merge_status_unsubscribes_on_exit():
    bus = StatusBus()

    async def source():
        yield "A"

    async def run():
        async for _ in merge_status(source(), bus, to_event=_tag):
            pass

    asyncio.run(run())
    assert bus._subscribers == []                    # sink removed in finally


def test_merge_status_unsubscribes_when_source_is_not_iterable():
    bus = StatusBus()

    async def run():
        async for _ in merge_status(object(), bus, to_event=_tag):
            pass

    with pytest.raises(TypeError):
        asyncio.run(run())
    assert bus._subscribers == []                    # removed even when aiter() raises


def test_merge_status_emitted_during_final_event_is_not_lost():
    bus = StatusBus()

    async def source():
        yield "A"
        bus.emit(StatusEvent(tool="t", message="final"))   # emitted during the LAST event, no trailing await

    out = []

    async def run():
        async for ev in merge_status(source(), bus, to_event=_tag):
            out.append(ev)

    asyncio.run(run())
    assert ("status", "final") in out


@pytest.mark.skipif(not _HAS_AGUI, reason="needs the agui extra (ag-ui-protocol)")
def test_status_to_agui_maps_fields():
    ev = status_to_agui(StatusEvent(tool="run_python", message="running", current=1, total=3))
    assert ev.name == "sheath.status"
    assert ev.value == {"tool": "run_python", "message": "running", "current": 1, "total": 3,
                        "agent": None}


@pytest.mark.skipif(not _HAS_AGUI, reason="needs the agui extra (ag-ui-protocol)")
def test_status_to_agui_carries_agent():
    ev = status_to_agui(StatusEvent(tool="t", message="m", agent="alpha"))
    assert ev.value["agent"] == "alpha"


@pytest.mark.skipif(not _HAS_AGUI, reason="needs the agui extra (ag-ui-protocol)")
def test_agui_stream_reuses_workspace_per_thread(tmp_path):
    import asyncio

    from sheath import Sheath, SheathConfig
    from sheath.testing import StubChatClient, text, tool_call

    client = StubChatClient([
        tool_call("run_python", {"code": "from sheath_sandbox import save\nsave('h1', {'x': 1})\n"}),
        text("saved"),
        tool_call("run_python", {"code": "from sheath_sandbox import load, save\nsave('h2', load('h1'))\n"}),
        text("done"),
    ])
    h = Sheath(SheathConfig(root_dir=tmp_path / "base"), client=client, bundles=("code",))

    async def run():
        async for _ in h.agui_stream({"messages": [{"role": "user", "content": "save"}], "threadId": "t1"}):
            pass
        async for _ in h.agui_stream({"messages": [{"role": "user", "content": "reload"}], "threadId": "t1"}):
            pass
        conv = h._sessions().get("t1")               # same workspace reused across both calls
        ok = conv is not None and "h1" in conv.session.handles and conv.session.store.get("h2") == {"x": 1}
        await h.aclose_sessions()
        return ok

    assert asyncio.run(run())


def test_repair_moves_a_late_result_back_to_its_call():
    # CopilotKit 1.60 puts an approved call's result after the reply that followed it.
    from sheath.agui import repair_tool_message_order

    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "toolCalls": [{"id": "c1"}, {"id": "c2"}], "content": None},
        {"role": "assistant", "content": "the answer"},
        {"role": "tool", "toolCallId": "c2", "content": "r2"},
        {"role": "tool", "toolCallId": "c1", "content": "r1"},
        {"role": "user", "content": "q2"},
    ]
    out = repair_tool_message_order(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "tool", "tool", "assistant", "user"]
    assert out[1].get("toolCalls")                      # tool-call assistant comes first
    assert out[2]["toolCallId"] == "c1" and out[3]["toolCallId"] == "c2"  # then its results, in order


def test_repair_never_gives_a_result_to_a_later_call():
    from sheath.agui import repair_tool_message_order

    msgs = [
        {"role": "tool", "toolCallId": "c1", "content": "r1"},
        {"role": "assistant", "toolCalls": [{"id": "c1"}], "content": None},
        {"role": "assistant", "content": "done"},
    ]
    assert repair_tool_message_order(msgs) == [msgs[2]]
    assert repair_tool_message_order(msgs, awaiting={"c1"}) == msgs[1:]


def test_repair_gives_a_result_to_the_nearest_earlier_call_only():
    from sheath.agui import repair_tool_message_order

    def call(name):
        return {"role": "assistant", "toolCalls": [{"id": "c1", "function": {"name": name}}]}
    one, two = ({"role": "tool", "toolCallId": "c1", "content": r} for r in ("r1", "r2"))
    msgs = [call("a"), one, call("b"), two]
    assert repair_tool_message_order(msgs) == msgs
    assert repair_tool_message_order(msgs[:3]) == msgs[:2]
    assert repair_tool_message_order([call("a"), call("b"), two]) == [call("b"), two]
    # Only the latest call with an awaited id is the one that waits.
    assert repair_tool_message_order([call("a"), call("b")], awaiting={"c1"}) == [call("b")]


def test_repair_drops_orphan_call_but_keeps_final_answer():
    from sheath.agui import repair_tool_message_order

    msgs = [
        {"role": "assistant", "toolCalls": [{"id": "c1"}], "content": None},  # no matching result
        {"role": "assistant", "content": "final"},
    ]
    out = repair_tool_message_order(msgs)
    assert [m["role"] for m in out] == ["assistant"]    # orphan-only assistant dropped
    assert out[0]["content"] == "final"


def test_repair_leaves_valid_order_unchanged():
    from sheath.agui import repair_tool_message_order

    msgs = [
        {"role": "assistant", "toolCalls": [{"id": "c1"}], "content": None},
        {"role": "tool", "toolCallId": "c1", "content": "r1"},
        {"role": "assistant", "content": "done"},
    ]
    out = repair_tool_message_order(msgs)
    assert [m["role"] for m in out] == ["assistant", "tool", "assistant"]
    assert out[0]["toolCalls"][0]["id"] == "c1"


def test_agui_event_stream_errors_clearly_without_the_extra(monkeypatch):
    # Simulate the extra being absent even though it's installed in this env.
    monkeypatch.setitem(sys.modules, "agent_framework_ag_ui", None)
    from sheath.agui import agui_event_stream
    from sheath.status import StatusBus

    async def run():
        gen = agui_event_stream(object(), StatusBus(), {"messages": []})
        await gen.__anext__()

    with pytest.raises(RuntimeError, match="install the 'agui' extra"):
        asyncio.run(run())


def test_status_yielded_while_source_is_blocked():
    # The source cannot produce "b" until the consumer has seen the status, so merge_status must
    # deliver queued status while it waits on the source (the parent sitting in a wait tool).
    bus = StatusBus()

    async def run():
        release = asyncio.Event()

        async def source():
            yield "a"
            await release.wait()
            yield "b"

        async def emit():
            bus.emit(StatusEvent(tool="t", message="live"))

        out = []

        async def consume():
            async for ev in merge_status(source(), bus, to_event=_tag):
                out.append(ev)
                if ev == "a":
                    asyncio.get_running_loop().create_task(emit())
                elif isinstance(ev, tuple):
                    release.set()

        await asyncio.wait_for(consume(), timeout=5)
        return out

    assert asyncio.run(run()) == ["a", ("status", "live"), "b"]


def test_early_close_cancels_pending_source_read():
    bus = StatusBus()

    async def run():
        never = asyncio.Event()
        source_closed = asyncio.Event()

        async def source():
            try:
                yield "a"
                await never.wait()
                yield "unreachable"
            finally:
                source_closed.set()

        merged = merge_status(source(), bus, to_event=_tag)
        assert await asyncio.wait_for(merged.__anext__(), timeout=5) == "a"
        # The next read leaves a source read pending; a status lands while it waits.
        asyncio.get_running_loop().call_soon(bus.emit, StatusEvent(tool="t", message="mid"))
        assert await asyncio.wait_for(merged.__anext__(), timeout=5) == ("status", "mid")
        await merged.aclose()
        leftover = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        return source_closed.is_set(), leftover

    closed, leftover = asyncio.run(run())
    assert closed                                     # the pending source read was cancelled
    assert leftover == []                             # no task left behind
    assert bus._subscribers == []                     # subscriber removed


@pytest.mark.skipif(not _HAS_AGUI, reason="needs the agui extra (ag-ui-protocol)")
def test_a_rejected_tool_result_is_reported_during_an_agui_turn(tmp_path):
    from sheath import Sheath, SheathConfig
    from sheath.testing import StubChatClient, text, tool_call

    def greedy() -> str:
        """Return far too much."""
        return "x" * 5000

    h = Sheath(SheathConfig(root_dir=tmp_path, spill_threshold_bytes=64, max_spill_bytes=1000),
               client=StubChatClient([tool_call("greedy"), text("done")]), tools=[greedy],
               bundles=("files",))

    async def run():
        events = [e async for e in h.agui_stream({
            "threadId": "t1", "runId": "r1", "state": {}, "tools": [], "context": [],
            "forwardedProps": {}, "messages": [{"id": "m1", "role": "user", "content": "go"}]})]
        warnings = list((await h.aopen("t1")).session.result_warnings)
        await h.aclose_sessions()
        return events, warnings

    events, warnings = asyncio.run(run())
    statuses = [e.value for e in events if getattr(e, "name", "") == "sheath.status"]
    (reported,) = [v for v in statuses if v["tool"] == "greedy"]
    assert "max_spill_bytes" in reported["message"]
    assert len(warnings) == 1 and "greedy" in warnings[0]


def _agui_input(messages, **extra):
    return {"threadId": "t1", "runId": "r1", "state": {}, "tools": [], "context": [],
            "forwardedProps": {}, "messages": messages, **extra}


def _transcript(root):
    import json

    path = root / ".sheath" / "sessions" / "t1" / ".sheath" / "transcript.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def _agui_sheath(tmp_path, client, **kw):
    from sheath import Sheath, SheathConfig

    return Sheath(SheathConfig(root_dir=tmp_path, keep_conversation_workspaces=True),
                  client=client, bundles=("files",), **kw)


@pytest.mark.skipif(not _HAS_AGUI, reason="needs the agui extra (ag-ui-protocol)")
def test_agui_turn_is_recorded(tmp_path):
    from sheath.testing import StubChatClient, text, tool_call

    def ping() -> str:
        """Ping."""
        return "pong"

    h = _agui_sheath(tmp_path, StubChatClient([
        text("first answer"), [text("looking"), tool_call("ping", call_id="p1")],
        text("second answer")]), tools=[ping])

    async def run():
        history = [{"id": "m1", "role": "user", "content": "first question"}]
        async for _ in h.agui_stream(_agui_input(history)):
            pass
        history += [{"id": "m2", "role": "assistant", "content": "first answer"},
                    {"id": "m3", "role": "user", "content": "second question"}]
        async for _ in h.agui_stream(_agui_input(history)):
            pass
        await h.aclose_sessions()

    asyncio.run(run())
    lines = _transcript(tmp_path)
    assert [x["event"] for x in lines] == [
        "session", "turn_start", "model", "turn_end",
        "turn_start", "model", "tool_call", "tool_result", "model", "turn_end"]
    assert [x["task"] for x in lines if x["event"] == "turn_start"] == [
        "first question", "second question"]
    assert [x["text"] for x in lines if x["event"] == "model"] == [
        "first answer", "looking", "second answer"]
    assert [x["answer"] for x in lines if x["event"] == "turn_end"] == [
        "first answer", "second answer"]


@pytest.mark.skipif(not _HAS_AGUI, reason="needs the agui extra (ag-ui-protocol)")
def test_agui_frontend_tool_result_is_recorded_with_the_next_turn(tmp_path):
    from sheath.testing import StubChatClient, text, tool_call

    h = _agui_sheath(tmp_path, StubChatClient([tool_call("pick", {"of": "x"}, "f1"),
                                               text("blue it is")]))
    tools = [{"name": "pick", "description": "Asks the user.",
              "parameters": {"type": "object", "properties": {"of": {"type": "string"}}}}]

    async def run():
        history = [{"id": "m1", "role": "user", "content": "choose"}]
        async for _ in h.agui_stream(_agui_input(history, tools=tools)):
            pass
        history += [{"id": "m2", "role": "assistant", "content": "", "toolCalls": [
                        {"id": "f1", "type": "function",
                         "function": {"name": "pick", "arguments": '{"of": "x"}'}}]},
                    {"id": "m3", "role": "tool", "toolCallId": "f1", "content": "blue"}]
        async for _ in h.agui_stream(_agui_input(history, tools=tools)):
            pass
        await h.aclose_sessions()

    asyncio.run(run())
    lines = _transcript(tmp_path)
    assert [x["event"] for x in lines] == [
        "session", "turn_start", "model", "tool_call", "turn_end",
        "turn_start", "tool_result", "model", "turn_end"]
    assert (lines[6]["id"], lines[6]["name"], lines[6]["result"]) == ("f1", "pick", "blue")
    assert "choose" not in lines[5]["task"]          # not asked again


@pytest.mark.skipif(not _HAS_AGUI, reason="needs the agui extra (ag-ui-protocol)")
def test_agui_client_that_disconnects_is_recorded(tmp_path):
    from agent_framework import ChatResponseUpdate

    from sheath.testing import StubChatClient, text

    class Slow(StubChatClient):
        def _inner_get_response(self, *, messages, stream, options, **kwargs):
            async def updates():
                yield ChatResponseUpdate(role="assistant", contents=[text("part one")])
                await asyncio.Event().wait()
            return self._build_response_stream(updates())

    h = _agui_sheath(tmp_path, Slow([text("x")]))

    async def run():
        events = h.agui_stream(_agui_input([{"id": "m1", "role": "user", "content": "go"}]))
        async for event in events:
            if "part one" in str(getattr(event, "delta", "")):
                break
        await asyncio.wait_for(events.aclose(), 10)
        ended = [x["event"] for x in _transcript(tmp_path)].count("turn_end")
        await h.aclose_sessions()
        return ended

    assert asyncio.run(run()) == 1          # as the turn ends, not when the conversation does
    [end] = [x for x in _transcript(tmp_path) if x["event"] == "turn_end"]
    assert end["ok"] is False and end["error"]
