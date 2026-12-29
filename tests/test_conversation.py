import asyncio
import time

import pytest
from agent_framework import (AgentMiddleware, AgentResponse, ChatMiddleware, ChatResponse,
                             FunctionMiddleware, Message, MiddlewareTermination, tool)
from agent_framework._types import Content

from sheath import SheathConfig
from sheath.conversation import Conversation
from sheath.testing import StubChatClient, text, tool_call


def _save(hid, value):
    return tool_call("run_python", {"code": f"from sheath_sandbox import save\nsave({hid!r}, {value!r})\n"})


def test_conversation_persists_workspace_across_turns(tmp_path):
    # StubChatClient consumes its script linearly across run() calls, so 4 steps = 2 turns.
    client = StubChatClient([
        _save("h1", {"x": 1}), text("saved"),
        tool_call("run_python", {"code": "from sheath_sandbox import load, save\nsave('h2', load('h1'))\n"}),
        text("done"),
    ])

    async def run():
        conv = await Conversation.acreate(id="c1", config=SheathConfig(root_dir=tmp_path / "r"),
                                          client=client, tools=[], bundles=("code",))
        r1 = await conv.aask("save it")
        r2 = await conv.aask("reload it")            # turn 2 reuses the same workspace
        loaded_ok = "h2" in r2.handles and conv.session.store.get("h2") == {"x": 1}
        await conv.aclose()
        return r1, r2, loaded_ok, conv

    r1, r2, loaded_ok, conv = asyncio.run(run())
    assert "h1" in r1.handles
    assert loaded_ok                                 # turn 2 read turn-1's handle from the persistent store
    assert not (tmp_path / "r").exists()             # reaped on close (reap_on_close default True)


def test_conversation_keep_on_close(tmp_path):
    client = StubChatClient([text("hi")])

    async def run():
        conv = await Conversation.acreate(id="c2", config=SheathConfig(root_dir=tmp_path / "k"),
                                          client=client, tools=[], bundles=(), reap_on_close=False)
        await conv.aask("hello")
        root = conv.session.root
        await conv.aclose()
        return root

    root = asyncio.run(run())
    assert root.exists()                             # retained when reap_on_close=False


def test_conversation_aclose_is_idempotent(tmp_path):
    client = StubChatClient([text("hi")])

    async def run():
        conv = await Conversation.acreate(id="c4", config=SheathConfig(root_dir=tmp_path / "i"),
                                          client=client, tools=[], bundles=())
        await conv.aask("hello")
        await conv.aclose()
        await conv.aclose()                          # second close must be a no-op, not raise

    asyncio.run(run())                               # completes without error


def test_conversation_error_is_non_fatal(tmp_path):
    class _Boom(StubChatClient):
        async def _inner_get_response(self, *, messages, stream, options, **kwargs):
            raise RuntimeError("model boom")

    async def run():
        conv = await Conversation.acreate(id="c3", config=SheathConfig(root_dir=tmp_path / "e"),
                                          client=_Boom([text("x")]), tools=[], bundles=())
        r = await conv.aask("go")                    # error captured, conversation survives
        ok = r.error is not None and "RuntimeError" in r.error
        await conv.aclose()
        return ok

    assert asyncio.run(run())


def _conv(tmp_path):
    async def make():
        return await Conversation.acreate(
            id="c1", config=SheathConfig(root_dir=tmp_path / "c1"),
            client=StubChatClient([text("ok")]), bundles=("files",))
    return make


def _fake_stream(events, gate=None):
    async def fake(agent, bus, input_data, **kwargs):
        for e in events:
            if gate is not None:
                await gate.wait()
            yield e
    return fake


def test_agui_turn_holds_the_lock_and_stamps_activity(tmp_path, monkeypatch):
    async def run():
        conv = await _conv(tmp_path)()
        monkeypatch.setattr("sheath.agui.agui_event_stream", _fake_stream(["a", "b"]))
        conv.last_activity = 0.0
        seen, busy = [], []
        async for event in conv.astream_agui({"messages": []}):
            seen.append(event)
            busy.append(conv.busy)
        assert seen == ["a", "b"] and busy == [True, True]
        assert not conv.busy and conv.last_activity > 0.0
        await conv.aclose()

    asyncio.run(run())


def test_agui_turns_on_one_conversation_are_serialized(tmp_path, monkeypatch):
    async def run():
        conv = await _conv(tmp_path)()
        gate = asyncio.Event()
        monkeypatch.setattr("sheath.agui.agui_event_stream", _fake_stream(["x"], gate))
        order = []

        async def turn(label):
            async for _ in conv.astream_agui({"messages": []}):
                order.append(label)

        first = asyncio.create_task(turn("first"))
        await asyncio.sleep(0.05)
        second = asyncio.create_task(turn("second"))
        await asyncio.sleep(0.05)
        assert conv.busy and order == []
        gate.set()
        await asyncio.gather(first, second)
        assert order == ["first", "second"]
        await conv.aclose()

    asyncio.run(run())


def test_abandoned_agui_stream_releases_the_lock(tmp_path, monkeypatch):
    async def run():
        conv = await _conv(tmp_path)()
        monkeypatch.setattr("sheath.agui.agui_event_stream", _fake_stream(["a", "b", "c"]))
        stream = conv.astream_agui({"messages": []})
        assert await stream.__anext__() == "a"
        assert conv.busy
        await stream.aclose()                     # what a server does on client disconnect
        assert not conv.busy
        assert (await conv.aask("still usable?")).error is None
        await conv.aclose()

    asyncio.run(run())


def test_closing_agui_stream_tears_down_inner_stream_while_lock_held(tmp_path, monkeypatch):
    async def run():
        conv = await _conv(tmp_path)()
        seen = []

        async def fake(agent, bus, input_data, **kwargs):
            try:
                yield "a"
                yield "b"
            finally:
                seen.append(conv.busy)

        monkeypatch.setattr("sheath.agui.agui_event_stream", fake)
        stream = conv.astream_agui({"messages": []})
        assert await stream.__anext__() == "a"
        await stream.aclose()
        assert seen == [True]
        assert not conv.busy
        await conv.aclose()

    asyncio.run(run())


def test_closing_agui_stream_closes_agent_stream_and_status_merge_under_lock(tmp_path, monkeypatch):
    import pytest
    agui_pkg = pytest.importorskip("agent_framework_ag_ui")

    async def run():
        conv = await _conv(tmp_path)()
        seen = []

        class FakeAFA:
            def __init__(self, agent, **kwargs):
                pass

            async def run(self, input_data):
                try:
                    yield "a"
                    yield "b"
                finally:
                    seen.append((conv.busy, len(conv.session.status_bus._subscribers)))

        monkeypatch.setattr(agui_pkg, "AgentFrameworkAgent", FakeAFA)
        stream = conv.astream_agui({"messages": []})
        assert await stream.__anext__() == "a"
        assert len(conv.session.status_bus._subscribers) == 1
        await stream.aclose()
        assert seen == [(True, 1)]               # agent stream closed while lock held
        assert conv.session.status_bus._subscribers == []
        assert not conv.busy
        await conv.aclose()

    asyncio.run(run())


class _GatedAgent:
    """Stands in for the MAF agent: a turn that blocks until ``gate`` is set."""

    def __init__(self, root):
        self.root = root
        self.gate = asyncio.Event()
        self.started = asyncio.Event()
        self.root_seen_during_turn = None

    async def run(self, question, session=None):
        self.started.set()
        await self.gate.wait()
        self.root_seen_during_turn = self.root.exists()

        class _R:
            text = "ok"
        return _R()


def test_aclose_waits_for_a_running_turn(tmp_path):
    async def run():
        conv = await _conv(tmp_path)()
        root = conv.session.root
        agent = conv.agent = _GatedAgent(root)
        turn = asyncio.create_task(conv.aask("go"))
        await agent.started.wait()
        closing = asyncio.create_task(conv.aclose())
        await asyncio.sleep(0.05)
        assert root.exists() and not closing.done()   # teardown waits for the turn
        agent.gate.set()
        result = await turn
        await closing
        return result, agent, root

    result, agent, root = asyncio.run(run())
    assert result.error is None and agent.root_seen_during_turn is True
    assert not root.exists()                         # reaped once the turn finished


def test_turn_queued_behind_aclose_sees_closed(tmp_path):
    async def run():
        conv = await _conv(tmp_path)()
        agent = conv.agent = _GatedAgent(conv.session.root)
        first = asyncio.create_task(conv.aask("go"))
        await agent.started.wait()
        closing = asyncio.create_task(conv.aclose())
        await asyncio.sleep(0.01)
        queued = asyncio.create_task(conv.aask("after close"))
        await asyncio.sleep(0.01)
        agent.gate.set()
        await first
        await closing
        return await queued

    late = asyncio.run(run())
    assert late.error is not None and "closed" in late.error


def test_agui_turn_survives_concurrent_aclose_and_later_turns_refuse(tmp_path, monkeypatch):
    import pytest

    async def run():
        conv = await _conv(tmp_path)()
        root = conv.session.root
        gate = asyncio.Event()
        seen_root = []

        async def fake(agent, bus, input_data, **kwargs):
            yield "a"
            await gate.wait()
            seen_root.append(root.exists())
            yield "b"

        monkeypatch.setattr("sheath.agui.agui_event_stream", fake)
        events = []

        async def consume():
            async for e in conv.astream_agui({"messages": []}):
                events.append(e)

        stream = asyncio.create_task(consume())
        await asyncio.sleep(0.02)
        closing = asyncio.create_task(conv.aclose())
        await asyncio.sleep(0.05)
        assert root.exists() and not closing.done()
        gate.set()
        await stream
        await closing
        assert events == ["a", "b"] and seen_root == [True] and not root.exists()
        with pytest.raises(RuntimeError, match="closed"):
            async for _ in conv.astream_agui({"messages": []}):
                pass

    asyncio.run(run())


def test_aclose_wait_is_bounded(tmp_path, monkeypatch):
    import sheath.conversation as conversation_mod

    monkeypatch.setattr(conversation_mod, "_CLOSE_WAIT_S", 0.05)

    async def run():
        conv = await _conv(tmp_path)()
        agent = conv.agent = _GatedAgent(conv.session.root)
        turn = asyncio.create_task(conv.aask("go"))
        await agent.started.wait()
        await asyncio.wait_for(conv.aclose(), timeout=5)   # proceeds despite the stuck turn
        assert not conv.session.root.exists()
        agent.gate.set()
        await turn

    asyncio.run(run())


def greedy() -> str:
    """Return far too much."""
    return "x" * 5000


_SMALL = {"spill_threshold_bytes": 64, "max_spill_bytes": 1000}


def test_a_rejected_result_is_a_warning_of_its_own_turn_only(tmp_path):
    client = StubChatClient([tool_call("greedy"), text("one"), text("two")])

    async def run():
        conv = await Conversation.acreate(
            id="w", config=SheathConfig(root_dir=tmp_path / "w", **_SMALL), client=client,
            tools=[greedy], bundles=())
        first, second = await conv.aask("go"), await conv.aask("again")
        await conv.aclose()
        return first, second

    first, second = asyncio.run(run())
    assert len(first.warnings) == 1 and "greedy" in first.warnings[0]
    assert first.error is None and first.final_text == "one"
    assert second.warnings == []


def test_a_subagents_rejected_result_is_in_the_parents_warnings(tmp_path):
    """Two warnings, one from before the sub-agent starts: starting it clears nothing."""
    from sheath import Sheath, SubagentSpec

    sub = StubChatClient([tool_call("greedy"), text("report")])
    parent = StubChatClient([
        tool_call("greedy", call_id="c1"),
        tool_call("background_agents_start_task",
                  {"agent_name": "a", "input": "go", "description": "d"}, call_id="c2"),
        tool_call("background_agents_wait_for_first_completion", {"task_ids": [1]},
                  call_id="c3"),
        text("done")])
    result = Sheath(SheathConfig(root_dir=tmp_path / "s", **_SMALL), client=parent,
                    tools=[greedy], bundles=("files",),
                    subagents={"a": SubagentSpec(description="d", client=sub,
                                                 tools=(greedy,))}).solve("go")
    assert result.error is None and result.final_text == "done"
    assert len(result.warnings) == 2


def test_an_agui_turn_starts_with_no_warnings(tmp_path, monkeypatch):
    monkeypatch.setattr("sheath.agui.agui_event_stream", _fake_stream(["e"]))

    async def run():
        conv = await _conv(tmp_path)()
        conv.session.warn_result("t", "from an earlier turn")
        [_ async for _ in conv.astream_agui({})]
        left = list(conv.session.result_warnings)
        await conv.aclose()
        return left

    assert asyncio.run(run()) == []


# --- incomplete runs ---------------------------------------------------------------------------

LIMIT = "incomplete: the tool-loop limit was reached before the agent finished"
EMPTY = "incomplete: the agent returned an empty answer"


def count(n: int) -> str:
    """Count item n."""
    return f"counted {n}"


def broken() -> str:
    """Always fail."""
    raise RuntimeError("no luck")


def _count(n=1):
    return tool_call("count", {"n": n}, call_id=f"c{n}")


def _ask(tmp_path, script, *, turns=1, limit=None, client=None, prepare=None, tools=(count, broken),
         name="t", **kw):
    """The results of ``turns`` turns on one conversation, over the framework's own loop."""
    async def run():
        conv = await Conversation.acreate(
            id=name, config=SheathConfig(root_dir=tmp_path / name, tool_loop_max_iterations=limit),
            client=client or StubChatClient(script), tools=list(tools), bundles=("files",), **kw)
        if prepare is not None:
            prepare(conv)
        try:
            return [await conv.aask("go") for _ in range(turns)]
        finally:
            await conv.aclose()

    return asyncio.run(asyncio.wait_for(run(), 30))


class _Storing(StubChatClient):
    """A client whose provider stores the conversation, as a host opts in to with store=True.
    It records each request's ``tool_choice``."""
    STORES_BY_DEFAULT = True

    def __init__(self, script):
        super().__init__(script)
        self.conversation_id = "conv_1"
        self.tool_choices = []

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        self.tool_choices.append(options.get("tool_choice"))
        inner = super()._inner_get_response(messages=messages, stream=stream, options=options,
                                            **kwargs)

        async def response():
            return ChatResponse(messages=(await inner).messages, conversation_id=self.conversation_id)
        return response()


def test_iteration_limit_is_an_error(tmp_path):
    [result] = _ask(tmp_path, [_count(1), _count(2), text("partial")], limit=2)
    assert result.error == LIMIT
    assert result.final_text == "partial"


def test_error_limit_is_an_error(tmp_path):
    [result] = _ask(tmp_path, [tool_call("broken")] * 3 + [text("gave up")])
    assert result.error == LIMIT
    assert result.final_text == "gave up"


def test_a_limited_run_with_no_answer_reports_the_limit(tmp_path):
    [result] = _ask(tmp_path, [_count(1), text("")], limit=1)
    assert result.error == LIMIT


@pytest.mark.parametrize("script", [
    [text("")], [text(" \n\t")], [_count(), text("")],
    [[text("I will count first."), _count()], text("")],
    [[Content("text_reasoning", text="hmm")]], [_count(), []],
    [[Content("error", message="provider failed", error_code="500")]],
    [_count(), [Content("error", message="provider failed")]],
], ids=["empty", "blank", "after-a-tool", "narration-only", "reasoning-only", "no-content",
        "error-only", "error-after-a-tool"])
def test_empty_answer_is_an_error(tmp_path, script):
    [result] = _ask(tmp_path, script)
    assert result.error == EMPTY


def test_an_answer_beside_an_error_is_an_answer(tmp_path):
    [result] = _ask(tmp_path, [[text("done"), Content("error", message="late")]])
    assert result.error is None and result.final_text == "done"


def test_normal_and_next_turn_are_clean(tmp_path):
    first, second = _ask(tmp_path, [_count(1), text("partial"), text("done")], limit=1, turns=2)
    assert first.error == LIMIT
    assert second.error is None and second.final_text == "done"


def test_host_tool_choice_none_is_not_a_limit(tmp_path):
    [result] = _ask(tmp_path, [text("done")],
                    agent_kwargs={"default_options": {"tool_choice": "none"}})
    assert result.error is None


def test_a_tool_called_with_tools_off_is_not_a_limit(tmp_path):
    """The host's "none" stays on every request, also the one after the tool's result."""
    client = _Storing([_count(), text("done")])
    client.conversation_id = None
    [result] = _ask(tmp_path, [], client=client,
                    agent_kwargs={"default_options": {"tool_choice": "none"}})
    assert client.tool_choices == ["none", "none"]
    assert result.error is None


def test_a_turn_with_no_model_request_does_not_repeat_the_last_ones_limit(tmp_path):
    class Canned(AgentMiddleware):
        turns = 0

        async def process(self, context, call_next):
            self.turns += 1
            if self.turns == 1:
                await call_next()
            else:
                context.result = AgentResponse(
                    messages=[Message(role="assistant", contents=["canned"])])

    first, second = _ask(tmp_path, [_count(), text("partial")], limit=1, turns=2,
                         agent_kwargs={"middleware": [Canned()]})
    assert first.error == LIMIT
    assert second.error is None and second.final_text == "canned"


def test_answer_on_the_last_allowed_round_is_complete(tmp_path):
    [result] = _ask(tmp_path, [_count(), text("done")], limit=2)
    assert result.error is None and result.final_text == "done"


class _StopAtTool(FunctionMiddleware):
    """A host's middleware that ends the run once a tool has run."""

    async def process(self, context, call_next):
        await call_next()
        raise MiddlewareTermination(result=context.result)


def test_provider_stored_conversation_is_not_inferred(tmp_path):
    def stored(conv):
        conv.agent_session.service_session_id = "conv_1"

    client = _Storing([_count(1), text("partial")])
    [result] = _ask(tmp_path, [], client=client, limit=1, prepare=stored,
                    agent_kwargs={"default_options": {"store": True}})
    assert client.tool_choices == ["auto", "none"]
    assert result.error is None and result.final_text == "partial"


def test_settling_a_provider_stored_conversation_is_not_a_limit(tmp_path):
    """The framework's own false signal: a host's middleware ends the run after a tool, and one
    more ``tool_choice="none"`` request hands the provider the tool's result."""
    client = _Storing([_count(), text("settled")])
    [result] = _ask(tmp_path, [], client=client, agent_kwargs={
        "middleware": [_StopAtTool()], "default_options": {"store": True}})
    assert client.tool_choices == ["auto", "none"]            # the signal is there; it is not the limit's
    assert result.error is None


def test_a_hosts_own_final_pass_without_tools_is_not_a_limit(tmp_path):
    """A host may run the agent again with tools off, to have it sum up."""
    class SumUp(AgentMiddleware):
        async def process(self, context, call_next):
            await call_next()
            context.options = {**(context.options or {}), "tool_choice": "none"}
            context.messages = [Message(role="user", contents=["Sum up."])]
            await call_next()

    [result] = _ask(tmp_path, [_count(), text("draft"), text("summary")],
                    agent_kwargs={"middleware": [SumUp()]})
    assert result.error is None and result.final_text == "summary"


def test_a_hosts_middleware_turning_tools_off_is_not_a_limit(tmp_path):
    class Off(ChatMiddleware):
        calls = 0

        async def process(self, context, call_next):
            self.calls += 1
            if self.calls == 2:
                context.options["tool_choice"] = "none"
            await call_next()

    [result] = _ask(tmp_path, [_count(), text("done")], agent_kwargs={"middleware": [Off()]})
    assert result.error is None


def test_a_forced_first_tool_is_not_a_limit(tmp_path):
    [result] = _ask(tmp_path, [_count(), text("done")],
                    agent_kwargs={"default_options": {"tool_choice": "required"}})
    assert result.error is None
    [result] = _ask(tmp_path, [_count(), text("partial")], limit=1, name="limited",
                    agent_kwargs={"default_options": {"tool_choice": "required"}})
    assert result.error == LIMIT


def test_a_rerun_that_finishes_after_a_limited_pass_is_complete(tmp_path):
    """The verify gate runs the agent again: only its last pass gives the answer."""
    from sheath.behaviors import Behaviors

    script = [tool_call("todos_add", {"todos": [{"title": "a"}]}), text("early"),
              tool_call("todos_complete", {"items": [{"id": 1, "reason": "ok"}]}), text("late")]
    gated = {"behaviors": Behaviors(todos=True, verify=True)}
    [result] = _ask(tmp_path, script, **gated)
    assert result.error is None and result.final_text == "late"
    # At one round-trip a pass, both passes are cut off; the last one's limit is reported.
    [result] = _ask(tmp_path, script, limit=1, name="limited", **gated)
    assert result.error == LIMIT and result.final_text == "late"
    # A first pass cut off, then a pass that needs no tool: complete.
    client = StubChatClient([script[0], text("early"), text("late")])
    [result] = _ask(tmp_path, [], client=client, limit=1, name="recovered",
                    agent_kwargs={"loop_max_iterations": 2}, **gated)
    assert client._turn == 3
    assert result.error is None and result.final_text == "late"


def test_a_subagents_limit_is_not_the_parents(tmp_path):
    from sheath import SubagentSpec

    sub = StubChatClient([tool_call("broken")] * 3 + [text("report")])
    parent = [tool_call("background_agents_start_task",
                        {"agent_name": "a", "input": "go", "description": "d"}, call_id="p1"),
              tool_call("background_agents_wait_for_first_completion", {"task_ids": [1]},
                        call_id="p2"),
              text("done")]
    [result] = _ask(tmp_path, parent, subagents={"a": SubagentSpec(description="d", client=sub,
                                                                   tools=(broken,))})
    assert sub._turn == 4                         # it did reach its limit
    assert result.error is None and result.final_text == "done"


def test_concurrent_conversations_on_one_client_keep_their_own_records(tmp_path):
    """One client, two agents: one is cut off while the other finishes."""
    class Shared(StubChatClient):
        def _inner_get_response(self, *, messages, stream, options, **kwargs):
            limited = any("LIMITED" in (m.text or "") for m in messages)
            answered = any(c.type == "function_result" for m in messages for c in m.contents)
            off = options.get("tool_choice") == "none"
            content = text("answer") if off or (answered and not limited) else _count()

            async def response():
                await asyncio.sleep(0.01)
                return ChatResponse(messages=Message(role="assistant", contents=[content]))
            return response()

    async def run():
        client = Shared([])
        convs = [await Conversation.acreate(
            id=n, config=SheathConfig(root_dir=tmp_path / n, tool_loop_max_iterations=3),
            client=client, tools=[count], bundles=()) for n in ("a", "b")]
        try:
            return await asyncio.gather(convs[0].aask("LIMITED"), convs[1].aask("go"))
        finally:
            for conv in convs:
                await conv.aclose()

    limited, fine = asyncio.run(run())
    assert limited.error == LIMIT
    assert fine.error is None


def test_an_exceptions_own_text_wins(tmp_path):
    def boom(messages):
        raise RuntimeError("model down")

    [result] = _ask(tmp_path, [_count(1), boom], limit=1)     # the final "none" request fails
    assert result.error is not None and "model down" in result.error
    assert "incomplete" not in result.error


@pytest.mark.parametrize("content", [
    Content("data", uri="data:image/png;base64,AAAA", media_type="image/png"),
    Content("hosted_file", file_id="f1"),
], ids=["image", "file"])
def test_an_answer_that_is_not_text_is_not_empty(tmp_path, content):
    [result] = _ask(tmp_path, [_count(), [content]])
    assert result.error is None


NEEDS_APPROVAL = "incomplete: {}, which only an AG-UI client can give"


@pytest.mark.parametrize("said", ["", "I'll pay now."])
def test_a_tool_that_needs_approval_ends_the_run_with_an_error(tmp_path, said):
    paid = []

    @tool(approval_mode="always_require")
    def pay(amount: int) -> str:
        """Pay."""
        paid.append(amount)
        return "paid"

    @tool(approval_mode="always_require")
    def sign() -> str:
        """Sign."""
        paid.append("signed")
        return "signed"

    pays = [text(said), tool_call("pay", {"amount": 1}, "p1"), _count()]   # count needs none
    first, both, last = _ask(tmp_path, [pays, [*pays, tool_call("sign", {}, "p2")], text("Fine.")],
                             turns=3, tools=[pay, sign, count])
    assert first.error == NEEDS_APPROVAL.format("tool 'pay' needs approval")
    assert first.final_text == said
    assert both.error == NEEDS_APPROVAL.format("tools 'pay', 'sign' need approval")
    assert (last.final_text, last.error) == ("Fine.", None)
    assert paid == []


def test_an_earlier_result_with_the_same_id_does_not_hide_a_needed_approval(tmp_path):
    """Some providers use a call id again within a run."""
    @tool(approval_mode="always_require")
    def pay() -> str:
        """Pay."""
        raise AssertionError("ran without approval")

    [result] = _ask(tmp_path, [_count(0), tool_call("pay", {}, "c0")], tools=[pay, count])
    assert result.error == NEEDS_APPROVAL.format("tool 'pay' needs approval")


def test_a_run_a_host_ends_at_a_tool_is_not_an_empty_answer(tmp_path):
    [result] = _ask(tmp_path, [_count()], agent_kwargs={"middleware": [_StopAtTool()]})
    assert result.error is None


def test_a_structured_value_is_not_an_empty_answer(tmp_path):
    class Structured(StubChatClient):
        def _inner_get_response(self, **kwargs):
            async def response():
                return ChatResponse(messages=Message(role="assistant", contents=[]),
                                    value={"n": 1})
            return response()

    [result] = _ask(tmp_path, [], client=Structured([]))
    assert result.error is None


def test_a_failing_check_reports_no_limit(tmp_path):
    """Best effort: a check that breaks never turns a run into a failed one."""
    class Odd:
        @property
        def service_session_id(self):
            raise RuntimeError("moved")

    def prepare(conv):
        run = conv.agent.run
        real = conv.agent_session
        conv.agent_session = Odd()
        conv.agent.run = lambda question, session: run(question, session=real)

        async def release(session):
            pass
        conv.session.release_subagents = release

    [result] = _ask(tmp_path, [_count(1), text("partial")], limit=1, prepare=prepare)
    assert result.error is None and result.final_text == "partial"


def test_a_client_that_leaves_while_a_conversation_opens_leaves_nothing_behind(tmp_path,
                                                                               monkeypatch):
    from sheath import Sheath
    from sheath.session import Session

    create, opening = Session.create, []

    def left(*args, **kwargs):
        # A web framework cancels more than once when its client disconnects.
        for task in opening:
            for _ in range(2):
                task.get_loop().call_soon_threadsafe(task.cancel)
                time.sleep(0.05)
        return create(*args, **kwargs)

    monkeypatch.setattr(Session, "create", left)
    sheath = Sheath(client=StubChatClient([text("ok")]), bundles=("files",),
                    config=SheathConfig(root_dir=tmp_path))

    async def run():
        for thread in ("gone", "back"):
            opening[:] = [asyncio.create_task(sheath.aopen(thread))]
            await asyncio.wait(opening)
        opening.clear()
        answer = (await (await sheath.aopen("back")).aask("hi")).final_text
        await sheath._sessions().aclose()
        return answer

    assert asyncio.run(run()) == "ok"
    assert list((tmp_path / ".sheath" / "sessions").iterdir()) == []
