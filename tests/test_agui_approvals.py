"""Tool approvals (``approval_mode="always_require"``) over ``Sheath.agui_stream``: the request
goes out in one turn and the user's reply arrives in the next."""

import asyncio
import json
from collections import Counter

import pytest

pytest.importorskip("agent_framework_ag_ui", reason="needs the agui extra")

from agent_framework import tool  # noqa: E402

from sheath import Sheath, SheathConfig  # noqa: E402
from sheath.testing import RecordingChatClient, text, tool_call  # noqa: E402

ASK = [{"id": "u1", "role": "user", "content": "delete it"}]


@pytest.fixture
def ran():
    return []


@pytest.fixture
def sheath(tmp_path, ran):
    """Builds a Sheath with the gated tool ``delete_it`` and the free tool ``ping``, driven by a
    script of model turns. Its ``client`` records what the model is sent."""
    @tool(approval_mode="always_require")
    def delete_it(name: str) -> str:
        """Delete a thing."""
        ran.append(name)
        return f"deleted {name}"

    def ping() -> str:
        """Ping."""
        ran.append("ping")
        return "pong"

    def build(*script):
        client = RecordingChatClient(list(script))
        h = Sheath(SheathConfig(root_dir=tmp_path), client=client, tools=[delete_it, ping],
                   bundles=())
        h.client = client
        return h
    return build


def dump(event):
    return json.loads(event.model_dump_json(by_alias=True, exclude_none=True))


async def ask(h, messages, thread="t1", resume=None, **kw):
    data = {"messages": messages, "threadId": thread, "runId": "r"}
    if resume is not None:
        data["resume"] = resume
    return [dump(e) async for e in h.agui_stream(data, **kw)]


def interrupts(events):
    [*_, finished] = [e for e in events if e["type"] == "RUN_FINISHED"]
    return finished["outcome"]["interrupts"]


def reply(interrupt, approved, **edited):
    return {"interruptId": interrupt["id"], "status": "resolved",
            "payload": {"approved": approved, **edited}}


def history(events):
    """The messages a client holds after ``events``, and sends with its next request."""
    [*_, snapshot] = [e for e in events if e["type"] == "MESSAGES_SNAPSHOT"]
    return snapshot["messages"]


def errors(events):
    return [e.get("code") for e in events if e["type"] == "RUN_ERROR"]


def answer(events):
    return "".join(e["delta"] for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")


def exchange(h):
    """The tool calls and results in the last model request, in order: a provider refuses a
    result without its call, and a call without its result."""
    return [(c.type, c.call_id) for m in h.client.requests[-1].messages for c in m.contents
            if c.type in ("function_call", "function_result")]


def unpaired(h):
    """For each model request, the ids that are not one call followed by one result."""
    bad = []
    for request in h.client.requests:
        calls = [c.call_id for m in request.messages for c in m.contents
                 if c.type == "function_call"]
        results = [c.call_id for m in request.messages for c in m.contents
                   if c.type == "function_result"]
        bad.append(sorted((Counter(calls) - Counter(results)) + (Counter(results) - Counter(calls))))
    return [ids for ids in bad if ids]


def cancel(interrupt):
    return {"interruptId": interrupt["id"], "status": "cancelled"}


def run(h, scenario):
    async def main():
        try:
            return await scenario()
        finally:
            await h.aclose_sessions()
    return asyncio.run(main())


def test_an_approved_tool_runs_once(sheath, ran):
    h = sheath(tool_call("delete_it", {"name": "a"}), text("all done"))

    async def scenario():
        first = await ask(h, ASK)
        assert ran == []
        [pending] = interrupts(first)
        return await ask(h, history(first), resume=[reply(pending, True)])

    second = run(h, scenario)
    assert errors(second) == []
    assert ran == ["a"]
    assert answer(second) == "all done"
    assert exchange(h) == [("function_call", "c"), ("function_result", "c")]


def test_a_rejected_tool_does_not_run(sheath, ran):
    h = sheath(tool_call("delete_it", {"name": "a"}), text("left alone"))

    async def scenario():
        first = await ask(h, ASK)
        [pending] = interrupts(first)
        return await ask(h, history(first), resume=[reply(pending, False)])

    second = run(h, scenario)
    assert errors(second) == []
    assert ran == []
    assert answer(second) == "left alone"
    assert exchange(h) == [("function_call", "c"), ("function_result", "c")]


def test_edited_arguments_reach_the_tool(sheath, ran):
    h = sheath(tool_call("delete_it", {"name": "a"}), text("all done"))

    async def scenario():
        first = await ask(h, ASK)
        [pending] = interrupts(first)
        return await ask(h, history(first),
                         resume=[reply(pending, True, editedArgs={"name": "b"})])

    assert errors(run(h, scenario)) == []
    assert ran == ["b"]


def test_the_same_reply_twice_runs_the_tool_once(sheath, ran):
    h = sheath(tool_call("delete_it", {"name": "a"}), text("all done"))

    async def scenario():
        first = await ask(h, ASK)
        [pending] = interrupts(first)
        for _ in range(2):
            events = await ask(h, history(first), resume=[reply(pending, True)])
            assert errors(events) == []
            assert ran == ["a"]

    run(h, scenario)
    assert len(h.client.requests) == 2          # the repeat is answered without the model
    assert unpaired(h) == []


def test_the_same_rejection_twice(sheath, ran):
    h = sheath(tool_call("delete_it", {"name": "a"}), text("left alone"))

    async def scenario():
        first = await ask(h, ASK)
        [pending] = interrupts(first)
        for _ in range(2):
            events = await ask(h, history(first), resume=[reply(pending, False)])
            assert errors(events) == []

    run(h, scenario)
    assert ran == []
    assert unpaired(h) == []


@pytest.mark.parametrize("approved, expected", [(True, ["a", "ping"]), (False, ["ping"])])
def test_a_cancelled_approval_beside_an_answered_one(sheath, ran, approved, expected):
    h = sheath([tool_call("delete_it", {"name": "a"}, "c1"), tool_call("ping", {}, "p1"),
                tool_call("delete_it", {"name": "b"}, "c2")], text("all done"))

    async def scenario():
        first = await ask(h, ASK)
        one, two = interrupts(first)
        return await ask(h, history(first), resume=[reply(one, approved), cancel(two)])

    second = run(h, scenario)
    assert errors(second) == []
    assert ran == expected
    assert unpaired(h) == []
    [result] = [c.result for m in h.client.requests[-1].messages for c in m.contents
                if c.type == "function_result" and c.call_id == "c2"]
    assert "cancelled by user" in result


def test_an_undecided_entry_with_nothing_pending(sheath, ran):
    h = sheath(text("hello"))
    held = [*ASK, {"id": "a1", "role": "assistant", "toolCalls": [
        {"id": "c", "type": "function",
         "function": {"name": "delete_it", "arguments": '{"name": "a"}'}}]},
        {"id": "u2", "role": "user", "content": "go on"}]

    async def scenario():
        return await ask(h, held, resume=[{"interruptId": "c", "status": "resolved",
                                           "payload": {}}])

    run(h, scenario)
    assert ran == []
    assert len(h.client.requests) == 1
    assert unpaired(h) == []


def test_a_reply_on_another_thread_is_refused(sheath, ran):
    h = sheath(tool_call("delete_it", {"name": "a"}), text("all done"))

    async def scenario():
        first = await ask(h, ASK)
        [pending] = interrupts(first)
        other = await ask(h, history(first), thread="t2", resume=[reply(pending, True)])
        assert errors(other) == ["APPROVAL_RESUME_NOT_FOUND"]
        assert ran == []
        return await ask(h, history(first), resume=[reply(pending, True)])

    assert errors(run(h, scenario)) == []
    assert ran == ["a"]


@pytest.mark.parametrize("approved, expected", [
    ((True, False), ["a", "ping"]), ((False, True), ["ping", "b"]),
    ((True, True), ["a", "ping", "b"]), ((False, False), ["ping"])])
def test_two_approvals_at_once(sheath, ran, approved, expected):
    # ping needs no approval, but waits for the calls it came with.
    h = sheath([tool_call("delete_it", {"name": "a"}, "c1"), tool_call("ping", {}, "p1"),
                tool_call("delete_it", {"name": "b"}, "c2")], text("all done"))

    async def scenario():
        first = await ask(h, ASK)
        assert ran == []
        pending = interrupts(first)
        assert [i["toolCallId"] for i in pending] == ["c1", "c2"]
        return await ask(h, history(first), resume=[
            reply(i, ok) for i, ok in zip(pending, approved, strict=True)])

    second = run(h, scenario)
    assert errors(second) == []
    assert sorted(ran) == sorted(expected)
    assert answer(second) == "all done"
    calls = [("function_call", i) for i in ("c1", "p1", "c2")]
    assert exchange(h)[:3] == calls
    assert sorted(exchange(h)[3:]) == [("function_result", i) for i in ("c1", "c2", "p1")]


def test_an_approval_survives_changed_options(sheath, ran):
    h = sheath(tool_call("delete_it", {"name": "a"}), text("all done"))

    async def scenario():
        first = await ask(h, ASK)
        [pending] = interrupts(first)
        return await ask(h, history(first), resume=[reply(pending, True)],
                         state_schema={"notes": {"type": "array"}})

    second = run(h, scenario)
    assert errors(second) == []
    assert ran == ["a"]
    assert [e["snapshot"] for e in second if e["type"] == "STATE_SNAPSHOT"][0] == {"notes": []}


def tool_result(call_id, **payload):
    return {"id": "m9", "role": "tool", "toolCallId": call_id, "content": json.dumps(payload)}


def test_the_wrapper_is_kept_while_the_options_are_the_same():
    from sheath.agui import AguiWrapper

    wrapper = AguiWrapper(object())
    first = wrapper.get(name="x")
    assert wrapper.get(name="x") is first
    assert wrapper.get(name="y") is not first
    assert wrapper.get(name="y").name == "y"


def test_an_approval_sent_as_a_confirm_changes_result(sheath, ran):
    # The framework does not take this form: it asks for a resume entry and keeps the approval.
    h = sheath(tool_call("delete_it", {"name": "a"}), text("all done"))

    async def scenario():
        first = await ask(h, ASK)
        [pending] = interrupts(first)
        [confirm] = [e["toolCallId"] for e in first if e["type"] == "TOOL_CALL_START"
                     and e["toolCallName"] == "confirm_changes"]
        second = await ask(h, [*history(first), tool_result(confirm, accepted=True)])
        assert errors(second) == ["APPROVAL_RESUME_REQUIRED"]
        assert ran == []
        return await ask(h, history(first), resume=[reply(pending, True)])

    assert errors(run(h, scenario)) == []
    assert ran == ["a"]


@pytest.mark.parametrize("approved", [True, False])
def test_an_approval_sent_as_the_result_of_the_gated_call(sheath, ran, approved):
    h = sheath([tool_call("delete_it", {"name": "a"}, "c1"), tool_call("ping", {}, "p1")],
               text("all done"))

    async def scenario():
        first = await ask(h, ASK)
        [pending] = interrupts(first)
        return [await ask(h, [*history(first),
                              tool_result(pending["toolCallId"], accepted=approved)])
                for _ in range(2)]

    second, again = run(h, scenario)
    assert errors(second) == errors(again) == []
    assert ran == (["a", "ping"] if approved else ["ping"])
    assert answer(second) == "all done"
    assert unpaired(h) == []


def test_a_pending_approval_is_answered_or_cancelled_before_the_next_message(sheath, ran):
    h = sheath(tool_call("delete_it", {"name": "a"}), text("fine"))

    async def scenario():
        first = await ask(h, ASK)
        [pending] = interrupts(first)
        more = [*history(first), {"id": "u2", "role": "user", "content": "never mind"}]
        assert errors(await ask(h, more)) == ["APPROVAL_RESUME_REQUIRED"]
        await ask(h, history(first), resume=[cancel(pending)])
        return await ask(h, more)

    last = run(h, scenario)
    assert errors(last) == []
    assert ran == []
    assert answer(last) == "fine"


def test_an_approval_survives_a_disconnect(sheath, ran):
    h = sheath(tool_call("delete_it", {"name": "a"}), text("all done"))

    async def scenario():
        stream = h.agui_stream({"messages": ASK, "threadId": "t1", "runId": "r"})
        async for event in stream:
            event = dump(event)
            if event["type"] == "CUSTOM" and event["name"] == "function_approval_request":
                break
        await stream.aclose()
        # What the client built from the events it got: no snapshot arrived.
        call = event["value"]["function_call"]
        held = [*ASK, {"id": "a1", "role": "assistant", "toolCalls": [
            {"id": call["call_id"], "type": "function", "function": {
                "name": call["name"], "arguments": json.dumps(call["arguments"])}}]}]
        return await ask(h, held, resume=[reply(event["value"], True)])

    assert errors(run(h, scenario)) == []
    assert ran == ["a"]
    assert exchange(h) == [("function_call", "c"), ("function_result", "c")]


def test_a_closed_conversation_forgets_its_approvals(sheath, ran):
    h = sheath(tool_call("delete_it", {"name": "a"}), text("all done"))

    async def scenario():
        first = await ask(h, ASK)
        [pending] = interrupts(first)
        await h.aclose_sessions()
        return await ask(h, history(first), resume=[reply(pending, True)])

    assert errors(run(h, scenario)) == ["APPROVAL_RESUME_NOT_FOUND"]
    assert ran == []
