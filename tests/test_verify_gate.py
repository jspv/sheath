"""The verify gate: with verify and todos on, the agent is re-run while its todos are open.

It shares one loop with the parent-wait loop that keeps a delegating agent waiting for the
tasks it started.
"""

import asyncio
import warnings

import pytest
from agent_framework import AgentLoopMiddleware

from sheath import Session, SheathConfig
from sheath.behaviors import Behaviors
from sheath.subagents import SpawnPolicy
from sheath.testing import RecordingChatClient, text, tool_call
from tests.test_spawn import Factory, Rec, spawn
from tests.test_subagents import results, wait

_GATED = Behaviors(todos=True, verify=True)
_NUDGE = "You still have 1 open todo(s)"
_POLICY = SpawnPolicy(models=("m-small",))


def add(title, call_id="a1"):
    return tool_call("todos_add", {"todos": [{"title": title}]}, call_id)


def complete(item_id, call_id="d1"):
    return tool_call("todos_complete", {"items": [{"id": item_id, "reason": "checked"}]}, call_id)


def _run(tmp_path, script, *, client=None, **kw):
    client = client or RecordingChatClient(script)
    kw.setdefault("bundles", ("files",))

    async def main():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as s:
            agent = await s.create_agent(client, **kw)
            response = await agent.run("go", session=agent.create_session())
            return agent, response

    agent, response = asyncio.run(asyncio.wait_for(main(), 20))
    return client, agent, response


def _loops(agent):
    return [m for m in agent.middleware if isinstance(m, AgentLoopMiddleware)]


def _texts(messages):
    return [c.text for m in messages for c in m.contents if c.type == "text" and c.text]


def test_gate_reruns_until_todos_closed(tmp_path):
    client, _, response = _run(tmp_path, [add("a"), text("early"), complete(1), text("final")],
                               behaviors=_GATED)
    assert response.text == "final"
    nudges = [t for r in client.requests for t in _texts(r.messages) if _NUDGE in t]
    assert nudges
    assert nudges[0] == (
        "You still have 1 open todo(s):\n- 1: a\n\nFinish and check each one, then mark it "
        "complete with todos_complete, or remove it with todos_remove if it no longer applies. "
        "Only then give your final answer.")


def test_no_gate_without_verify(tmp_path):
    _, agent, response = _run(tmp_path, [add("a"), text("early"), text("late")],
                              behaviors=Behaviors(todos=True))
    assert response.text == "early"
    assert _loops(agent) == []


def test_no_gate_without_todos(tmp_path):
    _, agent, response = _run(tmp_path, [text("early"), text("late")],
                              behaviors=Behaviors(verify=True))
    assert response.text == "early"
    assert _loops(agent) == []


def test_gate_is_bounded_by_loop_max_iterations(tmp_path):
    client, agent, response = _run(tmp_path, [add("a"), text("one"), text("two"), text("three")],
                                   behaviors=_GATED, loop_max_iterations=2)
    assert [loop.max_iterations for loop in _loops(agent)] == [2]
    assert response.text == "two"
    # Two passes: the todos_add turn and its answer, then the one re-run.
    assert len(client.requests) == 3


def test_host_loop_disables_gate_with_warning(tmp_path):
    def stop(**kw):
        return False

    with pytest.warns(UserWarning, match="open todos") as caught:
        _, agent, response = _run(tmp_path, [add("a"), text("early"), text("late")],
                                  behaviors=_GATED, loop_should_continue=stop)
    assert [str(w.message) for w in caught if "open todos" in str(w.message)] == [
        "loop_should_continue replaces sheath's loop, so behaviors=Behaviors(verify=True) no "
        "longer stops the agent finishing with open todos"]
    loops = _loops(agent)
    assert len(loops) == 1 and loops[0].should_continue is stop
    assert response.text == "early"


def test_host_loop_without_gate_does_not_warn(tmp_path):
    def stop(**kw):
        return False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run(tmp_path, [text("ok")], behaviors=Behaviors(todos=True),
             loop_should_continue=stop)
    assert not [w for w in caught if "replaces sheath's loop" in str(w.message)]


def test_gate_and_delegation_share_one_loop(tmp_path):
    seen: dict = {}
    release = asyncio.Event()

    async def slow(q: str = "") -> str:
        """Returns once the test lets it."""
        await release.wait()
        return "slow done"

    def nudged(messages):
        seen["texts"] = _texts(messages)
        release.set()
        return wait([1], 1)

    factory = Factory({"m-small": [tool_call("slow", {}, "x1"), text("report")]})
    script = [add("a"), spawn("lead", 1, tools=["slow"]), text("early"), nudged, results(1, 1),
              complete(1), text("final")]
    _, agent, response = _run(tmp_path, script, client=Rec(script), behaviors=_GATED,
                              spawn=_POLICY, client_factory=factory, tools=[slow])
    assert len(_loops(agent)) == 1
    assert response.text == "final"
    nudge = next(t for t in seen["texts"] if _NUDGE in t)
    # The task reminder first, then the todo reminder, in one nudge.
    assert "You still have 1 background task(s) running" in nudge
    assert nudge.index("background task(s) running") < nudge.index(_NUDGE)


def _results(messages):
    return [str(c.result) for m in messages for c in m.contents if c.type == "function_result"]


def _bare(tmp_path, script, *, stream=False, **kw):
    """Run the agent without an AgentSession: ``agent.run("TASK-ORIGINAL")``."""
    client = RecordingChatClient(script)
    kw.setdefault("bundles", ("files",))

    async def main():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as s:
            agent = await s.create_agent(client, **kw)
            if not stream:
                return await agent.run("TASK-ORIGINAL"), []
            response = agent.run("TASK-ORIGINAL", stream=True)
            updates = [u async for u in response]
            return await response.get_final_response(), updates

    response, updates = asyncio.run(asyncio.wait_for(main(), 20))
    return client, response, updates


def test_sessionless_rerun_keeps_the_request_and_tool_work(tmp_path):
    client, response, _ = _bare(tmp_path, [add("a"), text("early"), complete(1), text("final")],
                                behaviors=_GATED)
    assert response.text == "final"
    rerun = next(r for r in client.requests if any(_NUDGE in t for t in _texts(r.messages)))
    texts = _texts(rerun.messages)
    assert "TASK-ORIGINAL" in texts          # the original request
    assert "early" in texts                  # the answer the gate sent back
    assert any("a" in r for r in _results(rerun.messages))   # the earlier todos_add result
    # Every later request still carries the request.
    assert all("TASK-ORIGINAL" in _texts(r.messages) for r in client.requests)


def test_sessionless_streamed_rerun_does_not_repeat_earlier_output(tmp_path):
    _, response, updates = _bare(tmp_path, [add("a"), text("early"), complete(1), text("final")],
                                 behaviors=_GATED, stream=True)
    assert response.text == "final"
    streamed = [c.text for u in updates for c in u.contents if c.type == "text" and c.text]
    # Each pass's text once, in order; neither the request nor a nudge, and nothing carried
    # forward into the re-run is streamed again.
    assert streamed == ["early", "final"]
    assert [u.role for u in updates if u.role == "user"] == []
    calls = [c.call_id for u in updates for c in u.contents if c.type == "function_call"]
    assert calls == sorted(set(calls), key=calls.index)


def test_loop_uses_the_conditions_true_at_should_continue(tmp_path):
    # A condition true when the loop decides to continue but false a moment later must still
    # get its nudge into the next pass: the nudge is decided with the decision, once.
    from agent_framework import Agent

    from sheath.session import _add_loop

    calls = {"n": 0}

    def flips(**kw):
        calls["n"] += 1
        return calls["n"] == 1

    maf_kwargs: dict = {}
    _add_loop(maf_kwargs, [(flips, lambda **kw: "FLIP-NUDGE")])
    client = RecordingChatClient([text("one"), text("two")])
    agent = Agent(client=client, middleware=maf_kwargs["middleware"])

    async def main():
        return await agent.run("go", session=agent.create_session())

    response = asyncio.run(asyncio.wait_for(main(), 10))
    assert response.text == "two"
    assert len(client.requests) == 2
    assert "FLIP-NUDGE" in _texts(client.requests[1].messages)
    assert calls["n"] == 2       # once per pass: never re-evaluated to build the nudge
