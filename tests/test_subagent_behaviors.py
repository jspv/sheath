"""Behaviors and prompt overrides for sub-agents: declared roles set their own, spawned
sub-agents inherit their creator's, and each task of a sub-agent has a todo list of its own."""

from __future__ import annotations

import asyncio

import pytest

from sheath import SheathConfig, Session
from sheath.behaviors import Behaviors
from sheath.prompts import FRAGMENTS, Override, PromptOverrides
from sheath.subagents import SpawnPolicy, SubagentSpec
from sheath.testing import RecordingChatClient, text, tool_call

from tests.test_spawn import spawn
from tests.test_subagents import cont, record, results, start, wait

_TODO_TOOLS = {"todos_add", "todos_complete", "todos_remove", "todos_get_remaining",
               "todos_get_all"}


def _add(title, call_id="t1"):
    return tool_call("todos_add", {"todos": [{"title": title}]}, call_id)


def _run(tmp_path, script, *, box=None, **kw):
    """Run a top agent over ``script`` once; return its session and client."""
    top = RecordingChatClient(script)
    kw.setdefault("bundles", ("files",))

    async def main():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as s:
            if box is not None:
                box["sess"] = s
            agent = await s.create_agent(top, **kw)
            await agent.run("go", session=agent.create_session())
            return s

    return asyncio.run(asyncio.wait_for(main(), 10)), top


class _Factory:
    """A client factory handing out the given clients in creation order."""

    def __init__(self, *clients):
        self.clients = list(clients)

    def __call__(self, model):
        return self.clients.pop(0) if self.clients else RecordingChatClient([text("spare")])


_ROUND = [start("role", 1), wait([1], 1), results(1, 1), text("done")]


# --- declared roles ----------------------------------------------------------------------------

def test_declared_role_inherits_nothing(tmp_path):
    role = RecordingChatClient([text("role-done")])
    subs = {"role": SubagentSpec(description="d", client=role)}
    ov = PromptOverrides(fragments={"core": Override(replace="CORE-X")})
    _, top = _run(tmp_path, _ROUND, subagents=subs, behaviors=Behaviors(todos=True),
                  prompt_overrides=ov)
    assert "CORE-X" in top.requests[0].instructions          # the top agent has them
    assert _TODO_TOOLS <= top.requests[0].tools.keys()
    assert role.requests
    for req in role.requests:
        assert not _TODO_TOOLS & req.tools.keys()
        assert "CORE-X" not in req.instructions
        assert FRAGMENTS["core"].default in req.instructions


def test_declared_role_own_behaviors(tmp_path):
    role = RecordingChatClient([text("role-done")])
    ov = PromptOverrides(fragments={"core": Override(replace="ROLE-CORE"),
                                    "subagent": Override(append="ROLE-SUB")})
    subs = {"role": SubagentSpec(description="d", client=role, behaviors=Behaviors(todos=True),
                                 prompt_overrides=ov)}
    sess, top = _run(tmp_path, _ROUND, subagents=subs)
    assert not _TODO_TOOLS & top.requests[0].tools.keys()
    assert "ROLE-CORE" not in top.requests[0].instructions
    req = role.requests[0]
    assert _TODO_TOOLS <= req.tools.keys()
    assert "ROLE-CORE" in req.instructions and "ROLE-SUB" in req.instructions
    node = sess.delegation.node("role")
    assert node.behaviors == Behaviors(todos=True) and node.prompt_overrides is ov


def test_declared_role_verify_gate(tmp_path):
    # The gate keys the role's list by its task's session.
    role = RecordingChatClient([_add("a"), text("early"),
                                tool_call("todos_complete", {"ids": [1]}, "t2"), text("final")])
    subs = {"role": SubagentSpec(description="d", client=role,
                                 behaviors=Behaviors(todos=True, verify=True))}
    got: dict = {}
    script = [start("role", 1), wait([1], 1), results(1, 1), record(got)]
    _run(tmp_path, script, subagents=subs)
    assert "final" in got["r1"]
    assert any("You still have 1 open todo(s)" in m.text
               for req in role.requests for m in req.messages)


# --- spawned sub-agents ------------------------------------------------------------------------

_POLICY = SpawnPolicy(models=("m",))


def test_spawned_inherits_creator(tmp_path):
    child = RecordingChatClient([text("child-done")])
    ov = PromptOverrides(fragments={"subagent": Override(append="SUB-X")})
    script = [spawn("a", 1), wait([1], 1), results(1, 1), text("done")]
    sess, top = _run(tmp_path, script, spawn=_POLICY, client_factory=_Factory(child),
                     behaviors=Behaviors(todos=True), prompt_overrides=ov)
    assert "SUB-X" not in top.requests[0].instructions       # "subagent" is not the top's text
    assert child.requests
    for req in child.requests:
        assert _TODO_TOOLS <= req.tools.keys()
        assert "SUB-X" in req.instructions
    node = sess.delegation.node("a")
    assert node.behaviors == Behaviors(todos=True) and node.prompt_overrides is ov


def test_spawned_by_role_inherits_the_role(tmp_path):
    child = RecordingChatClient([text("child-done")])
    role_ov = PromptOverrides(fragments={"subagent": Override(append="ROLE-SUB")})
    role = RecordingChatClient([spawn("kid", 1), wait([1], 1), results(1, 1), text("role-done")])
    subs = {"role": SubagentSpec(description="d", client=role, can_spawn=True,
                                 behaviors=Behaviors(todos=True), prompt_overrides=role_ov)}
    top_ov = PromptOverrides(fragments={"subagent": Override(append="TOP-SUB")})
    _run(tmp_path, _ROUND, subagents=subs, spawn=_POLICY, client_factory=_Factory(child),
         prompt_overrides=top_ov)
    assert child.requests
    for req in child.requests:
        assert _TODO_TOOLS <= req.tools.keys()
        assert "ROLE-SUB" in req.instructions and "TOP-SUB" not in req.instructions


# --- per-task todo lists -----------------------------------------------------------------------

def _todo_role(script):
    role = RecordingChatClient(script)
    return role, {"role": SubagentSpec(description="d", client=role,
                                       behaviors=Behaviors(todos=True))}


def test_new_task_starts_with_empty_list(tmp_path):
    got: dict = {}
    role, subs = _todo_role([_add("a"), text("t1"), tool_call("todos_get_all", {}, "g1"),
                             record(got, lambda m: text("t2"))])
    script = [start("role", 1), wait([1], 1), results(1, 1),
              start("role", 2), wait([2], 2), results(2, 2), text("done")]
    sess, _ = _run(tmp_path, script, subagents=subs)
    assert got["g1"].replace(" ", "") == "[]"
    keys = [k for k in sess.todo_lists if k.startswith("role#")]
    assert len(keys) == 1 and [i.title for i in sess.todo_lists[keys[0]][0]] == ["a"]


def test_continue_task_keeps_list(tmp_path):
    got: dict = {}
    role, subs = _todo_role([_add("a"), text("t1"), tool_call("todos_get_all", {}, "g1"),
                             record(got, lambda m: text("t2"))])
    script = [start("role", 1), wait([1], 1), results(1, 1),
              cont(1, "more", 1), wait([1], 2), results(1, 2), text("done")]
    _run(tmp_path, script, subagents=subs)
    assert '"title":"a"' in got["g1"].replace(" ", "")


def test_concurrent_tasks_have_separate_lists(tmp_path):
    box: dict = {}

    async def gate() -> str:
        """Wait until both tasks are running."""
        node = box["sess"].delegation.node("role")

        async def both():
            while len(node.sessions) < 2:
                await asyncio.sleep(0.005)

        await asyncio.wait_for(both(), 5)
        return "both running"

    def step(messages):
        done = {c.call_id for m in messages for c in m.contents if c.type == "function_result"}
        if "g" not in done:
            return tool_call("gate", {}, "g")
        if "t" not in done:
            return _add("item", "t")
        return text("role-done")

    role = RecordingChatClient([step] * 6)
    subs = {"role": SubagentSpec(description="d", client=role, tools=(gate,),
                                 behaviors=Behaviors(todos=True))}
    script = [start("role", 1), start("role", 2), wait([1], 1), results(1, 1),
              wait([2], 2), results(2, 2), text("done")]
    sess, _ = _run(tmp_path, script, subagents=subs, box=box)
    keys = [k for k in sess.todo_lists if k.startswith("role#")]
    assert len(keys) == 2 and len(set(keys)) == 2
    for k in keys:
        assert [i.title for i in sess.todo_lists[k][0]] == ["item"]


# --- spec validation ---------------------------------------------------------------------------

@pytest.mark.parametrize("field, value, match", [
    ("behaviors", {"todos": True}, "sub-agent 'role': behaviors must be a Behaviors"),
    ("prompt_overrides", {"core": "x"},
     "sub-agent 'role': prompt_overrides must be a PromptOverrides"),
])
def test_spec_types_checked(tmp_path, field, value, match):
    subs = {"role": SubagentSpec(description="d", client=RecordingChatClient([text("x")]),
                                 **{field: value})}
    with pytest.raises(TypeError, match=match):
        _run(tmp_path, [text("x")], subagents=subs)


def test_cleared_task_drops_its_list(tmp_path):
    # A task's todo list goes when the task record does: one list per task, never kept after.
    got: dict = {}
    role, subs = _todo_role([_add("a"), text("t1"), _add("b", "t2"), text("t2")])
    clear = lambda tid, i: tool_call(  # noqa: E731
        "background_agents_clear_completed_task", {"task_id": tid}, f"x{i}")
    script = [start("role", 1), wait([1], 1), results(1, 1),
              start("role", 2), wait([2], 2), results(2, 2),
              clear(1, 1), record(got, lambda m: text("done"))]
    sess, _ = _run(tmp_path, script, subagents=subs)
    assert "Task 1 cleared." in got["x1"]
    keys = [k for k in sess.todo_lists if k.startswith("role#")]
    # Task 2's list remains; task 1's is gone with its record.
    assert len(keys) == 1 and [i.title for i in sess.todo_lists[keys[0]][0]] == ["b"]
