"""Opt-in behaviors: plan, todos and verify, with todo state held on the workspace session."""

import asyncio

import pytest
from agent_framework import AgentSession

from sheath import Session, SheathConfig
from sheath.behaviors import TODO_SOURCE_ID, Behaviors, WorkspaceTodoStore, todo_key
from sheath.prompts import FRAGMENTS, Override, PromptOverrides
from sheath.testing import RecordingChatClient, text, tool_call

_TODO_TOOLS = {"todos_add", "todos_complete", "todos_remove", "todos_get_remaining",
               "todos_get_all"}


def _run(tmp_path, script, *, prompts=("go",), keep=None, **kw):
    client = RecordingChatClient(script)
    kw.setdefault("bundles", ("files",))

    async def main():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as s:
            agent = await s.create_agent(client, **kw)
            sess = agent.create_session()
            for p in prompts:
                await agent.run(p, session=sess)
            if keep is not None:
                keep.append(s)

    asyncio.run(asyncio.wait_for(main(), 10))
    return client


def test_defaults_off_and_unchanged(tmp_path):
    base = _run(tmp_path, [text("ok")]).requests[0]
    for b in (None, Behaviors()):
        req = _run(tmp_path, [text("ok")], behaviors=b).requests[0]
        assert not _TODO_TOOLS & req.tools.keys()
        assert req.instructions == base.instructions


def test_behaviors_type_checked(tmp_path):
    with pytest.raises(TypeError):
        Behaviors(todos="yes")
    with pytest.raises(TypeError, match="behaviors"):
        _run(tmp_path, [text("ok")], behaviors={"todos": True})


def test_plan_and_verify_text_order(tmp_path):
    req = _run(tmp_path, [text("ok")], behaviors=Behaviors(plan=True, verify=True)).requests[0]
    t = req.instructions
    positions = [t.index(FRAGMENTS[n].default)
                 for n in ("core", "bundle.files", "behavior.plan", "behavior.verify")]
    assert positions == sorted(positions)
    assert FRAGMENTS["behavior.todos"].default not in t


def test_todos_tools_and_wording(tmp_path):
    req = _run(tmp_path, [text("ok")], behaviors=Behaviors(todos=True)).requests[0]
    assert _TODO_TOOLS <= req.tools.keys()
    assert FRAGMENTS["behavior.todos"].default in req.instructions
    assert "Ask questions from the user" not in req.instructions


def test_todo_state_lives_on_session(tmp_path):
    keep: list = []
    _run(tmp_path, [tool_call("todos_add", {"todos": [{"title": "a"}]}), text("ok")],
         behaviors=Behaviors(todos=True), keep=keep)
    assert keep[0].todo_lists[""][0][0].title == "a"


def test_top_list_survives_turns(tmp_path):
    seen: list[str] = []

    def read(messages):
        seen.append(" ".join(str(getattr(c, "result", "") or "")
                             for m in messages for c in m.contents))
        return text("done")

    _run(tmp_path, [tool_call("todos_add", {"todos": [{"title": "a"}]}, "c1"), text("t1"),
                    tool_call("todos_get_all", {}, "c2"), read],
         prompts=("one", "two"), behaviors=Behaviors(todos=True))
    assert '"title":"a"' in seen[-1].replace(" ", "")


def test_top_list_survives_bare_runs(tmp_path):
    keep: list = []
    client = RecordingChatClient([tool_call("todos_add", {"todos": [{"title": "a"}]}), text("1"),
                                  tool_call("todos_add", {"todos": [{"title": "b"}]}, "c2"),
                                  text("2")])

    async def main():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as s:
            agent = await s.create_agent(client, bundles=("files",),
                                         behaviors=Behaviors(todos=True))
            await agent.run("one")
            await agent.run("two")
            keep.append(s)

    asyncio.run(asyncio.wait_for(main(), 10))
    assert [i.title for i in keep[0].todo_lists[""][0]] == ["a", "b"]


def test_todo_overrides_apply(tmp_path):
    ov = PromptOverrides(fragments={"behavior.todos": Override(replace="TODO-X")})
    req = _run(tmp_path, [text("ok")], behaviors=Behaviors(todos=True),
               prompt_overrides=ov).requests[0]
    assert "TODO-X" in req.instructions
    assert FRAGMENTS["behavior.todos"].default not in req.instructions


@pytest.mark.parametrize("key", ["disable_todo", "todo_provider", "disable_mode",
                                 "disable_file_memory", "disable_web_search"])
def test_todo_kwargs_refused(tmp_path, key):
    with pytest.raises(TypeError, match="set by sheath; turn todos on with behaviors"):
        _run(tmp_path, [text("ok")], **{key: object()})


def test_todo_key():
    s = AgentSession()
    assert todo_key("", None) == ""
    assert todo_key("", s) == ""
    assert todo_key("a", s) == f"a#{s.session_id}"
    assert todo_key("a", None) is None


def test_store_roundtrip_and_source_id():
    lists: dict = {}
    store = WorkspaceTodoStore(lists, "")

    async def go():
        assert await store.load_state(None, source_id=TODO_SOURCE_ID) == ([], 1)
        await store.save_state(None, [], next_id=3, source_id=TODO_SOURCE_ID)
        return await store.load_state(None, source_id=TODO_SOURCE_ID)

    assert asyncio.run(go()) == ([], 3)


def test_todos_wording_says_when_the_list_is_shown():
    # The framework shows the list at the start of each run (each loop pass), not before each
    # model step.
    wording = FRAGMENTS["behavior.todos"].default
    assert wording.endswith("Your current list is shown to you at the start of each run.")
    assert "before each step" not in wording
