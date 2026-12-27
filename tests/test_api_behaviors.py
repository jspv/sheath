"""behaviors / prompt_overrides reach the agent through every public entry point."""

import asyncio
import importlib.util

import pytest

from sheath import (FRAGMENTS, Behaviors, Fragment, Override, PromptOverrides, Sheath,
                    SheathConfig, solve)
from sheath.conversation import Conversation
from sheath.testing import RecordingChatClient, text

_HAS_AGUI = importlib.util.find_spec("ag_ui") is not None
_TODOS = Behaviors(todos=True)


def _sheath(tmp_path, client, **kw) -> Sheath:
    cfg = SheathConfig(root_dir=tmp_path / "base")
    cfg.search.api_key = "x"   # skip the dotenv lookup
    return Sheath(cfg, client=client, bundles=("files",), **kw)


def _core(text_: str) -> PromptOverrides:
    return PromptOverrides(fragments={"core": Override(replace=text_)})


async def _ask(t: Sheath, **open_kw):
    conv = await t.aopen("s1", **open_kw)
    try:
        await conv.aask("go")
    finally:
        await t.aclose_sessions()


def _tool_names(client) -> set[str]:
    return set(client.requests[0].tools)


def test_sheath_default_behaviors(tmp_path):
    client = RecordingChatClient([text("ok")])
    asyncio.run(_ask(_sheath(tmp_path, client, behaviors=_TODOS)))
    assert "todos_add" in _tool_names(client)


def test_per_call_replaces_default(tmp_path):
    client = RecordingChatClient([text("ok")])
    asyncio.run(_ask(_sheath(tmp_path, client, behaviors=_TODOS), behaviors=Behaviors()))
    assert not any(n.startswith("todos_") for n in _tool_names(client))


def test_per_call_behaviors_without_default(tmp_path):
    client = RecordingChatClient([text("ok")])
    asyncio.run(_ask(_sheath(tmp_path, client), behaviors=_TODOS))
    assert "todos_add" in _tool_names(client)


def test_prompt_overrides_precedence(tmp_path):
    client = RecordingChatClient([text("ok")])
    asyncio.run(_ask(_sheath(tmp_path, client, prompt_overrides=_core("CORE-A-TEXT")),
                     prompt_overrides=_core("CORE-B-TEXT")))
    instr = client.requests[0].instructions
    assert "CORE-B-TEXT" in instr and "CORE-A-TEXT" not in instr


def test_sheath_default_prompt_overrides(tmp_path):
    client = RecordingChatClient([text("ok")])
    asyncio.run(_ask(_sheath(tmp_path, client, prompt_overrides=_core("CORE-A-TEXT"))))
    assert "CORE-A-TEXT" in client.requests[0].instructions


def _spy(monkeypatch):
    seen = {}
    real = Conversation.acreate.__func__

    async def spy(cls, **kw):
        seen.update(kw)
        return await real(cls, **kw)

    monkeypatch.setattr(Conversation, "acreate", classmethod(spy))
    return seen


def test_asolve_and_solve_pass_through(tmp_path, monkeypatch):
    seen = _spy(monkeypatch)
    po = _core("CORE-P")
    t = _sheath(tmp_path, RecordingChatClient([text("ok"), text("ok")]))
    asyncio.run(t.asolve("q", behaviors=_TODOS, prompt_overrides=po))
    assert seen["behaviors"] == _TODOS and seen["prompt_overrides"] is po
    seen.clear()
    t.solve("q", behaviors=_TODOS, prompt_overrides=po)
    assert seen["behaviors"] == _TODOS and seen["prompt_overrides"] is po


def test_asolve_uses_sheath_defaults_and_per_call_wins(tmp_path, monkeypatch):
    seen = _spy(monkeypatch)
    t = _sheath(tmp_path, RecordingChatClient([text("ok"), text("ok")]),
                behaviors=_TODOS, prompt_overrides=_core("A"))
    asyncio.run(t.asolve("q"))
    assert seen["behaviors"] == _TODOS and seen["prompt_overrides"].fragments["core"].replace == "A"
    asyncio.run(t.asolve("q", behaviors=Behaviors(plan=True)))
    assert seen["behaviors"] == Behaviors(plan=True)


def test_module_solve_passes_through(tmp_path, monkeypatch):
    seen = _spy(monkeypatch)
    cfg = SheathConfig(root_dir=tmp_path / "base")
    cfg.search.api_key = "x"
    po = _core("CORE-P")
    solve("q", config=cfg, client=RecordingChatClient([text("ok")]),
          behaviors=_TODOS, prompt_overrides=po)
    assert seen["behaviors"] == _TODOS and seen["prompt_overrides"] is po


@pytest.mark.skipif(not _HAS_AGUI, reason="needs the agui extra (ag-ui-protocol)")
def test_agui_uses_sheath_defaults(tmp_path):
    client = RecordingChatClient([text("ok")])
    t = _sheath(tmp_path, client, behaviors=_TODOS)

    async def run():
        try:
            async for _ in t.agui_stream({"messages": [{"role": "user", "content": "go"}],
                                          "threadId": "t1"}):
                pass
        finally:
            await t.aclose_sessions()

    asyncio.run(run())
    assert "todos_add" in _tool_names(client)


def test_exports():
    import sheath
    for name in ("Behaviors", "PromptOverrides", "Override", "Fragment", "FRAGMENTS"):
        assert name in sheath.__all__
    assert isinstance(FRAGMENTS["core"], Fragment)


_BAD = [({"behaviors": {"todos": True}}, "behaviors must be a sheath.behaviors.Behaviors"),
        ({"prompt_overrides": {"core": "x"}},
         "prompt_overrides must be a sheath.prompts.PromptOverrides")]


@pytest.mark.parametrize("kw, match", _BAD)
def test_sheath_type_checks_at_construction(tmp_path, kw, match):
    with pytest.raises(TypeError, match=match):
        _sheath(tmp_path, RecordingChatClient([text("ok")]), **kw)


@pytest.mark.parametrize("kw, match", _BAD)
def test_per_call_args_type_checked_before_any_work(tmp_path, monkeypatch, kw, match):
    async def no_conversation(*a, **k):
        raise AssertionError("a conversation was built before the arguments were checked")

    monkeypatch.setattr(Conversation, "acreate", no_conversation)
    t = _sheath(tmp_path, RecordingChatClient([text("ok")]))
    with pytest.raises(TypeError, match=match):
        asyncio.run(t.asolve("q", **kw))
    with pytest.raises(TypeError, match=match):
        t.solve("q", **kw)
    with pytest.raises(TypeError, match=match):
        asyncio.run(t.aopen("s1", **kw))
    assert t._manager is None or not t._manager._d
