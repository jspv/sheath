"""Host prompt overrides reach the model: instructions, per-run notes, tool descriptions."""

import asyncio

import pytest

from sheath import Session, SheathConfig
from sheath.subagents import SpawnPolicy
from sheath.prompts import FRAGMENTS, Override, PromptOverrides
from sheath.testing import RecordingChatClient, text
from tests.test_input_trees import _source


def _run(tmp_path, *, stage=None, **kw):
    client = RecordingChatClient([text("ok")])
    kw.setdefault("bundles", ("files",))

    async def main():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as s:
            if stage:
                stage(s)
            agent = await s.create_agent(client, **kw)
            await agent.run("go", session=agent.create_session())

    asyncio.run(asyncio.wait_for(main(), 10))
    return client.requests[0]


def test_core_replace_reaches_model(tmp_path):
    ov = PromptOverrides(fragments={"core": Override(replace="CORE-X")})
    req = _run(tmp_path, prompt_overrides=ov)
    assert "CORE-X" in req.instructions
    assert FRAGMENTS["core"].default not in req.instructions


def test_bundle_append_reaches_model(tmp_path):
    ov = PromptOverrides(fragments={"bundle.files": Override(append="APPEND-F")})
    req = _run(tmp_path, prompt_overrides=ov)
    assert FRAGMENTS["bundle.files"].default + "\n\nAPPEND-F" in req.instructions


def test_no_overrides_is_unchanged(tmp_path):
    assert (_run(tmp_path, prompt_overrides=PromptOverrides()).instructions
            == _run(tmp_path, prompt_overrides=None).instructions)


def test_blank_replace_leaves_no_empty_paragraph(tmp_path):
    ov = PromptOverrides(fragments={"core": Override(replace="")})
    req = _run(tmp_path, prompt_overrides=ov, agent_instructions="D")
    assert "\n\n\n\n" not in req.instructions
    assert not req.instructions.startswith("\n")


def test_tool_description_override(tmp_path):
    ov = PromptOverrides(tool_descriptions={"read_file": "READ-X"})
    base = _run(tmp_path)
    req = _run(tmp_path, prompt_overrides=ov)
    assert req.tools["read_file"] == "READ-X"
    assert req.tools["write_file"] == base.tools["write_file"]


def test_tool_override_keeps_signature(tmp_path):
    async def main():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as s:
            plain = {t.__name__: t for t in s.tools("files")}["read_file"]
            ov = PromptOverrides(tool_descriptions={"read_file": "READ-X"})
            over = {t.__name__: t for t in s.tools("files", overrides=ov)}["read_file"]
            import inspect
            assert inspect.signature(over) == inspect.signature(plain)
            assert over.__doc__ == "READ-X"

    asyncio.run(main())


def test_override_for_unselected_tool_is_ignored(tmp_path):
    ov = PromptOverrides(tool_descriptions={"fetch_url": "F"})
    req = _run(tmp_path, bundles=("files",), prompt_overrides=ov)
    assert "fetch_url" not in req.tools


def test_input_trees_note_override(tmp_path):
    ov = PromptOverrides(fragments={"input_trees": Override(replace="TREES: <trees>")})
    req = _run(tmp_path, prompt_overrides=ov,
               stage=lambda s: s.add_input_tree(_source(tmp_path), input_id="proj"))
    assert "TREES: " in req.instructions and "proj/" in req.instructions.split("TREES: ")[1]
    assert "<trees>" not in req.instructions


def test_delegation_notes_override(tmp_path):
    ov = PromptOverrides(fragments={
        "delegation.provider": Override(replace="PROVIDER-NOTE"),
        "delegation.top_messaging": Override(replace="TOPMSG-NOTE")})
    req = _run(tmp_path, prompt_overrides=ov, spawn=SpawnPolicy(models=("m",)),
               client_factory=lambda m: RecordingChatClient([text("x")]))
    assert "PROVIDER-NOTE" in req.instructions
    assert "TOPMSG-NOTE" in req.instructions
    assert FRAGMENTS["delegation.provider"].default not in req.instructions


def test_wrong_type_rejected(tmp_path):
    with pytest.raises(TypeError, match="prompt_overrides must be a sheath.prompts.PromptOverrides"):
        _run(tmp_path, prompt_overrides={"core": "x"})


def _blank(*names):
    return PromptOverrides(fragments={n: Override(replace="") for n in names})


def _tidy(instructions):
    """No blank paragraph left behind: no run of blank lines, nothing dangling at either end."""
    return "\n\n\n" not in instructions and instructions == instructions.strip()


def test_blank_plan_and_verify_leave_no_empty_paragraph(tmp_path):
    from sheath.behaviors import Behaviors

    base = _run(tmp_path, agent_instructions="D")
    req = _run(tmp_path, agent_instructions="D", behaviors=Behaviors(plan=True, verify=True),
               prompt_overrides=_blank("behavior.plan", "behavior.verify"))
    assert req.instructions == base.instructions
    assert _tidy(req.instructions)


def test_blank_todos_adds_no_instruction(tmp_path):
    from agent_framework._harness._todo import DEFAULT_TODO_INSTRUCTIONS

    from sheath.behaviors import Behaviors

    base = _run(tmp_path, behaviors=Behaviors())
    req = _run(tmp_path, behaviors=Behaviors(todos=True), prompt_overrides=_blank("behavior.todos"))
    assert "todos_add" in req.tools
    # Neither the framework's own wording (which an empty string would fall back to) nor a
    # blank line in its place.
    assert DEFAULT_TODO_INSTRUCTIONS not in req.instructions
    assert req.instructions == base.instructions


def _delegating(tmp_path, ov):
    return _run(tmp_path, prompt_overrides=ov, spawn=SpawnPolicy(models=("m",)),
                client_factory=lambda m: RecordingChatClient([text("x")]))


def test_blank_delegation_notes_leave_no_empty_paragraph(tmp_path):
    base = _delegating(tmp_path, None)
    req = _delegating(tmp_path, _blank("delegation.provider", "delegation.top_messaging"))
    assert FRAGMENTS["delegation.provider"].default not in req.instructions
    assert "information from another agent" not in req.instructions
    assert _tidy(req.instructions)
    # The sub-agent listing still follows, just without the note ahead of it.
    listing = base.instructions.split(FRAGMENTS["delegation.provider"].default + "\n\n")[1]
    assert listing.split("\n")[0] in req.instructions


def test_overridden_tool_still_runs(tmp_path):
    # The description override wraps the tool; calling it must still reach the real read_file.
    from sheath.testing import tool_call

    seen: dict = {}

    def answer(messages):
        seen["results"] = [str(c.result) for m in messages for c in m.contents
                           if c.type == "function_result"]
        return text("done")

    client = RecordingChatClient([tool_call("read_file", {"path": "notes.txt"}, "rf1"), answer])
    ov = PromptOverrides(tool_descriptions={"read_file": "READ-X"})

    async def main():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as s:
            (s.root / "notes.txt").write_text("NOTE-CONTENT-42\n", encoding="utf-8")
            agent = await s.create_agent(client, bundles=("files",), prompt_overrides=ov)
            return await agent.run("go", session=agent.create_session())

    response = asyncio.run(asyncio.wait_for(main(), 10))
    assert client.requests[0].tools["read_file"] == "READ-X"
    assert response.text == "done"
    assert any("NOTE-CONTENT-42" in r for r in seen["results"])
