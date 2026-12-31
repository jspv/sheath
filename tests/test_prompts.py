"""The prompt-fragment registry: defaults, overrides, validation, and the recording client."""

from __future__ import annotations

import asyncio
import itertools
import json
from pathlib import Path

import pytest

from sheath import bundles, delegation, input_trees
from sheath.config import SheathConfig
from sheath.prompts import FRAGMENTS, Override, PromptOverrides, render
from sheath.session import Session
from sheath.testing import RecordingChatClient, text

GOLDEN = Path(__file__).parent / "fixtures" / "prompt_defaults.json"
ALL = ("code", "files", "web", "deliver")


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_registry_names_and_order():
    assert list(FRAGMENTS) == ["core", "bundle.code", "bundle.files", "bundle.web",
        "bundle.deliver", "subagent", "delegation.provider", "delegation.top_messaging",
        "input_trees", "screen", "behavior.plan", "behavior.todos", "behavior.verify"]


def test_registry_is_read_only():
    with pytest.raises(TypeError):
        FRAGMENTS["x"] = FRAGMENTS["core"]  # type: ignore[index]


def test_protective_flags():
    assert {n for n, f in FRAGMENTS.items() if f.protective} == {
        "core", "subagent", "delegation.top_messaging", "input_trees", "screen"}


def test_defaults_render_byte_identical_to_v050(golden):
    subsets = [()] + [c for n in range(1, 5) for c in itertools.combinations(ALL, n)]
    for b in subsets:
        assert bundles.instructions_for(b) == golden["instructions_for"][",".join(b)]
    assert bundles.subagent_instructions("a") == golden["subagent"]["a"]
    assert bundles.subagent_instructions("lead/b", ["out", "notes.md"]) == golden["subagent"]["lead/b"]
    assert delegation._PROVIDER_NOTE == golden["delegation.provider"]
    assert delegation._TOP_MESSAGING_NOTE == golden["delegation.top_messaging"]
    assert render("delegation.provider") == golden["delegation.provider"]
    assert render("delegation.top_messaging") == golden["delegation.top_messaging"]
    t = lambda i, d=None: input_trees.InputTree(i, f"inputs/{i}", 1, 1, "s", d)  # noqa: E731
    assert input_trees.instruction({"a": t("a", "Quarterly sales")}) == golden["input_trees"]["described"]
    assert input_trees.instruction({"b": t("b")}) == golden["input_trees"]["plain"]
    assert input_trees.instruction({"a": t("a", "Quarterly sales"), "b": t("b")}) == \
        golden["input_trees"]["both"]


def test_replace_and_append():
    o = PromptOverrides(fragments={"core": Override(replace="C"), "bundle.web": Override(append="W2")})
    assert o.text("core") == "C"
    assert o.text("bundle.web") == FRAGMENTS["bundle.web"].default + "\n\n" + "W2"


def test_render_without_overrides_is_the_default():
    assert render("core") == FRAGMENTS["core"].default
    assert render("core", PromptOverrides(fragments={"core": Override(replace="C")})) == "C"


def test_placeholders_filled_after_override():
    o = PromptOverrides(fragments={"subagent": Override(append="Folder: <path>.")})
    assert o.text("subagent", path="a", grants="").endswith("Folder: a.")


def test_missing_placeholder_value_raises():
    with pytest.raises(KeyError):
        render("subagent", path="a")


def test_unknown_fragment_rejected():
    with pytest.raises(ValueError, match="unknown prompt fragment 'cor'; known fragments: core, bundle.code"):
        PromptOverrides(fragments={"cor": Override(replace="x")})


def test_replace_must_keep_placeholders():
    with pytest.raises(ValueError, match=r"override of 'subagent' drops the placeholder <grants>"):
        PromptOverrides(fragments={"subagent": Override(replace="only <path>")})


def test_override_sets_exactly_one():
    for bad in (Override, lambda: Override(replace="a", append="b")):
        with pytest.raises(ValueError, match="exactly one of replace or append"):
            bad()


def test_unknown_tool_description_rejected():
    with pytest.raises(ValueError, match="unknown built-in tool 'fetch'.*inspect_handle.*fetch_url"):
        PromptOverrides(tool_descriptions={"fetch": "x"})


def test_empty_tool_description_rejected():
    with pytest.raises(ValueError, match="tool description for 'fetch_url' must be a non-empty string"):
        PromptOverrides(tool_descriptions={"fetch_url": "  "})


def test_tool_description_lookup():
    o = PromptOverrides(tool_descriptions={"fetch_url": "Get it."})
    assert o.tool_description("fetch_url") == "Get it."
    assert o.tool_description("read_file") is None


def test_overrides_are_immutable_copies():
    src = {"core": Override(replace="C")}
    o = PromptOverrides(fragments=src)
    src["core"] = Override(replace="D")
    assert o.text("core") == "C"
    with pytest.raises(TypeError):
        o.fragments["core"] = Override(replace="E")  # type: ignore[index]


def test_protective_overrides_listed():
    o = PromptOverrides(fragments={"core": Override(append="x"), "bundle.code": Override(append="y")})
    assert o.protective_overrides() == ("core",)


def test_recording_client_records_instructions_and_tools(tmp_path):
    client = RecordingChatClient([text("ok")])

    async def main():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as s:
            agent = await s.create_agent(client, bundles=("files",))
            await agent.run("go", session=agent.create_session())

    asyncio.run(asyncio.wait_for(main(), 10))
    req = client.requests[0]
    assert "read_file" in req.tools and req.tools["read_file"]
    assert FRAGMENTS["core"].default in req.instructions
    assert req.messages


@pytest.mark.parametrize("kw, field, got", [
    ({"replace": 123}, "replace", "int"),
    ({"append": b"x"}, "append", "bytes"),
])
def test_override_value_must_be_str(kw, field, got):
    with pytest.raises(TypeError, match=f"Override.{field} must be a str, got {got}"):
        Override(**kw)


def test_fragment_override_must_be_an_override():
    # A bare str has a .replace attribute, so it once slipped through and rendered as a bound method.
    with pytest.raises(TypeError, match="override of 'behavior.plan' must be an Override, got str"):
        PromptOverrides(fragments={"behavior.plan": "Plan carefully."})  # type: ignore[dict-item]


def test_tool_description_must_be_a_str():
    with pytest.raises(TypeError, match="tool description for 'read_file' must be a str, got int"):
        PromptOverrides(tool_descriptions={"read_file": 5})  # type: ignore[dict-item]


def test_the_plan_behavior_keeps_the_plan_out_of_the_answer():
    """A stated plan ("I'll fetch both pages first") is not part of the answer."""
    text = FRAGMENTS["behavior.plan"].default
    assert "Do not write the plan or a preview of your next steps in your replies" in text
    assert "your final answer gives only the result" in text
