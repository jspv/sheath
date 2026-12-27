"""The example profiles under examples/profiles/ and the customization guide stay correct."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from sheath import FRAGMENTS, Sheath, load_profile
from sheath.profile_schema import profile_schema
from sheath.testing import RecordingChatClient, text, tool_call

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples" / "profiles"
CSV_ANALYST = EXAMPLES / "csv-analyst"
GUIDE = REPO / "docs" / "customizing.md"
TEMPLATE_AGENTS = REPO / "sheath" / "templates" / "profile" / "AGENTS.md"
VENDOR = re.compile("(?i)cl" + "aude")


def _example_folders() -> list[Path]:
    if not EXAMPLES.is_dir():
        return []
    return sorted(p for p in EXAMPLES.iterdir() if p.is_dir())


def test_there_is_an_example_profile():
    assert CSV_ANALYST in _example_folders()


@pytest.mark.parametrize("folder", _example_folders(), ids=lambda p: p.name)
def test_example_profiles_validate(folder):
    profile = load_profile(folder)
    assert profile.notices == ()
    schema = json.loads((folder / "sheath.schema.json").read_text(encoding="utf-8"))
    assert schema == profile_schema()


def test_csv_analyst_shape():
    profile = load_profile(CSV_ANALYST)
    assert (profile.behaviors.plan, profile.behaviors.todos, profile.behaviors.verify) == (
        True, True, True)
    assert profile.tools == ("tools.stats:percent_change",)
    assert dict(profile.mcp) == {}
    assert profile.prompt_overrides is not None
    assert len(profile.prompt_overrides.tool_descriptions) == 1
    assert "web" not in profile.bundles


def _tool_results(messages) -> list[str]:
    return [str(c.result) for m in messages for c in m.contents if c.type == "function_result"]


def test_csv_analyst_tool_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = RecordingChatClient([tool_call("percent_change", {"old": 80, "new": 100}),
                                  text("done")])
    result = Sheath.from_profile(CSV_ANALYST, client=client,
                                 root_dir=tmp_path / "r").solve("go")
    assert result.error is None
    (found,) = _tool_results(client.requests[1].messages)
    assert "25" in found


def test_csv_analyst_tool_refuses_a_zero_base(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = RecordingChatClient([tool_call("percent_change", {"old": 0, "new": 5}),
                                  text("done")])
    Sheath.from_profile(CSV_ANALYST, client=client, root_dir=tmp_path / "r").solve("go")
    (found,) = _tool_results(client.requests[1].messages)
    assert found.startswith("Error:")


def test_guide_lists_every_fragment():
    guide = GUIDE.read_text(encoding="utf-8")
    missing = [name for name in FRAGMENTS if f"`{name}`" not in guide]
    assert missing == []


@pytest.mark.parametrize("path", [GUIDE, TEMPLATE_AGENTS, CSV_ANALYST / "AGENTS.md"],
                         ids=lambda p: p.relative_to(REPO).as_posix())
def test_guide_and_agents_md_name_no_vendor(path):
    assert not VENDOR.search(path.read_text(encoding="utf-8"))
