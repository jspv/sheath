"""The example profile's sheath.lock stays current, and the docs cover the lock."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from sheath import check_profile

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "examples" / "profiles" / "csv-analyst"
GUIDE = REPO / "docs" / "customizing.md"
README = REPO / "README.md"
TEMPLATE_AGENTS = REPO / "sheath" / "templates" / "profile" / "AGENTS.md"
VENDOR = re.compile("(?i)cl" + "aude|\\bC" + "C\\b")


@pytest.fixture
def shipped_backend(monkeypatch):
    """The lock was written with the shipped sandbox default (``container``); the suite pins
    ``local`` through the environment, which a check rightly reports as security drift."""
    monkeypatch.delenv("SHEATH_SANDBOX_BACKEND", raising=False)


def test_example_lock_checks_clean(shipped_backend):
    report = check_profile(EXAMPLE, static=True)
    # Versions are context only, so a sheath or framework bump does not fail this.
    assert report.has_drift is False, report.format(str(EXAMPLE))


def test_example_lock_full_checks_clean(shipped_backend):
    report = check_profile(EXAMPLE)      # offline: the example declares no MCP server
    assert report.has_drift is False, report.format(str(EXAMPLE))
    assert report.not_checked == ()
    assert [d.kind for d in report.drifts] in ([], ["version"] * len(report.drifts))


def test_example_lock_holds_no_machine_paths():
    text = (EXAMPLE / "sheath.lock").read_text(encoding="utf-8")
    assert str(REPO) not in text
    assert not re.search(r"(/Users/|/home/|/private/|/tmp/|[A-Za-z]:\\\\)", text)


def test_guide_mentions_every_lock_command():
    guide = GUIDE.read_text(encoding="utf-8")
    for term in ("sheath lock", "--check", "--static", "--diff", "--probe",
                 "SheathDriftWarning", 'warnings.filterwarnings("error", '
                 "category=SheathDriftWarning)", "not locked", "To accept these changes"):
        assert term in guide, term


def test_readme_points_to_the_lock_guide():
    readme = README.read_text(encoding="utf-8")
    assert "sheath lock" in readme
    assert "docs/customizing.md#11-pinning-a-profile-sheathlock" in readme


@pytest.mark.parametrize("path", [TEMPLATE_AGENTS, EXAMPLE / "AGENTS.md"],
                         ids=lambda p: p.relative_to(REPO).as_posix())
def test_agents_md_loop_ends_with_the_lock(path):
    text = path.read_text(encoding="utf-8")
    assert "sheath lock --diff <dir>" in text
    assert "sheath lock <dir>" in text
    assert "`!`" in text


@pytest.mark.parametrize("path", [GUIDE, README, REPO / "CHANGELOG.md",
                                  REPO / "docs" / "ROADMAP.md", TEMPLATE_AGENTS,
                                  EXAMPLE / "AGENTS.md", EXAMPLE / "sheath.lock"],
                         ids=lambda p: p.relative_to(REPO).as_posix())
def test_docs_name_no_vendor(path):
    assert not VENDOR.search(path.read_text(encoding="utf-8"))
