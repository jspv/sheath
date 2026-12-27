"""The example profile's test cases, and the guide's and AGENTS.md's coverage of ``sheath test``."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

from sheath import check_profile, test_profile
from sheath.cli import run_cli
from sheath.profile_tests import CHECK_KINDS, load_cases
from sheath.testing import StubChatClient, text, tool_call

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "examples" / "profiles" / "csv-analyst"
FIXTURE = EXAMPLE / "fixtures" / "sales.csv"
GUIDE = REPO / "docs" / "customizing.md"
README = REPO / "README.md"
TEMPLATE_AGENTS = REPO / "sheath" / "templates" / "profile" / "AGENTS.md"
VENDOR = re.compile("(?i)cl" + "aude|\\bC" + "C\\b")
CASES = ("revenue-change", "top-region")


@pytest.fixture
def shipped_backend(monkeypatch):
    """The lock was written with the shipped sandbox default (``container``)."""
    monkeypatch.delenv("SHEATH_SANDBOX_BACKEND", raising=False)


@pytest.fixture
def offline_run(tmp_path, monkeypatch):
    """Run from an empty folder (no ./.env), with local code execution and no search key."""
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def _fixture_totals() -> dict[str, dict[str, int]]:
    """Revenue by quarter and region, read from the fixture."""
    out: dict[str, dict[str, int]] = {}
    with FIXTURE.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["quarter"], {})[row["region"]] = int(row["revenue"])
    return out


def _expected(case_name: str, kind: str) -> list[str]:
    (case,) = load_cases(EXAMPLE, [case_name])
    return [c.value for c in case.checks if c.kind == kind]


def test_example_cases_load():
    cases = load_cases(EXAMPLE)
    assert tuple(c.name for c in cases) == CASES
    for case in cases:
        assert case.inputs == (FIXTURE.resolve(),)
        assert ("tool_called", "run_python") in [(c.kind, c.value) for c in case.checks]


def test_example_expected_answers_follow_from_the_fixture():
    totals = _fixture_totals()
    q2, q3 = sum(totals["Q2"].values()), sum(totals["Q3"].values())
    (change,) = _expected("revenue-change", "answer_contains")
    assert float(change) == pytest.approx((q3 - q2) / q2 * 100)
    top = max(totals["Q3"], key=totals["Q3"].get)
    assert _expected("top-region", "answer_contains") == [str(totals["Q3"][top])]
    (pattern,) = _expected("top-region", "answer_matches")
    assert re.search(pattern, top) and not any(
        re.search(pattern, r) for r in totals["Q3"] if r != top)


def _correct_client(answers: dict[str, str]) -> StubChatClient:
    """Calls run_python once, then answers with ``answers[key]`` for the task holding
    ``key``."""
    def step(messages):
        if any(c.type == "function_result" for m in messages for c in m.contents):
            task = " ".join(m.text or "" for m in messages if m.role == "user")
            return text(next(a for k, a in answers.items() if k in task))
        return tool_call("run_python", {"code": "print('checked')"})
    return StubChatClient([step])


ANSWERS = {"percent change": "+12.50% (total revenue 800 -> 900).",
           "highest Q3 revenue": "East, with 382."}


def test_example_cases_pass_for_a_correct_answer(tmp_path, offline_run):
    report = test_profile(EXAMPLE, root_dir=tmp_path / "r", _client=_correct_client(ANSWERS))
    assert [c.name for c in report.cases] == list(CASES)
    assert report.exit_code == 0, report.format()


def test_example_cases_fail_for_a_wrong_answer(tmp_path, offline_run):
    wrong = {k: "About 10%, north." for k in ANSWERS}
    report = test_profile(EXAMPLE, root_dir=tmp_path / "r", _client=_correct_client(wrong))
    assert report.exit_code == 1, report.format()


def test_example_lock_unaffected_by_tests_folder(shipped_backend):
    # A test case or a fixture is not part of the agent, so adding them is not drift.
    assert (EXAMPLE / "tests").is_dir() and FIXTURE.is_file()
    report = check_profile(EXAMPLE, static=True)
    assert report.has_drift is False, report.format(str(EXAMPLE))
    full = check_profile(EXAMPLE)
    assert full.has_drift is False, full.format(str(EXAMPLE))


def test_guide_mentions_sheath_test():
    guide = GUIDE.read_text(encoding="utf-8")
    for term in ("sheath test", "--json", "--model", "-j", "test_profile", "atest_profile",
                 "ProfileTestReport", "timeout_s", "sheath schema --test",
                 "sheath lock --check --static", *CHECK_KINDS):
        assert term in guide, term


def _section_title(heading: str) -> str:
    return re.sub(r"^\d+\.\s+", "", heading)


def test_no_cases_message_names_a_guide_section(tmp_path, offline_run, capsys):
    d = tmp_path / "prof"
    assert run_cli(["init", str(d)]) == 0
    capsys.readouterr()
    assert run_cli(["test", str(d)], client=StubChatClient([text("x")])) == 1
    out = capsys.readouterr().out
    found = re.search(r'section (\d+), "([^"]+)", of docs/customizing\.md', out)
    assert found, out
    number, title = found.groups()
    headings = re.findall(r"^## (.+)$", GUIDE.read_text(encoding="utf-8"), re.M)
    assert f"{number}. {title}" in headings


def test_guide_contents_and_readme_link_the_test_section():
    guide = GUIDE.read_text(encoding="utf-8")
    assert "## 12. Testing a profile: sheath test" in guide
    assert "(#12-testing-a-profile-sheath-test)" in guide
    assert "Still coming" not in guide
    assert "docs/customizing.md#12-testing-a-profile-sheath-test" in README.read_text(
        encoding="utf-8")


def test_template_and_example_agents_md_identical():
    assert TEMPLATE_AGENTS.read_text(encoding="utf-8") == (EXAMPLE / "AGENTS.md").read_text(
        encoding="utf-8")


def test_agents_md_loop_runs_sheath_test_between_validate_and_lock():
    text_ = TEMPLATE_AGENTS.read_text(encoding="utf-8")
    loop = text_[text_.index("## The loop"):text_.index("## Rules")]
    validate, test, diff = (loop.index(s) for s in (
        "`sheath validate <dir>`", "`sheath test <dir>`", "`sheath lock --diff <dir>`"))
    assert validate < test < diff
    assert "tests/<name>.toml" in text_


def test_init_writes_no_tests_folder(tmp_path):
    # A case needs a real check; an empty or placeholder one would fail on a fresh profile.
    d = tmp_path / "p"
    assert run_cli(["init", str(d)]) == 0
    assert not (d / "tests").exists()


@pytest.mark.parametrize("path", [GUIDE, README, REPO / "CHANGELOG.md",
                                  REPO / "docs" / "ROADMAP.md", TEMPLATE_AGENTS,
                                  EXAMPLE / "AGENTS.md", FIXTURE,
                                  *(EXAMPLE / "tests" / f"{n}.toml" for n in CASES)],
                         ids=lambda p: p.relative_to(REPO).as_posix())
def test_docs_name_no_vendor(path):
    assert not VENDOR.search(path.read_text(encoding="utf-8"))


def test_agents_md_sample_case_names_no_real_fixture():
    # The sample is hypothetical: a file it names in the example would contradict its figure.
    body = TEMPLATE_AGENTS.read_text(encoding="utf-8")
    named = re.findall(r'inputs = \["([^"]+)"\]', body)
    assert named
    assert not any((EXAMPLE / path).exists() for path in named)
