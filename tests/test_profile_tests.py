"""Test cases for a profile: loading tests/<name>.toml and evaluating checks."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from sheath.profile_tables import Problem
from sheath.profile_tests import (CHECK_KINDS, Check, CheckResult, RunRecord, evaluate,
                                  load_cases)
from sheath.profiles import ProfileError

SAMPLE = '''
task = "Total EU revenue for 2024, in EUR."
inputs = ["fixtures/sales.csv"]
timeout_s = 600

[[check]]
answer_contains = "EUR"

[[check]]
answer_matches = "\\\\d[\\\\d,]*"

[[check]]
tool_called = "run_python"

[[check]]
file_exists = "out/summary.json"
'''


def _profile(tmp_path: Path, cases: dict[str, str], files: dict[str, str] | None = None) -> Path:
    root = tmp_path / "profile"
    (root / "tests").mkdir(parents=True)
    (root / "sheath.toml").write_text('format = 1\n[agent]\nname = "a"\n[model]\nname = "m"\n')
    for name, text in cases.items():
        (root / "tests" / f"{name}.toml").write_text(textwrap.dedent(text))
    for rel, text in (files or {}).items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def _problems(root: Path, names=None) -> tuple[Problem, ...]:
    with pytest.raises(ProfileError) as e:
        load_cases(root, names)
    return e.value.problems


MIN = 'task = "t"\n[[check]]\nanswer_contains = "x"\n'


def test_loads_a_case(tmp_path):
    root = _profile(tmp_path, {"eu-revenue": SAMPLE}, {"fixtures/sales.csv": "a,b\n"})
    (case,) = load_cases(root)
    assert case.name == "eu-revenue" and case.file == "tests/eu-revenue.toml"
    assert case.task.startswith("Total EU") and case.timeout_s == 600
    assert [c.kind for c in case.checks] == ["answer_contains", "answer_matches", "tool_called",
                                             "file_exists"]
    assert case.checks[0] == Check("answer_contains", "EUR")
    (inp,) = case.inputs
    assert inp == (root / "fixtures/sales.csv").resolve()


def test_defaults(tmp_path):
    (case,) = load_cases(_profile(tmp_path, {"c": MIN}))
    assert case.inputs == () and case.timeout_s == 600


def test_every_problem_is_reported(tmp_path):
    root = _profile(tmp_path, {"x": '''
        extra = 1
        timeout_s = 0
        [[check]]
        nope = "a"
        [[check]]
        answer_contains = "a"
        tool_called = "b"
        '''})
    problems = _problems(root)
    assert all(p.file == "tests/x.toml" and p.key for p in problems)
    keys = {p.key for p in problems}
    assert {"task", "extra", "timeout_s", "check[0].nope", "check[1]"} <= keys
    root2 = _profile(tmp_path / "b", {"x": 'task = "t"\n'})
    assert {p.key for p in _problems(root2)} == {"check"}


def test_unknown_check_type_names_the_valid_ones(tmp_path):
    (p,) = _problems(_profile(tmp_path, {"x": 'task = "t"\n[[check]]\nanswer_is = "a"\n'}))
    assert p.key == "check[0].answer_is"
    assert all(kind in p.fix for kind in CHECK_KINDS) and len(CHECK_KINDS) == 7


def test_bad_regex_is_a_load_error(tmp_path):
    (p,) = _problems(_profile(tmp_path, {"x": 'task = "t"\n[[check]]\nanswer_matches = "("\n'}))
    assert p.key == "check[0].answer_matches" and p.file == "tests/x.toml"


def test_input_outside_the_folder_is_refused(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("s")
    root = _profile(tmp_path, {"x": f'task = "t"\ninputs = ["../x", "{secret}", "link"]\n'
                                    '[[check]]\nanswer_contains = "x"\n'})
    (root / "link").symlink_to(secret)
    problems = _problems(root)
    assert sorted(p.key for p in problems) == ["inputs[0]", "inputs[1]", "inputs[2]"]
    assert all("not read" in p.message for p in problems)


def test_missing_input_is_an_error(tmp_path):
    root = _profile(tmp_path, {"x": 'task = "t"\ninputs = ["nope.csv"]\n'
                                    '[[check]]\nanswer_contains = "x"\n'})
    (p,) = _problems(root)
    assert p.key == "inputs[0]" and "does not exist" in p.message


@pytest.mark.parametrize("path", ["../x", "/etc/passwd", "a/../../x"])
def test_file_exists_outside_the_workspace_is_refused(tmp_path, path):
    root = _profile(tmp_path, {"x": f'task = "t"\n[[check]]\nfile_exists = "{path}"\n'})
    (p,) = _problems(root)
    assert p.key == "check[0].file_exists" and p.file == "tests/x.toml"


def test_handle_kind_must_be_known(tmp_path):
    (p,) = _problems(_profile(tmp_path, {"x": 'task = "t"\n[[check]]\nhandle_kind = "xml"\n'}))
    assert p.key == "check[0].handle_kind" and "json" in p.message


def test_select_cases_by_name(tmp_path):
    root = _profile(tmp_path, {"b": MIN, "a": MIN, "c": MIN})
    assert [c.name for c in load_cases(root)] == ["a", "b", "c"]
    assert [c.name for c in load_cases(root, ["c", "a"])] == ["a", "c"]


def test_unknown_case_name_lists_the_known_ones(tmp_path):
    root = _profile(tmp_path, {"b": MIN, "a": MIN})
    (p,) = _problems(root, ["zzz"])
    assert "zzz" in p.message and "a, b" in p.fix


def test_no_tests_folder_is_no_cases(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    assert load_cases(root) == ()


def test_a_broken_case_does_not_hide_the_others(tmp_path):
    root = _profile(tmp_path, {"a": 'task = 3\n', "b": 'task = "t"\n'})
    assert {p.file for p in _problems(root)} == {"tests/a.toml", "tests/b.toml"}


# --- evaluate --------------------------------------------------------------------------------

def _run(**kw) -> RunRecord:
    base = dict(final_text="Revenue is 1,234 EUR", tools_used=(), handle_kinds=(),
                workspace=None, error=None)
    return RunRecord(**{**base, **kw})


def test_answer_contains():
    ok = evaluate(Check("answer_contains", "EUR"), _run())
    assert ok.passed and "EUR" in ok.detail
    assert not evaluate(Check("answer_contains", "eur"), _run()).passed   # case-sensitive
    bad = evaluate(Check("answer_contains", "USD"), _run())
    assert not bad.passed and "USD" in bad.detail and "Revenue is" in bad.detail
    assert evaluate(Check("answer_contains", "a.c"), _run(final_text="a.c")).passed
    assert not evaluate(Check("answer_contains", "a.c"), _run(final_text="abc")).passed


def test_answer_not_contains():
    assert evaluate(Check("answer_not_contains", "USD"), _run()).passed
    bad = evaluate(Check("answer_not_contains", "EUR"), _run())
    assert not bad.passed and "EUR" in bad.detail


def test_answer_matches():
    ok = evaluate(Check("answer_matches", r"\d,\d+"), _run())
    assert ok.passed and "1,234" in ok.detail
    bad = evaluate(Check("answer_matches", r"^EUR"), _run())
    assert not bad.passed and "^EUR" in bad.detail and "Revenue" in bad.detail


def test_tool_called_matches_top_agent_or_any_role():
    run = _run(tools_used=((None, "run_python"), ("reader", "fetch_url")))
    top = evaluate(Check("tool_called", "run_python"), run)
    assert top.passed and "top agent" in top.detail
    role = evaluate(Check("tool_called", "fetch_url"), run)
    assert role.passed and "reader" in role.detail
    bad = evaluate(Check("tool_called", "search"), run)
    assert not bad.passed and "search" in bad.detail and "run_python" in bad.detail


def test_tool_not_called():
    run = _run(tools_used=(("reader", "fetch_url"),))
    assert evaluate(Check("tool_not_called", "run_python"), run).passed
    bad = evaluate(Check("tool_not_called", "fetch_url"), run)
    assert not bad.passed and "reader" in bad.detail


def test_file_exists(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out/a.json").write_text("{}")
    run = _run(workspace=tmp_path)
    ok = evaluate(Check("file_exists", "out/a.json"), run)
    assert ok.passed and "out/a.json" in ok.detail
    bad = evaluate(Check("file_exists", "out/b.json"), run)
    assert not bad.passed and "out/b.json" in bad.detail


def test_file_exists_symlink_out_of_the_workspace_fails(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "link").symlink_to(outside)
    res = evaluate(Check("file_exists", "link"), _run(workspace=ws))
    assert not res.passed and "outside the workspace" in res.detail


def test_evaluate_with_no_workspace_fails_file_exists():
    res = evaluate(Check("file_exists", "a"), _run(workspace=None))
    assert isinstance(res, CheckResult) and not res.passed and "workspace" in res.detail


def test_handle_kind():
    run = _run(handle_kinds=("json", "text", "json"))
    assert evaluate(Check("handle_kind", "json"), run).passed
    bad = evaluate(Check("handle_kind", "dataframe"), run)
    assert not bad.passed and "dataframe" in bad.detail and "json" in bad.detail
    assert not evaluate(Check("handle_kind", "text"), _run()).passed


# --- inputs that would show the model the profile's own files -----------------------------------

PROFILE_FILES = {".env": "TOKEN=s\n", "sheath.lock": "{}\n", "fixtures/a.csv": "a\n",
                 ".sheath/sessions/old/x.txt": "old\n"}


@pytest.mark.parametrize("raw", [".", "./", ".env", "fixtures/../.env", "sheath.lock",
                                 "./sheath.lock", ".sheath", ".sheath/sessions/old/x.txt"])
def test_an_input_that_exposes_the_profile_is_refused(tmp_path, raw):
    root = _profile(tmp_path, {"x": f'task = "t"\ninputs = ["{raw}"]\n'
                                    '[[check]]\nanswer_contains = "x"\n'}, PROFILE_FILES)
    (p,) = _problems(root)
    assert p.file == "tests/x.toml" and p.key == "inputs[0]"
    assert p.fix, p


@pytest.mark.parametrize("raw", [".", "./", ".env", "sheath.lock", ".sheath"])
def test_the_refusal_names_the_fixtures(tmp_path, raw):
    root = _profile(tmp_path, {"x": f'task = "t"\ninputs = ["{raw}"]\n'
                                    '[[check]]\nanswer_contains = "x"\n'}, PROFILE_FILES)
    (p,) = _problems(root)
    assert "name the fixture files, or a fixtures folder" in p.fix
    assert "not read" in p.message


def test_a_link_to_the_env_file_is_refused(tmp_path):
    root = _profile(tmp_path, {"x": 'task = "t"\ninputs = ["data.csv"]\n'
                                    '[[check]]\nanswer_contains = "x"\n'}, PROFILE_FILES)
    (root / "data.csv").symlink_to(root / ".env")
    (p,) = _problems(root)
    assert p.key == "inputs[0]" and ".env" in p.message


def test_a_fixtures_folder_is_still_an_input(tmp_path):
    root = _profile(tmp_path, {"x": 'task = "t"\ninputs = ["fixtures", "fixtures/a.csv"]\n'
                                    '[[check]]\nanswer_contains = "x"\n'}, PROFILE_FILES)
    (case,) = load_cases(root)
    assert case.inputs == ((root / "fixtures").resolve(), (root / "fixtures/a.csv").resolve())


def test_timeout_s_doc_says_what_is_not_counted():
    from sheath.profile_schema import case_schema

    assert case_schema()["properties"]["timeout_s"]["description"] == (
        "Seconds the model run may take (building the agent, starting MCP servers and staging "
        "inputs are not counted); a positive number.")
