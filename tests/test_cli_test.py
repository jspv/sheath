"""The ``sheath test`` subcommand."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sheath.cli import run_cli
from sheath.testing import RecordingChatClient, StubChatClient, text


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def _profile(tmp_path: Path, cases: dict[str, str] | None = None) -> Path:
    d = tmp_path / "prof"
    assert run_cli(["init", str(d)]) == 0
    for name, body in (cases or {}).items():
        (d / "tests").mkdir(exist_ok=True)
        (d / "tests" / f"{name}.toml").write_text(body)
    return d


def _case(task: str, contains: str) -> str:
    return f'task = "{task}"\n\n[[check]]\nanswer_contains = "{contains}"\n'


def _test(d: Path, *args: str, client=None) -> int:
    return run_cli(["test", str(d), *args], client=client or StubChatClient([text("42 files")]))


def test_cli_test_passes(tmp_path, capsys):
    d = _profile(tmp_path, {"count": _case("count", "42")})
    capsys.readouterr()
    assert _test(d) == 0
    out = capsys.readouterr().out
    assert "PASS count" in out
    assert "1 passed, 0 failed, 0 errors" in out


def test_cli_test_failed_check_exit_1(tmp_path, capsys):
    d = _profile(tmp_path, {"count": _case("count", "nope")})
    capsys.readouterr()
    assert _test(d) == 1
    out = capsys.readouterr().out
    assert "FAIL count" in out and "0 passed, 1 failed, 0 errors" in out


def test_cli_test_run_error_exit_2(tmp_path, capsys):
    d = _profile(tmp_path, {"count": _case("count", "42")})

    class Slow(StubChatClient):
        def _inner_get_response(self, *, messages, stream, options, **kwargs):
            async def boom():
                raise RuntimeError("model down")
            return boom()

    capsys.readouterr()
    assert _test(d, client=Slow([text("x")])) == 2
    assert "ERROR count" in capsys.readouterr().out


def test_cli_test_selects_cases(tmp_path, capsys):
    d = _profile(tmp_path, {"a": _case("a", "42"), "b": _case("b", "42")})
    capsys.readouterr()
    assert _test(d, "b") == 0
    out = capsys.readouterr().out
    assert "PASS b" in out and "PASS a" not in out


def test_cli_test_unknown_case(tmp_path, capsys):
    d = _profile(tmp_path, {"a": _case("a", "42"), "b": _case("b", "42")})
    capsys.readouterr()
    client = RecordingChatClient([text("x")])
    assert _test(d, "nope", client=client) == 1
    cap = capsys.readouterr()
    assert "error:" in cap.out and "a" in cap.out and "b" in cap.out
    assert "Traceback" not in cap.err
    assert client.requests == []


def test_cli_test_bad_case_file(tmp_path, capsys):
    d = _profile(tmp_path, {"bad": 'task = "x"\n'})
    capsys.readouterr()
    assert _test(d) == 1
    cap = capsys.readouterr()
    assert "error:" in cap.out and "bad" in cap.out
    assert "Traceback" not in cap.err


def test_cli_test_json(tmp_path, capsys):
    d = _profile(tmp_path, {"count": _case("count", "42")})
    capsys.readouterr()
    assert _test(d, "--json") == 0
    cap = capsys.readouterr()
    doc = json.loads(cap.out)
    assert doc["exit_code"] == 0 and doc["profile"] == str(d)
    assert [c["name"] for c in doc["cases"]] == ["count"]


def test_cli_test_no_cases(tmp_path, capsys):
    d = _profile(tmp_path)
    capsys.readouterr()
    assert _test(d) == 1
    out = capsys.readouterr().out
    assert "tests/<name>.toml" in out and "customizing.md" in out


def test_cli_test_prints_drift_once(tmp_path, capsys):
    d = _profile(tmp_path, {"count": _case("count", "42")})
    assert run_cli(["lock", str(d)]) == 0
    (d / "instructions.md").write_text("Changed rules.\n")
    capsys.readouterr()
    assert _test(d) == 0
    cap = capsys.readouterr()
    assert cap.out.count("instructions") >= 1
    marker = "differs from"
    assert (cap.out + cap.err).count(marker) == 1


def test_cli_test_model_override_is_reported(tmp_path, capsys):
    d = _profile(tmp_path, {"count": _case("count", "42")})
    capsys.readouterr()
    assert _test(d, "--model", "other-model") == 0
    assert "model overridden: other-model" in capsys.readouterr().out


def test_cli_test_jobs(tmp_path, capsys):
    d = _profile(tmp_path, {"a": _case("a", "42"), "b": _case("b", "42")})
    capsys.readouterr()
    assert _test(d, "-j", "2") == 0
    assert "2 passed" in capsys.readouterr().out


def test_cli_test_notices_go_to_stderr(tmp_path, capsys):
    d = _profile(tmp_path, {"count": _case("count", "42")})
    with (d / "sheath.toml").open("a") as f:
        f.write('\n[sandbox]\nbackend = "local"\n')
    capsys.readouterr()
    _test(d)
    cap = capsys.readouterr()
    assert "notice: " in cap.err and "notice: " not in cap.out


def test_cli_test_verbose_prints_status_on_stderr_without_repeating_drift(tmp_path, capsys):
    d = _profile(tmp_path, {"count": _case("count", "42")})
    assert run_cli(["lock", str(d)]) == 0
    (d / "instructions.md").write_text("Changed rules.\n")
    capsys.readouterr()
    assert _test(d, "-v") == 0
    cap = capsys.readouterr()
    assert (cap.out + cap.err).count("differs from") == 1


def _json_error(capsys, d, *args, client=None):
    capsys.readouterr()
    assert _test(d, "--json", *args, client=client) == 1
    cap = capsys.readouterr()
    doc = json.loads(cap.out)   # stdout is exactly one JSON document
    assert doc["exit_code"] == 1 and doc["profile"] == str(d)
    assert "error:" in cap.err and "error:" not in cap.out
    return doc["errors"], cap


def test_cli_test_json_no_cases(tmp_path, capsys):
    errors, _ = _json_error(capsys, _profile(tmp_path))
    assert len(errors) == 1 and "tests/<name>.toml" in errors[0]["message"]


def test_cli_test_json_bad_case_file(tmp_path, capsys):
    errors, _ = _json_error(capsys, _profile(tmp_path, {"bad": 'task = "x"\n'}))
    assert errors and all(set(e) == {"file", "key", "message", "fix"} for e in errors)
    assert "bad" in errors[0]["file"] and errors[0]["fix"]


def test_cli_test_json_unknown_case(tmp_path, capsys):
    d = _profile(tmp_path, {"a": _case("a", "42"), "b": _case("b", "42")})
    errors, _ = _json_error(capsys, d, "nope")
    text_ = json.dumps(errors)
    assert "nope" in text_ and "a" in text_ and "b" in text_


def test_cli_test_json_build_time_value_error(tmp_path, capsys):
    d = _profile(tmp_path, {"a": _case("a", "42")})
    errors, cap = _json_error(capsys, d, "-j", "0")
    assert errors == [{"message": errors[0]["message"]}] and "jobs" in errors[0]["message"]
    assert "1 error(s)" in cap.err


def _usage_args(d: Path) -> list[list[str]]:
    return [[str(d), "-j", "abc"], [str(d), "--bogus"], []]


@pytest.mark.parametrize("which", ["bad-jobs", "unknown-flag", "no-dir"])
def test_cli_test_json_usage_error_is_one_json_document(tmp_path, capsys, which):
    d = _profile(tmp_path, {"a": _case("a", "42")})
    args = dict(zip(["bad-jobs", "unknown-flag", "no-dir"], _usage_args(d)))[which]
    capsys.readouterr()
    code = run_cli(["test", *args, "--json"], client=StubChatClient([text("42")]))
    cap = capsys.readouterr()
    assert code == 1, cap
    doc = json.loads(cap.out)   # stdout is exactly one JSON document
    assert doc["exit_code"] == 1 and doc["errors"] and "message" in doc["errors"][0]
    assert "error:" in cap.err and "error:" not in cap.out


@pytest.mark.parametrize("which", ["bad-jobs", "unknown-flag", "no-dir"])
def test_cli_test_usage_error_exits_1(tmp_path, capsys, which):
    d = _profile(tmp_path, {"a": _case("a", "42")})
    args = dict(zip(["bad-jobs", "unknown-flag", "no-dir"], _usage_args(d)))[which]
    capsys.readouterr()
    code = run_cli(["test", *args], client=StubChatClient([text("42")]))
    cap = capsys.readouterr()
    assert code == 1, cap
    assert any(line.startswith("error: ") for line in cap.out.splitlines()), cap


def test_cli_test_help_still_exits_0(capsys):
    with pytest.raises(SystemExit) as exc:
        run_cli(["test", "--help"])
    assert exc.value.code == 0
    assert "sheath test" in capsys.readouterr().out
