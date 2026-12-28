"""test_profile: each case of a profile runs in its own conversation and is judged by its checks.

Offline: every agent answers through a scripted client, with the local sandbox."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from agent_framework import ChatResponse, Message

import profile_helpers
from profile_helpers import write_profile
from sheath import atest_profile, lock_profile, test_profile
from sheath.lock_runtime import DRIFT_HEADER
from sheath.profile_tests import CaseResult, ProfileTestReport
from sheath.testing import StubChatClient, record_request, text, tool_call

BASE = """\
format = 1
[agent]
name = "t"
[model]
name = "m1"
"""
FACTORY_BASE = BASE.replace('name = "m1"\n', 'name = "m1"\nprovider = "factory"\n'
                            'client_factory = "profile_helpers:recording_client_factory"\n')
HELPER = 'description = "Helps"\n'


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Run from an empty folder (no ./.env), with local code execution and no search key."""
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    profile_helpers.BUILT_CLIENTS.clear()


def _case(task: str, *checks: str, inputs: tuple[str, ...] = (), timeout_s: float | None = None
          ) -> str:
    lines = [f"task = {json.dumps(task)}"]
    if inputs:
        lines.append(f"inputs = {json.dumps(list(inputs))}")
    if timeout_s is not None:
        lines.append(f"timeout_s = {timeout_s}")
    for check in checks:
        lines += ["", "[[check]]", check]
    return "\n".join(lines) + "\n"


def _profile(tmp_path, cases: dict[str, str], *, toml: str = BASE,
             files: dict[str, str] | None = None) -> Path:
    return write_profile(tmp_path, toml, {
        "instructions.md": "Be brief.\n",
        **{f"tests/{name}.toml": body for name, body in cases.items()},
        **(files or {})})


class ByTask(StubChatClient):
    """Answers each conversation by its task: ``scripts[key]`` are the steps for the
    conversation whose user message holds ``key``, one per model turn. A step is Content (or a
    list of it), an exception to raise, or an async function returning Content."""

    def __init__(self, scripts: dict[str, list]) -> None:
        super().__init__([text("unused")])
        self.scripts = scripts
        self.turns: dict[str, int] = {}
        self.requests: dict[str, list] = {}

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        users = [m.text or "" for m in messages if m.role == "user"]
        key = next(k for k in self.scripts if any(k in u for u in users))
        self.requests.setdefault(key, []).append(record_request(messages, options))
        turn = self.turns.get(key, 0)
        self.turns[key] = turn + 1
        steps = self.scripts[key]
        step = steps[min(turn, len(steps) - 1)]

        async def respond() -> ChatResponse:
            got = step
            if isinstance(got, BaseException):
                raise got
            if callable(got):
                got = await got()
            contents = list(got) if isinstance(got, (list, tuple)) else [got]
            return ChatResponse(messages=Message(role="assistant", contents=contents))

        return respond()


def _start(name: str):
    return tool_call("background_agents_start_task",
                     {"agent_name": name, "input": "go", "description": name}, "s1")


def _wait():
    return tool_call("background_agents_wait_for_first_completion", {"task_ids": [1]}, "w1")


# --- one case ------------------------------------------------------------------------------------

def test_a_passing_case(tmp_path):
    d = _profile(tmp_path, {"count": _case("count the files", 'answer_contains = "42"',
                                           'tool_called = "list_files"')})
    client = ByTask({"count": [tool_call("list_files", {}, "l1"), text("There are 42.")]})
    report = test_profile(d, client=client, root_dir=tmp_path / "ws")
    assert isinstance(report, ProfileTestReport)
    (case,) = report.cases
    assert isinstance(case, CaseResult)
    assert case.name == "count"
    assert case.error is None, case.error
    assert all(c.passed for c in case.checks), case.checks
    assert case.passed
    assert report.exit_code == 0
    assert (None, "list_files") in case.tools_used
    assert case.final_text == "There are 42."
    assert case.workspace is not None and case.workspace.is_dir()
    assert case.workspace.parent == tmp_path / "ws" / ".sheath" / "sessions"
    assert case.seconds >= 0


def test_inputs_are_staged(tmp_path):
    d = _profile(tmp_path, {"read": _case("read the input", 'answer_contains = "a,b"',
                                          inputs=("fixtures/sales.csv", "fixtures/tree"))},
                 files={"fixtures/sales.csv": "a,b\n1,2\n", "fixtures/tree/x.txt": "hi\n"})
    seen: list[str] = []

    async def echo_result():
        return text(seen[-1] if seen else "")

    class Echo(ByTask):
        def _inner_get_response(self, *, messages, stream, options, **kwargs):
            for m in messages:
                for c in m.contents:
                    if c.type == "function_result":
                        seen.append(str(c.result))
            return super()._inner_get_response(messages=messages, stream=stream,
                                               options=options, **kwargs)

    path = "inputs/sales.csv/sales.csv"
    client = Echo({"read": [tool_call("read_file", {"path": path}, "r1"), echo_result]})
    report = test_profile(d, client=client, root_dir=tmp_path / "ws")
    (case,) = report.cases
    assert case.error is None, case.error
    first = client.requests["read"][0]
    sent = first.instructions + "\n".join(m.text or "" for m in first.messages)
    assert path in sent                       # the file input is named to the model
    assert "inputs/tree/" in sent             # the tree is announced by the session
    assert case.passed, case.checks           # read_file on it worked: the answer echoes it
    assert (case.workspace / path).read_text() == "a,b\n1,2\n"
    assert (case.workspace / "inputs/tree/x.txt").read_text() == "hi\n"


def test_inputs_with_the_same_name_get_distinct_ids(tmp_path):
    d = _profile(tmp_path, {"two": _case("two inputs", 'answer_contains = "ok"',
                                         inputs=("a/data.csv", "b/data.csv"))},
                 files={"a/data.csv": "one\n", "b/data.csv": "two\n"})
    report = test_profile(d, client=ByTask({"two": [text("ok")]}), root_dir=tmp_path / "ws")
    (case,) = report.cases
    assert case.error is None, case.error
    assert (case.workspace / "inputs/data.csv/data.csv").read_text() == "one\n"
    assert (case.workspace / "inputs/data-2.csv/data-2.csv").read_text() == "two\n"


def test_a_failed_check_gives_exit_1(tmp_path):
    d = _profile(tmp_path, {"miss": _case("say hi", 'answer_contains = "bye"',
                                          'tool_not_called = "run_python"')})
    report = test_profile(d, client=ByTask({"say hi": [text("hi")]}), root_dir=tmp_path / "ws")
    (case,) = report.cases
    assert case.error is None
    assert not case.passed
    assert [c.passed for c in case.checks] == [False, True]
    assert report.exit_code == 1


def test_a_run_error_gives_exit_2_and_other_cases_still_run(tmp_path):
    d = _profile(tmp_path, {
        "a_boom": _case("explode now", 'answer_contains = "x"'),
        "b_fine": _case("be fine", 'answer_contains = "fine"'),
        "c_miss": _case("miss it", 'answer_contains = "never"')})
    client = ByTask({"explode": [RuntimeError("the model is down")],
                     "be fine": [text("all fine")], "miss it": [text("nope")]})
    report = test_profile(d, client=client, root_dir=tmp_path / "ws")
    boom, fine, miss = report.cases
    assert [c.name for c in report.cases] == ["a_boom", "b_fine", "c_miss"]
    assert boom.error is not None and "the model is down" in boom.error
    assert not boom.passed
    assert boom.workspace is not None and boom.workspace.is_dir()
    assert fine.passed and fine.error is None
    assert not miss.passed and miss.error is None
    assert report.exit_code == 2          # 2 wins over the failed check's 1


def test_an_exception_is_a_run_error_for_that_case_only(tmp_path):
    """A failure outside the ask (building a role's client) is that case's error only."""
    d = _profile(tmp_path, {"a_first": _case("first", 'answer_contains = "ok"'),
                            "b_second": _case("second", 'answer_contains = "ok"')},
                 files={"agents/helper.toml": HELPER})
    built: list[str] = []

    def factory(model: str):
        built.append(model)
        if len(built) == 1:
            raise RuntimeError("no client today")
        return StubChatClient([text("r")])

    client = ByTask({"first": [text("ok")], "second": [text("ok")]})
    report = test_profile(d, client=client, client_factory=factory, root_dir=tmp_path / "ws")
    first, second = report.cases
    assert first.error is not None and "no client today" in first.error
    assert not first.passed
    assert second.passed, (second.error, second.checks)
    assert report.exit_code == 2


def test_an_exception_text_is_redacted(tmp_path, monkeypatch):
    """A profile's declared secrets never reach the report through an exception's text."""
    monkeypatch.setenv("SHEATH_TEST_SECRET", "s3cr3t-value")
    toml = BASE + textwrap.dedent("""\
        [mcp.remote]
        url = "https://mcp.example.test/mcp"
        headers = { Authorization = { env = "SHEATH_TEST_SECRET" } }
        """)
    d = _profile(tmp_path, {"leak": _case("leak", 'answer_contains = "ok"')}, toml=toml)

    import sheath.profile_tests as runner

    async def boom(*args, **kwargs):
        raise RuntimeError("request to https://mcp.example.test failed: s3cr3t-value")

    monkeypatch.setattr(runner, "_open", boom)
    report = test_profile(d, client=ByTask({"leak": [text("ok")]}), root_dir=tmp_path / "ws")
    (case,) = report.cases
    assert case.error is not None and "failed" in case.error
    assert "s3cr3t-value" not in case.error
    assert "s3cr3t-value" not in report.format()


def test_timeout_is_a_run_error(tmp_path):
    d = _profile(tmp_path, {"slow": _case("go slow", 'answer_contains = "late"',
                                          timeout_s=0.1)})

    async def slow():
        await asyncio.sleep(5)
        return text("late")

    report = test_profile(d, client=ByTask({"go slow": [slow]}), root_dir=tmp_path / "ws")
    (case,) = report.cases
    assert case.error is not None
    assert "timeout_s" in case.error and "0.1" in case.error
    assert case.workspace is not None and case.workspace.is_dir()
    assert not case.passed
    assert report.exit_code == 2
    assert case.seconds < 5


def test_role_tool_calls_are_recorded(tmp_path):
    d = _profile(tmp_path, {"delegate": _case("delegate it", 'tool_called = "list_files"')},
                 files={"agents/helper.toml": HELPER})

    def factory(model: str):
        return StubChatClient([tool_call("list_files", {}, "r1"), text("role done")])

    client = ByTask({"delegate": [_start("helper"), _wait(), text("ok")]})
    report = test_profile(d, client=client, client_factory=factory, root_dir=tmp_path / "ws")
    (case,) = report.cases
    assert case.error is None, case.error
    assert ("helper", "list_files") in case.tools_used
    assert (None, "background_agents_start_task") in case.tools_used
    assert (None, "list_files") not in case.tools_used
    assert case.passed


# --- the lock check -----------------------------------------------------------------------------

def test_drift_is_reported_not_failed(tmp_path):
    d = _profile(tmp_path, {"hi": _case("say hi", 'answer_contains = "hi"')})
    lock_profile(d)
    (d / "instructions.md").write_text("Be brief.\nAnd polite.\n", encoding="utf-8")
    report = test_profile(d, client=ByTask({"say hi": [text("hi")]}),
                          root_dir=tmp_path / "ws")
    (case,) = report.cases
    assert case.drift is not None
    assert case.drift.startswith(DRIFT_HEADER)
    assert "prompt" in case.drift
    assert case.error is None
    assert all(c.passed for c in case.checks)
    assert case.passed
    assert report.exit_code == 0


def _host_recorder(seen: list[tuple[str, str]], who: str):
    """A host's own function middleware: records ``(who, tool)`` and calls on."""
    from agent_framework import FunctionMiddleware

    class HostRecorder(FunctionMiddleware):
        async def process(self, context, call_next):
            seen.append((who, str(context.function.name)))
            await call_next()

    return HostRecorder()


def test_the_recorder_is_not_a_host_addition(tmp_path):
    """The runner's recorder is never named on the not-locked line, and the host's own
    middleware (the top agent's agent_kwargs middleware and its subagent_middleware) still runs
    beside it: wrapped, not replaced."""
    d = _profile(tmp_path, {"delegate": _case("delegate it", 'tool_called = "list_files"')},
                 files={"agents/helper.toml": HELPER})
    lock_profile(d)
    paths: list[str] = []
    seen: list[tuple[str, str]] = []

    def host_subagent_middleware(path: str):
        paths.append(path)
        return [_host_recorder(seen, f"host role {path}")]

    def factory(model: str):
        return StubChatClient([tool_call("list_files", {}, "r1"), text("role done")])

    client = ByTask({"delegate": [_start("helper"), _wait(), text("ok")]})
    report = test_profile(d, client=client, client_factory=factory,
                          subagent_middleware=host_subagent_middleware,
                          agent_kwargs={"middleware": [_host_recorder(seen, "host top")]},
                          root_dir=tmp_path / "ws")
    (case,) = report.cases
    assert case.error is None, case.error
    assert case.drift == "not locked: middleware, subagent_middleware, client, client_factory"
    assert paths == ["helper"]
    # The host's two middlewares saw the calls...
    assert ("host role helper", "list_files") in seen
    assert ("host top", "background_agents_start_task") in seen
    # ...and so did the runner's recorder.
    assert ("helper", "list_files") in case.tools_used
    assert (None, "background_agents_start_task") in case.tools_used


def test_the_recorder_alone_adds_nothing_to_the_lock_report(tmp_path):
    d = _profile(tmp_path, {"hi": _case("say hi", 'answer_contains = "ok"')},
                 toml=FACTORY_BASE, files={"agents/helper.toml": HELPER})
    lock_profile(d)
    report = test_profile(d, root_dir=tmp_path / "ws")
    (case,) = report.cases
    assert case.error is None, case.error
    assert case.drift is None
    assert case.passed


def test_model_override(tmp_path):
    d = _profile(tmp_path, {"hi": _case("say hi", 'answer_contains = "ok"')},
                 toml=FACTORY_BASE, files={"agents/helper.toml": HELPER})
    lock_profile(d)
    profile_helpers.BUILT_CLIENTS.clear()
    report = test_profile(d, model="m2", root_dir=tmp_path / "ws")
    (case,) = report.cases
    assert case.error is None, case.error
    by_model = {c.built_for: c for c in profile_helpers.BUILT_CLIENTS}
    assert set(by_model) == {"m1", "m2"}          # the role keeps the profile's model
    assert by_model["m2"].requests                 # the top agent's requests go to m2
    assert not by_model["m1"].requests
    assert report.model_override == "m2"
    assert "m2" in report.format() and "overridden" in report.format()
    assert report.to_json()["model_override"] == "m2"
    assert case.drift is not None and case.drift.startswith(DRIFT_HEADER)
    assert "model m1 -> m2" in case.drift
    assert case.passed
    assert report.exit_code == 0


def test_model_override_with_the_default_client(tmp_path, monkeypatch):
    """With the default OpenAI provider the top agent's client is built for the override;
    a role without a model of its own keeps the profile's."""
    import sheath.api

    built: list[str] = []

    def fake(model: str):
        built.append(model)
        return StubChatClient([text("ok")])

    monkeypatch.setattr(sheath.api, "_default_openai_client", fake)
    d = _profile(tmp_path, {"hi": _case("say hi", 'answer_contains = "ok"')},
                 files={"agents/helper.toml": HELPER,
                        "agents/other.toml": HELPER + 'model = "m3"\n'})
    report = test_profile(d, model="m2", root_dir=tmp_path / "ws")
    (case,) = report.cases
    assert case.error is None, case.error
    assert sorted(built) == ["m1", "m2", "m3"]
    assert built[0] == "m2"


# --- parallel runs and pytest ------------------------------------------------------------------

def test_jobs_run_in_parallel(tmp_path):
    d = _profile(tmp_path, {"a_one": _case("first one", 'answer_contains = "one"',
                                           timeout_s=10),
                            "b_two": _case("second two", 'answer_contains = "two"',
                                           timeout_s=10)})
    barrier = asyncio.Barrier(2)

    async def one():
        await barrier.wait()
        await asyncio.sleep(0.2)        # finishes last, but is reported first
        return text("one")

    async def two():
        await barrier.wait()
        return text("two")

    client = ByTask({"first one": [one], "second two": [two]})
    report = test_profile(d, jobs=2, client=client, root_dir=tmp_path / "ws")
    assert [c.name for c in report.cases] == ["a_one", "b_two"]
    assert all(c.passed for c in report.cases), [(c.error, c.checks) for c in report.cases]


def test_jobs_must_be_positive(tmp_path):
    d = _profile(tmp_path, {"hi": _case("say hi", 'answer_contains = "ok"')})
    with pytest.raises(ValueError, match="jobs"):
        test_profile(d, jobs=0, client=ByTask({"say hi": [text("ok")]}))


def test_the_async_twin(tmp_path):
    d = _profile(tmp_path, {"hi": _case("say hi", 'answer_contains = "ok"')})
    report = asyncio.run(atest_profile(d, client=ByTask({"say hi": [text("ok")]}),
                                       root_dir=tmp_path / "ws"))
    assert report.exit_code == 0


def test_only_the_named_cases_run(tmp_path):
    d = _profile(tmp_path, {"a": _case("aaa", 'answer_contains = "ok"'),
                            "b": _case("bbb", 'answer_contains = "ok"')})
    report = test_profile(d, ["b"], client=ByTask({"aaa": [text("ok")], "bbb": [text("ok")]}),
                          root_dir=tmp_path / "ws")
    assert [c.name for c in report.cases] == ["b"]


def test_status_events_reach_the_host(tmp_path):
    d = _profile(tmp_path, {"hi": _case("say hi", 'answer_contains = "ok"')})
    events: list = []
    test_profile(d, client=ByTask({"say hi": [text("ok")]}), on_status=events.append,
                 root_dir=tmp_path / "ws")
    assert any(e.tool == "sheath" for e in events)


def test_pytest_does_not_collect_test_profile(tmp_path):
    module = tmp_path / "test_host_module.py"
    module.write_text("from sheath import test_profile, atest_profile\n\n\n"
                      "def test_trivial():\n    assert True\n", encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q",
                           "-p", "no:cacheprovider", str(module)],
                          cwd=tmp_path, capture_output=True, text=True, timeout=120)
    collected = [line for line in done.stdout.splitlines() if "::" in line]
    assert collected == [f"{module.name}::test_trivial"], done.stdout + done.stderr
    assert done.returncode == 0, done.stdout + done.stderr


# --- the report ---------------------------------------------------------------------------------

def test_format_and_json(tmp_path):
    d = _profile(tmp_path, {"count": _case("count the files", 'answer_contains = "42"',
                                           'answer_contains = "zebra"',
                                           'tool_called = "list_files"')})
    lock_profile(d)
    (d / "instructions.md").write_text("Be brief.\nAnd polite.\n", encoding="utf-8")
    client = ByTask({"count": [tool_call("list_files", {}, "l1"), text("There are 42.")]})
    report = test_profile(d, client=client, root_dir=tmp_path / "ws")
    (case,) = report.cases
    out = report.format()
    lines = out.splitlines()
    assert any(line.strip().startswith("pass") and '"42"' in line for line in lines), out
    assert any(line.strip().startswith("FAIL") and '"zebra"' in line for line in lines), out
    assert "There are 42." in out
    assert "list_files" in out
    assert DRIFT_HEADER in out
    assert str(case.workspace) in out
    assert "count" in out

    data = report.to_json()
    assert json.loads(json.dumps(data)) == data
    assert data["profile"] == str(d)
    assert data["model_override"] is None
    assert data["exit_code"] == 1
    (jc,) = data["cases"]
    assert jc["name"] == "count" and jc["passed"] is False
    assert jc["final_text"] == "There are 42."
    assert [c["passed"] for c in jc["checks"]] == [True, False, True]
    assert jc["checks"][0]["kind"] == "answer_contains" and jc["checks"][0]["value"] == "42"
    assert jc["checks"][1]["detail"]
    assert [None, "list_files"] in jc["tools_used"]
    assert jc["drift"] == case.drift
    assert jc["workspace"] == str(case.workspace)
    assert jc["error"] is None
    assert isinstance(jc["seconds"], float)


def test_format_shows_an_error(tmp_path):
    d = _profile(tmp_path, {"boom": _case("explode", 'answer_contains = "x"')})
    report = test_profile(d, client=ByTask({"explode": [RuntimeError("the model is down")]}),
                          root_dir=tmp_path / "ws")
    out = report.format()
    assert "the model is down" in out
    assert "ERROR" in out


def test_escalated_drift_warning_still_only_reports(tmp_path):
    """A host that makes SheathDriftWarning an error (pytest's filterwarnings = ["error"])
    still gets drift reported, never failed: the runner's runs give no warning at all."""
    import warnings

    from sheath import SheathDriftWarning

    d = _profile(tmp_path, {"hi": _case("say hi", 'answer_contains = "ok"')},
                 toml=FACTORY_BASE)
    lock_profile(d)
    (d / "instructions.md").write_text("Be brief.\nAnd polite.\n", encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SheathDriftWarning)
        drifted = test_profile(d, root_dir=tmp_path / "ws")
        overridden = test_profile(d, model="m2", root_dir=tmp_path / "ws2")
    for report in (drifted, overridden):
        (case,) = report.cases
        assert case.error is None, case.error
        assert case.passed
        assert case.drift is not None and case.drift.startswith(DRIFT_HEADER)
        assert report.exit_code == 0
    assert "prompt" in drifted.cases[0].drift
    assert "model m1 -> m2" in overridden.cases[0].drift


def test_a_plain_profile_run_still_warns(tmp_path):
    """Only the runner opts out: a Sheath built from the profile as usual still warns."""
    import warnings

    from sheath import Sheath, SheathDriftWarning

    d = _profile(tmp_path, {}, toml=FACTORY_BASE)
    lock_profile(d)
    (d / "instructions.md").write_text("Be brief.\nAnd polite.\n", encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SheathDriftWarning)
        with pytest.raises(SheathDriftWarning, match="differs from"):
            Sheath.from_profile(d).solve("go")


# --- the report's lock block; model= with host values --------------------------------------------

def test_the_report_labels_the_lock_block_lock():
    case = CaseResult(name="c", passed=True, checks=(), final_text="a", tools_used=(),
                      drift="not locked: extra tool", workspace=None, error=None, seconds=0.0)
    report = ProfileTestReport(profile="p", model_override=None, cases=(case,))
    text_ = report.format()
    assert "  lock: not locked: extra tool" in text_
    assert "drift:" not in text_
    assert report.to_json()["cases"][0]["drift"] == "not locked: extra tool"


@pytest.mark.parametrize("keyword", ["client", "config", "subagents"])
def test_model_with_a_host_value_is_refused_before_any_case_runs(tmp_path, keyword):
    d = _profile(tmp_path, {"a": _case("alpha", 'answer_contains = "x"')})
    client = ByTask({"alpha": [text("x")]})
    with pytest.raises(ValueError, match=keyword):
        test_profile(d, model="other", **{keyword: object()})
    with pytest.raises(ValueError, match=keyword):
        asyncio.run(atest_profile(d, model="other", **{keyword: object()}))
    assert client.requests == {}


def test_no_cases_gives_exit_1(tmp_path):
    d = _profile(tmp_path, {"hi": _case("say hi", 'answer_contains = "ok"')})
    report = test_profile(d, cases=[], client=ByTask({"say hi": [text("ok")]}),
                          root_dir=tmp_path / "ws")
    assert report.cases == () and report.exit_code == 1
    assert ProfileTestReport(profile="p", model_override=None, cases=()).exit_code == 1


@pytest.mark.parametrize("keyword", ["on_publsh", "_observe", "_lock_folder", "_lock_warn",
                                     "_lock_check"])
def test_a_bad_keyword_is_refused_once_before_any_case_runs(tmp_path, keyword):
    d = _profile(tmp_path, {"a": _case("alpha", 'answer_contains = "x"'),
                            "b": _case("beta", 'answer_contains = "x"')})
    client = ByTask({"alpha": [text("x")], "beta": [text("x")]})
    with pytest.raises(TypeError, match=keyword):
        test_profile(d, client=client, root_dir=tmp_path / "ws", **{keyword: False})
    with pytest.raises(TypeError, match=keyword):
        asyncio.run(atest_profile(d, client=client, root_dir=tmp_path / "ws",
                                  **{keyword: False}))
    assert client.requests == {}
    assert not (tmp_path / "ws").exists()
