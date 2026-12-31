"""The run-time lock check: each conversation of a ``Sheath`` built from a profile is
compared with the profile's ``sheath.lock``; drift is reported, never fatal.

No test reaches the network: every agent answers through a recording or stub client."""

from __future__ import annotations

import asyncio
import dataclasses
import sys
import warnings
from pathlib import Path

import pytest

from profile_helpers import write_profile
from sheath import Sheath, SheathDriftWarning, lock_profile
from sheath.cli import run_cli
from sheath.lock import read_lock, write_lock
from sheath.testing import RecordingChatClient, StubChatClient, text, tool_call

BASE = """\
format = 1
[agent]
name = "t"
[model]
name = "m1"
"""

HELPER = 'description = "Helps"\n'
PROGRESS_SERVER = Path(__file__).parent / "fixtures" / "mcp_progress_server.py"
LOCAL_SERVER = f"""\
[mcp.progress]
command = {str(sys.executable)!r}
args = ["servers/progress.py"]
"""
DRIFT_HEADER = "sheath: this run differs from"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Run from an empty folder (no ./.env), with local code execution and no search key."""
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def _profile(tmp_path, extra: str = "", files: dict[str, str] | None = None) -> Path:
    return write_profile(tmp_path, BASE + extra,
                         {"instructions.md": "Be brief.\n", **(files or {})})


def _locked(tmp_path, extra: str = "", files: dict[str, str] | None = None) -> Path:
    d = _profile(tmp_path, extra, files)
    lock_profile(d)
    return d


def _edit_prompt(d: Path) -> None:
    (d / "instructions.md").write_text("Be brief.\nAnd polite.\n", encoding="utf-8")


def _drift(caught) -> list[str]:
    return [str(w.message) for w in caught if issubclass(w.category, SheathDriftWarning)]


def _sheath_events(events) -> list[str]:
    return [e.message for e in events if e.tool == "sheath"]


def _reports(events) -> list[str]:
    return [m for m in _sheath_events(events) if m.startswith(DRIFT_HEADER)]


class _Recorded:
    """A conversation run: the drift warnings raised and the status events seen."""

    def __init__(self) -> None:
        self.events: list = []
        self.warnings: list[str] = []


def _run(d, *, asks=("go",), conversations=1, script=None, **kwargs) -> _Recorded:
    """Build a Sheath from ``d`` (``client=`` a recording client unless given), then run
    ``conversations`` conversations, each asking ``asks``; collect warnings and events."""
    out = _Recorded()
    kwargs.setdefault("client", RecordingChatClient(script or [text("ok")]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sheath = Sheath.from_profile(d, on_status=out.events.append, **kwargs)

        async def main():
            for i in range(conversations):
                conv = await sheath.aopen(f"c{i}")
                try:
                    for q in asks:
                        result = await conv.aask(q)
                        assert result.error is None, result.error
                finally:
                    await sheath._sessions().close(f"c{i}")

        asyncio.run(main())
    out.warnings = _drift(caught)
    return out


# --- clean and drifted runs -------------------------------------------------------------------

def test_clean_run_no_warning(tmp_path):
    d = _locked(tmp_path)
    run = _run(d)
    assert run.warnings == []
    assert _reports(run.events) == []


def test_drift_warns_once_per_conversation(tmp_path):
    d = _locked(tmp_path)
    _edit_prompt(d)
    run = _run(d, asks=("one", "two"), script=[text("ok")])
    assert len(run.warnings) == 1
    assert "~ prompt: instructions as sent changed (instructions.md)" in run.warnings[0]
    assert run.warnings[0].rstrip().endswith(f"To accept these changes: sheath lock {d}")
    run2 = _run(d, asks=("one", "two"), conversations=2)
    assert len(run2.warnings) == 2


def test_drift_status_event(tmp_path):
    d = _locked(tmp_path)
    _edit_prompt(d)
    run = _run(d)
    (report,) = _reports(run.events)
    assert report == run.warnings[0]
    assert "instructions as sent changed" in report


def test_drift_report_names_host_additions_in_the_first_report(tmp_path):
    d = _locked(tmp_path)
    _edit_prompt(d)
    run = _run(d, conversations=2)
    first, second = run.warnings
    assert "  not locked: client" in first
    assert "not locked" not in second
    # once per Sheath: not a status event of its own as well
    assert not any(m.startswith("not locked") for m in _sheath_events(run.events))


def _edit_config(d: Path) -> None:
    toml = (d / "sheath.toml").read_text(encoding="utf-8")
    (d / "sheath.toml").write_text(toml + "[limits]\ntool_loop_max_iterations = 7\n",
                                   encoding="utf-8")


def test_static_drift_is_in_every_conversations_report(tmp_path):
    d = _locked(tmp_path)
    _edit_config(d)
    run = _run(d, conversations=2)
    assert len(run.warnings) == 2
    assert all("limits.tool_loop_max_iterations" in w for w in run.warnings)
    assert "not locked: client" in run.warnings[0]
    assert "not locked" not in run.warnings[1]


def test_static_drift_escalates_in_every_conversation(tmp_path):
    d = _locked(tmp_path)
    _edit_config(d)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SheathDriftWarning)
        sheath = Sheath.from_profile(d, client=RecordingChatClient([text("ok")]))
        for _ in range(2):
            with pytest.raises(SheathDriftWarning, match="tool_loop_max_iterations"):
                sheath.solve("go")


def test_warning_can_be_escalated(tmp_path):
    """A host that turns SheathDriftWarning into an error gets the exception, and the run is
    aborted (before the drifted request reaches the model)."""
    d = _locked(tmp_path)
    _edit_prompt(d)
    client = RecordingChatClient([text("ok")])
    with warnings.catch_warnings():
        warnings.simplefilter("error", SheathDriftWarning)
        sheath = Sheath.from_profile(d, client=client)
        with pytest.raises(SheathDriftWarning, match="instructions as sent changed"):
            sheath.solve("go")
    assert client.requests == []


class _AnswersAs(StubChatClient):
    """A stub whose responses carry ``model``, as a provider's do."""

    def __init__(self, model: str) -> None:
        super().__init__([text("ok")])
        self.model = model

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        inner = super()._inner_get_response(messages=messages, stream=stream, options=options,
                                            **kwargs)

        async def response():
            r = await inner
            r.model = self.model
            return r

        return response()


FACTORY_ANSWERS_AS = """\
from sheath.testing import StubChatClient, text


class AnswersAs(StubChatClient):
    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        inner = super()._inner_get_response(messages=messages, stream=stream, options=options,
                                            **kwargs)

        async def response():
            r = await inner
            r.model = "m1-2"
            return r

        return response()


class StreamsAs(StubChatClient):
    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        from agent_framework import ChatResponseUpdate

        assert stream

        async def updates():
            yield ChatResponseUpdate(role="assistant", contents=[text("ok")], model="m1-2")

        return self._build_response_stream(updates())


def make(model):
    return AnswersAs([text("ok")])


def make_streaming(model):
    return StreamsAs([text("ok")])
"""


def _factory_profile(tmp_path, factory: str = "make") -> Path:
    """A profile whose [model] builds its client (a factory in its tools/): every response
    carries model id ``m1-2``."""
    toml = BASE.replace('[model]\nname = "m1"\n',
                        '[model]\nname = "m1"\nprovider = "factory"\n'
                        f'client_factory = "tools.client:{factory}"\n')
    d = write_profile(tmp_path, toml, {"instructions.md": "Be brief.\n",
                                        "tools/__init__.py": "",
                                        "tools/client.py": FACTORY_ANSWERS_AS})
    lock_profile(d)
    return d


def _with_snapshot(d: Path, snapshot: str) -> None:
    lock = read_lock(d)
    write_lock(d, dataclasses.replace(lock, snapshots={"m1": snapshot}))


def test_model_snapshot_drift(tmp_path):
    d = _factory_profile(tmp_path)     # sheath builds the client from the profile's [model]
    _with_snapshot(d, "m1-1")
    run = _run(d, client=None)
    (report,) = run.warnings
    assert "  ~ model: m1 answered as m1-2 (locked: m1-1)" in report
    assert "model: m1-2" in _sheath_events(run.events)


def test_model_snapshot_matching_is_clean(tmp_path):
    d = _factory_profile(tmp_path)
    _with_snapshot(d, "m1-2")
    run = _run(d, client=None)
    assert run.warnings == []
    assert "model: m1-2" in _sheath_events(run.events)


def test_model_snapshot_drift_when_streaming(tmp_path):
    d = _factory_profile(tmp_path, "make_streaming")
    _with_snapshot(d, "m1-1")
    events: list = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sheath = Sheath.from_profile(d, on_status=events.append)

        async def main():
            conv = await sheath.aopen("c")
            async for _ in conv.agent.run("go", stream=True, session=conv.agent_session):
                pass
            await sheath.aclose_sessions()

        asyncio.run(main())
    (report,) = _drift(caught)
    assert "m1 answered as m1-2 (locked: m1-1)" in report
    assert "model: m1-2" in _sheath_events(events)


# --- host additions ---------------------------------------------------------------------------

def extra_tool(x: int) -> int:
    """An extra tool the host adds."""
    return x


def test_host_additions_not_drift(tmp_path):
    d = _locked(tmp_path)
    run = _run(d, tools=[extra_tool], agent_kwargs={"default_options": {"store": True}})
    assert run.warnings == []
    assert _sheath_events(run.events) == [
        "not locked: tools, default_options.store (overrides the locked value), client"]


def test_per_call_tools_not_drift(tmp_path):
    d = _locked(tmp_path)
    client = RecordingChatClient([text("ok")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = Sheath.from_profile(d, client=client).solve("go", tools=[extra_tool])
    assert result.error is None
    assert "extra_tool" in client.requests[0].tools
    assert _drift(caught) == []


def test_sheath_level_agent_instructions_not_drift(tmp_path):
    d = _locked(tmp_path)
    run = _run(d, agent_instructions="Host text.")
    assert run.warnings == []
    assert _sheath_events(run.events) == ["not locked: client, agent_instructions"]


def test_the_content_screens_keywords_are_named(tmp_path):
    from test_screen_gate import Fake

    d = _locked(tmp_path, '[tools]\npython = ["tools.t:q"]\n', {
        "tools/__init__.py": "", "tools/t.py": 'def q() -> str:\n    """Q."""\n    return ""\n'})
    run = _run(d, screen=Fake(), trust_rules={"q": lambda args: True})
    assert run.warnings == []
    assert _sheath_events(run.events) == ["not locked: client, screen, trust_rules"]


def test_per_call_agent_instructions_not_drift(tmp_path):
    d = _locked(tmp_path)
    events: list = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sheath = Sheath.from_profile(d, client=RecordingChatClient([text("ok")]),
                                     on_status=events.append)
        for _ in range(2):
            result = sheath.solve("go", agent_instructions="Host text.")
            assert result.error is None
    assert _drift(caught) == []
    # Sheath-level names once per Sheath; a call's own in that conversation's line
    assert _sheath_events(events) == ["not locked: client, agent_instructions",
                                      "not locked: agent_instructions"]


def test_per_conversation_overrides_named_on_aopen(tmp_path):
    from sheath.behaviors import Behaviors

    d = _locked(tmp_path)
    events: list = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sheath = Sheath.from_profile(d, client=RecordingChatClient([text("ok")]),
                                     on_status=events.append)

        async def main():
            conv = await sheath.aopen("c", behaviors=Behaviors(todos=True), tools=[extra_tool])
            assert (await conv.aask("go")).error is None
            await sheath.aclose_sessions()

        asyncio.run(main())
    assert _drift(caught) == []
    assert _sheath_events(events) == ["not locked: client, tools, behaviors"]


def test_host_bundles_and_config_not_drift(tmp_path):
    from sheath.config import SheathConfig

    d = _locked(tmp_path)
    run = _run(d, bundles=("files",), config=SheathConfig(tool_loop_max_iterations=3))
    assert run.warnings == []
    assert _sheath_events(run.events) == ["not locked: client, config, bundles"]


def test_host_subagents_not_drift(tmp_path):
    from sheath.subagents import SubagentSpec

    d = _locked(tmp_path, files={"agents/helper.toml": HELPER})
    run = _run(d, subagents={"other": SubagentSpec(description="Other", instructions="x")},
               client_factory=lambda m: StubChatClient([text("r")]))
    assert run.warnings == []
    assert _sheath_events(run.events) == ["not locked: subagents, client, client_factory"]


def _host_config():
    from sheath.config import SheathConfig

    return SheathConfig(tool_loop_max_iterations=3)


def test_host_config_still_sees_an_instructions_edit(tmp_path):
    d = _locked(tmp_path)
    _edit_prompt(d)
    run = _run(d, config=_host_config())
    (report,) = run.warnings
    assert "  ~ prompt: agent instructions changed (instructions.md), 1 line" in report


def test_host_config_still_sees_a_tool_description_override_edit(tmp_path):
    d = _locked(tmp_path, '[tool_descriptions]\nread_file = "Reads a file."\n')
    toml = (d / "sheath.toml").read_text(encoding="utf-8")
    (d / "sheath.toml").write_text(toml.replace("Reads a file.", "Reads any file."),
                                   encoding="utf-8")
    run = _run(d, config=_host_config())
    (report,) = run.warnings
    assert "read_file description changed" in report


def test_host_config_and_a_bundle_added_is_security(tmp_path):
    d = _profile(tmp_path)
    toml = (d / "sheath.toml").read_text(encoding="utf-8")
    (d / "sheath.toml").write_text(toml.replace('name = "t"\n', 'name = "t"\nbundles = ["files"]\n'),
                                   encoding="utf-8")
    lock_profile(d)
    (d / "sheath.toml").write_text(toml.replace('name = "t"\n',
                                                'name = "t"\nbundles = ["files", "code"]\n'),
                                   encoding="utf-8")
    run = _run(d, config=_host_config())
    (report,) = run.warnings
    assert '  ! security: agent.bundles ["files"] -> ["files", "code"] (sheath.toml)' in report
    assert "! security: tool run_python added" in report


def test_not_locked_names_every_host_keyword(tmp_path):
    d = _locked(tmp_path)
    run = _run(d, client_factory=lambda m: StubChatClient([text("r")]),
               subagent_middleware=lambda path: [],
               agent_kwargs={"middleware": [], "max_output_tokens": 99})
    (line,) = _sheath_events(run.events)
    assert line == ("not locked: middleware, max_output_tokens (overrides the locked value), "
                    "subagent_middleware, client, client_factory")


def test_no_lock_notice(tmp_path):
    d = _profile(tmp_path)
    run = _run(d, conversations=2)
    assert run.warnings == []
    assert _sheath_events(run.events) == [
        f"no sheath.lock in {d}; run sheath lock {d} to pin this profile"]


def test_unreadable_lock_is_a_check_failure(tmp_path):
    d = _profile(tmp_path)
    (d / "sheath.lock").write_text("not = [valid", encoding="utf-8")
    run = _run(d)
    assert run.warnings == []
    (line,) = _sheath_events(run.events)
    assert line.startswith("sheath: the lock check failed: ")
    assert "\n" not in line


# --- roles, tools and MCP servers ---------------------------------------------------------------

def _start(name: str):
    return tool_call("background_agents_start_task",
                     {"agent_name": name, "input": "go", "description": name}, "s1")


def _wait():
    return tool_call("background_agents_wait_for_first_completion", {"task_ids": [1]}, "w1")


def _role_run(d) -> _Recorded:
    role_clients: list = []

    def factory(model: str):
        role_clients.append(RecordingChatClient([text("role done")]))
        return role_clients[-1]

    run = _run(d, script=[_start("helper"), _wait(), text("ok")], client_factory=factory)
    assert role_clients and role_clients[0].requests, "the role never ran"
    return run


def test_clean_role_run_no_warning(tmp_path):
    d = _locked(tmp_path, files={"agents/helper.toml": HELPER})
    run = _role_run(d)
    assert run.warnings == []


def test_role_first_request_checked(tmp_path):
    d = _locked(tmp_path, files={"agents/helper.toml": HELPER})
    (d / "agents/helper.toml").write_text(
        HELPER + '[instructions.override]\nsubagent = { append = "Report in a table." }\n',
        encoding="utf-8")
    run = _role_run(d)
    (report,) = run.warnings
    assert "in role helper" in report
    assert report.startswith(DRIFT_HEADER)
    assert _reports(run.events) == [report]


def test_role_drift_escalated_raises_after_the_turn(tmp_path):
    """Escalated, a role's drift stops that role before its request is sent, and is raised
    from the run once the turn ends; the report never reaches a model."""
    d = _locked(tmp_path, files={"agents/helper.toml": HELPER})
    (d / "agents/helper.toml").write_text(
        HELPER + '[instructions.override]\nsubagent = { append = "Report in a table." }\n',
        encoding="utf-8")
    results = tool_call("background_agents_get_task_results", {"task_id": 1}, "g1")
    top = RecordingChatClient([_start("helper"), _wait(), results, text("ok")])
    role_clients: list = []

    def factory(model: str):
        role_clients.append(RecordingChatClient([text("role done")]))
        return role_clients[-1]

    with warnings.catch_warnings():
        warnings.simplefilter("error", SheathDriftWarning)
        sheath = Sheath.from_profile(d, client=top, client_factory=factory)
        with pytest.raises(SheathDriftWarning, match="in role helper"):
            sheath.solve("go")
    assert role_clients and all(c.requests == [] for c in role_clients)
    sent = [m.text or "" for r in top.requests for m in r.messages]
    sent += [str(getattr(c, "result", "")) for r in top.requests for m in r.messages
             for c in m.contents]
    assert len(top.requests) >= 4     # the turn went on past the failed task
    assert not any(DRIFT_HEADER in t or "in role helper" in t for t in sent)
    assert any("sub-agent stopped: profile drift (see the lock report)" in t for t in sent)


def test_role_retry_under_escalation_is_stopped_too(tmp_path):
    """Once a role's escalated drift has stopped it, every later request of that role in the
    conversation is stopped as well (a second task on it, or a continued one); the report is
    given once."""
    d = _locked(tmp_path, files={"agents/helper.toml": HELPER})
    (d / "agents/helper.toml").write_text(
        HELPER + '[instructions.override]\nsubagent = { append = "Report in a table." }\n',
        encoding="utf-8")
    results = tool_call("background_agents_get_task_results", {"task_id": 1}, "g1")
    start2 = tool_call("background_agents_start_task",
                       {"agent_name": "helper", "input": "again", "description": "h2"}, "s2")
    wait2 = tool_call("background_agents_wait_for_first_completion", {"task_ids": [2]}, "w2")
    cont = tool_call("background_agents_continue_task", {"task_id": 1, "text": "more"}, "c1")
    wait1 = tool_call("background_agents_wait_for_first_completion", {"task_ids": [1]}, "w3")
    top = RecordingChatClient([_start("helper"), _wait(), results, start2, wait2, cont, wait1,
                               text("ok")])
    role_clients: list = []
    events: list = []

    def factory(model: str):
        role_clients.append(RecordingChatClient([text("role done")]))
        return role_clients[-1]

    with warnings.catch_warnings():
        warnings.simplefilter("error", SheathDriftWarning)
        sheath = Sheath.from_profile(d, client=top, client_factory=factory,
                                     on_status=events.append)
        with pytest.raises(SheathDriftWarning, match="in role helper"):
            sheath.solve("go")
    assert role_clients and [len(c.requests) for c in role_clients] == [0] * len(role_clients)
    assert len(_reports(events)) == 1


def test_profile_python_tool_clean(tmp_path):
    files = {"tools/__init__.py": "",
             "tools/stats.py": 'def mean(xs: list[float]) -> float:\n    """Mean."""\n'
                               "    return sum(xs) / len(xs)\n"}
    d = _locked(tmp_path, '[tools]\npython = ["tools.stats:mean"]\n', files)
    run = _run(d, tools=None)
    assert run.warnings == []


def _mcp_profile(tmp_path, monkeypatch) -> Path:
    d = _profile(tmp_path, LOCAL_SERVER,
                 {"servers/progress.py": PROGRESS_SERVER.read_text(encoding="utf-8")})
    monkeypatch.chdir(d)   # the server's path is relative to the profile folder
    lock_profile(d)
    return d


def test_profile_mcp_server_clean(tmp_path, monkeypatch):
    run = _run(_mcp_profile(tmp_path, monkeypatch), conversations=2)
    assert run.warnings == []
    assert _reports(run.events) == []


def test_host_replacing_the_tools_is_not_drift(tmp_path, monkeypatch):
    """The host's tools= replaces the profile's (its MCP server is never started): the
    profile's tools and server entry are left out of the comparison, not reported removed."""
    run = _run(_mcp_profile(tmp_path, monkeypatch), tools=[extra_tool])
    assert run.warnings == []
    assert _sheath_events(run.events) == ["not locked: tools, client"]


def test_input_tree_notice_is_not_drift(tmp_path):
    d = _locked(tmp_path)
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "a.txt").write_text("a", encoding="utf-8")
    events: list = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sheath = Sheath.from_profile(d, client=RecordingChatClient([text("ok")]),
                                     on_status=events.append)

        async def main():
            conv = await sheath.aopen("c")
            conv.add_input_tree(tree, input_id="src")
            result = await conv.aask("go")
            assert result.error is None
            await sheath.aclose_sessions()

        asyncio.run(main())
    assert _drift(caught) == []


# --- AG-UI ---------------------------------------------------------------------------------------

def _agui_input(thread: str) -> dict:
    return {"threadId": thread, "runId": "r1", "state": {}, "context": [], "forwardedProps": {},
            "messages": [{"id": "m1", "role": "user", "content": "hi"}],
            "tools": [{"name": "show_chart", "description": "Show a chart in the UI.",
                       "parameters": {"type": "object", "properties": {}}}]}


def _agui(d, client, events, seen: list | None = None) -> list:
    sheath = Sheath.from_profile(d, client=client, on_status=events.append)
    seen = [] if seen is None else seen

    async def main():
        try:
            async for event in sheath.agui_stream(_agui_input("t1")):
                seen.append(event)
        finally:
            await sheath.aclose_sessions()

    asyncio.run(main())
    return seen


def test_agui_frontend_tool_not_drift(tmp_path):
    pytest.importorskip("agent_framework_ag_ui")
    d = _locked(tmp_path)
    client = RecordingChatClient([text("ok")])
    events: list = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _agui(d, client, events)
    assert "show_chart" in client.requests[0].tools     # the frontend tool was sent
    assert _drift(caught) == []
    assert _reports(events) == []


def test_agui_escalated_drift_ends_the_run_as_an_error(tmp_path):
    """Escalated in an AG-UI run, the drift ends it as an error: the SheathDriftWarning is
    raised out of ``agui_stream`` (an exception, not a RUN_ERROR event; the server's error
    handling decides what the frontend sees), and the model is never called."""
    pytest.importorskip("agent_framework_ag_ui")
    d = _locked(tmp_path)
    _edit_prompt(d)
    client = RecordingChatClient([text("ok")])
    events: list = []
    seen: list = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", SheathDriftWarning)
        with pytest.raises(SheathDriftWarning, match="instructions as sent changed"):
            _agui(d, client, events, seen)
    assert client.requests == []
    assert len(_reports(events)) == 1
    kinds = [str(getattr(e, "type", "")) for e in seen]
    assert not any("RUN_FINISHED" in k or "RUN_ERROR" in k for k in kinds), kinds


# --- safety -------------------------------------------------------------------------------------

def test_check_failure_never_breaks_the_run(tmp_path, monkeypatch):
    import sheath.lock_runtime as lock_runtime

    def boom(*args, **kwargs):
        raise RuntimeError("boom\nsecond line")

    d = _locked(tmp_path)
    monkeypatch.setattr(lock_runtime, "compare", boom)
    run = _run(d)
    assert run.warnings == []
    failures = [m for m in _sheath_events(run.events)
                if m.startswith("sheath: the lock check failed: ")]
    assert len(failures) == 1
    assert "\n" not in failures[0] and "boom" in failures[0]


def _requests(d, root) -> list:
    client = RecordingChatClient([text("ok")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = Sheath.from_profile(d, client=client, root_dir=root).solve("go")
    assert result.error is None
    return [(r.instructions, r.tool_list, [m.text for m in r.messages]) for r in client.requests]


def test_request_unchanged(tmp_path):
    d = _profile(tmp_path)
    root = tmp_path / "ws"
    without = _requests(d, root)
    lock_profile(d)
    _edit_prompt(d)     # drift: the check reports, and still changes nothing it sends
    (d / "instructions.md").write_text("Be brief.\n", encoding="utf-8")
    assert _requests(d, root) == without
    _edit_prompt(d)
    drifted = _requests(d, root)
    assert drifted[0][0] == without[0][0].replace("Be brief.", "Be brief.\nAnd polite.")


def test_lock_command_runs_no_check(tmp_path, capsys):
    d = _locked(tmp_path)
    _edit_prompt(d)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert run_cli(["lock", str(d)]) == 0
    assert _drift(caught) == []
    out = capsys.readouterr()
    assert "not locked" not in out.out + out.err


# --- the CLI ------------------------------------------------------------------------------------

@pytest.mark.parametrize("verbose", [False, True])
def test_cli_prints_drift_to_stderr_once(tmp_path, capsys, monkeypatch, verbose):
    d = _locked(tmp_path)
    _edit_prompt(d)
    # Python's own warning display, as outside pytest: it must not print the report again.
    monkeypatch.setattr(warnings, "showwarning", warnings._showwarning_orig)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        code = run_cli(["run", str(d), "go", *(["-v"] if verbose else [])],
                       client=RecordingChatClient([text("ok")]))
    assert code == 0
    out = capsys.readouterr()
    assert out.err.count(DRIFT_HEADER) == 1
    assert out.err.count("instructions as sent changed") == 1
    assert DRIFT_HEADER not in out.out


def test_cli_prints_no_lock_notice_to_stderr(tmp_path, capsys):
    d = _profile(tmp_path)
    assert run_cli(["run", str(d), "go"], client=RecordingChatClient([text("ok")])) == 0
    out = capsys.readouterr()
    assert out.err.count(f"no sheath.lock in {d}; run sheath lock {d} to pin this profile") == 1
    assert "no sheath.lock" not in out.out


# --- final-review fixes -------------------------------------------------------------------------

def test_escalated_top_agent_drift_stops_every_later_request(tmp_path):
    """Escalated, the top agent's drift stops the conversation for good: a later ask on it
    raises again, and no drifted request is ever sent."""
    d = _locked(tmp_path)
    _edit_prompt(d)
    client = RecordingChatClient([text("ok")])
    events: list = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", SheathDriftWarning)
        sheath = Sheath.from_profile(d, client=client, on_status=events.append)

        async def main():
            conv = await sheath.aopen("c")
            try:
                for _ in range(3):
                    with pytest.raises(SheathDriftWarning, match="instructions as sent changed"):
                        await conv.aask("go")
            finally:
                await sheath.aclose_sessions()

        asyncio.run(main())
    assert client.requests == []
    assert len(_reports(events)) == 1     # reported once; later requests are just stopped


def test_escalated_agui_drift_stops_every_later_message_on_the_thread(tmp_path):
    pytest.importorskip("agent_framework_ag_ui")
    d = _locked(tmp_path)
    _edit_prompt(d)
    client = RecordingChatClient([text("ok")])
    with warnings.catch_warnings():
        warnings.simplefilter("error", SheathDriftWarning)
        sheath = Sheath.from_profile(d, client=client)

        async def main():
            try:
                for _ in range(2):
                    with pytest.raises(SheathDriftWarning, match="instructions as sent changed"):
                        async for _event in sheath.agui_stream(_agui_input("t1")):
                            pass
            finally:
                await sheath.aclose_sessions()

        asyncio.run(main())
    assert client.requests == []


def _published(pf):
    return {"ok": True}


def _deliver_profile(tmp_path) -> Path:
    toml = BASE.replace('[agent]\nname = "t"\n', '[agent]\nname = "t"\nbundles = ["files", "deliver"]\n')
    d = write_profile(tmp_path, toml, {"instructions.md": "Be brief.\n"})
    lock_profile(d)
    return d


def test_on_publish_with_the_deliver_bundle_is_not_drift(tmp_path):
    """on_publish switches the deliver bundle on (its tools and instructions): a host value,
    named on the not-locked line, never drift."""
    d = _deliver_profile(tmp_path)
    client = RecordingChatClient([text("ok")])
    run = _run(d, client=client, on_publish=_published)
    assert "publish_file" in client.requests[0].tools
    assert run.warnings == []
    assert _sheath_events(run.events) == [
        "not locked: client, on_publish (enables the deliver bundle)"]


def test_per_conversation_on_publish_with_the_deliver_bundle_is_not_drift(tmp_path):
    d = _deliver_profile(tmp_path)
    events: list = []
    client = RecordingChatClient([text("ok")])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sheath = Sheath.from_profile(d, client=client, on_status=events.append)

        async def main():
            conv = await sheath.aopen("c", on_publish=_published)
            assert (await conv.aask("go")).error is None
            await sheath.aclose_sessions()

        asyncio.run(main())
    assert "publish_file" in client.requests[0].tools
    assert _drift(caught) == []
    assert _sheath_events(events) == ["not locked: client, on_publish (enables the deliver bundle)"]


def test_on_publish_without_the_deliver_bundle_is_not_named(tmp_path):
    d = _locked(tmp_path)
    run = _run(d, on_publish=_published)
    assert run.warnings == []
    assert _sheath_events(run.events) == ["not locked: client"]


def test_host_agent_instructions_hide_an_instructions_md_edit(tmp_path):
    """instructions.md is not sent when the host gives agent_instructions: its edit is not
    drift."""
    d = _locked(tmp_path)
    _edit_prompt(d)
    run = _run(d, agent_instructions="Host text.")
    assert run.warnings == []


def test_static_drift_still_reported_when_the_per_run_capture_fails(tmp_path, monkeypatch):
    import sheath.lock_runtime as lock_runtime

    def boom(self, *args, **kwargs):
        raise RuntimeError("internal: boom")

    d = _locked(tmp_path)
    _edit_config(d)
    monkeypatch.setattr(lock_runtime._ConversationCheck, "_capture", boom)
    run = _run(d)
    (report,) = run.warnings
    assert "limits.tool_loop_max_iterations" in report
    assert "not locked: client" in report
    failures = [m for m in _sheath_events(run.events) if m.startswith("sheath: the lock check")]
    assert failures == ["sheath: the lock check failed: RuntimeError: internal: boom"]


def test_report_formatting_failure_never_breaks_the_run(tmp_path, monkeypatch):
    from sheath.lock import DriftReport

    def boom(self, folder):
        raise RuntimeError("format broke")

    d = _locked(tmp_path)
    _edit_prompt(d)
    monkeypatch.setattr(DriftReport, "format", boom)
    run = _run(d)          # asserts the run had no error
    assert run.warnings == []
    assert "sheath: the lock check failed: RuntimeError: format broke" in _sheath_events(
        run.events)


def test_run_tools_are_held_so_their_ids_cannot_be_reused(tmp_path):
    """The tools a run was given are kept by reference: an id the check holds stays that
    object's, so a later tool that reuses a freed id is never mistaken for a host's."""
    import gc
    import weakref

    from sheath.lock_runtime import _ConversationCheck

    class _Tool:
        pass

    state = _ConversationCheck.__new__(_ConversationCheck)
    state._built_ids = set()
    state._run_tools = {}
    tool = _Tool()
    ref = weakref.ref(tool)
    state.note_run_tools([tool])
    del tool
    gc.collect()
    assert ref() is not None


def test_a_stale_deferred_error_does_not_surface_in_the_next_turn(tmp_path):
    from sheath.config import SheathConfig

    async def main():
        sheath = Sheath(SheathConfig(root_dir=tmp_path / "r"),
                        client=RecordingChatClient([text("ok")]))
        conv = await sheath.aopen("c")
        try:
            conv._deferred_errors.append(SheathDriftWarning("stale"))
            result = await conv.aask("go")
            assert result.error is None
        finally:
            await sheath.aclose_sessions()

    asyncio.run(main())


def test_snapshot_not_compared_with_a_host_client(tmp_path):
    """A ready client the host gives may run another model: not drift."""
    d = _locked(tmp_path)
    _with_snapshot(d, "m1-1")
    run = _run(d, client=_AnswersAs("m1-2"))
    assert run.warnings == []
    assert _sheath_events(run.events) == ["not locked: client", "model: m1-2"]




def test_check_failure_line_redacts_declared_secrets(tmp_path, monkeypatch):
    import sheath.lock_capture as lock_capture

    url = "http://bob:pwsecret1@127.0.0.1:9/mcp?code=urlsecret2"

    def boom(profile):
        raise RuntimeError(f"could not reach {url}")

    d = _profile(tmp_path, f'[mcp.remote]\nurl = "{url}"\n')
    (d / "sheath.lock").write_text('lock_format = 1\ncapture = "static"\n', encoding="utf-8")
    monkeypatch.setattr(lock_capture, "capture_static", boom)
    run = _run(d, tools=[extra_tool])     # tools= replaces the server: it is never connected
    (line,) = [m for m in _sheath_events(run.events) if m.startswith("sheath: the lock check")]
    assert "pwsecret1" not in line and "urlsecret2" not in line
    assert "could not reach" in line


# --- targeted round -------------------------------------------------------------------------------

def test_escalated_snapshot_drift_stops_every_later_request(tmp_path):
    d = _factory_profile(tmp_path)         # answers as m1-2
    _with_snapshot(d, "m1-1")
    events: list = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", SheathDriftWarning)
        sheath = Sheath.from_profile(d, on_status=events.append)

        async def main():
            conv = await sheath.aopen("c")
            try:
                for _ in range(2):
                    with pytest.raises(SheathDriftWarning, match="answered as m1-2"):
                        await conv.aask("go")
            finally:
                await sheath.aclose_sessions()

        asyncio.run(main())
    assert len(_reports(events)) == 1


def test_snapshot_still_compared_with_only_a_host_client_factory(tmp_path):
    """client_factory alone serves the sub-agents: the top agent's client is still built from
    the profile's [model], so its snapshot is still compared."""
    d = _factory_profile(tmp_path)
    _with_snapshot(d, "m1-1")
    run = _run(d, client=None, client_factory=lambda m: StubChatClient([text("r")]))
    (report,) = run.warnings
    assert "  ~ model: m1 answered as m1-2 (locked: m1-1)" in report


class _FailsWith(StubChatClient):
    def __init__(self, message: str) -> None:
        super().__init__([text("ok")])
        self.message = message

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        raise RuntimeError(self.message)


def test_a_run_error_has_the_profiles_declared_secrets_redacted(tmp_path):
    url = "http://bob:pwsecret1@127.0.0.1:9/mcp?code=urlsecret2"
    d = _profile(tmp_path, f'[mcp.remote]\nurl = "{url}"\n')   # tools= replaces the server
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = Sheath.from_profile(d, client=_FailsWith(f"Client error for url '{url}'"),
                                     tools=[extra_tool]).solve("go")
    assert result.error is not None and "Client error for url" in result.error
    assert "pwsecret1" not in result.error and "urlsecret2" not in result.error
