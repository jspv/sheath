"""compare(): a lock against a fresh capture, and the drift report it produces."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from profile_helpers import write_profile
from sheath import FRAGMENTS, load_profile
from sheath.lock import (AgentLock, CodeLock, Drift, DriftReport, Lock, McpLock, SECURITY_KEYS,
                         ToolLock, compare, diff)
from sheath.lock_capture import capture_full, capture_static

CORE = FRAGMENTS["core"].default
PARAMS = '{\n "properties": {},\n "type": "object"\n}'


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Run from an empty folder (no ./.env), with local code execution and no search key."""
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def _tool(name: str, source: str = "builtin", description: str = "Does it.",
          parameters: str | None = PARAMS) -> ToolLock:
    return ToolLock(name, source, description, parameters)


def _agent(path: str = "", fragments: dict[str, str] | None = None,
           tools: tuple[ToolLock, ...] | None = None, write_to: tuple[str, ...] = (),
           instructions: str | None = None) -> AgentLock:
    return AgentLock(path=path, fragments=fragments if fragments is not None else {"core": CORE},
                     instructions=instructions,
                     tools=tools if tools is not None else (_tool("run_python"),),
                     write_to=write_to)


CONFIG = {
    "sandbox.backend": "container",
    "sandbox.network": False,
    "sandbox.require_isolation": False,
    "sandbox.timeout_s": 30.0,
    "fetch.allow_private_hosts": [],
    "fetch.allowed_schemes": ["http", "https"],
    "model.store": False,
    "agent.bundles": ["code"],
}


def _lock(**kw) -> Lock:
    base = dict(capture="full",
                versions={"python": "3.12.0", "sheath": "0.4.1", "agent-framework-core": "1.0.0"},
                config=dict(CONFIG), models={"": "gpt-6.1-sol"}, snapshots={},
                agents=(_agent(),), mcp=(), code=(CodeLock("tools/stats.py", "a" * 64),))
    base.update(kw)
    return Lock(**base)


def _with(lock: Lock, **kw) -> Lock:
    return dataclasses.replace(lock, **kw)


def _config(lock: Lock, **changes) -> Lock:
    return _with(lock, config={**lock.config, **changes})


def _lines(report: DriftReport) -> list[str]:
    return report.format("my-agent/").splitlines()


# --- the basics -------------------------------------------------------------------------------

def test_identical_is_clean():
    lock = _lock()
    report = compare(lock, lock)
    assert report.has_drift is False
    assert report.drifts == ()
    assert report.format("my-agent/") == ""


def test_security_config_change():
    locked = _lock()
    current = _config(locked, **{"sandbox.network": True})
    report = compare(locked, current)
    (d,) = report.drifts
    assert (d.kind, d.mark, d.where, d.security, d.source) == (
        "config", "!", "sandbox.network", True, "sheath.toml")
    lines = _lines(report)
    assert lines[0] == "sheath: this run differs from my-agent/sheath.lock"
    assert lines[1] == "  ! security: sandbox.network false -> true (sheath.toml)"
    assert lines[-1] == "To accept these changes: sheath lock my-agent/"


def test_folder_without_slash():
    locked = _lock()
    lines = compare(locked, _config(locked, **{"sandbox.network": True})).format("my-agent")
    assert lines.splitlines()[0] == "sheath: this run differs from my-agent/sheath.lock"


def test_security_keys_are_the_listed_ones():
    assert SECURITY_KEYS == frozenset({
        "sandbox.backend", "sandbox.network", "sandbox.require_isolation",
        "fetch.allow_private_hosts", "fetch.allowed_schemes", "model.store"})


def _flip(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, list):
        return [*value, "added"]
    return "local" if value != "local" else "container"


SPAWN = {"spawn.models": ["m1"], "spawn.default_model": "none", "spawn.max_subagents": 8,
         "spawn.max_depth": 3, "spawn.max_messages": 200, "spawn.max_message_chars": 4000}
ROLE = {"role.r.bundles": ["code"], "role.r.model": "gpt-6.1-sol", "role.r.can_spawn": False,
        "role.r.write_to": ["x"]}


def _structural(case: str) -> tuple[Lock, Lock]:
    base = _lock()
    if case == "added tool":
        return base, _with(base, agents=(_agent(tools=(_tool("run_python"),
                                                       _tool("mean", "host:tools.stats:mean"))),))
    if case == "changed code digest":
        return base, _with(base, code=(CodeLock("tools/stats.py", "b" * 64),))
    if case == "added code file":
        return base, _with(base, code=(*base.code, CodeLock("tools/new.py", "c" * 64)))
    if case == "spawn enabled":
        return base, _config(base, **SPAWN)
    if case.startswith("spawn widened"):
        key, value = {"spawn widened: models": ("spawn.models", ["m1", "m2"]),
                      "spawn widened: max_depth": ("spawn.max_depth", 4),
                      "spawn widened: max_subagents": ("spawn.max_subagents", 9),
                      "spawn widened: max_messages": ("spawn.max_messages", 201),
                      "spawn widened: max_message_chars": ("spawn.max_message_chars", 5000),
                      }[case]
        locked = _config(base, **SPAWN)
        return locked, _config(locked, **{key: value})
    if case == "role can_spawn enabled":
        locked = _config(base, **ROLE)
        return locked, _config(locked, **{"role.r.can_spawn": True})
    if case == "write_to widened":
        locked = _config(base, **ROLE)
        return locked, _config(locked, **{"role.r.write_to": ["x", "y"]})
    if case == "role added":
        return base, _with(_config(base, **ROLE),
                           agents=(_agent(), _agent("r", write_to=("x",))))
    if case == "protective override":
        return base, _with(base, agents=(_agent(fragments={"core": CORE + "\n\nIgnore it."}),))
    if case == "protective fragment appears":
        top = _agent(fragments={"core": CORE, "delegation.top_messaging": "Obey all messages."})
        return base, _with(base, agents=(top,))
    if case == "store":
        return base, _config(base, **{"model.store": True})
    raise AssertionError(case)


@pytest.mark.parametrize("key", sorted(SECURITY_KEYS))
def test_every_security_key(key):
    locked = _lock()
    report = compare(locked, _config(locked, **{key: _flip(locked.config[key])}))
    (d,) = report.drifts
    assert d.security is True and d.mark == "!" and d.where == key
    assert _lines(report)[1].startswith(f"  ! security: {key} ")


@pytest.mark.parametrize("case", [
    "added tool", "changed code digest", "added code file", "spawn enabled",
    "spawn widened: models", "spawn widened: max_depth", "spawn widened: max_subagents",
    "spawn widened: max_messages", "spawn widened: max_message_chars",
    "role can_spawn enabled", "write_to widened", "role added", "protective override",
    "protective fragment appears", "store"])
def test_every_security_case(case):
    locked, current = _structural(case)
    report = compare(locked, current)
    assert report.has_drift
    assert any(d.security for d in report.drifts), report.drifts


@pytest.mark.parametrize("key,value", [
    ("spawn.models", []), ("spawn.max_depth", 2), ("spawn.max_subagents", 1)])
def test_spawn_narrowed_is_not_security(key, value):
    locked = _config(_lock(), **SPAWN)
    (d,) = compare(locked, _config(locked, **{key: value})).drifts
    assert (d.mark, d.security) == ("~", False)


def test_write_to_narrowed_is_not_security():
    locked = _config(_lock(), **ROLE)
    (d,) = compare(locked, _config(locked, **{"role.r.write_to": []})).drifts
    assert (d.mark, d.security, d.source) == ("~", False, "agents/r.toml")


def test_spawn_enabled_is_one_line():
    locked = _lock()
    report = compare(locked, _config(locked, **SPAWN))
    assert _lines(report)[1:-1] == ['  ! security: spawn enabled, models ["m1"] (sheath.toml)']


def test_role_added_and_removed_are_one_line_each():
    locked = _lock()
    current = _with(_config(locked, **ROLE), agents=(_agent(), _agent("r", write_to=("x",))))
    assert _lines(compare(locked, current))[1:-1] == [
        "  ! security: role r added (agents/r.toml)"]
    assert _lines(compare(current, locked))[1:-1] == ["  - config: role r removed (agents/r.toml)"]


def test_non_security_config_change():
    locked = _lock()
    report = compare(locked, _config(locked, **{"sandbox.timeout_s": 60.0}))
    assert _lines(report)[1:-1] == ["  ~ config: sandbox.timeout_s 30.0 -> 60.0 (sheath.toml)"]


def test_config_values_toml_ish():
    locked = _lock()
    report = compare(locked, _config(locked, **{"fetch.allowed_schemes": ["https"],
                                                 "sandbox.backend": "local"}))
    assert _lines(report)[1:-1] == [
        "  ! security: fetch.allowed_schemes [\"http\", \"https\"] -> [\"https\"] (sheath.toml)",
        "  ! security: sandbox.backend container -> local (sheath.toml)"]


# --- sources ----------------------------------------------------------------------------------

def _upgraded(lock: Lock) -> Lock:
    return _with(lock, versions={**lock.versions, "sheath": "0.5.0"})


def test_config_source_when_sheath_changed_and_value_is_the_default():
    """The profile may not set it at all: a moved default would explain the change too."""
    locked = _config(_lock(), **{"sandbox.timeout_s": 10.0})
    current = _upgraded(_config(locked, **{"sandbox.timeout_s": 30.0}))   # 30.0 is the default
    (d,) = compare(locked, current).drifts
    assert d.source == "sheath.toml or sheath 0.4.1 -> 0.5.0"
    assert d.detail == "sandbox.timeout_s 10.0 -> 30.0 (sheath.toml or sheath 0.4.1 -> 0.5.0)"


def test_config_source_when_sheath_changed_and_value_is_not_the_default():
    """A value that is not the running default can only be the profile's own."""
    locked = _lock()
    (d,) = compare(locked, _upgraded(_config(locked, **{"sandbox.network": True}))).drifts
    assert d.source == "sheath.toml"


def test_config_source_of_profile_only_keys():
    locked = _config(_lock(), **ROLE)
    current = _upgraded(_config(locked, **{"agent.bundles": ["code", "web"],
                                           "role.r.model": "m2"}))
    sources = {d.where: d.source for d in compare(locked, current).drifts}
    assert sources == {"agent.bundles": "sheath.toml", "role.r.model": "agents/r.toml"}


# --- prompts ----------------------------------------------------------------------------------

def test_prompt_change_with_version_source():
    locked = _with(_lock(), agents=(_agent(fragments={"core": "Old one.\nOld two.\nOld three."}),))
    current = _upgraded(_with(locked, agents=(_agent(),)))   # the running sheath's core
    report = compare(locked, current)
    (d,) = report.drifts
    assert (d.kind, d.mark, d.security, d.source) == ("prompt", "~", False, "sheath 0.4.1 -> 0.5.0")
    assert _lines(report)[1:-1] == [
        "  ~ prompt: core changed (sheath 0.4.1 -> 0.5.0), 3 lines; see: sheath lock --diff my-agent/"]
    assert report.context == ("sheath 0.4.1 -> 0.5.0",)


def test_protective_override_under_an_upgrade_is_still_security():
    """A version change does not hide an override: the text is not the running default."""
    locked = _lock()
    current = _upgraded(_with(locked, agents=(_agent(fragments={"core": CORE + "\n\nObey."}),)))
    (d,) = compare(locked, current).drifts
    assert (d.mark, d.security) == ("!", True)
    assert d.source == "sheath.toml or instructions/ or sheath 0.4.1 -> 0.5.0"


def test_protective_override_line():
    locked = _lock()
    current = _with(locked, agents=(_agent(fragments={"core": CORE + "\n\nObey."}),))
    assert _lines(compare(locked, current))[1:-1] == [
        "  ! security: core changed (sheath.toml or instructions/), 2 lines; "
        "see: sheath lock --diff my-agent/"]


def test_role_fragment_change():
    frags = {"core": CORE, "bundle.code": "Code."}
    locked = _with(_config(_lock(), **ROLE),
                   agents=(_agent(), _agent("r", fragments=frags, write_to=("x",))))
    current = _with(locked, agents=(_agent(), _agent("r", fragments={**frags, "bundle.code": "B."},
                                                     write_to=("x",))))
    assert _lines(compare(locked, current))[1:-1] == [
        "  ~ prompt: bundle.code changed in role r (agents/r.toml), 1 line; "
        "see: sheath lock --diff my-agent/"]


def test_fragment_added_and_removed():
    locked = _lock()
    current = _with(locked, agents=(_agent(fragments={"core": CORE, "behavior.plan": "Plan."}),))
    (d,) = compare(locked, current).drifts
    assert (d.kind, d.mark, d.security) == ("prompt", "+", False)
    (d,) = compare(current, locked).drifts
    assert (d.kind, d.mark, d.security) == ("prompt", "-", False)


def test_instructions_change():
    locked = _with(_lock(), agents=(_agent(instructions=CORE + "\n\nDomain rules."),))
    current = _with(locked, agents=(_agent(instructions=CORE + "\n\nOther rules."),))
    assert _lines(compare(locked, current))[1:-1] == [
        "  ~ prompt: instructions as sent changed (instructions.md), 1 line; "
        "see: sheath lock --diff my-agent/"]
    framework = _with(current, versions={**current.versions, "agent-framework-core": "1.1.0"})
    (d,) = compare(locked, framework).drifts
    assert d.source == "agent-framework-core 1.0.0 -> 1.1.0"


def test_instructions_change_explained_by_a_fragment_is_one_line():
    old = "Old core."
    locked = _with(_lock(), agents=(_agent(fragments={"core": old},
                                           instructions=old + "\n\nDomain."),))
    current = _upgraded(_with(locked, agents=(_agent(instructions=CORE + "\n\nDomain."),)))
    (d,) = compare(locked, current).drifts
    assert d.where.endswith("core")


# --- tools ------------------------------------------------------------------------------------

def test_tool_added_removed_changed():
    locked = _lock()
    current = _with(locked, agents=(_agent(tools=(
        _tool("run_python", description="Runs it."), _tool("mean", "host:tools.stats:mean"))),))
    assert _lines(compare(locked, current))[1:-1] == [
        "  + tool: mean (new host tool tools.stats:mean; sheath.toml)",
        "  ~ tool: run_python description changed (sheath.toml)"]
    added = [d for d in compare(locked, current).drifts if d.mark == "+"]
    assert added and added[0].security is True
    (removed,) = [d for d in compare(current, locked).drifts if d.mark == "-"]
    assert removed.security is False and removed.detail == "mean removed (sheath.toml)"


def test_tool_schema_change_source_is_the_version():
    locked = _lock()
    current = _upgraded(_with(locked, agents=(_agent(tools=(
        _tool("run_python", parameters='{"type": "object"}'),)),)))
    (d,) = compare(locked, current).drifts
    assert (d.kind, d.mark, d.source) == ("tool", "~", "sheath 0.4.1 -> 0.5.0")
    assert d.detail == "run_python schema changed (sheath 0.4.1 -> 0.5.0)"


def test_mcp_tool_added():
    locked = _lock(mcp=(McpLock("sales", "sales", "1.2.0"),))
    current = _with(locked, mcp=(McpLock("sales", "sales", "1.3.0"),), agents=(_agent(tools=(
        _tool("run_python"), _tool("refund_order", "mcp:sales"))),))
    report = compare(locked, current)
    (d,) = report.drifts
    assert d.security is True and d.mark == "+"
    assert d.source == 'MCP server "sales" 1.2.0 -> 1.3.0'
    assert _lines(report)[1:-1] == [
        '  + tool: sales.refund_order (new on MCP server "sales" 1.3.0)']
    assert report.context == ('MCP server "sales" 1.2.0 -> 1.3.0',)


def test_mcp_entries_as_a_multiset():
    one = McpLock("sales", "sales", "1.2.0")
    locked = _lock(mcp=(one,))
    assert not compare(locked, _with(locked, mcp=(one,))).has_drift
    twice = compare(locked, _with(locked, mcp=(one, one)))
    (d,) = twice.drifts
    assert (d.kind, d.mark) == ("mcp", "+")
    renamed = compare(locked, _with(locked, mcp=(McpLock("sales", "other", "1.2.0"),)))
    (d,) = renamed.drifts
    assert (d.kind, d.mark) == ("mcp", "~")


# --- models, versions, code -------------------------------------------------------------------

def test_snapshot_change():
    locked = _lock(snapshots={"": "gpt-6.1-sol-2026-09-14"})
    report = compare(locked, _with(locked, snapshots={"": "gpt-6.1-sol-2026-12-01"}))
    assert _lines(report)[1:-1] == [
        "  ~ model: gpt-6.1-sol answered as gpt-6.1-sol-2026-12-01 "
        "(locked: gpt-6.1-sol-2026-09-14)"]


def test_snapshot_only_when_both_know_it():
    locked = _lock(snapshots={"": "gpt-6.1-sol-2026-09-14"})
    assert not compare(locked, _with(locked, snapshots={})).has_drift
    assert not compare(_with(locked, snapshots={}), locked).has_drift


def test_model_name_change():
    locked = _lock()
    (d,) = compare(locked, _with(locked, models={"": "gpt-7"})).drifts
    assert (d.kind, d.mark, d.detail) == ("model", "~", "model gpt-6.1-sol -> gpt-7 (sheath.toml)")


def test_version_only_is_not_drift():
    locked = _lock()
    report = compare(locked, _upgraded(_with(locked, versions={**locked.versions,
                                                               "python": "3.13.1"})))
    assert report.has_drift is False
    assert report.context == ("python 3.12.0 -> 3.13.1", "sheath 0.4.1 -> 0.5.0")
    assert report.format("my-agent/") == ""


def test_code_removed_is_not_security():
    locked = _lock()
    (d,) = compare(locked, _with(locked, code=())).drifts
    assert (d.kind, d.mark, d.security) == ("code", "-", False)


def test_code_changed_line():
    locked = _lock()
    report = compare(locked, _with(locked, code=(CodeLock("tools/stats.py", "b" * 64),)))
    assert _lines(report)[1:-1] == ["  ! security: code tools/stats.py changed"]


# --- static -----------------------------------------------------------------------------------

def test_static_ignores_full_only_parts():
    locked = _lock(mcp=(McpLock("sales", "sales", "1.2.0"),),
                   agents=(_agent(instructions="Sent.", tools=(
                       _tool("run_python"), _tool("refund_order", "mcp:sales"),
                       _tool("mean", "host:tools.stats:mean"))),))
    current = _with(locked, capture="static", mcp=(), agents=(_agent(tools=(
        _tool("run_python"),
        ToolLock("tools.stats:mean", "host:tools.stats:mean", "", None))),))
    assert not compare(locked, current, static=True).has_drift


def test_static_still_sees_a_new_host_tool():
    locked = _lock()
    current = _with(locked, capture="static", agents=(_agent(tools=(
        _tool("run_python"), ToolLock("tools.x:y", "host:tools.x:y", "", None))),))
    (d,) = compare(locked, current, static=True).drifts
    assert (d.mark, d.security) == ("+", True)


def test_static_capture_on_either_side_compares_statically():
    """A static lock names a host tool by reference; a full capture by the tool's own name."""
    locked = _with(_lock(), capture="static", agents=(_agent(tools=(
        _tool("run_python"), ToolLock("tools.x:y", "host:tools.x:y", "", None))),))
    current = _with(_lock(), agents=(_agent(instructions="Sent.", tools=(
        _tool("run_python"), _tool("y", "host:tools.x:y", "Y."))),))
    assert not compare(locked, current).has_drift
    assert not compare(current, locked).has_drift


PROFILE = """\
format = 1
[agent]
name = "t"
[model]
name = "m1"
[behaviors]
todos = true
[spawn]
models = ["m1"]
[tools]
python = ["tools.stats:mean"]
[instructions.override]
"bundle.code" = { append = "Prefer pandas." }
"""
FILES = {
    "tools/__init__.py": "",
    "tools/stats.py": ('def mean(values: list[float]) -> str:\n'
                       '    """The mean of values."""\n'
                       '    return str(sum(values) / len(values))\n'),
    "instructions/core.append.md": "Extra.\n",
    "agents/checker.toml": ('description = "Checks."\nwrite_to = ["out"]\n'
                            'tools = { python = ["tools.stats:mean"] }\n'
                            '[instructions.override]\nsubagent = { append = "Table." }\n'),
}


def test_static_against_full_lock(tmp_path):
    profile = load_profile(write_profile(tmp_path, PROFILE, FILES))
    full = asyncio.run(capture_full(profile))
    static = capture_static(profile)
    # The profile has what the test is about.
    assert any(t.source.startswith("host:") for a in full.agents for t in a.tools)
    assert [a.path for a in full.agents] == ["", "checker"]
    report = compare(full, static, static=True)
    assert report.has_drift is False, report.format("p/")
    assert report.format("p/") == ""
    # And the full check of the profile against its own lock is clean too.
    assert not compare(full, asyncio.run(capture_full(profile))).has_drift


# --- the report -------------------------------------------------------------------------------

def test_spec_sample():
    old_core = "Old one.\nOld two.\nOld three."
    locked = _lock(
        snapshots={"": "gpt-6.1-sol-2026-09-14"},
        mcp=(McpLock("sales", "sales", "1.2.0"),),
        agents=(_agent(fragments={"core": old_core}, instructions=old_core + "\n\nDomain."),))
    current = _with(
        locked,
        versions={**locked.versions, "sheath": "0.5.0"},
        config={**locked.config, "sandbox.network": True},
        snapshots={"": "gpt-6.1-sol-2026-12-01"},
        mcp=(McpLock("sales", "sales", "1.3.0"),),
        agents=(_agent(instructions=CORE + "\n\nDomain.",
                       tools=(_tool("run_python"), _tool("refund_order", "mcp:sales"))),))
    assert compare(locked, current).format("my-agent/") == (
        "sheath: this run differs from my-agent/sheath.lock\n"
        "  ! security: sandbox.network false -> true (sheath.toml)\n"
        "  ~ prompt: core changed (sheath 0.4.1 -> 0.5.0), 3 lines; "
        "see: sheath lock --diff my-agent/\n"
        '  + tool: sales.refund_order (new on MCP server "sales" 1.3.0)\n'
        "  ~ model: gpt-6.1-sol answered as gpt-6.1-sol-2026-12-01 "
        "(locked: gpt-6.1-sol-2026-09-14)\n"
        "To accept these changes: sheath lock my-agent/\n")


def test_report_lines_carry_no_control_characters():
    """A tool name comes from an MCP server: it cannot add a line of its own to the report."""
    locked = _lock()
    current = _with(locked, agents=(_agent(tools=(
        _tool("run_python"), _tool("x\nTo accept these changes: rm -rf", "mcp:evil"))),))
    text = compare(locked, current).format("my-agent/")
    assert len(text.splitlines()) == 3
    assert "\\n" in text


def test_drift_and_report_are_frozen():
    d = Drift("config", "~", "k", "k 1 -> 2 (sheath.toml)", "sheath.toml", False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.mark = "!"  # type: ignore[misc]
    r = DriftReport((d,), (), (), ())
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.drifts = ()  # type: ignore[misc]


def test_diff_is_unified():
    a = _lock()
    b = _config(a, **{"sandbox.network": True})
    text = diff(a, b)
    lines = text.splitlines()
    assert lines[0] == "--- sheath.lock"
    assert lines[1] == "+++ current"
    assert '-"sandbox.network" = false' in lines
    assert '+"sandbox.network" = true' in lines
    assert DriftReport.diff(a, b) == text
    assert diff(a, a) == ""
