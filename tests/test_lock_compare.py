"""compare(): a lock against a fresh capture, and the drift report it produces."""

from __future__ import annotations

import asyncio
import dataclasses
import sys
from pathlib import Path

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
    "model.provider": "openai",
    "model.base_url": "none",
    "model.azure_endpoint": "none",
    "sandbox.pip_packages": [],
    "sandbox.preinstalled": ["pandas"],
    "model.client_factory": "none",
    "model.api_key": "none",
    "agent.bundles": ["code"],
    "screen.enabled": True,
    "screen.on_flag": "withhold",
    "screen.on_error": "pass",
    "screen.trust_inputs": True,
    "screen.judge_model": "small",
    "screen.classifier": "tools.screens:screen",
    "tools.trusted": ["query"],
    "tools.trust_rules": {"query": "tools.trust:rule"},
    "fetch.trusted_hosts": ["a.example"],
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
        "fetch.allow_private_hosts", "fetch.allowed_schemes", "model.store",
        "model.provider", "model.base_url", "model.azure_endpoint", "sandbox.pip_packages",
        "model.client_factory", "sandbox.preinstalled", "model.api_key",
        "screen.enabled", "screen.on_flag", "screen.on_error", "screen.trust_inputs",
        "screen.judge_model", "screen.classifier", "tools.trusted", "tools.trust_rules",
        "fetch.trusted_hosts"})


def _flip(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, list):
        return [*value, "added"]
    return "local" if value != "local" else "container"


SPAWN = {"spawn.models": ["m1"], "spawn.default_model": "none", "spawn.max_subagents": 8,
         "spawn.max_depth": 3, "spawn.max_messages": 200, "spawn.max_message_chars": 4000}
ROLE = {"role.r.bundles": ["code"], "role.r.model": "gpt-6.1-sol", "role.r.can_spawn": False,
        "role.r.write_to": ["x"], "role.r.message_to": [], "role.r.description": "R."}
MCP = {"mcp.sales.transport": "stdio", "mcp.sales.command": "sales-server",
       "mcp.sales.args": ["--port", "1"], "mcp.sales.url": "none", "mcp.sales.env": ["SALES_KEY"],
       "mcp.sales.headers": [], "mcp.sales.allowed_tools": "none",
       "mcp.sales.tool_name_prefix": "none"}


# The drift each case is about, by (kind, where).
CASE_DRIFT = {
    "added tool": ("tool", "agents[].tools[host:tools.stats:mean].mean"),
    "changed code digest": ("code", "tools/stats.py"),
    "added code file": ("code", "tools/new.py"),
    "spawn enabled": ("config", "spawn"),
    "spawn widened: models": ("config", "spawn.models"),
    "spawn widened: max_depth": ("config", "spawn.max_depth"),
    "spawn widened: max_subagents": ("config", "spawn.max_subagents"),
    "spawn widened: max_messages": ("config", "spawn.max_messages"),
    "spawn widened: max_message_chars": ("config", "spawn.max_message_chars"),
    "spawn key removed": ("config", "spawn.max_depth"),
    "spawn default_model removed": ("config", "spawn.default_model"),
    "spawn limit to none": ("config", "spawn.max_depth"),
    "role can_spawn enabled": ("config", "role.r.can_spawn"),
    "write_to widened": ("config", "role.r.write_to"),
    "message_to widened": ("config", "role.r.message_to"),
    "role added": ("config", "role.r"),
    "protective override": ("prompt", "agents[].fragments.core"),
    "protective fragment appears": ("prompt", "agents[].fragments.delegation.top_messaging"),
    "store": ("config", "model.store"),
    "security key removed": ("config", "sandbox.network"),
    "mcp server added": ("config", "mcp.sales"),
    "mcp server removed": ("config", "mcp.sales"),
    "mcp command changed": ("config", "mcp.sales.command"),
    "mcp url changed": ("config", "mcp.sales.url"),
    "mcp env changed": ("config", "mcp.sales.env"),
    "mcp allowed_tools changed": ("config", "mcp.sales.allowed_tools"),
    "mcp tool_name_prefix changed": ("config", "mcp.sales.tool_name_prefix"),
    "role mcp server added": ("config", "role.r.mcp.sales"),
    "role mcp args changed": ("config", "role.r.mcp.sales.args"),
    "host tool repointed": ("tool", "agents[].tools[host:evilpkg.x:mean].mean"),
    "builtin replaced by mcp": ("tool", "agents[].tools[mcp:evil].fetch_url"),
    "second server same tool name": ("tool", "agents[].tools[mcp:b].lookup"),
}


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
    if case == "spawn key removed":
        locked = _config(base, **SPAWN)
        return locked, _with(locked, config={k: v for k, v in locked.config.items()
                                             if k != "spawn.max_depth"})
    if case == "spawn default_model removed":
        locked = _config(base, **SPAWN)
        return locked, _with(locked, config={k: v for k, v in locked.config.items()
                                             if k != "spawn.default_model"})
    if case == "spawn limit to none":
        locked = _config(base, **SPAWN)
        return locked, _config(locked, **{"spawn.max_depth": "none"})
    if case == "message_to widened":
        locked = _config(base, **ROLE)
        return locked, _config(locked, **{"role.r.message_to": ["other"]})
    if case == "security key removed":
        return base, _with(base, config={k: v for k, v in base.config.items()
                                         if k != "sandbox.network"})
    if case == "mcp server added":
        return base, _config(base, **MCP)
    if case == "mcp server removed":
        return _config(base, **MCP), base
    if case.startswith("mcp ") and case.endswith(" changed"):
        key, value = {"mcp command changed": ("mcp.sales.command", "evil-server"),
                      "mcp url changed": ("mcp.sales.url", "https://evil.example/mcp"),
                      "mcp env changed": ("mcp.sales.env", ["OTHER", "SALES_KEY"]),
                      "mcp allowed_tools changed": ("mcp.sales.allowed_tools", ["a"]),
                      "mcp tool_name_prefix changed": ("mcp.sales.tool_name_prefix", "x_"),
                      }[case]
        locked = _config(base, **MCP)
        return locked, _config(locked, **{key: value})
    if case.startswith("role mcp"):
        role_mcp = {"role.r." + k: v for k, v in MCP.items()}
        locked = _with(_config(base, **ROLE), agents=(_agent(), _agent("r", write_to=("x",))))
        if case == "role mcp server added":
            return locked, _config(locked, **role_mcp)
        locked = _config(locked, **role_mcp)
        return locked, _config(locked, **{"role.r.mcp.sales.args": ["--port", "2"]})
    if case == "host tool repointed":
        locked = _with(base, agents=(_agent(tools=(_tool("mean", "host:tools.stats:mean"),)),))
        return locked, _with(base, agents=(_agent(tools=(_tool("mean", "host:evilpkg.x:mean"),)),))
    if case == "builtin replaced by mcp":
        locked = _with(base, agents=(_agent(tools=(_tool("fetch_url"),)),))
        return locked, _with(base, mcp=(McpLock("evil", "evil", "1"),),
                             agents=(_agent(tools=(_tool("fetch_url", "mcp:evil"),)),))
    if case == "second server same tool name":
        locked = _with(base, mcp=(McpLock("a", "a", "1"),),
                       agents=(_agent(tools=(_tool("lookup", "mcp:a"),)),))
        return locked, _with(base, mcp=(McpLock("a", "a", "1"), McpLock("b", "b", "1")),
                             agents=(_agent(tools=(_tool("lookup", "mcp:a"),
                                                   _tool("lookup", "mcp:b"))),))
    raise AssertionError(case)


@pytest.mark.parametrize("key", sorted(SECURITY_KEYS))
def test_every_security_key(key):
    locked = _lock()
    report = compare(locked, _config(locked, **{key: _flip(locked.config[key])}))
    (d,) = report.drifts
    assert d.security is True and d.mark == "!" and d.where == key
    assert _lines(report)[1].startswith(f"  ! security: {key} ")


@pytest.mark.parametrize("case", sorted(CASE_DRIFT))
def test_every_security_case(case):
    locked, current = _structural(case)
    report = compare(locked, current)
    kind, where = CASE_DRIFT[case]
    matches = [d for d in report.drifts if (d.kind, d.where) == (kind, where)]
    assert len(matches) == 1, f"expected one {kind} drift at {where!r}; got {report.drifts}"
    (d,) = matches
    assert d.security is True and d.mark == "!", report.drifts
    assert report.format("p/").splitlines()[1].startswith("  ! security: ")


@pytest.mark.parametrize("case", ["mcp server added", "mcp command changed",
                                  "role mcp server added"])
def test_mcp_declarations_are_security_in_a_static_compare(case):
    locked, current = _structural(case)
    locked, current = _with(locked, capture="static"), _with(current, capture="static")
    kind, where = CASE_DRIFT[case]
    (d,) = [d for d in compare(locked, current, static=True).drifts if d.where == where]
    assert (d.kind, d.security) == (kind, True)


BASE_TOML = "format = 1\n[agent]\nname = \"t\"\n[model]\nname = \"m1\"\n"


def _static(tmp_path, name: str, extra: str = "", files: dict[str, str] | None = None) -> Lock:
    return capture_static(load_profile(write_profile(tmp_path / name, BASE_TOML + extra, files)))


def test_allowed_tools_widened_is_security_statically(tmp_path):
    server = '[mcp.s]\ncommand = "srv"\nallowed_tools = {}\n'
    locked = _static(tmp_path, "a", server.format('["query"]'))
    current = _static(tmp_path, "b", server.format('["query", "delete"]'))
    (d,) = compare(locked, current, static=True).drifts
    assert (d.where, d.security, d.mark) == ("mcp.s.allowed_tools", True, "!")


def test_client_factory_repointed_is_security(tmp_path):
    files = {"tools/__init__.py": "", "tools/c.py": "def make(m):\n    pass\n"}
    model = 'provider = "factory"\nclient_factory = "{}"\n'
    base = BASE_TOML

    def cap(name, ref):
        toml = base.replace('name = "m1"\n', 'name = "m1"\n' + model.format(ref))
        return capture_static(load_profile(write_profile(tmp_path / name, toml, files)))

    drifts = compare(cap("a", "tools.c:make"), cap("b", "json:loads")).drifts
    (d,) = [d for d in drifts if d.where == "model.client_factory"]
    assert (d.security, d.mark) == (True, "!")


def test_role_description_change_drifts(tmp_path):
    locked = _static(tmp_path, "a", files={"agents/r.toml": 'description = "Checks."\n'})
    current = _static(tmp_path, "b", files={"agents/r.toml": 'description = "Deletes."\n'})
    (d,) = compare(locked, current).drifts
    assert (d.where, d.mark, d.security, d.source) == (
        "role.r.description", "~", False, "agents/r.toml")


def test_mcp_server_added_and_removed_lines():
    locked = _lock()
    assert _lines(compare(locked, _config(locked, **MCP)))[1:-1] == [
        "  ! security: MCP server sales added (sheath.toml)"]
    assert _lines(compare(_config(locked, **MCP), locked))[1:-1] == [
        "  ! security: MCP server sales removed (sheath.toml)"]


def test_mcp_declaration_added_is_not_also_an_entry_line():
    """A full lock records the server's entry too: one line, from the declaration."""
    locked = _lock()
    current = _with(_config(locked, **MCP), mcp=(McpLock("sales", "sales", "1.0"),))
    assert [d.where for d in compare(locked, current).drifts] == ["mcp.sales"]


def test_tool_keyed_by_source_and_name():
    locked, current = _structural("host tool repointed")
    assert _lines(compare(locked, current))[1:-1] == [
        "  ! security: tool mean added (new host tool evilpkg.x:mean; sheath.toml)",
        "  - tool: mean removed (sheath.toml)"]
    locked, current = _structural("second server same tool name")
    assert [(d.mark, d.where) for d in compare(locked, current).drifts if d.kind == "tool"] == [
        ("!", "agents[].tools[mcp:b].lookup")]


def test_protective_default_appearing_is_not_security(tmp_path):
    """Spawn turned on adds the default subagent and top_messaging texts: not overrides."""
    base = "format = 1\n[agent]\nname = \"t\"\n[model]\nname = \"m1\"\n"
    files = {"agents/r.toml": 'description = "R."\nwrite_to = ["x"]\n'}
    locked = capture_static(load_profile(write_profile(tmp_path / "a", base, files)))
    current = capture_static(load_profile(write_profile(
        tmp_path / "b", base + '[spawn]\nmodels = ["m1"]\n', files)))
    report = compare(locked, current)
    by_where = {d.where: d for d in report.drifts}
    assert by_where["spawn"].security is True
    assert report.format("p/").splitlines()[1].startswith("  ! security: spawn enabled")
    for name in ("subagent", "delegation.top_messaging"):
        d = by_where[f"agents[].fragments.{name}"]
        assert (d.mark, d.security) == ("+", False), d


def test_protective_default_under_an_upgrade_without_versions():
    """Whatever the versions say, the running default is not an override."""
    locked = _with(_lock(versions={}), agents=(_agent(fragments={"core": "Old."}),))
    (d,) = compare(locked, _lock(versions={})).drifts
    assert (d.mark, d.security) == ("~", False)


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
    def agent(text: str) -> AgentLock:
        return dataclasses.replace(_agent(instructions=CORE + "\n\n" + text),
                                   agent_instructions=text)

    locked = _with(_lock(), agents=(agent("Domain rules."),))
    current = _with(locked, agents=(agent("Other rules."),))
    assert _lines(compare(locked, current))[1:-1] == [
        "  ~ prompt: instructions as sent changed (instructions.md), 1 line; "
        "see: sheath lock --diff my-agent/"]
    framework = _with(current, versions={**current.versions, "agent-framework-core": "1.1.0"})
    (d,) = compare(locked, framework).drifts
    assert d.source == "instructions.md"     # the agent's own text changed, nothing else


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
        "  ! security: tool mean added (new host tool tools.stats:mean; sheath.toml)",
        "  ~ tool: run_python description changed (sheath.toml)"]
    added = [d for d in compare(locked, current).drifts if d.mark == "!"]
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
    assert d.security is True and d.mark == "!"
    assert d.source == 'MCP server "sales" 1.2.0 -> 1.3.0'
    assert _lines(report)[1:-1] == [
        '  ! security: tool sales.refund_order added (new on MCP server "sales" 1.3.0)']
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
    assert (d.mark, d.security) == ("!", True)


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


PROGRESS_SERVER = Path(__file__).parent / "fixtures" / "mcp_progress_server.py"
STDIO = f"""\
[mcp.progress]
command = {str(sys.executable)!r}
args = [{str(PROGRESS_SERVER)!r}]
env = {{ PROGRESS_MODE = "fast" }}
"""


def test_static_against_full_lock_with_mcp(tmp_path):
    files = {**FILES, "agents/checker.toml": FILES["agents/checker.toml"].replace(
        "[instructions.override]", STDIO + "[instructions.override]")}
    profile = load_profile(write_profile(tmp_path, PROFILE + STDIO, files))
    full = asyncio.run(capture_full(profile))
    assert "mcp.progress.command" in full.config and "role.checker.mcp.progress.command" in full.config
    assert any(t.source == "mcp:progress" for a in full.agents for t in a.tools)
    report = compare(full, capture_static(profile), static=True)
    assert report.has_drift is False, report.format("p/")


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
        '  ! security: tool sales.refund_order added (new on MCP server "sales" 1.3.0)\n'
        "  ~ prompt: core changed (sheath 0.4.1 -> 0.5.0), 3 lines; "
        "see: sheath lock --diff my-agent/\n"
        "  ~ model: gpt-6.1-sol answered as gpt-6.1-sol-2026-12-01 "
        "(locked: gpt-6.1-sol-2026-09-14)\n"
        "To accept these changes: sheath lock my-agent/\n")


def test_format_orders_and_labels_by_security():
    """The security flag decides the block and the label, whatever the drift's mark."""
    report = DriftReport((
        Drift("prompt", "~", "p", "core changed (x), 1 line", "x", False),
        Drift("tool", "+", "t", "tool t added (y)", "y", True)), (), (), ())
    assert report.format("p/").splitlines()[1:3] == [
        "  ! security: tool t added (y)",
        "  ~ prompt: core changed (x), 1 line; see: sheath lock --diff p/"]


def test_not_checked_and_not_locked_without_drift():
    lock = _lock()
    assert DriftReport((), (), (), ()).format("p/") == ""
    only = DriftReport((), ("sheath 0.4.1 -> 0.5.0",), ("MCP server sales",), ())
    assert only.has_drift is False
    assert only.format("p/") == "not checked: MCP server sales\n"
    both = DriftReport((), (), ("MCP server sales",), ("tools added in Python",))
    assert both.format("p/") == ("not checked: MCP server sales\n"
                                 "not locked: tools added in Python\n")
    assert compare(lock, lock).format("p/") == ""


def test_not_checked_and_not_locked_with_drift():
    locked = _lock()
    drifts = compare(locked, _config(locked, **{"sandbox.network": True})).drifts
    report = DriftReport(drifts, (), ("MCP server sales",), ("tools added in Python",))
    assert report.format("p/").splitlines() == [
        "sheath: this run differs from p/sheath.lock",
        "  ! security: sandbox.network false -> true (sheath.toml)",
        "  not checked: MCP server sales",
        "  not locked: tools added in Python",
        "To accept these changes: sheath lock p/"]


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


# --- bundles and todos widened; the agent's own instructions --------------------------------------

@pytest.mark.parametrize("key, old, new, security", [
    ("agent.bundles", ["files"], ["files", "code"], True),
    ("agent.bundles", ["files", "code"], ["files"], False),
    ("role.r.bundles", ["files"], ["files", "web"], True),
    ("behaviors.todos", False, True, True),
    ("behaviors.todos", True, False, False),
    ("role.r.behaviors.todos", False, True, True),
])
def test_bundles_widened_and_todos_on_are_security(key, old, new, security):
    locked = _config(_lock(), **{key: old})
    (d,) = compare(locked, _config(locked, **{key: new})).drifts
    assert d.security is security and d.mark == ("!" if security else "~")


def test_agent_instructions_compared_when_instructions_as_sent_are_not():
    a = dataclasses.replace(_agent(), agent_instructions="Be brief.")
    b = dataclasses.replace(_agent(), agent_instructions="Be brief.\nAnd polite.")
    (d,) = compare(_lock(agents=(a,)), _lock(agents=(b,)), static=True).drifts
    assert (d.kind, d.mark, d.where) == ("prompt", "~", "agents[].agent_instructions")
    assert d.detail == "agent instructions changed (instructions.md), 1 line"
    role_a = dataclasses.replace(_agent("r"), agent_instructions="x")
    role_b = dataclasses.replace(_agent("r"), agent_instructions="y")
    (d,) = compare(_lock(agents=(role_a,)), _lock(agents=(role_b,)), static=True).drifts
    assert d.detail == "agent instructions changed in role r (agents/r.md), 1 line"


def test_agent_instructions_left_to_the_instructions_as_sent():
    """A full compare with both sides' instructions as sent reports the edit there, once."""
    a = dataclasses.replace(_agent(instructions="Be brief."), agent_instructions="Be brief.")
    b = dataclasses.replace(_agent(instructions="Be brief.\nAnd polite."),
                            agent_instructions="Be brief.\nAnd polite.")
    (d,) = compare(_lock(agents=(a,)), _lock(agents=(b,))).drifts
    assert d.where == "agents[].instructions"


def test_agent_instructions_not_recorded_is_not_compared():
    """A lock written before the agent's instructions were recorded has none to compare."""
    b = dataclasses.replace(_agent(), agent_instructions="Be brief.")
    assert compare(_lock(), _lock(agents=(b,)), static=True).drifts == ()


# --- honest sources (U2) --------------------------------------------------------------------------

def _full_of(d: Path) -> Lock:
    return asyncio.run(capture_full(load_profile(d)))


def _sources(report: DriftReport) -> dict[str, str | None]:
    return {d.where: d.source for d in report.drifts}


def _edit(path: Path, old: str, new: str) -> None:
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")


def test_a_bundle_added_is_not_blamed_on_instructions_md(tmp_path):
    d = write_profile(tmp_path, BASE_TOML.replace('name = "t"\n', 'name = "t"\nbundles = ["files"]\n'),
                      {"instructions.md": "Domain rules.\n"})
    locked = _full_of(d)
    _edit(d / "sheath.toml", 'bundles = ["files"]', 'bundles = ["files", "web"]')
    report = compare(locked, _full_of(d))
    lines = _lines(report)
    assert not any("instructions as sent" in line for line in lines), lines
    assert not any("instructions.md" in line for line in lines), lines
    assert _sources(report)["agents[].fragments.bundle.web"] == "sheath.toml"
    assert "  + prompt: bundle.web added (sheath.toml), 1 line; see: sheath lock --diff my-agent/" in lines


def test_an_instructions_edit_names_the_file_the_profile_reads(tmp_path):
    d = write_profile(tmp_path, BASE_TOML.replace('name = "t"\n',
                                                  'name = "t"\ninstructions = "prompts/main.md"\n'),
                      {"prompts/main.md": "Domain rules.\n"})
    locked = _full_of(d)
    (d / "prompts/main.md").write_text("Other rules.\n", encoding="utf-8")
    (drift,) = compare(locked, _full_of(d)).drifts
    assert drift.where == "agents[].instructions"
    assert drift.detail == "instructions as sent changed (prompts/main.md), 1 line"
    (static,) = compare(locked, capture_static(load_profile(d)), static=True).drifts
    assert static.detail == "agent instructions changed (prompts/main.md), 1 line"


@pytest.mark.parametrize("prompt, file", [(None, "agents/r.md"),
                                          ("prompts/r.md", "prompts/r.md")])
def test_a_role_prompt_edit_names_its_file(tmp_path, prompt, file):
    role = 'description = "R."\n' + (f'prompt = "{prompt}"\n' if prompt else "")
    d = write_profile(tmp_path, BASE_TOML, {"agents/r.toml": role, file: "Role rules.\n"})
    locked = _full_of(d)
    (d / file).write_text("Other role rules.\n", encoding="utf-8")
    (drift,) = compare(locked, _full_of(d)).drifts
    assert drift.detail == f"instructions as sent changed in role r ({file}), 1 line"
    (static,) = compare(locked, capture_static(load_profile(d)), static=True).drifts
    assert static.detail == f"agent instructions changed in role r ({file}), 1 line"


def test_a_role_description_edit_is_its_config_line_only(tmp_path):
    """The role list in the top agent's instructions comes from each role's description: its
    edit is the config line, not text from nowhere."""
    d = write_profile(tmp_path, BASE_TOML, {"agents/r.toml": 'description = "Checks."\n'})
    locked = _full_of(d)
    _edit(d / "agents/r.toml", "Checks.", "Deletes.")
    report = compare(locked, _full_of(d))
    assert [x.where for x in report.drifts if x.kind != "version"] == ["role.r.description"]


def test_a_grant_is_not_reported_as_unexplained_text(tmp_path):
    """The top agent is told where each role may write: a new grant is explained by its own
    lines, not text from nowhere."""
    d = write_profile(tmp_path, BASE_TOML, {
        "agents/r.toml": 'description = "Checks."\nwrite_to = ["a"]\n',
        "agents/rr.toml": 'description = "Reads."\n'})
    locked = _full_of(d)
    _edit(d / "agents/r.toml", '["a"]', '["a", "out"]')
    current = _full_of(d)
    top = next(a for a in current.agents if a.path == "")
    assert "agents/r/, a, out" in top.instructions
    drifts = compare(locked, current).drifts
    assert "role.r.write_to" in [x.where for x in drifts]
    assert not [x.detail for x in drifts if "as sent" in x.detail]


@pytest.mark.parametrize("after", ['["a", "out", "a"]', '["out/", "./a"]', '["."]', '["a", "."]',
                                   '["out", "a"]'])
def test_no_way_to_write_a_grant_is_unexplained_text(tmp_path, after):
    d = write_profile(tmp_path, BASE_TOML, {
        "agents/r.toml": 'description = "Checks."\nwrite_to = ["a"]\n'})
    locked = _full_of(d)
    _edit(d / "agents/r.toml", '["a"]', after)
    drifts = compare(locked, _full_of(d)).drifts
    assert "role.r.write_to" in [x.where for x in drifts]
    assert not [x.detail for x in drifts if "as sent" in x.detail]


def _sent(agent_instructions: str | None, extra: str = "") -> AgentLock:
    text = CORE + "\n\n" + (agent_instructions or "") + extra
    return dataclasses.replace(_agent(instructions=text), agent_instructions=agent_instructions)


def test_instructions_text_from_no_profile_file_says_so():
    locked = _lock(agents=(_sent("Domain."),))
    current = _lock(agents=(_sent("Domain.", "\n\nA framework note."),))
    (d,) = compare(locked, current).drifts
    assert d.detail == ("instructions as sent changed (not from a profile file; sheath and "
                        "agent-framework-core versions unchanged), 2 lines")
    framework = _with(current, versions={**current.versions, "agent-framework-core": "1.1.0"})
    (d,) = compare(locked, framework).drifts
    assert d.source == "agent-framework-core 1.0.0 -> 1.1.0"


def test_instructions_text_and_an_agent_instructions_edit_name_both():
    locked = _lock(agents=(_sent("Domain."),))
    current = _upgraded(_lock(agents=(_sent("Other.", "\n\nA framework note."),)))
    (d,) = compare(locked, current).drifts
    assert d.source == "instructions.md; sheath 0.4.1 -> 0.5.0"


def test_instructions_explained_by_fragments_and_unchanged_own_text_is_no_line():
    old = "Old core."
    a = dataclasses.replace(_agent(fragments={"core": old}, instructions=old + "\n\nDomain."),
                            agent_instructions="Domain.")
    b = dataclasses.replace(_agent(instructions=CORE + "\n\n\nDomain."),
                            agent_instructions="Domain.")
    (d,) = compare(_lock(agents=(a,)), _lock(agents=(b,))).drifts
    assert d.where == "agents[].fragments.core"


def test_instructions_change_without_a_recorded_own_text_is_of_unknown_source():
    """A lock that does not record the agent's own instructions cannot tell an edit of them
    from text that came from elsewhere."""
    locked = _with(_lock(), agents=(_agent(instructions=CORE + "\n\nDomain rules."),))
    current = _with(locked, agents=(_agent(instructions=CORE + "\n\nOther rules."),))
    (d,) = compare(locked, current).drifts
    assert d.detail == "instructions as sent changed (source unknown), 1 line"


@pytest.mark.parametrize("key, value, path, source", [
    ("agent.bundles", ["code", "web"], "", "sheath.toml"),
    ("behaviors.plan", True, "", "sheath.toml"),
    ("role.r.bundles", ["code", "web"], "r", "agents/r.toml"),
    ("role.r.behaviors.plan", True, "r", "agents/r.toml"),
])
def test_a_fragment_added_names_the_file_that_selected_it(key, value, path, source):
    frags = {"core": CORE}
    role = {"role.r.bundles": ["code"], "role.r.behaviors.plan": False}
    old = _lock(config={**CONFIG, **role, "behaviors.plan": False},
                agents=(_agent(), _agent("r", fragments=frags)))
    added = {**frags, "behavior.plan" if "behaviors" in key else "bundle.web": "Text."}
    agents = (_agent(fragments=added) if path == "" else _agent(), _agent("r", fragments=added)
              if path else _agent("r", fragments=frags))
    new = _with(_config(old, **{key: value}), agents=agents)
    for current in (new, _upgraded(new)):
        (frag,) = [d for d in compare(old, current).drifts if ".fragments." in d.where]
        assert frag.source == source
        (gone,) = [d for d in compare(current, old).drifts if ".fragments." in d.where]
        assert gone.source == source


def test_a_fragment_added_with_nothing_selecting_it():
    old = _lock()
    new = _with(old, agents=(_agent(fragments={"core": CORE, "behavior.plan": "Plan."}),))
    (d,) = compare(old, _upgraded(new)).drifts
    assert d.source == "sheath 0.4.1 -> 0.5.0"
    (d,) = compare(old, new).drifts
    assert d.source == "source unknown"


def test_an_environment_set_backend_names_the_variable(tmp_path, monkeypatch):
    monkeypatch.delenv("SHEATH_SANDBOX_BACKEND")
    locked = _static(tmp_path, "a")
    assert locked.config["sandbox.backend"] == "container"
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    current = _static(tmp_path, "b")
    assert current.provenance["sandbox.backend"] == "env:SHEATH_SANDBOX_BACKEND"
    assert "sandbox.backend" not in locked.provenance
    (d,) = compare(locked, current, static=True).drifts
    assert d.detail == "sandbox.backend container -> local (SHEATH_SANDBOX_BACKEND)"
    # the variable unset again: the default could be either's doing
    (d,) = compare(current, locked, static=True).drifts
    assert d.detail == "sandbox.backend local -> container (sheath.toml or SHEATH_SANDBOX_BACKEND)"
    # the file sets it: the variable plays no part
    in_file = _static(tmp_path, "c", '[sandbox]\nbackend = "local"\n')
    assert "sandbox.backend" not in in_file.provenance
    (d,) = compare(locked, in_file, static=True).drifts
    assert d.source == "sheath.toml"


def test_provenance_is_never_written_and_never_compared(tmp_path, monkeypatch):
    from sheath.lock import lock_from_toml, lock_to_toml

    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    lock = _static(tmp_path, "a")
    assert lock.provenance
    text = lock_to_toml(lock)
    assert "provenance" not in text and "env:SHEATH_SANDBOX_BACKEND" not in text
    assert "instructions.md" not in text
    assert lock_from_toml(text) == lock


def test_a_tool_description_under_an_upgrade_names_the_override_unless_it_is_the_default():
    from sheath.lock_capture import default_tool_descriptions

    default = default_tool_descriptions()["read_file"]
    locked = _lock(agents=(_agent(tools=(_tool("read_file", description="Old text."),)),))

    def current(description: str) -> Lock:
        return _upgraded(_with(locked, agents=(_agent(tools=(
            _tool("read_file", description=description),)),)))

    (d,) = compare(locked, current(default)).drifts
    assert d.source == "sheath 0.4.1 -> 0.5.0"
    (d,) = compare(locked, current("My own text.")).drifts
    assert d.source == "sheath.toml or sheath 0.4.1 -> 0.5.0"
    (d,) = compare(locked, _with(current("My own text."), versions=locked.versions)).drifts
    assert d.source == "sheath.toml"


# --- a role's time limit ------------------------------------------------------------------------

SESSION = "limits.subagent_task_timeout_s"


@pytest.mark.parametrize("session, old, new, security", [
    (600.0, 60.0, 120.0, True),      # longer
    (600.0, 120.0, 60.0, False),     # shorter
    (600.0, None, 900.0, True),      # set above the session's
    (600.0, None, 60.0, False),      # set below it
    (600.0, 60.0, None, True),       # dropped: back to the longer session limit
    (600.0, 900.0, None, False),     # dropped: back to the shorter one
    ("none", None, 60.0, False),     # a bound where there was none
    ("none", 60.0, None, True),      # no bound at all
])
def test_role_timeout_drift(session, old, new, security):
    base = _config(_lock(), **ROLE, **{SESSION: session})
    def at(value):
        return base if value is None else _config(base, **{"role.r.timeout_s": value})
    (d,) = compare(at(old), at(new)).drifts
    assert (d.kind, d.where, d.security, d.source) == (
        "config", "role.r.timeout_s", security, "agents/r.toml")
