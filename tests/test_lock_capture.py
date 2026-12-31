"""capture_static and capture_full: what a profile folder turns into, recorded as a lock."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

import pytest

from profile_helpers import fake_client_factory, write_profile
from sheath import FRAGMENTS, Sheath, load_profile
from sheath.bundles import BUNDLE_TOOL_NAMES, CORE_TOOL_NAMES
from sheath.config import DocumentConfig, FetchConfig, SandboxConfig, SearchConfig, SheathConfig
from sheath.lock import (AgentLock, CodeLock, LockError, ToolLock, lock_from_toml,
                         lock_to_toml)
from sheath.lock_capture import capture_full, capture_static
from sheath.subagents import SpawnPolicy
from sheath.testing import RecordingChatClient, text, tool_call

BASE = """\
format = 1
[agent]
name = "t"
[model]
name = "m1"
"""


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Run from an empty folder (no ./.env), with local code execution and no search key."""
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def _capture(tmp_path, extra: str = "", files: dict[str, str] | None = None, base: str = BASE):
    return capture_static(load_profile(write_profile(tmp_path, base + extra, files)))


def _agent(lock, path: str = ""):
    (agent,) = [a for a in lock.agents if a.path == path]
    return agent


def _tool(agent, name: str) -> ToolLock:
    (tool,) = [t for t in agent.tools if t.name == name]
    return tool


# --- the document ---------------------------------------------------------------------------

def test_static_lock_shape(tmp_path):
    lock = _capture(tmp_path)
    assert lock.capture == "static"
    assert lock.mcp == () and lock.snapshots == {}
    assert all(a.instructions is None for a in lock.agents)
    assert [a.path for a in lock.agents] == [""]


# --- versions -------------------------------------------------------------------------------

def test_static_versions(tmp_path):
    import importlib.metadata as md
    import platform

    lock = _capture(tmp_path / "a")
    assert lock.versions["python"] == platform.python_version()
    assert lock.versions["sheath"] == md.version("sheath")
    assert lock.versions["agent-framework-core"] == md.version("agent-framework-core")
    assert lock.versions["agent-framework-openai"] == md.version("agent-framework-openai")
    assert "mcp" not in lock.versions

    with_mcp = _capture(tmp_path / "b", '[mcp.x]\ncommand = "/nonexistent"\n')
    assert with_mcp.versions["mcp"] == md.version("mcp")

    stdlib = _capture(tmp_path / "c", '[tools]\npython = ["json:dumps"]\n')
    assert set(stdlib.versions) == set(lock.versions)


def test_static_versions_of_tool_packages(tmp_path):
    import importlib.metadata as md

    lock = _capture(tmp_path, '[tools]\npython = ["pydantic.main:BaseModel", '
                              '"profile_helpers:fake_client_factory"]\n')
    assert lock.versions["pydantic"] == md.version("pydantic")
    # On the path, but installed by no distribution (the tests folder).
    assert lock.versions["profile_helpers"] == "unknown"


def test_static_versions_of_a_role_tool_package(tmp_path):
    import importlib.metadata as md

    lock = _capture(tmp_path, files={
        "agents/r.toml": 'description = "R."\n[tools]\npython = ["pydantic.main:BaseModel"]\n'})
    assert lock.versions["pydantic"] == md.version("pydantic")


# --- config ---------------------------------------------------------------------------------

def _fields(cls) -> list[str]:
    import dataclasses
    return [f.name for f in dataclasses.fields(cls)]


def test_static_config_defaults_included(tmp_path):
    lock = _capture(tmp_path)
    config = lock.config
    assert config["sandbox.network"] is False
    assert config["limits.max_output_tokens"] == 4096
    nested = ("model", "root_dir", "allow_importable_root", "cleanup", "sandbox",
              "fetch", "search", "documents", "screen", "transcript")
    expected = [f"limits.{n}" for n in _fields(SheathConfig) if n not in nested]
    expected += [f"sandbox.{n}" for n in _fields(SandboxConfig)]
    expected += [f"fetch.{n}" for n in _fields(FetchConfig) if n != "trusted_hosts"]
    expected += [f"search.{n}" for n in _fields(SearchConfig) if n != "api_key"]
    expected += [f"documents.{n}" for n in _fields(DocumentConfig)]
    expected += ["agent.bundles", "agent.transcript", "behaviors.plan", "behaviors.todos", "behaviors.verify"]
    expected += [f"model.{n}" for n in ("provider", "base_url", "azure_endpoint", "api_version",
                                        "client_factory", "store", "api_key")]
    assert sorted(config) == sorted(expected)
    assert config["agent.bundles"] == ["code", "files", "web"]
    assert config["sandbox.preinstalled"] == list(SandboxConfig().preinstalled)
    assert config["sandbox.container_runtime"] == "none"
    assert config["limits.tool_loop_max_iterations"] == "none"
    assert config["model.provider"] == "openai"
    assert config["model.api_key"] == "none"
    assert [k for k in config if k.endswith("api_key")] == ["model.api_key"]
    assert not any(k.startswith("spawn.") or k.startswith("role.") for k in config)


def test_static_config_profile_values(tmp_path, monkeypatch):
    monkeypatch.setenv("EXAMPLE_KEY", "sk-secret")
    lock = _capture(tmp_path, """\
[behaviors]
plan = true
[sandbox]
network = true
pip_packages = ["polars"]
[fetch]
allow_private_hosts = ["intranet.example"]
[spawn]
models = ["m1", "m2"]
max_depth = 2
""", base=BASE.replace('name = "m1"\n', 'name = "m1"\nbase_url = "https://models.example.test/v1"\n'
                       'api_key = { env = "EXAMPLE_KEY" }\n'))
    c = lock.config
    assert c["behaviors.plan"] is True and c["behaviors.todos"] is False
    assert c["sandbox.network"] is True and c["sandbox.pip_packages"] == ["polars"]
    assert c["fetch.allow_private_hosts"] == ["intranet.example"]
    assert c["model.base_url"] == "https://models.example.test/v1"
    assert c["model.api_key"] == "env:EXAMPLE_KEY"
    assert c["spawn.models"] == ["m1", "m2"] and c["spawn.max_depth"] == 2
    assert c["spawn.default_model"] == "none"
    assert sorted(k for k in c if k.startswith("spawn.")) == sorted(
        f"spawn.{n}" for n in _fields(SpawnPolicy))


def test_trusted_hosts_are_locked_only_when_there_are_some(tmp_path):
    lock = _capture(tmp_path, '[fetch]\ntrusted_hosts = ["data.example"]\n')
    assert lock.config["fetch.trusted_hosts"] == ["data.example"]
    assert "fetch.trusted_hosts" not in _capture(tmp_path / "none").config


def test_static_config_roles(tmp_path):
    lock = _capture(tmp_path, files={
        "agents/checker.toml": ('description = "Checks."\nmodel = "m2"\nmax_round_trips = 4\n'
                                'write_to = ["out"]\n[behaviors]\nverify = true\n'),
        "agents/plain.toml": 'description = "Plain."\nbundles = ["files"]\n'})
    c = lock.config
    assert c["role.checker.model"] == "m2"
    assert c["role.checker.max_round_trips"] == 4
    assert c["role.checker.bundles"] == ["code", "files", "web"]   # the top agent's
    assert c["role.checker.can_spawn"] is False
    assert c["role.checker.message_to"] == []
    assert c["role.checker.write_to"] == ["out"]
    assert c["role.checker.behaviors.verify"] is True
    assert c["role.checker.behaviors.plan"] is False
    assert c["role.plain.bundles"] == ["files"]
    assert c["role.plain.model"] == "m1"
    assert c["role.plain.max_round_trips"] == "none"
    assert lock.models == {"": "m1", "checker": "m2", "plain": "m1"}
    assert [a.path for a in sorted(lock.agents, key=lambda a: a.path)] == ["", "checker", "plain"]
    assert _agent(lock, "checker").write_to == ("out",)
    assert _agent(lock).write_to == ()


MCP_DECLS = """\
[mcp.sales]
command = "sales-server"
args = ["--port", "8080", "--api-key", "plainvalue123", "--token=abc", "sk-literalsecret"]
env = { SALES_KEY = { env = "SALES_KEY" }, MODE = "literal-env-value" }
[mcp.remote]
url = "https://user:hunter2@mcp.example/api?api_key=qsecret&x=1"
headers = { Authorization = { env = "REMOTE_TOKEN" }, X-Static = "literal-header-value" }
allowed_tools = ["query", "lookup"]
tool_name_prefix = "r_"
[mcp.token_srv]
command = "t"
[mcp.gh]
command = "docker"
args = ["run", "-e", "GITHUB_TOKEN=shortsecret1", "--header", "Authorization: Bearer hdrsecret2",
        "-c", "API_KEY=inlinesecret3 srv", "img"]
[mcp.web]
url = "https://mcp.example/hooks/pathsecret4/sse?x=1#token=fragsecret5&page=2"
"""


def test_static_config_mcp_declarations(tmp_path, monkeypatch):
    monkeypatch.setenv("SALES_KEY", "env-secret-value")
    monkeypatch.setenv("REMOTE_TOKEN", "env-secret-token")
    lock = _capture(tmp_path, MCP_DECLS, files={
        "agents/r.toml": 'description = "R."\n[mcp.sales]\ncommand = "role-sales"\n'})
    c = lock.config
    assert c["mcp.sales.transport"] == "stdio"
    assert c["mcp.sales.command"] == "sales-server"
    assert c["mcp.sales.args"] == ["--port", "8080", "--api-key", "***", "--token=***", "***"]
    assert c["mcp.gh.args"] == ["run", "-e", "GITHUB_TOKEN=***", "--header", "Authorization: ***",
                                "-c", "API_KEY=*** srv", "img"]
    # A credential in a URL path is not detected (documented); one in the fragment is.
    assert c["mcp.web.url"] == "https://mcp.example/hooks/pathsecret4/sse?x=1#token=***&page=2"
    assert c["mcp.sales.allowed_tools"] == "none" and c["mcp.sales.tool_name_prefix"] == "none"
    assert c["mcp.remote.allowed_tools"] == ["query", "lookup"]
    assert c["mcp.remote.tool_name_prefix"] == "r_"
    assert c["mcp.sales.url"] == "none"
    assert c["mcp.sales.env"] == ["MODE", "SALES_KEY"]
    assert c["mcp.sales.headers"] == []
    assert c["mcp.remote.transport"] == "http"
    assert c["mcp.remote.command"] == "none" and c["mcp.remote.args"] == []
    assert c["mcp.remote.url"] == "https://***@mcp.example/api?api_key=***&x=1"
    assert c["mcp.remote.headers"] == ["Authorization", "X-Static"]
    assert c["mcp.token_srv.command"] == "t"      # a server's own name is not a secret's
    assert c["role.r.mcp.sales.command"] == "role-sales"
    assert c["role.r.mcp.sales.env"] == []
    text = lock_to_toml(lock)
    for secret in ("hunter2", "qsecret", "plainvalue123", "abc", "sk-literalsecret",
                   "literal-env-value", "literal-header-value", "env-secret", "shortsecret1",
                   "hdrsecret2", "inlinesecret3", "fragsecret5"):
        assert secret not in text, secret


def test_mcp_args_redaction_is_the_loaders_check():
    from sheath.lock_capture import _redact_args
    from sheath.profile_tools import _credential_args, _redacted_args

    args = ["--x", "ghp_abc", "-p", "1", "--password", "pw", "AKIAXYZ", "-e", "MY_TOKEN=v"]
    assert _redact_args(args) == _redacted_args(args)
    changed = [i for i, (a, b) in enumerate(zip(args, _redact_args(args))) if a != b]
    assert changed == _credential_args(args) == [1, 5, 6, 8]


@pytest.mark.parametrize("args, secret", [
    (["--env=API_KEY=leak1"], "leak1"),
    (["-H", "Bearer leak2"], "leak2"),
    (["--header", "Bearer leak2b"], "leak2b"),
    (["--header=Authorization: Bearer leak3"], "leak3"),
    (["-c", 'TOKEN="leak4 more" srv'], "leak4"),
    (["-eGITHUB_TOKEN=leak5"], "leak5"),
])
def test_mcp_arg_secrets_never_reach_the_lock(tmp_path, args, secret):
    profile = load_profile(write_profile(
        tmp_path, BASE + '[mcp.s]\ncommand = "srv"\nargs = ' + json.dumps(args) + "\n"))
    text = lock_to_toml(capture_static(profile))
    assert secret not in text
    if secret == "leak4":
        assert "more" not in text
    assert [n for n in profile.notices if n.key.startswith("mcp.s.args")]


def test_plain_mcp_args_kept_and_quiet(tmp_path):
    args = ["--port", "8080", "-v", "-p", "8080:80"]
    profile = load_profile(write_profile(
        tmp_path, BASE + '[mcp.s]\ncommand = "srv"\nargs = ' + json.dumps(args) + "\n"))
    assert capture_static(profile).config["mcp.s.args"] == args
    assert not [n for n in profile.notices if n.key.startswith("mcp.s.args")]


def test_url_path_credentials_are_documented():
    from sheath.lock_capture import _redact_url

    phrase = "a credential in a URL path is not detected; keep secrets in env"
    assert phrase in " ".join(_redact_url.__doc__.split())
    docs = Path(__file__).parent.parent / "docs" / "customizing.md"
    assert phrase in " ".join(docs.read_text(encoding="utf-8").split())


def test_static_config_role_description(tmp_path):
    lock = _capture(tmp_path, files={"agents/r.toml": 'description = "Checks the totals."\n'})
    assert lock.config["role.r.description"] == "Checks the totals."


def test_no_secret_values(tmp_path, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tv-secret")
    monkeypatch.setenv("EXAMPLE_KEY", "sk-secret")
    lock = _capture(tmp_path, """\
[mcp.x]
command = "/nonexistent"
env = { T = { env = "EXAMPLE_KEY" } }
""", base=BASE.replace('name = "m1"\n', 'name = "m1"\nbase_url = "https://models.example.test/v1"\n'
                       'api_key = { env = "EXAMPLE_KEY" }\n'))
    out = lock_to_toml(lock)
    assert "tv-secret" not in out and "sk-secret" not in out
    assert "env:EXAMPLE_KEY" in out


# --- agents ---------------------------------------------------------------------------------

def test_fragments_after_overrides(tmp_path):
    lock = _capture(tmp_path, files={
        "instructions/core.append.md": "Extra.\n",
        "agents/checker.toml": ('description = "Checks."\n'
                                '[instructions.override]\nsubagent = { append = "Table." }\n')})
    top = _agent(lock)
    assert top.fragments["core"].endswith("Extra.")
    assert top.fragments["core"].startswith(FRAGMENTS["core"].default)
    assert "subagent" not in top.fragments
    checker = _agent(lock, "checker")
    assert checker.fragments["subagent"].endswith("Table.")
    assert "agents/checker/" in checker.fragments["subagent"]
    assert "<path>" not in checker.fragments["subagent"]
    # A role inherits nothing from the top agent: its core is the default.
    assert checker.fragments["core"] == FRAGMENTS["core"].default


def test_fragments_by_bundle_and_behavior(tmp_path):
    lock = _capture(tmp_path, '[behaviors]\nplan = true\ntodos = true\n', base=BASE.replace(
        '[agent]\nname = "t"\n', '[agent]\nname = "t"\nbundles = ["files", "deliver"]\n'))
    top = _agent(lock)
    # deliver needs a host publish callback, which a profile cannot give: it is inert.
    assert set(top.fragments) == {"core", "bundle.files", "behavior.plan", "behavior.todos",
                                  "input_trees"}
    assert top.fragments["bundle.files"] == FRAGMENTS["bundle.files"].default
    assert top.fragments["input_trees"] == FRAGMENTS["input_trees"].default
    assert top.fragments["behavior.todos"] == FRAGMENTS["behavior.todos"].default
    assert top.fragments["behavior.plan"] == FRAGMENTS["behavior.plan"].default
    assert {t.name for t in top.tools} == {*BUNDLE_TOOL_NAMES["files"], *CORE_TOOL_NAMES}


def test_fragments_of_delegation(tmp_path):
    lock = _capture(tmp_path, '[spawn]\nmodels = ["m1"]\nmax_depth = 2\n', files={
        "agents/a.toml": 'description = "A."\ncan_spawn = true\nwrite_to = ["shared/x"]\n',
        "agents/b.toml": 'description = "B."\n'})
    top = _agent(lock)
    assert "delegation.provider" in top.fragments
    assert "delegation.top_messaging" in top.fragments
    a, b = _agent(lock, "a"), _agent(lock, "b")
    assert "delegation.provider" in a.fragments
    assert "delegation.provider" not in b.fragments
    assert "delegation.top_messaging" not in a.fragments
    assert "shared/x" in a.fragments["subagent"]
    assert a.write_to == ("shared/x",)


def test_role_without_spawn_has_no_delegation(tmp_path):
    lock = _capture(tmp_path, files={"agents/a.toml": 'description = "A."\ncan_spawn = false\n'})
    top = _agent(lock)
    assert "delegation.provider" in top.fragments          # it delegates to the role
    assert "delegation.top_messaging" not in top.fragments  # no spawn policy: no messaging
    assert "delegation.provider" not in _agent(lock, "a").fragments


def test_no_workspace_path_in_the_lock(tmp_path):
    lock = _capture(tmp_path, files={
        "agents/a.toml": 'description = "A."\nwrite_to = ["shared/x"]\n'})
    out = lock_to_toml(lock)
    import tempfile
    assert tempfile.gettempdir() not in out
    assert "/private/" not in out and "/tmp/" not in out


def test_builtin_tool_schemas(tmp_path):
    lock = _capture(tmp_path, '[tool_descriptions]\nread_file = "Read one file."\n')
    read_file = _tool(_agent(lock), "read_file")
    assert read_file.source == "builtin"
    assert read_file.description == "Read one file."
    schema = json.loads(read_file.parameters)
    assert "properties" in schema and "path" in schema["properties"]
    other = _tool(_agent(lock), "write_file")
    assert other.description.startswith("Write `content` to a file")


def test_schemas_read_as_written_in_the_lock(tmp_path):
    """A JSON Schema is a literal multi-line string in the lock: its quotes are not escaped,
    so a schema change diffs as plain JSON lines."""
    lock = _capture(tmp_path)
    out = lock_to_toml(lock)
    params = _tool(_agent(lock), "read_file").parameters
    assert f"parameters = '''\n{params}'''" in out
    assert '"type": "object"' in out and '\\"type\\"' not in out
    assert lock_from_toml(out) == lock


def test_host_tools_listed_by_reference(tmp_path):
    lock = _capture(tmp_path, '[tools]\npython = ["tools.stats:mean"]\n',
                    {"tools/__init__.py": "", "tools/stats.py": "def mean(xs): ...\n"})
    assert ToolLock(name="tools.stats:mean", source="host:tools.stats:mean", description="",
                    parameters=None) in _agent(lock).tools


def test_role_tools_listed(tmp_path):
    lock = _capture(tmp_path, files={
        "tools/__init__.py": "", "tools/stats.py": "def mean(xs): ...\n",
        "agents/calc.toml": ('description = "Calc."\nbundles = ["files"]\n'
                             '[tool_descriptions]\nread_file = "Calc reads."\n'
                             '[tools]\npython = ["tools.stats:mean"]\n'
                             '[mcp.p]\ncommand = "/nonexistent"\n')})
    calc = _agent(lock, "calc")
    assert {t.name for t in calc.tools} == {*BUNDLE_TOOL_NAMES["files"], *CORE_TOOL_NAMES,
                                            "tools.stats:mean"}
    assert _tool(calc, "read_file").description == "Calc reads."
    assert _tool(_agent(lock), "read_file").description != "Calc reads."
    assert not any(t.source.startswith("mcp:") for a in lock.agents for t in a.tools)


# --- code -----------------------------------------------------------------------------------

def test_code_digests(tmp_path):
    files = {"tools/__init__.py": "", "tools/stats.py": "def mean(xs): return 1\n",
             "tools/__pycache__/x.pyc": "junk", "tools/sub/deep.py": "X = 1\n"}
    folder = write_profile(tmp_path, BASE, files)
    lock = capture_static(load_profile(folder))
    assert [c.path for c in lock.code] == ["tools/__init__.py", "tools/stats.py",
                                           "tools/sub/deep.py"]
    assert lock.code[1] == CodeLock("tools/stats.py", hashlib.sha256(
        b"def mean(xs): return 1\n").hexdigest())
    (folder / "tools" / "stats.py").write_text("def mean(xs): return 2\n", encoding="utf-8")
    after = capture_static(load_profile(folder))
    assert after.code[0] == lock.code[0] and after.code[2] == lock.code[2]
    assert after.code[1] != lock.code[1]


def test_code_digests_ignore_stray_pyc(tmp_path):
    lock = _capture(tmp_path, files={"tools/__init__.py": "", "tools/old.pyc": "junk"})
    assert [c.path for c in lock.code] == ["tools/__init__.py"]


def test_no_tools_folder_no_code(tmp_path):
    assert _capture(tmp_path).code == ()


# --- no code runs ---------------------------------------------------------------------------

def test_static_runs_no_code(tmp_path, monkeypatch):
    import socket
    import subprocess

    def refuse(*a, **k):
        raise AssertionError("capture_static must not start a process or open a connection")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    before = set(sys.modules)
    lock = _capture(tmp_path, '[tools]\npython = ["tools.stats:mean"]\n'
                              '[mcp.s]\ncommand = "/nonexistent"\n',
                    {"tools/__init__.py": "", "tools/stats.py": "raise RuntimeError('ran')\n"})
    assert [c.path for c in lock.code] == ["tools/__init__.py", "tools/stats.py"]
    assert not any(m.startswith("_sheath_profile_") for m in set(sys.modules) - before)


def test_static_touches_nothing_outside(tmp_path):
    folder = write_profile(tmp_path, BASE)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    capture_static(load_profile(folder))
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before


def test_static_is_deterministic(tmp_path):
    files = {"tools/__init__.py": "", "tools/stats.py": "def mean(xs): ...\n",
             "agents/b.toml": 'description = "B."\nwrite_to = ["x"]\n',
             "agents/a.toml": 'description = "A."\n'}
    folder = write_profile(tmp_path, BASE + '[tools]\npython = ["tools.stats:mean"]\n', files)
    lock = capture_static(load_profile(folder))
    one = lock_to_toml(lock)
    two = lock_to_toml(capture_static(load_profile(folder)))
    assert one == two
    assert lock_from_toml(one) == lock


# --- the same text a run sends --------------------------------------------------------------

_BUILTIN = {*CORE_TOOL_NAMES, *(n for names in BUNDLE_TOOL_NAMES.values() for n in names)}


class SchemaRecorder(RecordingChatClient):
    """Also records the JSON Schema of each function tool it is sent, by name."""

    def __init__(self, script) -> None:
        super().__init__(script)
        self.schemas: dict[str, str] = {}

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        for t in options.get("tools") or []:
            if hasattr(t, "parameters"):
                self.schemas.setdefault(t.name, json.dumps(t.parameters(), sort_keys=True,
                                                           indent=1))
        return super()._inner_get_response(messages=messages, stream=stream, options=options,
                                           **kwargs)


# Locked as templates, not sent as such: input_trees only when a tree is staged, and the top
# agent's subagent preamble only to the children it spawns.
_NOT_SENT = {"": {"input_trees", "subagent"}}


def _assert_sent(agent, request, schemas) -> None:
    for name, body in agent.fragments.items():
        if name in _NOT_SENT.get(agent.path, {"input_trees"}):
            continue
        assert body in request.instructions, name
    locked = {t.name: t for t in agent.tools if t.source == "builtin"}
    sent = {n for n in request.tools if n in _BUILTIN}
    assert sent == set(locked)
    for name, t in locked.items():
        assert request.tools[name] == t.description, name
        assert schemas[name] == t.parameters, name


def test_fragments_match_a_real_run(tmp_path):
    folder = write_profile(tmp_path, BASE + """\
[behaviors]
plan = true
todos = true
verify = true
[spawn]
models = ["m1"]
[tool_descriptions]
read_file = "Read one file."
[instructions.override]
"bundle.web" = { append = "Cite sources." }
""", {"agents/a.toml": 'description = "A."\n'})
    profile = load_profile(folder)
    lock = capture_static(profile)
    client = SchemaRecorder([text("ok")])
    Sheath.from_profile(profile, client=client, client_factory=fake_client_factory).solve("go")
    _assert_sent(_agent(lock), client.requests[0], client.schemas)


def test_role_fragments_match_a_real_run(tmp_path):
    folder = write_profile(tmp_path, BASE + '[spawn]\nmodels = ["m1"]\nmax_depth = 2\n', {
        "instructions/core.append.md": "TOP-ONLY-CORE.\n",
        "agents/a.toml": ('description = "A."\ncan_spawn = true\nbundles = ["files"]\n'
                          'write_to = ["shared/./x"]\n[behaviors]\nverify = true\ntodos = true\n'
                          '[tool_descriptions]\nread_file = "A reads."\n'
                          '[instructions.override]\nsubagent = { append = "Table." }\n')})
    profile = load_profile(folder)
    lock = capture_static(profile)
    built: list[SchemaRecorder] = []

    def factory(model: str) -> SchemaRecorder:
        built.append(SchemaRecorder([text("done")]))
        return built[-1]

    top = RecordingChatClient([
        tool_call("background_agents_start_task",
                  {"agent_name": "a", "input": "x", "description": "d"}, "c1"),
        tool_call("background_agents_wait_for_first_completion", {"task_ids": [1]}, "c2"),
        tool_call("background_agents_get_task_results", {"task_id": 1}, "c3"),
        text("ok")])
    Sheath.from_profile(profile, client=top, client_factory=factory).solve("go")
    (client,) = [c for c in built if c.requests]
    request = client.requests[0]
    a = _agent(lock, "a")
    assert a.write_to == ("shared/x",)
    assert "TOP-ONLY-CORE." not in request.instructions
    assert "TOP-ONLY-CORE." not in a.fragments["core"]
    _assert_sent(a, request, client.schemas)


# --- what a spawned child inherits ------------------------------------------------------------

def test_spawn_locks_the_top_agents_subagent_preamble(tmp_path):
    lock = _capture(tmp_path, '[spawn]\nmodels = ["m1"]\n[instructions.override]\n'
                              'subagent = { append = "SPAWNED-PREAMBLE-OVERRIDE." }\n')
    preamble = _agent(lock).fragments["subagent"]
    assert preamble == FRAGMENTS["subagent"].default + "\n\nSPAWNED-PREAMBLE-OVERRIDE."
    assert "<path>" in preamble and "<grants>" in preamble      # filled per spawned child
    assert "SPAWNED-PREAMBLE-OVERRIDE." in lock_to_toml(lock)


def test_no_spawn_no_top_subagent_preamble(tmp_path):
    lock = _capture(tmp_path, '[instructions.override]\nsubagent = { append = "X." }\n',
                    {"agents/a.toml": 'description = "A."\n'})
    assert "subagent" not in _agent(lock).fragments


def test_a_spawning_roles_preamble_override_is_locked(tmp_path):
    lock = _capture(tmp_path, '[spawn]\nmodels = ["m1"]\nmax_depth = 2\n', {
        "agents/a.toml": ('description = "A."\ncan_spawn = true\n'
                          '[instructions.override]\nsubagent = { replace = "Mine: <path> '
                          '<grants> ROLE-CHILD-OVERRIDE." }\n')})
    assert _agent(lock, "a").fragments["subagent"] == "Mine: a  ROLE-CHILD-OVERRIDE."


# --- secrets in config ----------------------------------------------------------------------

@pytest.mark.parametrize("key", ["base_url", "azure_endpoint"])
def test_endpoint_credentials_never_reach_the_lock(tmp_path, monkeypatch, key):
    monkeypatch.setenv("EXAMPLE_KEY", "k")
    provider = "" if key == "base_url" else 'provider = "azure_openai"\n'
    url = "https://user:tok-SECRET-1@models.example.test/v1?api_key=tok-SECRET-2&v=1"
    lock = _capture(tmp_path, base=BASE.replace('name = "m1"\n', f'name = "m1"\n{provider}'
                                                f'{key} = "{url}"\n'
                                                'api_key = { env = "EXAMPLE_KEY" }\n'))
    out = lock_to_toml(lock)
    assert "tok-SECRET" not in out and "user:" not in out
    assert lock.config[f"model.{key}"] == "https://***@models.example.test/v1?api_key=***&v=1"


def test_plain_endpoint_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("EXAMPLE_KEY", "k")
    url = "https://models.example.test:8443/v1?v=1"
    lock = _capture(tmp_path, base=BASE.replace('name = "m1"\n', f'name = "m1"\nbase_url = '
                                                f'"{url}"\napi_key = {{ env = "EXAMPLE_KEY" }}\n'))
    assert lock.config["model.base_url"] == url


_SECRETISH = re.compile(r"key|token|secret|password", re.IGNORECASE)


def test_no_config_key_names_a_secret(tmp_path):
    """Every config dataclass field is captured; a key whose name suggests a secret fails here
    until it is reviewed and added to the capture's allow-list."""
    from sheath.lock_capture import REVIEWED_CONFIG_KEYS

    lock = _capture(tmp_path, '[spawn]\nmodels = ["m1"]\n', {
        "agents/a.toml": 'description = "A."\n'})
    flagged = {k for k in lock.config
               if _SECRETISH.search(re.sub(r"^role\.[^.]+\.", "role.<name>.", k))}
    assert flagged <= set(REVIEWED_CONFIG_KEYS)
    assert "model.api_key" in REVIEWED_CONFIG_KEYS


def test_a_new_secretish_config_field_fails(tmp_path):
    import dataclasses

    @dataclasses.dataclass
    class FetchWithToken(FetchConfig):
        auth_token: str = "tok-SECRET"

    profile = load_profile(write_profile(tmp_path, BASE))
    profile = dataclasses.replace(profile, config=dataclasses.replace(
        profile.config, fetch=FetchWithToken()))
    with pytest.raises(LockError, match="fetch.auth_token"):
        capture_static(profile)


def test_a_role_named_like_a_secret_is_fine(tmp_path):
    lock = _capture(tmp_path, files={"agents/secret_keeper.toml": 'description = "S."\n'})
    assert lock.config["role.secret_keeper.can_spawn"] is False


# --- linked folders under tools/ ------------------------------------------------------------

def test_a_linked_folder_inside_the_profile_is_walked(tmp_path):
    import os

    folder = write_profile(tmp_path, BASE, {"tools/__init__.py": "", "lib_real/x.py": "X=1\n"})
    os.symlink(folder / "lib_real", folder / "tools" / "lib")
    lock = capture_static(load_profile(folder))
    assert [c.path for c in lock.code] == ["tools/__init__.py", "tools/lib/x.py"]
    assert lock.code[1].sha256 == hashlib.sha256(b"X=1\n").hexdigest()


def test_a_linked_folder_outside_the_profile_is_recorded_by_target(tmp_path):
    import os

    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "y.py").write_text("SECRET_CODE = 1\n", encoding="utf-8")
    folder = write_profile(tmp_path, BASE, {"tools/__init__.py": ""})
    os.symlink(outside, folder / "tools" / "ext")
    lock = capture_static(load_profile(folder))
    assert [c.path for c in lock.code] == ["tools/__init__.py", "tools/ext"]
    assert lock.code[1].sha256 == hashlib.sha256(
        b"link: " + os.fsencode(str(outside))).hexdigest()
    # Retargeting the link changes its digest.
    other = tmp_path / "other"
    other.mkdir()
    (folder / "tools" / "ext").unlink()
    os.symlink(other, folder / "tools" / "ext")
    assert capture_static(load_profile(folder)).code[1] != lock.code[1]


def test_a_link_loop_under_tools_terminates(tmp_path):
    import os

    folder = write_profile(tmp_path, BASE, {"tools/__init__.py": ""})
    os.symlink(folder / "tools", folder / "tools" / "again")
    lock = capture_static(load_profile(folder))
    assert [c.path for c in lock.code] == ["tools/__init__.py", "tools/again"]


# === full capture ============================================================================

PROGRESS_SERVER = Path(__file__).parent / "fixtures" / "mcp_progress_server.py"
STDIO = f"""\
[mcp.progress]
command = {str(sys.executable)!r}
args = [{str(PROGRESS_SERVER)!r}]
"""
STATS = {"tools/__init__.py": "",
         "tools/stats.py": ('def mean(values: list[float]) -> str:\n'
                            '    """The mean of values."""\n'
                            '    return str(sum(values) / len(values))\n')}


def _full(tmp_path, extra: str = "", files: dict[str, str] | None = None, base: str = BASE):
    return asyncio.run(capture_full(load_profile(write_profile(tmp_path, base + extra, files))))


def test_full_records_the_request(tmp_path):
    lock = _full(tmp_path, "[behaviors]\ntodos = true\n", {"instructions.md": "Domain rules.\n"})
    assert lock.capture == "full"
    top = _agent(lock)
    assert "Domain rules." in top.instructions
    todos = [t for t in top.tools if t.name.startswith("todos_")]
    assert todos and all(t.source == "builtin" for t in todos)
    assert all(t.parameters is not None for t in top.tools)


def test_full_reuses_the_static_parts(tmp_path):
    """Everything the static capture records is in the full one, unchanged: the full capture
    adds instructions and the tools as sent, and the built-in tools are the same text."""
    folder = write_profile(tmp_path, BASE + '[behaviors]\nplan = true\n[spawn]\nmodels = ["m1"]\n'
                           '[tools]\npython = ["tools.stats:mean"]\n',
                           {**STATS, "agents/a.toml": 'description = "A."\nwrite_to = ["x"]\n'})
    profile = load_profile(folder)
    static = capture_static(profile)
    full = asyncio.run(capture_full(profile))
    for name in ("versions", "config", "models", "code"):
        assert getattr(full, name) == getattr(static, name), name
    assert [a.path for a in full.agents] == [a.path for a in static.agents]
    for s, f in zip(static.agents, full.agents):
        assert f.fragments == s.fragments and f.write_to == s.write_to
        sent = {t.name: t for t in f.tools}
        for t in s.tools:
            if t.source == "builtin":
                assert sent[t.name] == t, t.name
        # Each fragment is in the text sent, except the two templates filled per run.
        for name, body in f.fragments.items():
            if name not in _NOT_SENT.get(f.path, {"input_trees"}):
                assert body in f.instructions, (f.path, name)


def test_full_host_tool_schema(tmp_path):
    lock = _full(tmp_path, '[tools]\npython = ["tools.stats:mean"]\n', STATS)
    mean = _tool(_agent(lock), "mean")
    assert mean.source == "host:tools.stats:mean"
    assert mean.description == "The mean of values."
    schema = json.loads(mean.parameters)
    assert "values" in schema["properties"]
    assert mean.parameters == json.dumps(schema, sort_keys=True, indent=1)


def test_full_framework_tool_by_its_own_name(tmp_path):
    lock = _full(tmp_path, '[tools]\npython = ["tools.fw:pct"]\n', {
        "tools/__init__.py": "",
        "tools/fw.py": ("from agent_framework import tool\n\n\n"
                        "@tool(name=\"pct\", description=\"Percent of a part.\")\n"
                        "def pct(part: float, whole: float) -> str:\n"
                        "    return str(100 * part / whole)\n")})
    pct = _tool(_agent(lock), "pct")
    assert pct.source == "host:tools.fw:pct"
    assert pct.description == "Percent of a part."
    assert set(json.loads(pct.parameters)["properties"]) == {"part", "whole"}
    assert "tool" not in {t.name for t in _agent(lock).tools}


def test_full_mcp_tools_and_server(tmp_path):
    lock = _full(tmp_path, STDIO)
    slow = _tool(_agent(lock), "slow")
    assert slow.source == "mcp:progress"
    assert "n" in json.loads(slow.parameters)["properties"]
    (server,) = lock.mcp
    assert server.name == "progress"
    assert server.server == "statusfixture"   # the name the server reports
    assert server.version is None             # it reports an empty version


VERSIONED_SERVER = """\
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("versioned-srv", version="9.9.9")


@mcp.tool()
def ping() -> str:
    \"\"\"Ping.\"\"\"
    return "pong"


if __name__ == "__main__":
    mcp.run()
"""


def test_full_mcp_reported_version_and_prefix(tmp_path, monkeypatch):
    folder = write_profile(tmp_path, BASE + f"""\
[mcp.v]
command = {str(sys.executable)!r}
args = ["servers/versioned.py"]
tool_name_prefix = "v_"
""", {"servers/versioned.py": VERSIONED_SERVER})
    monkeypatch.chdir(folder)   # the server's path is relative to the profile folder
    lock = asyncio.run(capture_full(load_profile(folder)))
    assert [(m.name, m.server, m.version) for m in lock.mcp] == [("v", "versioned-srv", "9.9.9")]
    names = {t.name for t in _agent(lock).tools if t.source == "mcp:v"}
    assert names == {"v_ping"}       # as the model sees it, prefix included


def test_full_role_mcp_tools(tmp_path):
    lock = _full(tmp_path, files={"agents/r.toml": 'description = "R."\n' + STDIO})
    assert _tool(_agent(lock, "r"), "slow").source == "mcp:progress"
    assert "slow" not in {t.name for t in _agent(lock).tools}
    assert [m.name for m in lock.mcp] == ["progress"]


def test_full_closes_mcp_servers(tmp_path, monkeypatch):
    from agent_framework import MCPStdioTool

    closed: list = []
    real = MCPStdioTool.close

    async def close(self, *a, **k):
        closed.append(self.name)
        return await real(self, *a, **k)

    monkeypatch.setattr(MCPStdioTool, "close", close)
    _full(tmp_path, STDIO)
    assert "progress" in closed


def _spy_mcp(monkeypatch) -> tuple[list, list]:
    from agent_framework import MCPStdioTool

    opened: list = []
    closed: list = []
    real_connect, real_close = MCPStdioTool.connect, MCPStdioTool.close

    async def connect(self, *a, **k):
        await real_connect(self, *a, **k)
        opened.append(self.name)

    async def close(self, *a, **k):
        closed.append(self.name)
        return await real_close(self, *a, **k)

    monkeypatch.setattr(MCPStdioTool, "connect", connect)
    monkeypatch.setattr(MCPStdioTool, "close", close)
    return opened, closed


def test_full_closes_a_connected_server_when_a_later_one_fails(tmp_path, monkeypatch):
    """A role's server connects first (roles are built before the top agent's own servers);
    the top agent's then fails: the capture fails naming it, and the role's is closed."""
    opened, closed = _spy_mcp(monkeypatch)
    with pytest.raises(LockError, match="'gone'"):
        _full(tmp_path, '[mcp.gone]\ncommand = "/nonexistent"\n',
              {"agents/r.toml": 'description = "R."\n' + STDIO})
    assert opened == ["progress"]
    assert "progress" in closed


def test_full_one_mcp_entry_per_declaring_agent(tmp_path):
    """The top agent and a role each declare a server named alike: two servers run, and the
    lock has an entry for each, even though they report the same."""
    lock = _full(tmp_path, STDIO, {"agents/r.toml": 'description = "R."\n' + STDIO})
    assert [(m.name, m.server) for m in lock.mcp] == [("progress", "statusfixture")] * 2
    assert lock_to_toml(lock).count("[[mcp]]") == 2
    assert lock_from_toml(lock_to_toml(lock)) == lock


def test_full_leaves_a_module_level_mcp_tool_as_it_was(tmp_path):
    """A profile tool that is a module-level MCP tool object gets its own connect back."""
    from agent_framework import MCPStdioTool

    from sheath.profile_build import _private_name

    folder = write_profile(tmp_path, BASE + '[tools]\npython = ["tools.srv:server"]\n', {
        "tools/__init__.py": "",
        "tools/srv.py": ("from agent_framework import MCPStdioTool\n"
                         f"server = MCPStdioTool(name='mod', command={str(sys.executable)!r}, "
                         f"args=[{str(PROGRESS_SERVER)!r}])\n")})
    profile = load_profile(folder)
    lock = asyncio.run(capture_full(profile))
    assert _tool(_agent(lock), "slow").source == "host:tools.srv:server"
    server = sys.modules[_private_name(profile.root) + ".srv"].server
    assert "connect" not in vars(server)
    assert server.connect.__func__ is MCPStdioTool.connect


def test_full_unreachable_mcp(tmp_path):
    with pytest.raises(LockError, match="unreachable"):
        _full(tmp_path, '[mcp.unreachable]\ncommand = "/nonexistent"\n')


def test_full_unreachable_role_mcp(tmp_path):
    with pytest.raises(LockError, match="gone"):
        _full(tmp_path, files={"agents/r.toml": 'description = "R."\n'
                                                '[mcp.gone]\ncommand = "/nonexistent"\n'})


def test_full_roles_captured(tmp_path):
    lock = _full(tmp_path, files={"agents/checker.toml": 'description = "Checks."\n',
                                  "agents/checker.md": "CHECKER-RULES.\n"})
    checker = _agent(lock, "checker")
    assert isinstance(checker, AgentLock)
    assert "You are a sub-agent" in checker.instructions
    assert "agents/checker" in checker.instructions
    assert "CHECKER-RULES." in checker.instructions
    assert "CHECKER-RULES." not in _agent(lock).instructions
    # The top agent delegates to it; the role does not delegate.
    assert "checker: Checks." in _agent(lock).instructions
    assert any(t.name.startswith("background_agents_") for t in _agent(lock).tools)
    assert not any(t.name.startswith("background_agents_") for t in checker.tools)


def test_full_role_host_tool(tmp_path):
    lock = _full(tmp_path, files={**STATS, "agents/r.toml": (
        'description = "R."\n[tools]\npython = ["tools.stats:mean"]\n')})
    assert _tool(_agent(lock, "r"), "mean").source == "host:tools.stats:mean"
    assert "mean" not in {t.name for t in _agent(lock).tools}


def test_full_is_reproducible(tmp_path, monkeypatch):
    made: list[str] = []
    real = tempfile.mkdtemp

    def spy(*a, **k):
        made.append(real(*a, **k))
        return made[-1]

    monkeypatch.setattr(tempfile, "mkdtemp", spy)
    folder = write_profile(tmp_path, BASE + '[behaviors]\ntodos = true\n[spawn]\nmodels = ["m1"]\n'
                           '[tools]\npython = ["tools.stats:mean"]\n' + STDIO,
                           {**STATS, "agents/b.toml": 'description = "B."\nwrite_to = ["x"]\n',
                            "agents/a.toml": 'description = "A."\n'})
    one = lock_to_toml(asyncio.run(capture_full(load_profile(folder))))
    two = lock_to_toml(asyncio.run(capture_full(load_profile(folder))))
    assert one == two
    assert lock_from_toml(one).capture == "full"
    assert made   # the captures did use temporary folders
    for path in {*made, *(str(Path(p).resolve()) for p in made), str(tmp_path),
                 str(tmp_path.resolve())}:
        assert path not in one, path
    assert "sheath-lock-" not in one
    assert not any(Path(p).exists() for p in made)   # removed afterwards


_CAPTURE_SCRIPT = """\
import asyncio, sys
from sheath import load_profile
from sheath.lock import lock_to_toml
from sheath.lock_capture import capture_full
sys.stdout.write(lock_to_toml(asyncio.run(capture_full(load_profile(sys.argv[1])))))
"""


def test_full_is_reproducible_across_processes(tmp_path):
    """Separate processes with different hash seeds (so set and str-hash order differ)
    write the same lock."""
    import os
    import subprocess

    folder = write_profile(tmp_path, BASE + '[behaviors]\ntodos = true\n[spawn]\nmodels = ["m1"]\n'
                           '[tools]\npython = ["tools.stats:mean"]\n' + STDIO,
                           {**STATS, "agents/b.toml": 'description = "B."\n',
                            "agents/a.toml": 'description = "A."\nwrite_to = ["x", "y"]\n'})
    outs = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run([sys.executable, "-c", _CAPTURE_SCRIPT, str(folder)], env=env,
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        outs.append(done.stdout)
    assert outs[0] == outs[1]
    assert lock_from_toml(outs[0]).capture == "full"


def test_full_scrubs_the_workspace(tmp_path, monkeypatch):
    """A workspace path that reaches the text sent is recorded as <workspace>."""
    import sheath.lock_capture as lc

    seen: list[str] = []
    real = tempfile.mkdtemp

    def spy(*a, **k):
        seen.append(real(*a, **k))
        return seen[-1]

    monkeypatch.setattr(tempfile, "mkdtemp", spy)
    real_run = lc._run_capture

    async def run(*a, **k):
        out = await real_run(*a, **k)
        out.agents[""].instructions += f"\nworkspace: {Path(seen[-1]).resolve()}"
        out.agents[""].instructions += f"\nunresolved: {seen[-1]}"
        return out

    monkeypatch.setattr(lc, "_run_capture", run)
    lock = _full(tmp_path)
    assert _agent(lock).instructions.endswith("\nworkspace: <workspace>\nunresolved: <workspace>")


def test_full_refuses_a_lock_with_a_temporary_path(tmp_path, monkeypatch):
    """A workspace path that escapes the scrubbing (in a spelling it does not know) stops the
    capture instead of reaching the lock."""
    import sheath.lock_capture as lc

    real_run = lc._run_capture

    async def run(profile, root):
        out = await real_run(profile, root)
        out.agents[""].instructions += f"\nworkspace: {root}"
        return out

    monkeypatch.setattr(lc, "_run_capture", run)
    monkeypatch.setattr(lc, "_scrub", lambda text, roots: text)
    with pytest.raises(LockError, match="temporary workspace"):
        _full(tmp_path)


def test_full_makes_no_model_call(tmp_path, monkeypatch):
    from agent_framework.openai import OpenAIChatClient

    def refuse(self, *a, **k):
        raise AssertionError("capture_full must not build a model client")

    monkeypatch.setattr(OpenAIChatClient, "__init__", refuse)
    lock = _full(tmp_path, files={"agents/r.toml": 'description = "R."\nmodel = "m2"\n'})
    assert {a.path for a in lock.agents} == {"", "r"}


def test_full_factory_provider_imports_no_factory(tmp_path):
    from profile_helpers import FACTORY_MODEL

    base = BASE.replace('[model]\nname = "m1"\n', FACTORY_MODEL)
    lock = _full(tmp_path, base=base, files={
        "tools/__init__.py": "", "tools/client.py": "raise RuntimeError('factory imported')\n"})
    assert lock.models == {"": "m1"}


def test_full_needs_no_container(tmp_path, monkeypatch):
    """The capture runs no code, so it needs no sandbox: the default (container) backend with
    no runtime available still captures."""
    import sheath.session as session_mod

    def refuse(*a, **k):
        raise AssertionError("capture_full must not build a sandbox")

    monkeypatch.delenv("SHEATH_SANDBOX_BACKEND", raising=False)
    monkeypatch.setattr(session_mod, "_build_sandbox", refuse)
    lock = _full(tmp_path, "[sandbox]\nrequire_isolation = true\n")
    assert lock.config["sandbox.require_isolation"] is True


def test_full_no_secret_values(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEATH_LOCK_TOKEN", SECRET_VALUE)
    monkeypatch.setenv("TAVILY_API_KEY", SECRET_VALUE + "-tavily")
    lock = _full(tmp_path, STDIO + 'env = { T = { env = "SHEATH_LOCK_TOKEN" } }\n')
    out = lock_to_toml(lock)
    assert SECRET_VALUE not in out
    assert _tool(_agent(lock), "slow").source == "mcp:progress"


SECRET_VALUE = "tok-SECRET-full-9b1e"


# --- the recording client --------------------------------------------------------------------

def test_recorder_snapshots_schemas_on_receipt():
    """A client further down that edits a tool's cached schema in place (as the Responses
    client adds additionalProperties) does not change what was recorded."""
    from agent_framework import Agent, FunctionTool

    def f(x: int) -> str:
        """F."""
        return ""

    tool = FunctionTool(func=f, name="f", description="F.")
    client = RecordingChatClient([text("ok")])
    asyncio.run(Agent(client, tools=[tool]).run("hi"))
    tool.parameters()["additionalProperties"] = False   # cached dict, edited in place
    (recorded,) = client.requests[0].tool_list
    assert recorded.name == "f" and recorded.description == "F."
    assert "additionalProperties" not in recorded.parameters
    assert recorded.parameters == json.dumps({k: v for k, v in tool.parameters().items()
                                              if k != "additionalProperties"},
                                             sort_keys=True, indent=1)
    assert recorded.tool is tool


def test_agent_instructions_recorded_by_both_captures(tmp_path):
    d = write_profile(tmp_path, BASE, {"instructions.md": "Be brief.\n",
                                       "agents/helper.toml": 'description = "Helps"\n',
                                       "agents/helper.md": "Help well.\n"})
    profile = load_profile(d)
    for lock in (capture_static(profile), asyncio.run(capture_full(profile))):
        assert _agent(lock).agent_instructions == profile.agent_instructions
        assert _agent(lock, "helper").agent_instructions == profile.subagents["helper"].instructions
    text = lock_to_toml(capture_static(profile))
    assert lock_from_toml(text) == capture_static(profile)


def test_no_agent_instructions_recorded_as_empty(tmp_path):
    """No instructions is ``""``: ``None`` means a lock that does not record them."""
    profile = load_profile(write_profile(tmp_path, BASE))
    assert profile.agent_instructions is None
    assert _agent(capture_static(profile)).agent_instructions == ""


# --- an MCP connect error never prints a declared secret ----------------------------------------

SECRET_URL = "http://bob:pwsecret1@127.0.0.1:9/mcp?code=urlsecret2&x=1"


def _failing_connect(monkeypatch):
    """Every streamable-HTTP MCP server fails to connect with an error that quotes its URL,
    as an HTTP client's error does."""
    from agent_framework import MCPStreamableHTTPTool

    async def connect(self, *args, **kwargs):
        raise RuntimeError(f"Client error '401 Unauthorized' for url '{SECRET_URL}'")

    monkeypatch.setattr(MCPStreamableHTTPTool, "connect", connect)


def test_mcp_connect_error_redacts_the_declared_url(tmp_path, monkeypatch):
    _failing_connect(monkeypatch)
    with pytest.raises(LockError) as info:
        _full(tmp_path, f'[mcp.remote]\nurl = "{SECRET_URL}"\n')
    message = str(info.value)
    assert "could not be connected" in message and "401 Unauthorized" in message
    assert "pwsecret1" not in message and "urlsecret2" not in message
    assert "code=***" in message


def test_redact_declared_secrets():
    from sheath.lock_capture import redact_declared
    from sheath.profile_tools import EnvRef, McpSpec

    servers = [McpSpec(name="a", transport="http", url=SECRET_URL,
                       headers={"Authorization": "Bearer hdrsecret3",
                                "X-Ref": EnvRef("SHEATH_TEST_UNSET_VAR")}),
               McpSpec(name="b", transport="stdio", command="srv",
                       args=("--token=argsecret4", "--port", "8080"),
                       env={"API_KEY": "envsecret5", "MODE": "fast"})]
    text = ("GET http://127.0.0.1:9/mcp?code=urlsecret2 with Bearer hdrsecret3; "
            "started srv --token=argsecret4 --port 8080 (API_KEY=envsecret5, MODE=fast); "
            f"url {SECRET_URL}")
    out = redact_declared(text, servers)
    for secret in ("pwsecret1", "urlsecret2", "hdrsecret3", "argsecret4", "envsecret5"):
        assert secret not in out, secret
    assert "--port 8080" in out and "MODE=fast" in out
    assert redact_declared("nothing to hide", servers) == "nothing to hide"


def test_role_timeout_is_recorded_only_when_set(tmp_path):
    """A role without one records no key, so a lock written before the key existed still
    matches."""
    c = _capture(tmp_path, files={
        "agents/slow.toml": 'description = "S."\ntimeout_s = 90\n',
        "agents/plain.toml": 'description = "P."\n'}).config
    assert c["role.slow.timeout_s"] == 90.0
    assert "role.plain.timeout_s" not in c
