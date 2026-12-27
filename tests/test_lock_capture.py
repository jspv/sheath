"""capture_static: what a profile folder turns into, recorded without running it."""

from __future__ import annotations

import hashlib
import json
import re
import sys

import pytest

from profile_helpers import fake_client_factory, write_profile
from sheath import FRAGMENTS, Sheath, load_profile
from sheath.bundles import BUNDLE_TOOL_NAMES, CORE_TOOL_NAMES
from sheath.config import DocumentConfig, FetchConfig, SandboxConfig, SearchConfig, SheathConfig
from sheath.lock import CodeLock, ToolLock, lock_from_toml, lock_to_toml
from sheath.lock_capture import capture_static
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
    nested = ("model", "root_dir", "cleanup", "sandbox", "fetch", "search", "documents")
    expected = [f"limits.{n}" for n in _fields(SheathConfig) if n not in nested]
    expected += [f"sandbox.{n}" for n in _fields(SandboxConfig)]
    expected += [f"fetch.{n}" for n in _fields(FetchConfig)]
    expected += [f"search.{n}" for n in _fields(SearchConfig) if n != "api_key"]
    expected += [f"documents.{n}" for n in _fields(DocumentConfig)]
    expected += ["agent.bundles", "behaviors.plan", "behaviors.todos", "behaviors.verify"]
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

    from sheath.lock import LockError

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
