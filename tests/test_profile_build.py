"""Sheath.from_profile: a loaded profile becomes a working Sheath."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from agent_framework import MCPStdioTool, MCPStreamableHTTPTool

import profile_helpers
from profile_helpers import write_profile
from sheath import FRAGMENTS, Behaviors, Profile, ProfileError, Sheath, SubagentSpec, load_profile
from sheath.api import ToolFactory
from sheath.bundles import BUNDLE_TOOL_NAMES, CORE_TOOL_NAMES
from sheath.profile_build import build_sheath_kwargs
from sheath.testing import RecordingChatClient, StubChatClient, text, tool_call

PROGRESS_SERVER = Path(__file__).parent / "fixtures" / "mcp_progress_server.py"

BASE = """\
format = 1
[agent]
name = "t"
bundles = ["files"]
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


def _profile(tmp_path, extra: str = "", files: dict[str, str] | None = None,
             base: str = BASE) -> Path:
    return write_profile(tmp_path, base + extra, files)


def _tool_results(messages) -> list[str]:
    return [str(c.result) for m in messages for c in m.contents if c.type == "function_result"]


def _problem(err: pytest.ExceptionInfo) -> tuple[str, str, str]:
    (p,) = err.value.problems
    return p.file, p.key, p.message


# --- the run ----------------------------------------------------------------------------------

def test_profile_settings_reach_the_run(tmp_path):
    folder = _profile(tmp_path, """\
[behaviors]
plan = true
[tool_descriptions]
read_file = "Read one file."
""", {"instructions.md": "Domain rules."})
    client = RecordingChatClient([text("ok")])
    Sheath.from_profile(folder, client=client).solve("go")
    request = client.requests[0]
    assert "Domain rules." in request.instructions
    assert FRAGMENTS["behavior.plan"].default in request.instructions
    assert set(request.tools) == {*BUNDLE_TOOL_NAMES["files"], *CORE_TOOL_NAMES}
    assert request.tools["read_file"] == "Read one file."


TOOLS_FILES = {
    "tools/__init__.py": "",
    "tools/_fmt.py": "def fmt(x):\n    return f'mean={x}'\n",
    "tools/stats.py": (
        "from ._fmt import fmt\n\n\n"
        "def mean(values: list[float]) -> str:\n"
        "    \"\"\"The mean of values.\"\"\"\n"
        "    return fmt(sum(values) / len(values))\n"),
}


def test_local_tool_package_is_called(tmp_path):
    folder = _profile(tmp_path, '[tools]\npython = ["tools.stats:mean"]\n', TOOLS_FILES)
    client = RecordingChatClient([tool_call("mean", {"values": [1, 2, 3]}), text("done")])
    result = Sheath.from_profile(folder, client=client).solve("go")
    assert result.error is None
    results = _tool_results(client.requests[1].messages)
    assert results and "2" in results[0]


def _which_profile(tmp_path, name: str, value: str) -> Path:
    return write_profile(tmp_path / name, BASE + '[tools]\npython = ["tools.stats:which"]\n', {
        "tools/__init__.py": "",
        "tools/stats.py": f"def which() -> str:\n    return {value!r}\n"})


def test_two_profiles_have_separate_tools(tmp_path):
    before = list(sys.path)
    a = build_sheath_kwargs(load_profile(_which_profile(tmp_path, "a", "A")))
    b = build_sheath_kwargs(load_profile(_which_profile(tmp_path, "b", "B")))
    assert [t() for t in a["tools"]] == ["A"]
    assert [t() for t in b["tools"]] == ["B"]
    assert sys.path == before
    loaded = [n for n, m in list(sys.modules.items())
              if str(getattr(m, "__file__", None) or "").startswith(str(tmp_path))]
    assert loaded and all(n.startswith("_sheath_profile_") for n in loaded)


def test_import_error_reported(tmp_path):
    folder = _profile(tmp_path, '[tools]\npython = ["tools.stats:mean"]\n', {
        "tools/__init__.py": "", "tools/stats.py": "raise RuntimeError('boom')\n"})
    with pytest.raises(ProfileError) as err:
        Sheath.from_profile(folder, client=StubChatClient([text("ok")]))
    file, key, message = _problem(err)
    assert (file, key) == ("sheath.toml", "tools.python[0]")
    assert "RuntimeError" in message and "boom" in message


def test_non_tool_attribute(tmp_path):
    folder = _profile(tmp_path, '[tools]\npython = ["json:__name__"]\n')
    with pytest.raises(ProfileError) as err:
        build_sheath_kwargs(load_profile(folder))
    assert _problem(err)[:2] == ("sheath.toml", "tools.python[0]")


def test_missing_attribute(tmp_path):
    folder = _profile(tmp_path, '[tools]\npython = ["json:no_such_thing"]\n')
    with pytest.raises(ProfileError) as err:
        build_sheath_kwargs(load_profile(folder))
    file, key, message = _problem(err)
    assert (file, key) == ("sheath.toml", "tools.python[0]") and "no_such_thing" in message


def test_installed_module_tool(tmp_path):
    folder = _profile(tmp_path, '[tools]\npython = ["profile_helpers:fake_client_factory"]\n')
    assert build_sheath_kwargs(load_profile(folder))["tools"] == [
        profile_helpers.fake_client_factory]


def test_caller_tools_skip_the_profile_imports(tmp_path):
    folder = _profile(tmp_path, '[tools]\npython = ["tools.stats:mean"]\n', {
        "tools/__init__.py": "", "tools/stats.py": "raise RuntimeError('boom')\n"})
    h = Sheath.from_profile(folder, client=StubChatClient([text("ok")]), tools=[])
    assert h._tools == []


# --- MCP --------------------------------------------------------------------------------------

STDIO = f"""\
[mcp.progress]
command = {str(sys.executable)!r}
args = [{str(PROGRESS_SERVER)!r}]
"""


def test_mcp_is_a_factory_per_conversation(tmp_path):
    kwargs = build_sheath_kwargs(load_profile(_profile(tmp_path, STDIO)))
    (factory,) = kwargs["tools"]
    assert isinstance(factory, ToolFactory)
    one, two = factory.build(), factory.build()
    assert isinstance(one, MCPStdioTool) and isinstance(two, MCPStdioTool) and one is not two
    assert one.command == sys.executable and one.args == [str(PROGRESS_SERVER)]
    assert one.env is None   # unset keys are not passed


def test_mcp_env_resolved_at_build(tmp_path, monkeypatch):
    monkeypatch.delenv("SHEATH_TEST_TOKEN", raising=False)
    profile = load_profile(_profile(tmp_path, STDIO + 'env = { T = { env = "SHEATH_TEST_TOKEN" }'
                                    ', MODE = "plain" }\n'))
    (factory,) = build_sheath_kwargs(profile)["tools"]
    monkeypatch.setenv("SHEATH_TEST_TOKEN", "v1")
    assert factory.build().env == {"T": "v1", "MODE": "plain"}

    monkeypatch.delenv("SHEATH_TEST_TOKEN")
    with pytest.raises(ProfileError) as err:
        factory.build()
    file, key, message = _problem(err)
    assert (file, key) == ("sheath.toml", "mcp.progress.env.T")
    assert "SHEATH_TEST_TOKEN" in message and "v1" not in str(err.value)


def test_mcp_env_from_dotenv_is_not_exported(tmp_path, monkeypatch):
    monkeypatch.delenv("SHEATH_TEST_TOKEN", raising=False)
    Path(".env").write_text("SHEATH_TEST_TOKEN=from-file\n", encoding="utf-8")
    profile = load_profile(_profile(tmp_path, STDIO + 'env = { T = { env = "SHEATH_TEST_TOKEN" } }\n'))
    (factory,) = build_sheath_kwargs(profile)["tools"]
    assert factory.build().env == {"T": "from-file"}
    assert "SHEATH_TEST_TOKEN" not in __import__("os").environ


def test_mcp_http_headers_and_options(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEATH_TEST_TOKEN", "secret-value")
    profile = load_profile(_profile(tmp_path, """\
[mcp.remote]
url = "https://mcp.example.com/mcp"
headers = { Authorization = { env = "SHEATH_TEST_TOKEN" }, X-Team = "data" }
allowed_tools = ["a", "b"]
tool_name_prefix = "r"
request_timeout = 12
description = "Remote tools."
"""))
    (factory,) = build_sheath_kwargs(profile)["tools"]
    built = factory.build()
    assert isinstance(built, MCPStreamableHTTPTool)
    assert built.url == "https://mcp.example.com/mcp"
    assert built.allowed_tools == ["a", "b"] or tuple(built.allowed_tools) == ("a", "b")
    assert built.description == "Remote tools."

    monkeypatch.delenv("SHEATH_TEST_TOKEN")
    with pytest.raises(ProfileError) as err:
        factory.build()
    assert _problem(err)[1] == "mcp.remote.headers.Authorization"
    assert "secret-value" not in str(err.value)


def test_mcp_http_headers_reach_the_tool(tmp_path, monkeypatch):
    seen = {}

    def spy(self, *args, **kwargs):
        seen.update(kwargs)
        real(self, *args, **kwargs)

    real = MCPStreamableHTTPTool.__init__
    monkeypatch.setattr(MCPStreamableHTTPTool, "__init__", spy)
    monkeypatch.setenv("SHEATH_TEST_TOKEN", "tok")
    profile = load_profile(_profile(tmp_path, """\
[mcp.remote]
url = "https://mcp.example.com/mcp"
headers = { Authorization = { env = "SHEATH_TEST_TOKEN" } }
"""))
    build_sheath_kwargs(profile)["tools"][0].build()
    assert seen["static_headers"] == {"Authorization": "tok"}
    assert {"allowed_tools", "tool_name_prefix", "request_timeout", "description"}.isdisjoint(seen)


# --- the client -------------------------------------------------------------------------------

def test_default_provider_builds_no_client(tmp_path):
    kwargs = build_sheath_kwargs(load_profile(_profile(tmp_path)))
    assert "client" not in kwargs and "client_factory" not in kwargs


def test_factory_provider(tmp_path):
    folder = _profile(tmp_path, base=BASE.replace(
        'name = "m1"\n', 'name = "m1"\nprovider = "factory"\n'
                         'client_factory = "profile_helpers:fake_client_factory"\n'))
    kwargs = build_sheath_kwargs(load_profile(folder))
    assert kwargs["client"].built_for == "m1"
    assert kwargs["client_factory"] is profile_helpers.fake_client_factory


def test_factory_provider_not_callable(tmp_path):
    folder = _profile(tmp_path, base=BASE.replace(
        'name = "m1"\n', 'name = "m1"\nprovider = "factory"\nclient_factory = "json:__name__"\n'))
    with pytest.raises(ProfileError) as err:
        build_sheath_kwargs(load_profile(folder))
    assert _problem(err)[:2] == ("sheath.toml", "model.client_factory")


def test_openai_base_url(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    Path(".env").write_text("", encoding="utf-8")   # env_file_path=".env" requires the file
    folder = _profile(tmp_path, base=BASE.replace(
        'name = "m1"\n', 'name = "m1"\nbase_url = "http://localhost:1234/v1"\n'))
    kwargs = build_sheath_kwargs(load_profile(folder))
    assert kwargs["client"].model == "m1"
    assert "localhost:1234" in str(kwargs["client"].client.base_url)
    assert kwargs["client_factory"]("m2").model == "m2"


def test_azure_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-test")
    Path(".env").write_text("", encoding="utf-8")
    folder = _profile(tmp_path, base=BASE.replace(
        'name = "m1"\n', 'name = "m1"\nprovider = "azure_openai"\n'
                         'azure_endpoint = "https://res.openai.azure.com"\n'))
    kwargs = build_sheath_kwargs(load_profile(folder))
    assert kwargs["client"].model == "m1"
    assert "res.openai.azure.com" in str(kwargs["client"].client.base_url)


def test_caller_client_skips_building_one(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(profile_helpers, "fake_client_factory",
                        lambda model: calls.append(model) or StubChatClient([text("ok")]))
    folder = _profile(tmp_path, base=BASE.replace(
        'name = "m1"\n', 'name = "m1"\nprovider = "factory"\n'
                         'client_factory = "profile_helpers:fake_client_factory"\n'))
    c = StubChatClient([text("ok")])
    h = Sheath.from_profile(folder, client=c)
    assert h._client is c and calls == []
    assert h._client_factory is profile_helpers.fake_client_factory


# --- keywords ---------------------------------------------------------------------------------

def test_store_true(tmp_path):
    folder = _profile(tmp_path, base=BASE.replace('name = "m1"\n', 'name = "m1"\nstore = true\n'))
    assert build_sheath_kwargs(load_profile(folder))["agent_kwargs"] == {
        "default_options": {"store": True}}
    assert "agent_kwargs" not in build_sheath_kwargs(load_profile(_profile(tmp_path / "d")))


def test_explicit_arguments_win(tmp_path):
    folder = _profile(tmp_path, base=BASE.replace('name = "m1"\n', 'name = "m1"\nstore = true\n'),
                      files={"instructions.md": "Domain rules."})
    c = StubChatClient([text("ok")])
    h = Sheath.from_profile(folder, client=c, agent_instructions="X",
                            agent_kwargs={"default_options": {"temperature": 0}})
    assert h._agent_instructions == "X"
    assert h._agent_kwargs["default_options"] == {"store": True, "temperature": 0}


def test_unknown_keyword(tmp_path):
    with pytest.raises(TypeError, match="nonsense"):
        Sheath.from_profile(_profile(tmp_path), nonsense=1)


def test_root_dir(tmp_path):
    c = StubChatClient([text("ok")])
    h = Sheath.from_profile(_profile(tmp_path), root_dir=tmp_path / "r", client=c)
    assert h.config.root_dir == tmp_path / "r"
    assert h.config.model == "m1"


def test_accepts_a_loaded_profile(tmp_path):
    profile = load_profile(_profile(tmp_path))
    assert isinstance(profile, Profile)
    h = Sheath.from_profile(profile, client=StubChatClient([text("ok")]))
    assert h._bundles == ("files",)
    assert "subagents" not in build_sheath_kwargs(profile)


# --- roles ------------------------------------------------------------------------------------

def test_role_becomes_subagent_spec(tmp_path):
    folder = _profile(tmp_path, files={
        "agents/checker.toml": ('description = "Checks."\nmodel = "m2"\nmax_round_trips = 4\n'
                                '[behaviors]\nverify = true\n'),
        "agents/checker.md": "Check things."})
    h = Sheath.from_profile(folder, client=StubChatClient([text("ok")]))
    spec = h._subagents["checker"]
    assert isinstance(spec, SubagentSpec)
    assert (spec.description, spec.instructions, spec.model, spec.max_round_trips) == (
        "Checks.", "Check things.", "m2", 4)
    assert spec.behaviors == Behaviors(verify=True)


def test_role_tools_and_mcp(tmp_path):
    folder = _profile(tmp_path, files={
        **TOOLS_FILES,
        "agents/calc.toml": ('description = "Calc."\n[tools]\npython = ["tools.stats:mean"]\n'
                             + STDIO.replace("[mcp.progress]", "[mcp.p]"))})
    spec = build_sheath_kwargs(load_profile(folder))["subagents"]["calc"]
    fn, factory = spec.tools
    assert fn([2, 4]) == "mean=3.0"
    assert isinstance(factory, ToolFactory) and isinstance(factory.build(), MCPStdioTool)


def test_role_tool_import_error_names_the_role_file(tmp_path):
    folder = _profile(tmp_path, files={
        "tools/__init__.py": "", "tools/bad.py": "raise ValueError('nope')\n",
        "agents/calc.toml": 'description = "Calc."\n[tools]\npython = ["tools.bad:f"]\n'})
    with pytest.raises(ProfileError) as err:
        build_sheath_kwargs(load_profile(folder))
    file, key, message = _problem(err)
    assert (file, key) == ("agents/calc.toml", "tools.python[0]") and "nope" in message
