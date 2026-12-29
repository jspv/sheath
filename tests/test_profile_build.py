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


def _private_modules() -> list[str]:
    return [n for n in sys.modules if n.startswith("_sheath_profile_")]


def test_system_exit_at_import(tmp_path):
    folder = _profile(tmp_path, '[tools]\npython = ["tools.stats:mean"]\n', {
        "tools/__init__.py": "", "tools/stats.py": "import sys\nsys.exit(3)\n"})
    before = _private_modules()
    with pytest.raises(ProfileError) as err:
        build_sheath_kwargs(load_profile(folder))
    file, key, message = _problem(err)
    assert (file, key) == ("sheath.toml", "tools.python[0]") and "SystemExit" in message
    assert _private_modules() == before


def test_retry_after_failed_import(tmp_path):
    folder = _profile(tmp_path, '[tools]\npython = ["tools.stats:mean"]\n', {
        **TOOLS_FILES, "tools/__init__.py": "from . import _fmt\n",
        "tools/stats.py": "from ._fmt import fmt\nraise RuntimeError('boom')\n"})
    before = _private_modules()
    with pytest.raises(ProfileError):
        build_sheath_kwargs(load_profile(folder))
    assert _private_modules() == before   # the package and _fmt are gone too
    (folder / "tools" / "stats.py").write_text(TOOLS_FILES["tools/stats.py"], encoding="utf-8")
    (tool,) = build_sheath_kwargs(load_profile(folder))["tools"]
    assert tool([1, 3]) == "mean=2.0"


def test_helper_symlinked_out_of_the_folder_is_refused(tmp_path):
    outside = tmp_path / "outside_fmt.py"
    outside.write_text("def fmt(x):\n    return str(x)\n", encoding="utf-8")
    files = {k: v for k, v in TOOLS_FILES.items() if k != "tools/_fmt.py"}
    folder = _profile(tmp_path, '[tools]\npython = ["tools.stats:mean"]\n', files)
    (folder / "tools" / "_fmt.py").symlink_to(outside)
    before = _private_modules()
    with pytest.raises(ProfileError) as err:
        build_sheath_kwargs(load_profile(folder))
    file, key, message = _problem(err)
    assert (file, key) == ("sheath.toml", "tools.python[0]") and "outside" in message
    assert _private_modules() == before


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


SENTINEL = "SENTINEL-value-7f3a9c"


def test_mcp_env_resolved_at_build(tmp_path, monkeypatch):
    monkeypatch.delenv("SHEATH_TEST_TOKEN", raising=False)
    monkeypatch.delenv("SHEATH_TEST_OTHER", raising=False)
    profile = load_profile(_profile(tmp_path, STDIO + 'env = { T = { env = "SHEATH_TEST_TOKEN" }'
                                    ', O = { env = "SHEATH_TEST_OTHER" }, MODE = "plain" }\n'))
    (factory,) = build_sheath_kwargs(profile)["tools"]
    monkeypatch.setenv("SHEATH_TEST_TOKEN", "v1")
    monkeypatch.setenv("SHEATH_TEST_OTHER", "v2")
    assert factory.build().env == {"T": "v1", "O": "v2", "MODE": "plain"}

    # One entry resolves (to a sentinel), another is missing: the error shows neither value.
    monkeypatch.setenv("SHEATH_TEST_TOKEN", SENTINEL)
    monkeypatch.delenv("SHEATH_TEST_OTHER")
    with pytest.raises(ProfileError) as err:
        factory.build()
    file, key, message = _problem(err)
    assert (file, key) == ("sheath.toml", "mcp.progress.env.O")
    assert "SHEATH_TEST_OTHER" in message
    assert SENTINEL not in str(err.value) and "plain" not in str(err.value)


def test_mcp_env_from_dotenv_is_not_exported(tmp_path, monkeypatch):
    monkeypatch.delenv("SHEATH_TEST_TOKEN", raising=False)
    Path(".env").write_text("SHEATH_TEST_TOKEN=from-file\n", encoding="utf-8")
    profile = load_profile(_profile(tmp_path, STDIO + 'env = { T = { env = "SHEATH_TEST_TOKEN" } }\n'))
    (factory,) = build_sheath_kwargs(profile)["tools"]
    assert factory.build().env == {"T": "from-file"}
    assert "SHEATH_TEST_TOKEN" not in __import__("os").environ


def test_mcp_http_headers_and_options(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEATH_TEST_TOKEN", "secret-value")
    monkeypatch.setenv("SHEATH_TEST_OTHER", SENTINEL)
    profile = load_profile(_profile(tmp_path, """\
[mcp.remote]
url = "https://mcp.example.com/mcp"
headers = { Authorization = { env = "SHEATH_TEST_TOKEN" }, X-Other = { env = "SHEATH_TEST_OTHER" }, X-Team = "data-team" }
allowed_tools = ["a", "b"]
tool_name_prefix = "r"
request_timeout = 12
description = "Remote tools."
"""))
    (factory,) = build_sheath_kwargs(profile)["tools"]
    built = factory.build()
    assert isinstance(built, MCPStreamableHTTPTool)
    assert built.url == "https://mcp.example.com/mcp"
    assert built.allowed_tools == ["a", "b"]
    assert built.description == "Remote tools."
    assert built.tool_name_prefix == "r"
    assert built.request_timeout == 12

    monkeypatch.delenv("SHEATH_TEST_TOKEN")
    with pytest.raises(ProfileError) as err:
        factory.build()
    assert _problem(err)[1] == "mcp.remote.headers.Authorization"
    for value in ("secret-value", SENTINEL, "data-team"):
        assert value not in str(err.value)


def test_mcp_stdio_options_reach_the_tool(tmp_path):
    profile = load_profile(_profile(tmp_path, STDIO + 'allowed_tools = ["slow"]\n'
                                    'tool_name_prefix = "p"\nrequest_timeout = 7\n'))
    built = build_sheath_kwargs(profile)["tools"][0].build()
    assert built.allowed_tools == ["slow"]
    assert built.tool_name_prefix == "p"
    assert built.request_timeout == 7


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


class _FakeOpenAI:
    """Stands in for OpenAIChatClient, recording its keyword arguments."""

    calls: list[dict] = []

    def __init__(self, **kwargs):
        type(self).calls.append(kwargs)
        self.model = kwargs.get("model")


@pytest.fixture
def fake_openai(monkeypatch):
    import agent_framework.openai

    _FakeOpenAI.calls = []
    monkeypatch.setattr(agent_framework.openai, "OpenAIChatClient", _FakeOpenAI)
    return _FakeOpenAI.calls


def _model(tmp_path, lines: str) -> Path:
    return _profile(tmp_path, base=BASE.replace('name = "m1"\n', f'name = "m1"\n{lines}\n'))


BASE_URL = 'base_url = "http://localhost:1234/v1"\napi_key = { env = "SHEATH_TEST_KEY" }'
AZURE = ('provider = "azure_openai"\nazure_endpoint = "https://res.openai.azure.com"\n'
         'api_key = { env = "SHEATH_TEST_KEY" }')


def test_openai_base_url(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-default")
    monkeypatch.setenv("SHEATH_TEST_KEY", "sk-endpoint")
    kwargs = build_sheath_kwargs(load_profile(_model(tmp_path, BASE_URL)))
    client = kwargs["client"]
    assert client.model == "m1"
    assert "localhost:1234" in str(client.client.base_url)
    assert client.client.api_key == "sk-endpoint"   # the named key, not OPENAI_API_KEY
    assert kwargs["client_factory"]("m2").model == "m2"


def test_azure_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-default")
    monkeypatch.setenv("SHEATH_TEST_KEY", "az-endpoint")
    kwargs = build_sheath_kwargs(load_profile(_model(tmp_path, AZURE)))
    assert kwargs["client"].model == "m1"
    assert "res.openai.azure.com" in str(kwargs["client"].client.base_url)
    assert kwargs["client"].client.api_key == "az-endpoint"


@pytest.mark.parametrize("with_dotenv", [False, True], ids=["no-dotenv", "dotenv"])
def test_env_file_only_when_present(tmp_path, monkeypatch, fake_openai, with_dotenv):
    monkeypatch.setenv("SHEATH_TEST_KEY", "k")
    if with_dotenv:
        Path(".env").write_text("", encoding="utf-8")
    build_sheath_kwargs(load_profile(_model(tmp_path, BASE_URL)))
    (call,) = fake_openai
    assert call == {"model": "m1", "base_url": "http://localhost:1234/v1", "api_key": "k",
                    **({"env_file_path": ".env"} if with_dotenv else {})}


def test_azure_call(tmp_path, monkeypatch, fake_openai):
    monkeypatch.setenv("SHEATH_TEST_KEY", "k")
    build_sheath_kwargs(load_profile(_model(tmp_path, AZURE + '\napi_version = "2024-10-21"')))
    assert fake_openai == [{"model": "m1", "azure_endpoint": "https://res.openai.azure.com",
                            "api_version": "2024-10-21", "api_key": "k"}]


def test_default_endpoint_with_own_key(tmp_path, monkeypatch, fake_openai):
    monkeypatch.setenv("SHEATH_TEST_KEY", "mine")
    kwargs = build_sheath_kwargs(load_profile(_model(tmp_path,
                                                     'api_key = { env = "SHEATH_TEST_KEY" }')))
    assert fake_openai == [{"model": "m1", "api_key": "mine"}]
    assert callable(kwargs["client_factory"])


def test_api_key_from_dotenv(tmp_path, monkeypatch, fake_openai):
    monkeypatch.delenv("SHEATH_TEST_KEY", raising=False)
    Path(".env").write_text("SHEATH_TEST_KEY=from-file\n", encoding="utf-8")
    build_sheath_kwargs(load_profile(_model(tmp_path, BASE_URL)))
    assert fake_openai[0]["api_key"] == "from-file"
    assert "SHEATH_TEST_KEY" not in __import__("os").environ


def test_api_key_missing(tmp_path, monkeypatch, fake_openai):
    monkeypatch.delenv("SHEATH_TEST_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", SENTINEL)
    with pytest.raises(ProfileError) as err:
        build_sheath_kwargs(load_profile(_model(tmp_path, BASE_URL)))
    file, key, message = _problem(err)
    assert (file, key) == ("sheath.toml", "model.api_key") and "SHEATH_TEST_KEY" in message
    assert SENTINEL not in str(err.value) and fake_openai == []


def test_client_construction_error(tmp_path, monkeypatch):
    import agent_framework.openai

    def broken(**kwargs):
        raise ValueError(f"cannot use key {kwargs['api_key']}")

    monkeypatch.setattr(agent_framework.openai, "OpenAIChatClient", broken)
    monkeypatch.setenv("SHEATH_TEST_KEY", SENTINEL)
    with pytest.raises(ProfileError) as err:
        build_sheath_kwargs(load_profile(_model(tmp_path, BASE_URL)))
    file, key, message = _problem(err)
    assert (file, key) == ("sheath.toml", "model") and "ValueError" in message
    assert SENTINEL not in str(err.value)


def test_user_factory_error(tmp_path, monkeypatch):
    def broken(model):
        raise RuntimeError("no client today")

    monkeypatch.setattr(profile_helpers, "fake_client_factory", broken)
    folder = _model(tmp_path, 'provider = "factory"\n'
                              'client_factory = "profile_helpers:fake_client_factory"')
    with pytest.raises(ProfileError) as err:
        build_sheath_kwargs(load_profile(folder))
    file, key, message = _problem(err)
    assert (file, key) == ("sheath.toml", "model.client_factory")
    assert "RuntimeError" in message and "no client today" in message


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
                                'timeout_s = 90\n[behaviors]\nverify = true\n'),
        "agents/checker.md": "Check things."})
    h = Sheath.from_profile(folder, client=StubChatClient([text("ok")]))
    spec = h._subagents["checker"]
    assert isinstance(spec, SubagentSpec)
    assert (spec.description, spec.instructions, spec.model, spec.max_round_trips) == (
        "Checks.", "Check things.", "m2", 4)
    assert spec.behaviors == Behaviors(verify=True)
    assert spec.timeout_s == 90.0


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


def test_from_profile_client_none_uses_the_profile_endpoint(tmp_path, monkeypatch):
    """``client=None`` means "build the default", and a profile's default is its [model]."""
    from profile_helpers import ENDPOINT_MODEL, stub_http
    seen = stub_http(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-default-openai-key")
    monkeypatch.setenv("SHEATH_TEST_PROFILE_KEY", "sk-profile-key")
    folder = write_profile(tmp_path, BASE.replace('[model]\nname = "m1"\n', ENDPOINT_MODEL))
    for kwargs in ({"client": None}, {"client": None, "client_factory": None}):
        seen.clear()
        Sheath.from_profile(folder, root_dir=tmp_path / "r", **kwargs).solve("go")
        assert seen, kwargs
        assert {r.url.host for r in seen} == {"models.example.test"}, kwargs
        assert {r.headers.get("authorization") for r in seen} == {"Bearer sk-profile-key"}


def test_from_profile_client_none_calls_the_profile_factory(tmp_path, monkeypatch):
    from profile_helpers import FACTORY_MODEL, FACTORY_MODULE, stub_http
    seen = stub_http(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-default-openai-key")
    folder = write_profile(tmp_path, BASE.replace('[model]\nname = "m1"\n', FACTORY_MODEL),
                           {"tools/__init__.py": "", "tools/client.py": FACTORY_MODULE})
    for kwargs in ({"client": None}, {"client_factory": None},
                   {"client": None, "client_factory": None}):
        sheath = Sheath.from_profile(folder, root_dir=tmp_path / "r", **kwargs)
        assert sheath.solve("go").final_text == "from-factory-m1", kwargs
        assert sheath._client_factory is not None, kwargs
    assert seen == []


def test_from_profile_none_keywords_keep_the_profile_values(tmp_path):
    """Every keyword whose ``Sheath`` default is ``None`` treats ``None`` as not given."""
    folder = write_profile(tmp_path, BASE + '[behaviors]\nplan = true\n[spawn]\nmodels = ["m1"]\n'
                           '[tools]\npython = ["profile_helpers:fake_client_factory"]\n'
                           '[limits]\ntool_loop_max_iterations = 7\n',
                           {"instructions.md": "Domain rules."})
    toml = folder / "sheath.toml"
    toml.write_text(toml.read_text().replace('name = "t"\n',
                                             'name = "t"\ninstructions = "instructions.md"\n'))
    given = Sheath.from_profile(folder)
    none = Sheath.from_profile(folder, config=None, tools=None, agent_instructions=None,
                               agent_kwargs=None, subagents=None, spawn=None, behaviors=None,
                               prompt_overrides=None, on_status=None, on_publish=None,
                               subagent_middleware=None)
    assert none.config == given.config
    assert none._tools == given._tools
    assert none._agent_instructions == given._agent_instructions == "Domain rules."
    assert none._behaviors == given._behaviors
    assert none._spawn == given._spawn
    assert none._prompt_overrides == given._prompt_overrides


# --- the transcript setting ---------------------------------------------------------------------

def test_transcript_setting_reaches_the_config_and_the_lock(tmp_path):
    from sheath.lock_capture import capture_config

    folder = _profile(tmp_path, base=BASE.replace('name = "t"', 'name = "t"\ntranscript = "metadata"'))
    profile = load_profile(folder)
    assert Sheath.from_profile(folder).config.transcript == "metadata"
    config = capture_config(profile)
    assert config["agent.transcript"] == "metadata" and "limits.transcript" not in config
    assert load_profile(_profile(tmp_path)).config.transcript == "full"


def test_transcript_setting_is_checked(tmp_path):
    with pytest.raises(ProfileError) as err:
        load_profile(_profile(tmp_path, base=BASE.replace('name = "t"',
                                                          'name = "t"\ntranscript = "loud"')))
    file, key, message = _problem(err)
    assert (file, key) == ("sheath.toml", "agent.transcript") and '"loud"' in message


def test_transcript_under_limits_is_pointed_to_agent(tmp_path):
    with pytest.raises(ProfileError) as err:
        load_profile(_profile(tmp_path, '[limits]\ntranscript = "off"\n'))
    [problem] = err.value.problems
    assert problem.key == "limits.transcript" and "in [agent]" in problem.fix
