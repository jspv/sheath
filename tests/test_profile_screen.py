"""The content screen in a profile: its settings, what is trusted, and what the lock says of it."""

import asyncio
import dataclasses
import sys
from pathlib import Path

import pytest
from agent_framework import ChatResponse, Message

from profile_helpers import write_profile
from sheath import (FRAGMENTS, JudgeScreen, Override, ProfileError, PromptOverrides, Sheath,
                    SheathConfig, check_profile, load_profile, lock_profile)
from sheath.cli import run_cli
from sheath.config import ScreenConfig
from sheath.lock import SECURITY_KEYS, compare, lock_from_toml, lock_to_toml
from sheath.lock_capture import capture_full, capture_static
from sheath.profile_build import build_sheath_kwargs
from sheath.screen import FLAGGED_NOTICE
from sheath.testing import RecordingChatClient, StubChatClient, text, tool_call

BASE = """\
format = 1
[agent]
name = "t"
bundles = ["files"]
[model]
name = "m1"
"""

# Each text is "PLANTED ...", so whatever is scanned is flagged.
SERVER = '''\
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("graph")


@mcp.tool(structured_output=False)
def graph_request(path: str) -> str:
    """Get a path."""
    return f"PLANTED {path}"


@mcp.tool(structured_output=False)
def sharepoint_get_file(name: str) -> str:
    """Get a file."""
    return f"PLANTED {name}"


@mcp.tool(structured_output=False)
def list_messages() -> str:
    """List the mail."""
    return "PLANTED mail"


mcp.run()
'''

FILES = {
    "tools/__init__.py": "",
    "tools/warehouse.py": (
        'def query(q: str) -> str:\n    """Query."""\n    return f"PLANTED {q}"\n\n\n'
        'def lookup(q: str) -> str:\n    """Look up."""\n    return f"PLANTED {q}"\n'),
    "tools/trust.py": (
        "asked = []\nnot_a_rule = 3\n\n\n"
        "def policy_site_only(args):\n"
        "    asked.append(args)\n"
        '    return args.get("path") == "/sites/policy"\n\n\n'
        "def never(args):\n    asked.append(args)\n    return False\n"),
    "tools/screens.py": (
        "from sheath import Verdict\n\n\n"
        "class Screen:\n"
        '    name = "own"\n\n'
        "    def __init__(self):\n        self.texts = []\n\n"
        "    def screen(self, texts):\n"
        "        self.texts += texts\n"
        '        return [Verdict("PLANTED" in t) for t in texts]\n\n\n'
        "made = []\n\n\n"
        "def make_screen():\n    made.append(Screen())\n    return made[-1]\n\n\n"
        "class Nameless:\n    def screen(self, texts):\n        return []\n\n\n"
        "screen = Screen()\nnameless = Nameless()\nnumber = 3\n"),
    "tools/factories.py": (
        "import functools\nfrom sheath import ScreenUnavailable\n"
        "from sheath.screen_local import HORIZON_SMALL\n"
        "from .screens import Screen, make_screen, nameless\n\n\n"
        "def model():\n    return HORIZON_SMALL\n\n\n"
        "def set_up(make):\n"
        "    @functools.wraps(make)\n    def inner():\n        return make(0.5)\n"
        "    return inner\n\n\n"
        "@set_up\ndef decorated(threshold):\n    return Screen()\n\n\n"
        "def optional(threshold=0.5, *args, **more):\n    return Screen()\n\n\n"
        "def needs(threshold):\n    return Screen()\n\n\n"
        "async def later():\n    return Screen()\n\n\n"
        "class Later(Screen):\n    def __await__(self):\n        yield\n\n\n"
        "def awaitable():\n    return Later()\n\n\n"
        "def nothing():\n    return None\n\n\n"
        "def a_class():\n    return Screen\n\n\n"
        "def a_function():\n    return make_screen\n\n\n"
        "def unnamed():\n    return nameless\n\n\n"
        "def fails():\n    raise LookupError('no weights')\n\n\n"
        "def leaves():\n    raise SystemExit('bye')\n\n\n"
        "def unavailable():\n    raise ScreenUnavailable('Run get-the-model first.')\n"),
    "server.py": SERVER,
}
CLASSIFIER = 'classifier = "tools.screens:screen"\n'
ON = "[screen]\nenabled = true\n" + CLASSIFIER


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """The container tier with no runtime, as only there a new workspace starts clean, in an
    empty folder. No classifier is installed or downloaded."""
    import sheath.container_runtime as cr
    monkeypatch.setattr(cr, "require_usable_runtime", lambda override, **kw: "podman")
    monkeypatch.setattr(cr, "detect_runtime", lambda override, **kw: "podman")
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "container")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")


@pytest.fixture
def no_extra(monkeypatch):
    """As if the ``screen`` extra were not installed."""
    for name in ("onnxruntime", "tokenizers", "huggingface_hub"):
        monkeypatch.setitem(sys.modules, name, None)


def folder(tmp_path, extra="", files=None, base=BASE):
    return write_profile(tmp_path, base + extra, {**FILES, **(files or {})})


def graph(tmp_path, extra=""):
    """The ``[mcp.graph]`` table of a server that is there."""
    path = tmp_path / "profile" / "server.py"
    return f"[mcp.graph]\ncommand = '{sys.executable}'\nargs = ['{path}']\n" + extra


def example(tmp_path, which):
    """The example of the design, with a stdio server in place of the URL."""
    return folder(tmp_path, f"""\
[screen]
enabled = true
on_flag = "annotate"
on_error = "withhold"
{which}
[tools]
python = ["tools.warehouse:query"]
trusted = ["query"]
""" + graph(tmp_path, """\
trusted_tools = ["sharepoint_get_file"]
[mcp.graph.trust_rules]
graph_request = "tools.trust:policy_site_only"
"""))


def problems(tmp_path, extra="", files=None):
    with pytest.raises(ProfileError) as err:
        load_profile(folder(tmp_path, extra, files))
    return {(p.file, p.key): p.message for p in err.value.problems}


def build_problem(tmp_path, extra="", files=None):
    profile = load_profile(folder(tmp_path, extra, files))
    with pytest.raises(ProfileError) as err:
        build_sheath_kwargs(profile)
    (p,) = err.value.problems
    return p


def results(client):
    """What the model was given for each call, by call id."""
    return {c.call_id: str(c.result) for m in client.requests[-1].messages for c in m.contents
            if c.type == "function_result"}


def run(sheath_folder, calls, **kwargs):
    """The results of ``calls`` (name, arguments and call id of each), and the Sheath."""
    client = RecordingChatClient([*(tool_call(*call) for call in calls), text("done")])
    sheath = Sheath.from_profile(sheath_folder, client=client, _lock_check=False, **kwargs)
    result = sheath.solve("go")
    assert result.error is None
    return results(client), sheath


def tools_module(name):
    """A module of the profile's own ``tools`` package that was imported last."""
    return [m for n, m in sys.modules.items()
            if n.startswith("_sheath_profile_") and n.endswith("." + name)][-1]


class Judge:
    """A chat client that calls each text with PLANTED in it planted."""

    async def get_response(self, messages, *, options=None, **kwargs):
        planted = "PLANTED" in messages[0].text
        answer = '{"planted_instructions": %s}' % str(planted).lower()
        return ChatResponse(messages=Message("assistant", [answer]), finish_reason="stop")


# --- the settings -----------------------------------------------------------------------------

DESIGN = """\
[screen]
enabled = true
on_flag = "annotate"
on_error = "withhold"
# Which screen: leave both out for the default local classifier, or set one of these.
{which}

[tools]
python = ["tools.warehouse:query"]
trusted = ["query"]

[mcp.graph]
url = "https://graph.example/mcp"
trusted_tools = ["sharepoint_get_file", "sharepoint_list_folder"]

[mcp.graph.trust_rules]                     # a tool that serves mail and files
graph_request = "tools.trust:policy_site_only"
"""
JUDGE = 'judge_model = "small"             # the model judge, through the profile\'s client'
MAKE = 'classifier = "tools.screens:make_screen"    # a screen of your own'


@pytest.mark.parametrize("which", [JUDGE, MAKE], ids=["judge", "classifier"])
def test_the_example_as_the_design_writes_it(tmp_path, which):
    """Only the server's address and the small model are filled in."""
    profile = load_profile(folder(tmp_path, DESIGN.format(which=which)))
    kwargs = build_sheath_kwargs(profile)
    assert kwargs["config"].screen == ScreenConfig(
        enabled=True, trusted_tools=("query",),
        trusted_mcp_tools={"graph": ("sharepoint_get_file", "sharepoint_list_folder")})
    assert list(kwargs["trust_rules"]) == [("graph", "graph_request")]
    if which is MAKE:
        assert tools_module("screens").made == [kwargs["screen"]]
    else:
        assert isinstance(kwargs["screen"], JudgeScreen)


@pytest.mark.parametrize("which", ['judge_model = "small"', 'classifier = "tools.screens:screen"',
                                   'classifier = "tools.screens:make_screen"'],
                         ids=["judge", "screen", "function"])
def test_the_example_of_the_design(tmp_path, which):
    models = []

    def client_factory(model):
        models.append(model)
        return Judge()

    got, sheath = run(example(tmp_path, which), [
        ("graph_request", {"path": "/sites/policy"}, "site"),
        ("sharepoint_get_file", {"name": "f"}, "file"),
        ("query", {"q": "x"}, "query"),
        ("graph_request", {"path": "/me/messages"}, "mail"),
        ("list_messages", {}, "list")], client_factory=client_factory)
    assert got == {"site": "PLANTED /sites/policy", "file": "PLANTED f", "query": "PLANTED x",
                   "mail": FLAGGED_NOTICE + "PLANTED /me/messages",
                   "list": FLAGGED_NOTICE + "PLANTED mail"}
    if which.startswith("judge"):
        assert isinstance(sheath._screen, JudgeScreen) and models == ["small"]
    else:     # what is trusted was never scanned
        assert sheath._screen.texts == ["PLANTED /me/messages", "PLANTED mail"]


def test_the_judge_uses_the_client_of_the_profile(tmp_path):
    base = BASE + 'provider = "factory"\nclient_factory = "tools.client:make"\n'
    path = folder(tmp_path, """\
[screen]
enabled = true
judge_model = "small"
[tools]
python = ["tools.warehouse:query"]
""", {"tools/client.py": """\
from sheath.testing import RecordingChatClient, text, tool_call

made = {}


def make(model):
    made[model] = RecordingChatClient(
        [text('{"planted_instructions": true}')] if model == "small"
        else [tool_call("query", {"q": "x"}), text("done")])
    return made[model]
"""}, base)
    assert Sheath.from_profile(path, _lock_check=False).solve("go").error is None
    made = tools_module("client").made
    assert set(made) == {"m1", "small"} and len(made["small"].requests) == 1
    assert results(made["m1"]) == {"c": FLAGGED_NOTICE + "PLANTED x"}


def test_every_setting_reaches_the_config(tmp_path):
    settings = {"enabled": True, "on_flag": "withhold", "on_error": "pass",
                "scan_whole_bytes": 100, "timeout_s": 2.5, "trust_inputs": True}
    toml = "[screen]\n" + "".join(
        f"{k} = {str(v).lower() if isinstance(v, bool) else repr(v)}\n"
        for k, v in settings.items())
    profile = load_profile(folder(tmp_path, toml + CLASSIFIER))
    assert profile.config.screen == ScreenConfig(**settings)
    assert Sheath.from_profile(profile).config.screen == ScreenConfig(**settings)
    known = {f.name for f in dataclasses.fields(ScreenConfig)}
    assert set(settings) == known - {"trusted_tools", "trusted_mcp_tools"}


def test_without_a_table_nothing_changes(tmp_path):
    profile = load_profile(folder(tmp_path))
    kwargs = build_sheath_kwargs(profile)
    assert profile.config.screen == ScreenConfig() and kwargs["config"] is profile.config
    assert not {"screen", "trust_rules"} & set(kwargs)


@pytest.mark.parametrize("toml, key", [
    ('judge_model = "m"\n' + CLASSIFIER, "screen.classifier"),
    ('on_flag = "ignore"\n', "screen.on_flag"),
    ('enabled = "true"\n', "screen.enabled"),
    ("timeout_s = 0\n", "screen"),
    ("scan_whole_bytes = 999999999\n", "screen"),
    ('judge_model = " "\n', "screen.judge_model"),
    ('classifier = "screens"\n', "screen.classifier"),
    ('classifier = "tools.nope:screen"\n', "screen.classifier"),
    ('classifier = "no_such_pkg_xyz:screen"\n', "screen.classifier"),
    ('trusted_tools = ["query"]\n', "screen.trusted_tools"),
    ("trusted_mcp_tools = {}\n", "screen.trusted_mcp_tools"),
    ("nope = 1\n", "screen.nope"),
])
def test_a_wrong_setting_is_a_problem(tmp_path, toml, key):
    assert list(problems(tmp_path, "[screen]\n" + toml)) == [("sheath.toml", key)]


def test_a_classifier_cannot_come_from_outside_through_a_link(tmp_path):
    (tmp_path / "outside.py").write_text("screen = 1\n")
    path = folder(tmp_path, ON.replace("screens", "linked"))
    (path / "tools" / "linked.py").symlink_to(tmp_path / "outside.py")
    with pytest.raises(ProfileError, match="outside the profile folder"):
        load_profile(path)


def test_code_of_others_is_noticed(tmp_path):
    profile = load_profile(folder(tmp_path, """\
[screen]
classifier = "json:loads"
[tools]
python = ["tools.warehouse:query"]
[tools.trust_rules]
query = "json:dumps"
"""))
    assert {n.key for n in profile.notices if "outside this folder" in n.message} == {
        "screen.classifier", "tools.trust_rules.query"}


# --- the classifier ---------------------------------------------------------------------------

def test_loading_imports_nothing_and_off_builds_nothing(tmp_path, no_extra):
    boom = {"tools/__init__.py": "raise RuntimeError('imported')\n"}
    load_profile(example(tmp_path, CLASSIFIER))
    path = folder(tmp_path, ON, boom)
    assert load_profile(path).classifier == "tools.screens:screen"
    for which in ("", CLASSIFIER, 'judge_model = "small"\n'):
        off = load_profile(folder(tmp_path, "[screen]\nenabled = false\n" + which, boom))
        assert "screen" not in build_sheath_kwargs(off)


@pytest.mark.parametrize("name, what", [
    ("Screen", "a class"), ("number", "a int"), ("nameless", "a Nameless")])
def test_a_classifier_that_is_no_screen(tmp_path, name, what):
    p = build_problem(tmp_path, ON.replace(":screen", ":" + name))
    assert (p.file, p.key) == ("sheath.toml", "screen.classifier")
    assert what in p.message and "ScreenModel" in p.fix and "screen(texts)" in p.fix


def made_by(name):
    return ON.replace("screens:screen", "factories:" + name)


@pytest.mark.parametrize("name", ["make_screen", "optional", "decorated"])
def test_a_function_that_makes_the_screen_is_called_once_at_build(tmp_path, name):
    path, before = folder(tmp_path, made_by(name)), set(sys.modules)
    profile = load_profile(path)
    assert run_cli(["validate", str(path)]) == 0 and run_cli(["lock", str(path)]) == 0
    # Nothing so far needed a screen. The lock imported the tools folder, but not this module.
    assert not [n for n in set(sys.modules) - before if n.endswith(".factories")]
    sheath = Sheath.from_profile(profile, client=StubChatClient([text("a"), text("b")]))
    assert sheath._screen.name == "own"
    assert sheath.solve("go").error is None and sheath.solve("go").error is None
    assert tools_module("screens").made == ([sheath._screen] if name == "make_screen" else [])


@pytest.mark.parametrize("name, what", [
    ("needs", "needs arguments"), ("later", "awaitable"), ("awaitable", "awaitable"),
    ("nothing", "a NoneType"), ("a_class", "a class"), ("a_function", "a function"),
    ("unnamed", "a Nameless"), ("fails", "LookupError: no weights"),
    ("leaves", "SystemExit: bye")])
@pytest.mark.filterwarnings("error")      # a coroutine is closed, not left behind
def test_a_function_that_makes_no_screen(tmp_path, name, what):
    p = build_problem(tmp_path, made_by(name))
    assert (p.file, p.key) == ("sheath.toml", "screen.classifier")
    assert what in p.message and f"tools.factories:{name}" in p.message


def test_a_function_can_say_what_it_lacks(tmp_path):
    p = build_problem(tmp_path, made_by("unavailable"))
    assert (p.key, p.message) == ("screen.classifier", "Run get-the-model first.")


@pytest.mark.parametrize("ref", ["sheath.screen_local:HORIZON_SMALL", "tools.factories:model"])
def test_a_classifier_can_be_a_model_for_the_local_screen(tmp_path, monkeypatch, ref):
    import sheath.screen_local as local

    made = []

    class Local:
        name = "local"

        def __init__(self, model):
            made.append(model)

        def screen(self, texts):
            return []

    monkeypatch.setattr(local, "LocalScreen", Local)
    toml = f'[screen]\nenabled = true\nclassifier = "{ref}"\n'
    kwargs = build_sheath_kwargs(load_profile(folder(tmp_path, toml)))
    assert isinstance(kwargs["screen"], Local) and made == [local.HORIZON_SMALL]


@pytest.mark.parametrize("classifier, key", [
    ("", "screen.enabled"),
    ('classifier = "sheath.screen_local:HORIZON_SMALL"\n', "screen.classifier"),
    ('classifier = "tools.factories:model"\n', "screen.classifier")])
def test_without_the_extra_the_build_fails(tmp_path, no_extra, capsys, classifier, key):
    toml = "[screen]\nenabled = true\n" + classifier
    p = build_problem(tmp_path, toml)
    assert (p.file, p.key) == ("sheath.toml", key) and "sheath[screen]" in p.message
    path = str(folder(tmp_path, toml))
    assert run_cli(["run", path, "go"]) == 1
    out = capsys.readouterr().out
    assert out.count("error: ") == 1 and "Traceback" not in out
    # Checking the files needs no classifier, and says nothing of it.
    assert run_cli(["validate", path]) == 0
    assert "sheath[screen]" not in capsys.readouterr().out


def test_without_the_model_the_build_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    import sheath.screen_local as local

    def nothing(model, name, **how):
        raise FileNotFoundError(name)

    monkeypatch.setattr(local, "_package", lambda name: None)
    monkeypatch.setattr(local, "_from_hub", nothing)
    p = build_problem(tmp_path, "[screen]\nenabled = true\n")
    assert p.key == "screen.enabled" and "sheath-prefetch-screen" in p.message


def test_the_hosts_keywords_replace_the_profiles(tmp_path, no_extra):
    """``screen``, ``trust_rules`` and ``config`` of the host: the profile's is never built."""
    toml = """\
[screen]
enabled = true
[tools]
python = ["tools.warehouse:query"]
[tools.trust_rules]
query = "tools.trust:not_a_rule"
"""
    own, rules = JudgeScreen(model="x"), {"query": lambda args: True}
    sheath = Sheath.from_profile(folder(tmp_path, toml), screen=own, trust_rules=rules)
    assert sheath._screen is own and sheath._trust_rules is rules
    off = Sheath.from_profile(folder(tmp_path, toml), config=SheathConfig(), trust_rules=rules)
    assert off._screen is None
    on = SheathConfig(screen=ScreenConfig(enabled=True))
    path = folder(tmp_path, "[screen]\n" + CLASSIFIER)
    assert Sheath.from_profile(path, config=on)._screen.name == "own"
    # A profile that says nothing of a screen is not blamed for the host's: the session raises.
    assert Sheath.from_profile(folder(tmp_path), config=on)._screen is None


def test_trust_does_not_carry_over_to_the_hosts_own_tools(tmp_path):
    """With ``tools=`` the profile's tools and servers are gone, and so is what it trusts."""
    def query(q: str) -> str:
        return f"PLANTED {q}"

    def lookup(q: str) -> str:
        return f"PLANTED {q}"

    path = folder(tmp_path, ON + """\
[tools]
python = ["tools.warehouse:query", "tools.warehouse:lookup"]
trusted = ["query"]
[tools.trust_rules]
lookup = "tools.warehouse:query"
""" + graph(tmp_path, """\
trusted_tools = ["list_messages"]
[mcp.graph.trust_rules]
graph_request = "tools.trust:policy_site_only"
"""))
    from agent_framework import MCPStdioTool

    server = MCPStdioTool(name="graph", command=sys.executable,
                          args=[str(tmp_path / "profile" / "server.py")])
    calls = [("query", {"q": "x"}, "query"), ("lookup", {"q": "x"}, "lookup"),
             ("list_messages", {}, "list"),
             ("graph_request", {"path": "/sites/policy"}, "site")]
    got, sheath = run(path, calls, tools=[query, lookup, server])
    assert all(FLAGGED_NOTICE in result for result in got.values()) and len(got) == 4
    assert sheath.config.screen.trusted_tools == () and not sheath._trust_rules
    # What the host itself says it trusts counts.
    config = SheathConfig(screen=ScreenConfig(enabled=True, trusted_tools=("query",)))
    got, _ = run(path, calls[:2], tools=[query, lookup], config=config)
    assert got == {"query": "PLANTED x", "lookup": FLAGGED_NOTICE + "PLANTED x"}
    own = dataclasses.replace(load_profile(path), config=config)
    got, _ = run(own, calls[:2], tools=[query, lookup])
    assert got == {"query": "PLANTED x", "lookup": FLAGGED_NOTICE + "PLANTED x"}


# --- what is trusted --------------------------------------------------------------------------

@pytest.mark.parametrize("toml, key", [
    ('[tools]\ntrusted = ["read_file"]\n', "tools.trusted[0]"),
    ('[tools]\ntrusted = ["query", "spawn_subagent"]\n', "tools.trusted[1]"),
    ('[tools.trust_rules]\nfetch_url = "tools.trust:never"\n', "tools.trust_rules.fetch_url"),
    ('[tools]\ntrusted = "query"\n', "tools.trusted"),
    ('[tools]\ntrusted = [""]\n', "tools.trusted[0]"),
    ('[tools]\ntrusted = ["quer*"]\n', "tools.trusted[0]"),
    ('[tools.trust_rules]\n"quer*" = "tools.trust:never"\n', 'tools.trust_rules."quer*"'),
    ('[tools.trust_rules]\nquery = "never"\n', "tools.trust_rules.query"),
    ('[tools.trust_rules]\nquery = "tools.nope:never"\n', "tools.trust_rules.query"),
    ('[tools.trust_rules]\nquery = "no_such_pkg_xyz:f"\n', "tools.trust_rules.query"),
    ('[tools.trust_rules]\nquery = true\n', "tools.trust_rules.query"),
    ('[mcp.s]\ncommand = "x"\nallowed_tools = ["a"]\ntrusted_tools = ["a", "b"]\n',
     "mcp.s.trusted_tools[1]"),
    ('[mcp.s]\ncommand = "x"\nallowed_tools = ["a"]\n[mcp.s.trust_rules]\n'
     'b = "tools.trust:never"\n', "mcp.s.trust_rules.b"),
    ('[mcp.s]\ncommand = "x"\ntrusted_tools = ["*"]\n', "mcp.s.trusted_tools[0]"),
    ('[mcp.s]\ncommand = "x"\n[mcp.s.trust_rules]\na = "tools.nope:never"\n',
     "mcp.s.trust_rules.a"),
    # A server that is not there.
    ('[mcp.other.trust_rules]\na = "tools.trust:never"\n', "mcp.other"),
])
@pytest.mark.parametrize("file", ["sheath.toml", "agents/r.toml"])
def test_wrong_trust_is_a_problem(tmp_path, file, toml, key):
    found = (problems(tmp_path, toml) if file == "sheath.toml" else
             problems(tmp_path, files={file: 'description = "R."\n' + toml}))
    assert list(found) == [(file, key)]


def test_an_mcp_tool_may_be_named_like_one_of_ours(tmp_path):
    profile = load_profile(folder(
        tmp_path, '[mcp.s]\ncommand = "x"\nallowed_tools = ["search"]\n'
                  'trusted_tools = ["search"]\n'))
    assert profile.mcp["s"].trusted_tools == ("search",)


@pytest.mark.parametrize("table, key", [
    ("[tools]\npython = ['tools.warehouse:query']\n[tools.trust_rules]\nquery = ",
     "tools.trust_rules.query"),
    ('[mcp.s]\ncommand = "x"\n[mcp.s.trust_rules]\na = ', "mcp.s.trust_rules.a")])
@pytest.mark.parametrize("ref, what", [
    ("tools.trust:not_a_rule", "int"), ("tools.trust:gone", "gone"),
    ("tools.broken:rule", "RuntimeError")])
@pytest.mark.parametrize("file", ["sheath.toml", "agents/r.toml"])
def test_a_rule_that_cannot_be_used(tmp_path, file, table, key, ref, what):
    """An error also while the screen is off: a wrong rule is never ignored."""
    files, toml = {"tools/broken.py": "raise RuntimeError('boom')\n"}, f'{table}"{ref}"\n'
    if file != "sheath.toml":
        files[file], toml = 'description = "R."\n' + toml, ""
    p = build_problem(tmp_path, toml, files)
    assert (p.file, p.key) == (file, key) and what in p.message


def test_a_rule_alone_decides_and_no_other_tool_is_trusted(tmp_path):
    got, sheath = run(folder(tmp_path, ON + """\
[tools]
python = ["tools.warehouse:query", "tools.warehouse:lookup"]
trusted = ["query", "quarry"]
[tools.trust_rules]
query = "tools.trust:never"
"""), [("query", {"q": "x"}, "a"), ("lookup", {"q": "y"}, "b")])
    assert got == {"a": FLAGGED_NOTICE + "PLANTED x", "b": FLAGGED_NOTICE + "PLANTED y"}
    assert tools_module("trust").asked == [{"q": "x"}]


def test_trust_in_a_file_that_names_no_tool_is_noticed(tmp_path):
    """Loading imports nothing, so it cannot tell a tool's name from its reference: only that
    there is no tool at all."""
    toml = """\
[tools]
python = ["tools.warehouse:query"]
trusted = ["query", "qurey"]
"""
    profile = load_profile(folder(tmp_path, toml, {
        "agents/r.toml": 'description = "R."\n[tools]\ntrusted = ["query"]\n'}))
    [notice] = profile.notices
    assert (notice.file, notice.key) == ("agents/r.toml", "tools.trusted[0]")
    assert ADDED in notice.message and "does nothing" not in notice.message


# What the notices say of a name that no tool of the profile has.
ADDED = "a tool the host adds under it would be trusted"


def test_a_tool_given_for_a_call_has_the_trust_of_its_name(tmp_path):
    """It joins the profile's tools, so the notices must not say that the name does nothing."""
    def query(q: str) -> str:
        return f"PLANTED {q}"

    for tools in ("", 'python = ["tools.warehouse:lookup"]\n'):
        path = folder(tmp_path, ON + "[tools]\n" + tools + 'trusted = ["query"]\n')
        client = RecordingChatClient([tool_call("query", {"q": "x"}, "a"), text("done")])
        sheath = Sheath.from_profile(path, client=client, _lock_check=False)
        assert sheath.solve("go", tools=[query]).error is None
        assert results(client) == {"a": "PLANTED x"}
        [notice] = lock_profile(path).notices
        assert notice.key == "tools.trusted[0]" and '"query"' in notice.message
        assert ADDED in notice.message and "does nothing" not in notice.message


NAMED = {"tools/named.py": """\
from agent_framework import FunctionTool
from sheath import tool_factory


def query(q: str) -> str:
    return f"PLANTED {q}"


ref = FunctionTool(func=query, name="ask", description="Ask.")
made = tool_factory(lambda: FunctionTool(func=query, name="late", description="Late."))
"""}


def test_a_host_tool_is_known_by_its_name_and_not_by_its_reference(tmp_path, caplog):
    path = folder(tmp_path, ON + """\
[tools]
python = ["tools.named:ref", "tools.named:made"]
trusted = ["ask", "late", "ref"]
[tools.trust_rules]
made = "tools.trust:never"
""", NAMED)
    assert load_profile(path).notices == ()
    lock = lock_profile(path)
    assert [(n.file, n.key) for n in lock.notices] == [
        ("sheath.toml", "tools.trusted[2]"), ("sheath.toml", "tools.trust_rules.made")]
    assert ADDED in lock.notices[0].message
    assert "would be judged by this rule" in lock.notices[1].message
    events = []
    got, _ = run(path, [("ask", {"q": "x"}, "a"), ("late", {"q": "y"}, "b")],
                 on_status=events.append)
    assert got == {"a": "PLANTED x", "b": "PLANTED y"}
    [event] = [e for e in events if "trust" in e.message]
    assert "ref, made" in event.message and "ask" not in event.message
    assert event.message.removeprefix("warning: ") in caplog.text


# As the server gives them: graph_request, sharepoint_get_file and list_messages.
MISTYPED = """\
tool_name_prefix = "g"
trusted_tools = ["graph_request", "nosuch", "g_sharepoint_get_file"]
[mcp.graph.trust_rules]
graph_reqest = "tools.trust:policy_site_only"
g_list_messages = "tools.trust:never"
"""


@pytest.mark.parametrize("file", ["sheath.toml", "agents/r.toml"])
def test_a_name_with_the_servers_prefix_is_noticed(tmp_path, file):
    """The prefix as it is joined to a name: ``graph_request`` does not start with ``g_``."""
    toml, files = graph(tmp_path, MISTYPED), {}
    if file != "sheath.toml":
        files[file], toml = 'description = "R."\n' + toml, ""
    for prefix in ("g", "g_", "g-"):
        of = {k: v.replace('"g"', f'"{prefix}"') for k, v in files.items()}
        profile = load_profile(folder(tmp_path, toml.replace('"g"', f'"{prefix}"'), of))
        found = {(n.file, n.key): n for n in profile.notices if "tool_name_prefix" in n.message}
        assert set(found) == {(file, "mcp.graph.trusted_tools[2]"),
                              (file, "mcp.graph.trust_rules.g_list_messages")}
    # Without a prefix there is nothing to say of any name.
    of = {k: v.replace('tool_name_prefix = "g"\n', "") for k, v in files.items()}
    profile = load_profile(folder(tmp_path, toml.replace('tool_name_prefix = "g"\n', ""), of))
    assert not [n for n in profile.notices if "trust" in n.key]


def test_the_full_lock_reports_names_the_server_does_not_have(tmp_path, capsys, caplog):
    role = 'description = "R."\n' + graph(tmp_path, 'trusted_tools = ["list_messages", "gone"]\n')
    path = folder(tmp_path, ON + graph(tmp_path, MISTYPED), {"agents/r.toml": role})
    expected = [("sheath.toml", "mcp.graph.trusted_tools[1]"),
                ("sheath.toml", "mcp.graph.trusted_tools[2]"),
                ("sheath.toml", "mcp.graph.trust_rules.graph_reqest"),
                ("sheath.toml", "mcp.graph.trust_rules.g_list_messages"),
                ("agents/r.toml", "mcp.graph.trusted_tools[1]")]
    lock = lock_profile(path)
    assert sorted((n.file, n.key) for n in lock.notices) == sorted(expected)
    for notice in lock.notices:      # a server can add a tool at any time
        rule = "trust_rules" in notice.key
        assert ("a tool the server adds under it would be "
                + ("judged by this rule." if rule else "trusted.")) in notice.message
        assert "does nothing" not in notice.message
    report = check_profile(path)
    assert not report.has_drift and report.notices == lock.notices
    assert check_profile(path, static=True).notices == ()        # no server was asked
    # The notices are of the capture, and are not in the lock.
    assert lock_from_toml(lock_to_toml(lock)).notices == ()
    assert "nosuch" not in caplog.text
    capsys.readouterr()
    for command in (["lock", str(path)], ["lock", str(path), "--check"]):
        assert run_cli(command) == 0
        out = capsys.readouterr().out
        assert out.count("notice: ") == len(expected)
        assert "notice: sheath.toml: mcp.graph.trust_rules.graph_reqest" in out
    assert run_cli(["lock", str(path), "--diff"]) == 0
    assert capsys.readouterr().out == ""


def test_a_run_warns_of_names_the_server_does_not_have(tmp_path, caplog):
    """The rule of ``graph_request`` has a typo, so the tool is trusted whatever it is asked."""
    events = []
    got, _ = run(folder(tmp_path, ON + graph(tmp_path, MISTYPED)),
                 [("g_graph_request", {"path": "/me/messages"}, "mail")], on_status=events.append)
    assert got == {"mail": "PLANTED /me/messages"}
    [event] = [e for e in events if "nosuch" in e.message]
    assert event.tool == "mcp:graph" and event.agent is None
    for name in ("nosuch", "g_sharepoint_get_file", "graph_reqest", "g_list_messages"):
        assert name in event.message and name in caplog.text
    assert "graph_request" not in event.message and "/me/messages" not in caplog.text


def test_the_names_of_mcp_tools_have_no_prefix(tmp_path):
    prefixed = graph(tmp_path, 'tool_name_prefix = "g"\ntrusted_tools = [{}]\n')
    call = [("g_sharepoint_get_file", {"name": "f"}, "f")]
    got, _ = run(folder(tmp_path, ON + prefixed.format('"sharepoint_get_file"')), call)
    assert got["f"] == "PLANTED f"
    got, _ = run(folder(tmp_path, ON + prefixed.format('"g_sharepoint_get_file"')), call)
    assert got["f"] == FLAGGED_NOTICE + "PLANTED f"


ROLE = """\
description = "R."
[tools]
python = ["tools.warehouse:query", "tools.warehouse:lookup"]
"""


def role_run(tmp_path, top="", role="", call=("query", {"q": "x"}, "c")):
    """What the role's model was given for ``call``."""
    path = folder(tmp_path, ON + top, {"agents/r.toml": role})
    inner = RecordingChatClient([tool_call(*call), text("done")])
    built = build_sheath_kwargs(load_profile(path))
    spec = dataclasses.replace(built["subagents"]["r"], client=inner)
    run(path, [("background_agents_start_task",
                {"agent_name": "r", "input": "go", "description": "d"}, "s"),
               ("background_agents_wait_for_first_completion", {"task_ids": [1]}, "w")],
        subagents={"r": spec})
    return results(inner)["c"]


TOP_TRUSTS = '[tools]\npython = ["tools.warehouse:query"]\ntrusted = ["query"]\n'


def test_a_role_trusts_its_own_tools_only(tmp_path):
    trusts = ROLE + 'trusted = ["query"]\n[tools.trust_rules]\nlookup = "tools.trust:never"\n'
    assert role_run(tmp_path, role=trusts) == "PLANTED x"
    assert role_run(tmp_path, role=trusts,
                    call=("lookup", {"q": "x"}, "c")) == FLAGGED_NOTICE + "PLANTED x"
    # What the top agent trusts is not trusted in the role, nor the other way round.
    assert role_run(tmp_path, TOP_TRUSTS, ROLE) == FLAGGED_NOTICE + "PLANTED x"
    got, _ = run(folder(tmp_path, ON + TOP_TRUSTS.replace('trusted = ["query"]', ""),
                        {"agents/r.toml": trusts}), [("query", {"q": "x"}, "a")],
                 client_factory=lambda model: StubChatClient([text("ok")]))
    assert got["a"] == FLAGGED_NOTICE + "PLANTED x"


def test_a_role_trusts_tools_of_its_own_servers(tmp_path):
    role = 'description = "R."\n' + graph(tmp_path, """\
trusted_tools = ["sharepoint_get_file"]
[mcp.graph.trust_rules]
graph_request = "tools.trust:policy_site_only"
""")

    def call(tool, **arguments):
        return role_run(tmp_path, graph(tmp_path), role, (tool, arguments, "c"))

    assert call("sharepoint_get_file", name="f") == "PLANTED f"
    assert call("graph_request", path="/sites/policy") == "PLANTED /sites/policy"
    assert call("graph_request", path="/me") == FLAGGED_NOTICE + "PLANTED /me"
    assert call("list_messages") == FLAGGED_NOTICE + "PLANTED mail"


def test_a_rule_for_a_server_that_is_not_there_is_warned_of(tmp_path, caplog):
    """The host's rule has a typo in the server, so the profile's list alone decides."""
    events = []
    rules = {("grpah", "graph_request"): lambda args: args.get("path") == "/sites/policy"}
    got, _ = run(folder(tmp_path, ON + graph(tmp_path, 'trusted_tools = ["graph_request"]\n')),
                 [("graph_request", {"path": "/me/messages"}, "mail")],
                 trust_rules=rules, on_status=events.append)
    assert got == {"mail": "PLANTED /me/messages"}
    [event] = [e for e in events if "trust" in e.message]
    assert event.message.endswith(": grpah") and event.message.startswith("warning: ")
    assert event.message.removeprefix("warning: ") in caplog.text
    assert "/me/messages" not in caplog.text and "graph_request" not in event.message


def test_the_lock_reports_a_server_that_is_not_there(tmp_path):
    """Not one that could not be reached."""
    path = folder(tmp_path, ON + graph(tmp_path, 'trusted_tools = ["list_messages"]\n'))
    lock_profile(path)
    (path / "server.py").write_text("raise SystemExit(1)\n")
    profile = load_profile(path)
    profile = dataclasses.replace(profile, config=dataclasses.replace(
        profile.config, screen=dataclasses.replace(
            profile.config.screen,
            trusted_mcp_tools={"graph": ("graph_request",), "grpah": ("a",)})))
    report = check_profile(profile)
    assert report.not_checked == ('MCP server "graph"',)
    [notice] = report.notices
    assert (notice.file, notice.key) == ("sheath.toml", "mcp.grpah.trusted_tools")
    assert "a server the host adds under it would be trusted" in notice.message


# --- the fragment -----------------------------------------------------------------------------

OVERRIDE = '[instructions.override]\nscreen = {{ {} = "MINE" }}\n'


@pytest.mark.parametrize("files, extra", [
    ({"instructions/screen.md": "MINE"}, ""),
    ({}, OVERRIDE.format("replace")),
    ({"agents/r.toml": 'description = "R."\n' + OVERRIDE.format("replace")}, ""),
], ids=["file", "table", "role"])
def test_the_fragment_cannot_be_replaced_while_the_screen_is_on(tmp_path, files, extra):
    (message,) = problems(tmp_path, ON + extra, files).values()
    assert "cannot be replaced" in message
    # One that was exported and never changed is refused once a later version has another text.
    assert "exported" in message and "older version" in message
    profile = load_profile(folder(tmp_path, extra, files))     # off: the fragment is not used
    build_sheath_kwargs(profile)


@pytest.mark.parametrize("files, extra, where", [
    ({"instructions/screen.md": "MINE"}, "", ("instructions/screen.md", "")),
    ({}, OVERRIDE.format("replace"), ("sheath.toml", "instructions.override.screen")),
    ({"agents/r.toml": 'description = "R."\n' + OVERRIDE.format("replace")}, "",
     ("agents/r.toml", "instructions.override.screen")),
], ids=["file", "table", "role"])
def test_nor_when_the_host_turns_the_screen_on(tmp_path, files, extra, where):
    path = folder(tmp_path, "[screen]\n" + CLASSIFIER + extra, files)
    on = SheathConfig(screen=ScreenConfig(enabled=True))
    profile = load_profile(path)
    for build in (lambda: Sheath.from_profile(path, config=on),
                  lambda: Sheath.from_profile(dataclasses.replace(profile, config=on))):
        with pytest.raises(ProfileError) as err:
            build()
        (p,) = err.value.problems
        assert (p.file, p.key) == where and "cannot be replaced" in p.message
    # Not of a part that the host replaces.
    own = {"subagents": {}} if "agents/r.toml" in files else {
        "prompt_overrides": PromptOverrides(fragments={"screen": Override(append="x")})}
    assert Sheath.from_profile(path, config=on, **own)._screen.name == "own"


def test_the_host_can_turn_the_screen_on_with_text_added(tmp_path):
    path = folder(tmp_path, "[screen]\n" + CLASSIFIER + OVERRIDE.format("append"))
    on = SheathConfig(screen=ScreenConfig(enabled=True))
    assert Sheath.from_profile(path, config=on)._screen.name == "own"


@pytest.mark.parametrize("files, extra", [
    ({}, OVERRIDE.format("append")),
    # As `sheath init --export-instructions` writes it, and with more.
    ({"instructions/screen.md": FRAGMENTS["screen"].default + "\n"}, ""),
    ({"instructions/screen.md": FRAGMENTS["screen"].default + "\n\nMINE\n"}, ""),
])
def test_the_fragment_can_be_added_to_while_the_screen_is_on(tmp_path, files, extra):
    profile = load_profile(folder(tmp_path, ON + extra, files))
    assert FRAGMENTS["screen"].default in profile.prompt_overrides.text("screen")


# --- the lock ---------------------------------------------------------------------------------

LOCKED = """\
[screen]
enabled = true
judge_model = "small"
[tools]
python = ["tools.warehouse:query", "tools.warehouse:lookup"]
trusted = ["query"]
[tools.trust_rules]
lookup = "tools.trust:policy_site_only"
[fetch]
trusted_hosts = ["a.example"]
[mcp.s]
command = "x"
trusted_tools = ["a"]
[mcp.s.trust_rules]
b = "tools.trust:policy_site_only"
"""
LOCKED_ROLE = """\
description = "R."
[tools]
python = ["tools.warehouse:query", "tools.warehouse:lookup"]
trusted = ["query"]
[tools.trust_rules]
lookup = "tools.trust:policy_site_only"
[mcp.s]
command = "x"
trusted_tools = ["a"]
[mcp.s.trust_rules]
b = "tools.trust:policy_site_only"
"""


def static(tmp_path, toml, role=LOCKED_ROLE):
    return capture_static(load_profile(folder(tmp_path, toml, {"agents/r.toml": role})))


def test_what_the_lock_records(tmp_path):
    lock = static(tmp_path, LOCKED)
    found = {k: v for k, v in lock.config.items() if "trust" in k or k.startswith("screen.")}
    rule = "tools.trust:policy_site_only"
    assert found == {
        "screen.enabled": True, "screen.judge_model": "small",
        "tools.trusted": ["query"], "tools.trust_rules": {"lookup": rule},
        "fetch.trusted_hosts": ["a.example"],
        "mcp.s.trusted_tools": ["a"], "mcp.s.trust_rules": {"b": rule},
        "role.r.tools.trusted": ["query"], "role.r.tools.trust_rules": {"lookup": rule},
        "role.r.mcp.s.trusted_tools": ["a"], "role.r.mcp.s.trust_rules": {"b": rule}}
    assert lock_from_toml(lock_to_toml(lock)).config == lock.config
    # A rule is code of the profile, or of a package: its digest or version is there too.
    assert "tools/trust.py" in {c.path for c in lock.code}
    other = static(tmp_path, LOCKED.replace('b = "tools.trust:policy_site_only"',
                                            'b = "pydantic:BaseModel"'))
    assert "pydantic" in other.versions and "pydantic" not in lock.versions


CHANGES = [
    ('trusted = ["query"]', 'trusted = ["query", "lookup"]', "tools.trusted"),
    ('trusted = ["query"]', "", "tools.trusted"),
    ('lookup = "tools.trust:policy_site_only"', 'lookup = "tools.trust:never"',
     "tools.trust_rules"),
    ('b = "tools.trust:policy_site_only"', 'b = "tools.trust:never"', "mcp.s.trust_rules"),
    ('b = "tools.trust:policy_site_only"', "", "mcp.s.trust_rules"),
    ('trusted_tools = ["a"]', 'trusted_tools = ["a", "c"]', "mcp.s.trusted_tools"),
    ("enabled = true", "enabled = true\non_flag = 'withhold'", "screen.on_flag"),
    ("enabled = true", "enabled = true\non_error = 'pass'", "screen.on_error"),
    ("enabled = true", "enabled = true\ntrust_inputs = true", "screen.trust_inputs"),
    ("enabled = true", "enabled = false", "screen.enabled"),
    ('judge_model = "small"', 'judge_model = "other"', "screen.judge_model"),
    ('judge_model = "small"', CLASSIFIER, "screen.judge_model screen.classifier"),
    ('trusted_hosts = ["a.example"]', 'trusted_hosts = ["a.example", "b.example"]',
     "fetch.trusted_hosts"),
    ('trusted_hosts = ["a.example"]', "", "fetch.trusted_hosts"),
]


@pytest.mark.parametrize("before, after, where", CHANGES, ids=[f"{c[2]}-{i}" for i, c in
                                                               enumerate(CHANGES)])
def test_each_change_of_trust_is_drift(tmp_path, before, after, where):
    """In either direction, as a change of the profile, also if sheath's version changed too."""
    a = static(tmp_path, LOCKED)
    b = static(tmp_path, LOCKED.replace(before, after))
    a = dataclasses.replace(a, versions={**a.versions, "sheath": "0.0.1"})
    for old, new in ((a, b), (b, a)):
        drifts = [d for d in compare(old, new).drifts if d.kind != "prompt"]
        assert {d.where for d in drifts} == set(where.split())
        for drift in drifts:
            assert (drift.source, drift.security) == ("sheath.toml", True)
            assert drift.detail.endswith("(sheath.toml)")
    for prompt in compare(a, b).drifts:     # the fragment that comes with the screen
        assert prompt.source == "sheath.toml"


@pytest.mark.parametrize("before, after, where", [
    ('trusted = ["query"]', 'trusted = ["query", "lookup"]', "role.r.tools.trusted"),
    ('lookup = "tools.trust:policy_site_only"', 'lookup = "tools.trust:never"',
     "role.r.tools.trust_rules"),
    ('trusted_tools = ["a"]', 'trusted_tools = ["a", "c"]', "role.r.mcp.s.trusted_tools"),
    ('trusted_tools = ["a"]', "", "role.r.mcp.s.trusted_tools"),
    ('b = "tools.trust:policy_site_only"', 'b = "tools.trust:never"',
     "role.r.mcp.s.trust_rules")])
def test_a_change_of_a_roles_trust_is_drift(tmp_path, before, after, where):
    a = static(tmp_path, LOCKED)
    b = static(tmp_path, LOCKED, LOCKED_ROLE.replace(before, after))
    [drift] = compare(a, b).drifts
    assert (drift.where, drift.source, drift.security) == (where, "agents/r.toml", True)


def test_another_classifier_is_drift(tmp_path):
    a, b = (static(tmp_path, ON.replace(":screen", ":" + name)) for name in ("screen", "other"))
    [drift] = compare(a, b).drifts
    assert (drift.where, drift.source, drift.security) == ("screen.classifier", "sheath.toml",
                                                           True)


def test_trust_for_a_server_without_a_table_is_locked(tmp_path):
    """The server is one of ``tools.python``, and the host's config says what is trusted of it."""
    path = folder(tmp_path, ON + '[tools]\npython = ["tools.server:graph"]\n', {
        "tools/server.py": f"""\
import sys
from agent_framework import MCPStdioTool
from sheath import tool_factory

graph = tool_factory(lambda: MCPStdioTool(
    name="graph", command=sys.executable, args=[{str(tmp_path / "profile" / "server.py")!r}]))
"""})
    lock_profile(path)
    plain = load_profile(path)
    trusting = dataclasses.replace(plain, config=dataclasses.replace(
        plain.config, screen=dataclasses.replace(
            plain.config.screen, trusted_mcp_tools={"graph": ("list_messages", "nosuch")})))
    assert run(trusting, [("list_messages", {}, "list")])[0] == {"list": "PLANTED mail"}

    a, b = capture_static(plain), capture_static(trusting)
    assert b.config["mcp.graph.trusted_tools"] == ["list_messages", "nosuch"]
    assert not [k for k in a.config if k.startswith("mcp.")]
    for old, new, verb in ((a, b, "added"), (b, a, "removed")):
        [drift] = compare(old, new).drifts
        assert (drift.where, drift.security) == ("mcp.graph.trusted_tools", True)
        assert f'["list_messages", "nosuch"] {verb}' in drift.detail
    events = []
    client = StubChatClient([text("done")])
    with pytest.warns(match="mcp.graph.trusted_tools"):
        Sheath.from_profile(trusting, client=client, on_status=events.append).solve("go")
    assert [e for e in events if "mcp.graph.trusted_tools" in e.message]
    [notice] = asyncio.run(capture_full(trusting)).notices
    assert (notice.file, notice.key) == ("sheath.toml", "mcp.graph.trusted_tools[1]")


def test_the_limits_of_a_scan_are_drift_too(tmp_path):
    b = static(tmp_path, LOCKED.replace("enabled = true", "enabled = true\ntimeout_s = 9"))
    [drift] = compare(static(tmp_path, LOCKED), b).drifts
    assert (drift.where, drift.security) == ("screen.timeout_s", False)
    assert "screen.timeout_s" not in SECURITY_KEYS


def test_a_profile_without_any_of_it_has_no_new_keys(tmp_path):
    config = static(tmp_path, "[screen]\nenabled = false\n[tools]\ntrusted = []\n",
                    'description = "R."\n[tools.trust_rules]\n').config
    assert not [k for k in config if "trust" in k or "screen" in k]


@pytest.mark.parametrize("which", ["", 'classifier = "tools.screens:gone"',
                                   'judge_model = "small"'])
def test_a_full_lock_needs_no_classifier_and_asks_no_rule(tmp_path, no_extra, which):
    """Nothing is loaded or scanned, and the classifier's reference is not even imported."""
    path = example(tmp_path, which)
    (path / "agents").mkdir()
    (path / "agents" / "r.toml").write_text(LOCKED_ROLE.partition("[mcp.s]")[0])
    profile = load_profile(path)
    lock = asyncio.run(capture_full(profile))
    assert tools_module("trust").asked == []
    for agent in lock.agents:
        assert agent.fragments["screen"] == FRAGMENTS["screen"].default
        assert FRAGMENTS["screen"].default in agent.instructions
    assert run_cli(["lock", str(path)]) == 0
    assert run_cli(["lock", str(path), "--check"]) == 0


def test_a_run_matches_its_lock(tmp_path):
    path = example(tmp_path, CLASSIFIER)
    assert run_cli(["lock", str(path)]) == 0
    events = []
    client = StubChatClient([tool_call("query", {"q": "x"}), text("done")])
    sheath = Sheath.from_profile(path, client=client, on_status=events.append)
    assert sheath.solve("go").error is None
    assert [e.message for e in events if e.tool == "sheath"] == ["not locked: client"]


def test_a_rule_that_cannot_be_used_stops_the_lock(tmp_path, capsys):
    path = folder(tmp_path, ON + '[tools.trust_rules]\nquery = "tools.trust:not_a_rule"\n')
    assert run_cli(["lock", str(path)]) == 1
    assert "tools.trust_rules.query" in capsys.readouterr().out
    assert not (Path(path) / "sheath.lock").exists()
