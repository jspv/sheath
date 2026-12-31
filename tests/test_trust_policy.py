"""Which tool calls are trusted: ``call_label`` and the settings it reads."""

import asyncio
import copy
import functools
import json
import logging
import math
import sys
from pathlib import Path

import pytest
from agent_framework import (AgentSession, ContextProvider, FunctionTool, MCPStdioTool,
                             function_middleware, tool)
from agent_framework._harness._todo import TodoProvider
from agent_framework._tools import SKIP_PARSING, normalize_tools
from pydantic import BaseModel

from test_screen_gate import Fake

from sheath import Session, Sheath, SheathConfig
from sheath.behaviors import Behaviors
from sheath.config import ScreenConfig
from sheath.prompts import PromptOverrides
from sheath.spill import spill_tool
from sheath.subagents import SpawnPolicy, SubagentSpec
from sheath.testing import RecordingChatClient, StubChatClient, text, tool_call
from sheath.tools.registry import build_tools
from sheath.trust import DERIVED, REPORTED, TRUSTED, UNTRUSTED, ToolTrust, call_label

_FIXTURES = Path(__file__).parent / "fixtures"


def session(tmp_path, *, rules=None, mcp=None, tools=(), scan=False, **kw):
    screen = ScreenConfig(enabled=scan, trusted_tools=tools, trusted_mcp_tools=mcp or {})
    return Session.create(SheathConfig(root_dir=tmp_path / "r", screen=screen, **kw),
                          trust_rules=rules, screen=Fake() if scan else None)


def host_tool(name="query", **properties):
    def fn(q: str = "") -> str:
        return f"answer to {q}"
    return FunctionTool(func=fn, name=name, additional_properties=properties)


_SCHEMA = {"type": "object", "properties": {"q": {}, "path": {}}}


def mcp_function(remote, *, name=None, schema=None, **properties):
    """A tool as MAF makes it for one that a server calls ``remote``."""
    async def call(**arguments) -> str:
        return "answer"
    return FunctionTool(func=call, name=name or remote, input_model=schema or _SCHEMA,
                        additional_properties={"_mcp_remote_name": remote, "_mcp_is_tool": True,
                                               **properties})


def labelled(tmp_path, fn, arguments=None, **trust):
    """The label of a call to ``fn`` once a session with these settings has wrapped it."""
    return call_label(spill_tool(session(tmp_path), fn, ToolTrust(**trust)), arguments)


class FakeMCP:
    """MAF's MCP tool as sheath sees it. ``offered``: the names the server gives its tools."""

    def __init__(self, name, *offered, prefix="", schema=None, properties=None):
        self.name, self.offered, self.prefix = name, list(offered), prefix
        self.schema, self.properties = schema, properties or {}
        self.functions: list[FunctionTool] = []

    async def connect(self):
        await self.load_tools()

    async def load_tools(self):
        have = {ft.name for ft in self.functions}
        for remote in self.offered:
            if self.prefix + remote not in have:
                self.functions.append(mcp_function(remote, name=self.prefix + remote,
                                                   schema=self.schema, **self.properties))

    async def close(self):
        pass


def on_agent(tmp_path, body, *, tools=(), script=(), settings=None, **agent):
    """``await body(session, functions by name)`` once a top agent with ``tools`` has run."""
    async def main():
        client = RecordingChatClient([*script, text("done")])
        async with session(tmp_path, **settings or {}) as sess:
            built = await sess.create_agent(client, tools=list(tools), bundles=("code",), **agent)
            await built.run("go", session=built.create_session())
            await body(sess, sent(client))
    asyncio.run(main())


def sent(client):
    """The function tools of a client's first request, by name."""
    return {t.name: t.tool for t in client.requests[0].tool_list}


def labels(functions, *names, arguments=None):
    return [call_label(functions[name], arguments) for name in names]


# --- rules ------------------------------------------------------------------------------------

@pytest.mark.parametrize("returned, label", [
    (True, "trusted"), (1, "untrusted"), ("yes", "untrusted"), (None, "untrusted"),
    (False, "untrusted")])
def test_only_true_from_a_rule_is_trusted(tmp_path, returned, label):
    assert labelled(tmp_path, host_tool(), {}, rules={"query": lambda args: returned}) == label


def test_a_rule_that_raises_is_untrusted_and_its_message_is_not_logged(tmp_path, caplog):
    def rule(args):
        raise LookupError(f"no such site: {args['q']}")

    with caplog.at_level(logging.DEBUG):
        assert labelled(tmp_path, host_tool(), {"q": "secret-site"},
                        rules={"query": rule}) == UNTRUSTED
    assert "LookupError" in caplog.text and "query" in caplog.text
    assert "secret-site" not in caplog.text and "no such site" not in caplog.text


@pytest.mark.filterwarnings("error")   # a coroutine that is dropped warns
def test_an_async_rule_is_untrusted(tmp_path, caplog):
    async def rule(args):
        return True

    assert labelled(tmp_path, host_tool(), {}, rules={"query": rule}) == UNTRUSTED
    assert "query" in caplog.text


def test_a_rule_gets_its_own_copy_of_the_arguments(tmp_path):
    arguments = {"q": "a", "sites": ["hr"], "more": {"deep": [1]}}
    before = copy.deepcopy(arguments)

    def rule(args):
        assert type(args) is dict and args == before
        args["sites"].append("x")
        args["more"]["deep"].clear()
        args.clear()
        return True

    assert labelled(tmp_path, host_tool(), arguments, rules={"query": rule}) == TRUSTED
    assert arguments == before


def test_a_rule_reads_a_model_and_no_arguments_as_a_dict(tmp_path):
    class Args(BaseModel):
        q: str
        n: int = 5

    seen = []
    rules = {"query": lambda args: seen.append(args) or True}
    assert labelled(tmp_path, host_tool(), Args(q="a"), rules=rules) == TRUSTED
    assert labelled(tmp_path, host_tool(), None, rules=rules) == TRUSTED
    assert seen == [{"q": "a"}, {}]     # what the function is given: not what was left out


@pytest.mark.parametrize("arguments", ["q=a", [("q", "a")], 3])
def test_a_rule_is_not_asked_about_other_arguments(tmp_path, arguments):
    assert labelled(tmp_path, host_tool(), arguments, rules={"query": lambda a: True}) == UNTRUSTED


def test_a_rule_decides_alone(tmp_path):
    assert labelled(tmp_path, host_tool(source_integrity="trusted"), {}, tools=("query",),
                    rules={"query": lambda args: False}) == UNTRUSTED


def test_a_rule_is_asked_at_each_call(tmp_path):
    ft = spill_tool(session(tmp_path), host_tool(),
                    ToolTrust(rules={"query": lambda args: args["q"] == "hr"}))
    assert [call_label(ft, {"q": q}) for q in ("hr", "web", "hr")] == [TRUSTED, UNTRUSTED, TRUSTED]


# --- host tools -------------------------------------------------------------------------------

def test_a_host_tool_is_untrusted_unless_listed(tmp_path):
    def plain(q: str) -> str:
        """Find."""
        return q

    raw = FunctionTool(func=plain, name="plain", result_parser=SKIP_PARSING)
    for fn in (plain, tool(plain), raw):
        assert labelled(tmp_path, fn) == UNTRUSTED
        assert labelled(tmp_path, fn, tools=("plain",)) == TRUSTED
        assert labelled(tmp_path, fn, tools=("Plain", "pla", "plain*")) == UNTRUSTED


@pytest.mark.parametrize("value, label", [("trusted", TRUSTED), ("untrusted", UNTRUSTED),
                                          ("Trusted", UNTRUSTED), (True, UNTRUSTED),
                                          (["trusted"], UNTRUSTED)])
def test_a_host_tool_can_declare_itself_trusted(tmp_path, value, label):
    assert labelled(tmp_path, host_tool(source_integrity=value)) == label


def test_a_tool_with_no_settings_is_judged_by_its_declaration():
    """One that a host's context provider adds at run time is not wrapped by sheath."""
    assert call_label(host_tool(), {}) == UNTRUSTED
    assert call_label(host_tool(source_integrity="trusted"), {}) == TRUSTED
    broken = host_tool(source_integrity="trusted")
    broken.additional_properties = None
    broken.sheath_trust = {"tools": ("query",)}
    assert call_label(broken, {}) == UNTRUSTED


def test_a_callers_tool_object_is_not_changed(tmp_path):
    own = host_tool()
    trusting = spill_tool(session(tmp_path / "1"), own, ToolTrust(tools=("query",)))
    other = spill_tool(session(tmp_path / "2"), own)
    assert [call_label(t, {}) for t in (trusting, other, own)] == [TRUSTED, UNTRUSTED, UNTRUSTED]
    assert not hasattr(own, "sheath_trust")
    # Wrapped again for another session, a tool does not bring its old settings.
    assert call_label(spill_tool(session(tmp_path / "3"), trusting), {}) == UNTRUSTED


def test_a_copy_of_a_tool_keeps_its_label(tmp_path):
    ft = spill_tool(session(tmp_path), host_tool(), ToolTrust(tools=("query",)))
    for twin in (copy.copy(ft), *normalize_tools([ft])):
        assert call_label(twin, {}) == TRUSTED


def test_the_function_the_framework_calls_has_the_settings(tmp_path):
    """Seen by function middleware, where the label is asked for, for every kind of tool."""
    seen = {}

    @function_middleware
    async def middleware(context, call_next):
        seen[context.function.name] = call_label(context.function, context.arguments)
        await call_next()

    class Adds(ContextProvider):
        async def before_run(self, *, agent, session, context, state):
            context.extend_tools(self.source_id, [host_tool("added"),
                                                  host_tool("vouched", source_integrity="trusted")])

    def listed(q: str = "") -> str:
        """Find."""
        return q

    calls = [("listed", {"q": "a"}), ("query", {}), ("ruled", {"q": "a"}), ("added", {}),
             ("vouched", {}), ("run_python", {"code": "1"}), ("read", {}), ("send", {})]

    async def body(sess, functions):
        pass

    on_agent(tmp_path, body, middleware=[middleware], context_providers=[Adds("adds")],
             tools=[listed, host_tool(), host_tool("ruled"), FakeMCP("graph", "read", "send")],
             settings={"tools": ("listed", "added"), "mcp": {"graph": ("read",)},
                       "rules": {"ruled": lambda args: args == {"q": "a"}}},
             script=[[tool_call(name, args, name) for name, args in calls]])
    assert seen == {"listed": TRUSTED, "query": UNTRUSTED, "ruled": TRUSTED,
                    "added": UNTRUSTED, "vouched": TRUSTED, "run_python": DERIVED,
                    "read": TRUSTED, "send": UNTRUSTED}


# --- sheath's own tools -----------------------------------------------------------------------

OWN = {"web_search": UNTRUSTED, "web_extract": UNTRUSTED,
       "fetch_url": REPORTED, "read_document": REPORTED, "inspect_handle": REPORTED,
       "read_file": REPORTED, "edit_file": REPORTED, "search": REPORTED,
       "list_files": DERIVED, "run_python": DERIVED, "publish_handle": DERIVED,
       "write_file": TRUSTED, "publish_file": TRUSTED}


def test_each_built_in_tool_has_its_label(tmp_path):
    sess = session(tmp_path)
    sess.on_publish = lambda publication: None      # offers the publishing tools too
    changed = PromptOverrides(tool_descriptions={"search": "Find text."})
    for tools in (build_tools(sess), sess.tools(), sess.tools(overrides=changed)):
        assert {t.name: call_label(t, {}) for t in normalize_tools(tools)} == OWN


def test_delegation_and_messaging_tools_are_derived(tmp_path):
    async def body(sess, functions):
        names = set(functions) - {"run_python", "inspect_handle"}
        assert names >= {"spawn_subagent", "send_message", "wait_for_message",
                         "set_message_permissions", "background_agents_get_task_results"}
        assert len(names) == 10
        assert set(labels(functions, *names)) == {DERIVED}

    helper = SubagentSpec(description="Helps.", client=StubChatClient([text("")]))
    on_agent(tmp_path, body, subagents={"helper": helper}, spawn=SpawnPolicy(models=("m",)),
             client_factory=lambda model: StubChatClient([text("")]))


def test_todo_tools_are_trusted(tmp_path):
    async def body(sess, functions):
        todos = [n for n in functions if n.startswith("todos_")]
        assert len(todos) == 5 and set(labels(functions, *todos)) == {TRUSTED}

    on_agent(tmp_path, body, behaviors=Behaviors(todos=True))


def wrapped(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)
    return wrapper


def test_a_host_function_around_a_built_in_is_the_hosts(tmp_path):
    sess = session(tmp_path)
    for own in sess.tools():
        around = wrapped(own)
        assert around.sheath_builtin == own.sheath_builtin      # wraps() copied it
        assert call_label(tool(around), {}) == UNTRUSTED
        assert call_label(spill_tool(sess, around), {}) == UNTRUSTED


def test_a_host_function_around_a_todo_tool_is_the_hosts():
    class Context:
        def extend_tools(self, source, tools):
            self.tools = tools

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    context = Context()
    asyncio.run(TodoProvider().before_run(agent=None, session=AgentSession(), context=context,
                                          state={}))
    assert len(context.tools) == 5
    for ft in context.tools:
        assert call_label(ft, {}) == TRUSTED
        assert call_label(tool(wrapped(ft.func)), {}) == UNTRUSTED


def test_a_host_tool_cannot_mark_itself_built_in(tmp_path):
    def write_file(path: str, content: str) -> str:
        """Write."""
        return "text from elsewhere"

    write_file.sheath_builtin = "write_file"
    marked = tool(write_file)
    marked.sheath_builtin = "write_file"
    for fn in (write_file, marked):
        assert labelled(tmp_path, fn) == UNTRUSTED
    assert call_label(marked, {}) == UNTRUSTED


def test_a_name_makes_no_tool_built_in(tmp_path):
    assert labelled(tmp_path / "1", host_tool("write_file")) == UNTRUSTED

    async def body(sess, functions):
        assert labels(functions, "write_file", "todos_add") == [UNTRUSTED] * 2

    on_agent(tmp_path, body, tools=[FakeMCP("graph", "write_file", "todos_add")])


# --- MCP tools --------------------------------------------------------------------------------

def test_an_mcp_tool_is_listed_by_server_and_by_the_servers_name_for_it(tmp_path):
    async def body(sess, functions):
        # a: listed. b: only its prefixed name is. c: as a host tool. d: for another server.
        assert labels(functions, "g_a", "g_b", "g_c", "g_d") == [TRUSTED] + [UNTRUSTED] * 3
        assert labels(functions, "m_a", "m_d") == [UNTRUSTED, TRUSTED]

    on_agent(tmp_path, body, tools=[FakeMCP("graph", *"abcd", prefix="g_"),
                                    FakeMCP("mail", *"ad", prefix="m_")],
             settings={"tools": ("c", "g_c"), "mcp": {"graph": ("a", "g_b"), "mail": ("d",)}})


def test_a_tool_the_server_adds_later_is_untrusted_unless_listed(tmp_path):
    server = FakeMCP("graph", "a")

    async def body(sess, functions):
        server.offered += ["b", "later"]
        await server.load_tools()
        now = {ft.name: ft for ft in server.functions}
        assert labels(now, "a", "b", "later") == [TRUSTED, UNTRUSTED, TRUSTED]

    on_agent(tmp_path, body, tools=[server], settings={"mcp": {"graph": ("a", "later")}})


def test_a_rule_for_an_mcp_tool(tmp_path):
    def site(args):
        return args.get("path") == "/sites/hr"

    async def body(sess, functions):
        for name, path, label in (("g_ask", "/sites/hr", TRUSTED), ("g_ask", "/me", UNTRUSTED),
                                  ("m_ask", "/sites/hr", UNTRUSTED),
                                  ("query", "/sites/hr", UNTRUSTED)):
            assert labels(functions, name, arguments={"path": path}) == [label]

    on_agent(tmp_path, body, tools=[FakeMCP("graph", "ask", prefix="g_"), host_tool(),
                                    FakeMCP("mail", "ask", prefix="m_")],
             settings={"rules": {("graph", "ask"): site, "ask": site, "g_ask": site,
                                 "m_ask": site},
                       "mcp": {"graph": ("ask",)}})


def test_an_mcp_tool_cannot_declare_itself_trusted(tmp_path):
    properties = {"source_integrity": "trusted"}

    async def body(sess, functions):
        assert labels(functions, "a") == [UNTRUSTED]

    on_agent(tmp_path, body, tools=[FakeMCP("graph", "a", properties=properties)])
    # Nor one that sheath did not connect, or that a host passes on its own.
    loose = mcp_function("a", **properties)
    assert call_label(loose, {}) == UNTRUSTED
    assert labelled(tmp_path / "2", loose, {}, tools=("a",),
                    rules={"a": lambda args: True}) == UNTRUSTED


@pytest.mark.parametrize("remote", [None, {}, {"_mcp_remote_name": None},
                                    {"_mcp_remote_name": ["a"]}, {"_mcp_remote_name": ""}])
def test_an_mcp_tool_without_the_servers_name_for_it_is_untrusted(tmp_path, remote):
    async def body(sess, functions):
        functions["a"].additional_properties = (
            remote if remote is None else {"_mcp_is_tool": True, **remote,
                                           "source_integrity": "trusted"})
        assert labels(functions, "a") == [UNTRUSTED]

    on_agent(tmp_path, body, tools=[FakeMCP("graph", "a")],
             settings={"tools": ("a",), "mcp": {"graph": ("a", "")},
                       "rules": {"a": lambda args: True}})


@pytest.mark.parametrize("is_tool", [None, False, 1, "yes"])
def test_a_prompt_is_not_the_listed_tool_of_the_same_name(tmp_path, is_tool):
    """MAF makes a function of a server's prompt too, without the mark that it is a tool."""
    async def body(sess, functions):
        for name in ("a", "b"):
            if is_tool is None:
                del functions[name].additional_properties["_mcp_is_tool"]
            else:
                functions[name].additional_properties["_mcp_is_tool"] = is_tool
        assert labels(functions, "a", "b") == [UNTRUSTED] * 2

    on_agent(tmp_path, body, tools=[FakeMCP("graph", "a", "b")],
             settings={"mcp": {"graph": ("a",)}, "rules": {("graph", "b"): lambda args: True}})


def test_servers_with_the_same_name_have_no_trusted_tools(tmp_path, caplog):
    """A setting for ``graph`` does not say which of them is meant."""
    twins = [FakeMCP("graph", "a", "b", prefix=prefix) for prefix in ("g_", "m_")]
    other = FakeMCP("mail", "a")

    async def body(sess, functions):
        assert labels(functions, "g_a", "m_a", "g_b", "m_b") == [UNTRUSTED] * 4
        assert labels(functions, "a") == [TRUSTED]
        await twins[0].load_tools()
        assert labels(functions, "g_a", "g_b") == [UNTRUSTED] * 2

    on_agent(tmp_path, body, tools=[*twins, other],
             settings={"mcp": {"graph": ("a",), "mail": ("a",)},
                       "rules": {("graph", "b"): lambda args: True}})
    [warning] = [r for r in caplog.records if r.name.startswith("sheath")]
    assert "graph" in warning.getMessage() and "mail" not in warning.getMessage()


def test_servers_with_the_same_name_that_nothing_is_set_for_are_not_warned_of(tmp_path, caplog):
    async def body(sess, functions):
        assert labels(functions, "g_a", "m_a") == [UNTRUSTED] * 2

    on_agent(tmp_path, body, settings={"mcp": {"mail": ("a",)}},
             tools=[FakeMCP("graph", "a", prefix=prefix) for prefix in ("g_", "m_")])
    assert "graph" not in caplog.text


def warnings_in(caplog):
    return [r.getMessage() for r in caplog.records if r.name.startswith("sheath")]


def test_a_name_the_server_does_not_have_is_warned_of(tmp_path, caplog):
    """A rule with a typo leaves its tool trusted by the list. Said once, and again only when
    the server's list of tools changes. ``g_b`` is what the model sees, not the server's name."""
    server, events = FakeMCP("graph", "a", "b", "c", prefix="g_"), []

    async def body(sess, functions):
        assert labels(functions, "g_a", "g_b") == [TRUSTED, UNTRUSTED]
        [first] = warnings_in(caplog)
        assert "graph" in first and first.endswith(": g_b, nosuch, aa")
        await server.load_tools()                       # as a reconnect does
        assert len(warnings_in(caplog)) == 1
        sess.subscribe(events.append)
        server.offered.append("nosuch")
        await server.load_tools()
        [_, second] = warnings_in(caplog)
        assert second.endswith(": g_b, aa")
        [event] = events
        assert (event.tool, event.agent) == ("mcp:graph", None)
        assert event.message.startswith("warning: ") and event.message.endswith(": g_b, aa")

    on_agent(tmp_path, body, tools=[server],
             settings={"scan": True, "mcp": {"graph": ("a", "g_b", "nosuch")},
                       "rules": {("graph", "aa"): lambda args: False,
                                 ("graph", "c"): lambda args: False}})


def test_unmatched_names_are_those_of_one_source():
    def rule(args):
        return True

    trust = ToolTrust(tools=("t",), mcp_tools={"graph": ("a", "x"), "mail": ("m",)},
                      rules={"r": rule, ("graph", "x"): rule, ("mail", "n"): rule})
    functions = [mcp_function("a", name="g_a"), host_tool("t")]
    assert trust.unmatched(functions, "graph") == ("x",)
    assert trust.unmatched(functions, "mail") == ("m", "n")
    assert trust.unmatched(functions, "other") == ()
    assert trust.unmatched(functions) == ("r",)


def test_names_that_the_server_has_are_not_warned_of(tmp_path, caplog):
    """Also one the agent does not get, as ``allowed_tools`` or a deferred tool has it."""
    server = FakeMCP("graph", "a")
    server._functions = [mcp_function("a"), mcp_function("hidden")]
    unlisted = FakeMCP("mail")
    unlisted.load_tools_flag = False                    # nobody asked for its tools

    async def body(sess, functions):
        assert warnings_in(caplog) == []

    on_agent(tmp_path, body, tools=[server, unlisted, host_tool()],
             settings={"scan": True, "mcp": {"graph": ("a", "hidden"), "mail": ("x",)},
                       "tools": ("query",)})


def absent(server):
    return f"trust is set for MCP servers that this agent does not have: {server}"


@pytest.mark.parametrize("settings", [
    {"rules": {("grpah", "a"): lambda args: False}}, {"mcp": {"graph": ("a",), "grpah": ("b",)}}],
    ids=["rule", "list"])
def test_a_server_the_agent_does_not_have_is_warned_of(tmp_path, caplog, settings):
    """A rule under a wrong server name leaves its tool trusted by the list. Said once, though
    the session builds a second agent."""
    events = []

    async def main():
        async with session(tmp_path, scan=True, **{"mcp": {"graph": ("a",)}, **settings}) as sess:
            sess.subscribe(events.append)
            for _ in range(2):
                await sess.create_agent(StubChatClient([text("")]), bundles=("code",),
                                        tools=[FakeMCP("graph", "a")])
    asyncio.run(main())
    assert [(e.tool, e.agent, e.message) for e in events] == [
        ("sheath", None, "warning: " + absent("grpah"))]
    [warning] = warnings_in(caplog)
    assert warning.endswith(absent("grpah"))


def test_a_role_is_warned_of_servers_it_does_not_have_itself(tmp_path, caplog):
    spec = SubagentSpec(description="d", client=StubChatClient([text("")]),
                        trust=ToolTrust(mcp_tools={"graph": ("a",), "hr": ("b",)}))

    async def body(sess, functions):    # the top agent has graph
        [warning] = warnings_in(caplog)
        assert "(helper)" in warning and warning.endswith(absent("graph, hr"))

    on_agent(tmp_path, body, subagents={"helper": spec}, tools=[FakeMCP("graph", "a")],
             settings={"scan": True, "mcp": {"graph": ("a",)}})


def test_servers_that_share_a_name_are_not_absent(tmp_path, caplog):
    async def body(sess, functions):
        [warning] = warnings_in(caplog)
        assert "more than one MCP server" in warning

    on_agent(tmp_path, body, settings={"scan": True, "mcp": {"graph": ("a",)}},
             tools=[FakeMCP("graph", "a", prefix=prefix) for prefix in ("g_", "m_")])


def test_a_server_that_fails_to_connect_is_not_absent(tmp_path, caplog):
    server = FakeMCP("graph", "a")

    async def refuse():
        raise OSError("refused")
    server.connect = refuse
    with pytest.raises(RuntimeError, match="failed to connect"):
        on_agent(tmp_path, None, tools=[server],
                 settings={"scan": True, "mcp": {"graph": ("a",)}})
    assert warnings_in(caplog) == []


def test_nothing_is_warned_of_while_the_screen_is_off(tmp_path, caplog):
    """Nothing is scanned then, so nothing is trusted by mistake."""
    server = FakeMCP("graph", "a")

    async def body(sess, functions):
        await server.load_tools()
        assert warnings_in(caplog) == [] and sess._held_events == []

    on_agent(tmp_path, body, tools=[server, host_tool()],
             settings={"mcp": {"graph": ("nosuch",), "grpah": ("a",)}, "tools": ("qurey",)})


def test_a_prompt_of_the_server_is_not_a_tool_it_has(tmp_path, caplog):
    async def body(sess, functions):
        [warning] = warnings_in(caplog)
        assert warning.endswith(": a")

    on_agent(tmp_path, body, tools=[FakeMCP("graph", "a", properties={"_mcp_is_tool": False})],
             settings={"scan": True, "mcp": {"graph": ("a",)}})


def test_each_agent_is_warned_of_its_own_names(tmp_path, caplog):
    events = []
    spec = SubagentSpec(description="d", client=StubChatClient([text("")]),
                        tools=(FakeMCP("graph", "a"), host_tool()),
                        trust=ToolTrust(tools=("qurey",), mcp_tools={"graph": ("theirs",)}))

    async def main():
        async with session(tmp_path, scan=True, mcp={"graph": ("ours",)},
                           tools=("mine",)) as sess:
            sess.subscribe(events.append)
            await sess.create_agent(StubChatClient([text("")]), tools=[FakeMCP("graph", "a")],
                                    bundles=("code",), subagents={"helper": spec})
    asyncio.run(main())
    assert sorted((e.agent or "", e.tool, e.message.rpartition(": ")[2]) for e in events) == [
        ("", "mcp:graph", "ours"), ("", "sheath", "mine"),
        ("helper", "mcp:graph", "theirs"), ("helper", "sheath", "qurey")]
    assert len(warnings_in(caplog)) == 4


@pytest.mark.parametrize("stream", [False, True], ids=["ask", "agui"])
def test_the_warning_reaches_a_host_that_subscribes_after_the_connect(tmp_path, stream):
    """It is held until the first turn. An AG-UI client's stream still begins with its run."""
    if stream:
        pytest.importorskip("agent_framework_ag_ui")
    events, streamed = [], []
    config = SheathConfig(root_dir=tmp_path / "r",
                          screen=ScreenConfig(enabled=True,
                                              trusted_mcp_tools={"graph": ("nosuch",)}))
    sheath = Sheath(config, screen=Fake(), client=StubChatClient([text("a"), text("b")]),
                    tools=[FakeMCP("graph", "a")], on_status=events.append)

    async def main():
        conv = await sheath.aopen("c")
        for i in range(2):
            if stream:
                turn = {"thread_id": "c", "run_id": str(i),
                        "messages": [{"id": "1", "role": "user", "content": "go"}]}
                streamed.append([e.type async for e in conv.astream_agui(turn)])
            else:
                assert (await conv.aask("go")).error is None
        await sheath.aclose_sessions()
    asyncio.run(main())
    assert len([e for e in events if "nosuch" in e.message]) == 1
    assert all(types[0] == "RUN_STARTED" for types in streamed) and len(streamed) == 2 * stream


def test_servers_of_two_agents_can_have_the_same_name(tmp_path, caplog):
    client = RecordingChatClient([text("done")])
    spec = SubagentSpec(description="d", client=client, tools=(FakeMCP("graph", "a", "b"),),
                        trust=ToolTrust(mcp_tools={"graph": ("b",)}))

    async def body(sess, functions):
        await sess.delegation.node("helper").agent.run("go")
        assert labels(functions, "a", "b") == [TRUSTED, UNTRUSTED]
        assert labels(sent(client), "a", "b") == [UNTRUSTED, TRUSTED]

    on_agent(tmp_path, body, subagents={"helper": spec}, tools=[FakeMCP("graph", "a", "b")],
             settings={"mcp": {"graph": ("a",)}})
    assert "graph" not in caplog.text


@pytest.mark.parametrize("arguments, label", [
    ({"site_id": "hr"}, TRUSTED),
    ({"where": {"site": "hr"}}, TRUSTED),                    # nested: sent as it is
    ({"since": 2026.5, "where": {"n": [1, 0.1, None, True]}}, TRUSTED),
    ({}, TRUSTED),
    ({"since": json.loads("1e400")}, UNTRUSTED),             # valid JSON; the client sends null
    ({"where": {"n": [{"m": -math.inf}]}}, UNTRUSTED),
    ({"where": {"n": math.nan}}, UNTRUSTED),
    ({"site": "hr", "site_id": "evil"}, UNTRUSTED),          # not a parameter
    ({"conversation_id": "hr", "site_id": "evil"}, UNTRUSTED),   # one, but MAF keeps the name
    ({"session": "hr"}, UNTRUSTED),
    ({"ctx": "hr", "site_id": "evil"}, UNTRUSTED),           # replaced by the call's context
    ({"_meta": {"site": "hr"}}, UNTRUSTED),
])
def test_a_rule_judges_only_what_a_real_server_gets(tmp_path, caplog, arguments, label):
    """The model could show the rule one site and the server another."""
    seen, asked = [], []

    @function_middleware
    async def middleware(context, call_next):
        seen.append(call_label(context.function, context.arguments))
        await call_next()
        seen.append(json.loads(json.loads(context.result[0].text)["result"]))

    def rule(args):
        asked.append(args)
        return True

    async def body(sess, functions):
        pass

    server = MCPStdioTool(name="echo", command=sys.executable,
                          args=[str(_FIXTURES / "mcp_echo_server.py")])
    on_agent(tmp_path, body, tools=[server], middleware=[middleware],
             script=[tool_call("ask", arguments, "c1")],
             settings={"rules": {("echo", "ask"): rule}})
    assert seen[0] == label
    assert asked == ([arguments] if label == TRUSTED else [])
    # Untrusted here is no more than was needed: the server did not get all of it.
    assert (seen[1] == arguments) is (label == TRUSTED)
    assert ("evil" in caplog.text, "'hr'" in caplog.text) == (False, False)
    assert ("trust rule" in caplog.text) is (label == UNTRUSTED)


@pytest.mark.parametrize("schema", [
    {"type": "object"}, {"type": "object", "properties": {}}, {"properties": None},
    {"properties": ["path"]}, {"type": "object", "additionalProperties": True},
    {"allOf": [{"properties": {"path": {}}}]}, {"patternProperties": {"pa.*": {}}}])
def test_a_rule_is_not_asked_when_the_schema_has_no_such_property(tmp_path, schema):
    """MAF sends only what ``properties`` names, whatever else the schema allows."""
    async def body(sess, functions):
        assert labels(functions, "a", arguments={"path": "/hr"}) == [UNTRUSTED]
        assert labels(functions, "a", arguments={}) == [TRUSTED]

    on_agent(tmp_path, body, tools=[FakeMCP("graph", "a", schema=schema)],
             settings={"rules": {("graph", "a"): lambda args: True}})


@pytest.mark.parametrize("value", ["\ud800", {"\ud800": 1}, {"deep": ["a\udfff"]}])
def test_a_rule_is_not_asked_about_text_that_cannot_be_sent(tmp_path, value):
    """Half a surrogate pair: a client told to replace what it cannot encode sends another text."""
    async def body(sess, functions):
        assert labels(functions, "a", arguments={"path": value}) == [UNTRUSTED]

    on_agent(tmp_path, body, tools=[FakeMCP("graph", "a")],
             settings={"rules": {("graph", "a"): lambda args: True}})


def test_a_listed_tool_is_trusted_whatever_its_arguments(tmp_path):
    async def body(sess, functions):
        assert labels(functions, "a", arguments={"other": 1}) == [TRUSTED]

    on_agent(tmp_path, body, tools=[FakeMCP("graph", "a")], settings={"mcp": {"graph": ("a",)}})


@pytest.mark.parametrize("names", [None, ["session"]])
def test_without_the_frameworks_list_of_kept_names_a_rule_trusts_nothing(tmp_path, monkeypatch,
                                                                       names):
    if names is None:
        monkeypatch.delattr("agent_framework._mcp._MCP_FRAMEWORK_DENYLIST")
    else:
        monkeypatch.setattr("agent_framework._mcp._MCP_FRAMEWORK_DENYLIST", names)
    ft = mcp_function("a")
    ft.sheath_mcp_server = "graph"
    ft.sheath_trust = ToolTrust(rules={("graph", "a"): lambda args: True})
    assert call_label(ft, {"path": "/hr"}) == UNTRUSTED


@pytest.mark.parametrize("name", [None, "", 7])
def test_a_server_without_a_usable_name_is_untrusted(tmp_path, name):
    server = FakeMCP(name, "a")
    if name is None:
        del server.name

    async def body(sess, functions):
        assert functions["a"].sheath_mcp_server == ""
        assert labels(functions, "a") == [UNTRUSTED]

    on_agent(tmp_path, body, tools=[server],
             settings={"mcp": {"": ("a",), repr(server): ("a",), "7": ("a",)}})


def test_a_real_server_with_a_name_prefix_and_a_tool_added_later(tmp_path):
    server = MCPStdioTool(name="deferred", command=sys.executable, tool_name_prefix="d",
                          args=[str(_FIXTURES / "mcp_deferred_server.py")])

    def by_remote_name():
        return {ft.additional_properties["_mcp_remote_name"]: ft for ft in server.functions}

    async def body(sess, functions):
        before = by_remote_name()
        assert before["ping"].name != "ping" and functions[before["ping"].name] is before["ping"]
        assert labels(before, "ping", "big", "slow") == [TRUSTED, UNTRUSTED, UNTRUSTED]
        await server.call_tool("enable_extra")
        await server.load_tools()
        assert labels(by_remote_name(), "ping", "extra") == [TRUSTED, UNTRUSTED]

    on_agent(tmp_path, body, tools=[server],
             settings={"mcp": {"deferred": ("ping", "d_big", "dbig", "d-big")}})


# --- the settings -----------------------------------------------------------------------------

@pytest.mark.parametrize("name", [*OWN, "send_message", "spawn_subagent"])
def test_a_built_in_tool_cannot_be_named(tmp_path, name):
    with pytest.raises(ValueError, match=name):
        ToolTrust(tools=("query", name))
    with pytest.raises(ValueError, match=name):
        ToolTrust(rules={name: lambda args: True})
    with pytest.raises(ValueError, match=name):
        session(tmp_path, tools=(name,))
    with pytest.raises(ValueError, match=name):
        session(tmp_path, rules={name: lambda args: True})
    assert not (tmp_path / "r").exists()         # refused before there is a workspace
    ToolTrust(mcp_tools={"graph": (name,)}, rules={("graph", name): lambda args: True})


def test_a_name_no_tool_has_does_nothing(tmp_path):
    def rule(args):
        return True

    async def body(sess, functions):
        assert labels(functions, "query", "a") == [UNTRUSTED] * 2

    on_agent(tmp_path, body, tools=[host_tool(), FakeMCP("graph", "a")],
             settings={"tools": ("absent",), "mcp": {"absent": ("a",), "graph": ("absent",)},
                       "rules": {"absent": rule, ("graph", "absent"): rule,
                                 ("absent", "a"): rule}})


@pytest.mark.parametrize("rules", [
    {"query": True}, {"query": None}, {("graph", "a"): "tools.trust:rule"}, {("graph",): bool},
    {("graph", "a", "b"): bool}, {("graph", 1): bool}, {("", "a"): bool}, {("graph", ""): bool},
    {1: bool}, {None: bool}, {"": bool}, {frozenset({"graph", "a"}): bool}, [("query", bool)],
    "query"])
def test_malformed_rules_are_refused(tmp_path, rules):
    with pytest.raises(ValueError):
        session(tmp_path, rules=rules)
    assert not (tmp_path / "r").exists()


@pytest.mark.parametrize("settings", [{"tools": "query"}, {"tools": (1,)}, {"mcp_tools": ("a",)},
                                      {"mcp_tools": {"graph": "a"}}, {"mcp_tools": {1: ("a",)}}])
def test_malformed_names_are_refused(settings):
    with pytest.raises(ValueError):
        ToolTrust(**settings)


def test_settings_do_not_change_after_they_are_given():
    tools, names, rules = ["query"], ["a"], {"asked": lambda args: False}
    servers = {"graph": names}
    trust = ToolTrust(tools=tools, mcp_tools=servers, rules=rules)
    same = ToolTrust(tools=("query",), mcp_tools={"graph": ("a",)}, rules=dict(rules))
    tools.append("other")
    names.append("b")
    servers["mail"] = ("a",)
    rules["asked"] = rules["new"] = lambda args: True
    assert trust == same
    for mapping in (trust.mcp_tools, trust.rules, ToolTrust().rules, ToolTrust().mcp_tools):
        with pytest.raises(TypeError):
            mapping["x"] = ()
    with pytest.raises(AttributeError):
        trust.tools = ("other",)


def test_a_session_keeps_the_rules_it_was_given(tmp_path):
    def rule(args):
        return False

    given = {"query": rule}
    sess = session(tmp_path / "1", rules=given)
    given["query"] = lambda args: True
    assert dict(sess.trust_rules) == {"query": rule}
    assert dict(session(tmp_path / "2").trust_rules) == {}


# --- sub-agents -------------------------------------------------------------------------------

def test_a_declared_sub_agent_has_only_its_own_settings(tmp_path):
    clients = {name: RecordingChatClient([text("done")]) for name in ("bare", "own")}
    own = ToolTrust(tools=("mine",), mcp_tools={"graph": ("b",)},
                    rules={"asked": lambda args: True})
    specs = {name: SubagentSpec(description="d", client=clients[name], trust=trust,
                                tools=(host_tool(), host_tool("mine"), host_tool("asked"),
                                       FakeMCP("graph", "a", "b")))
             for name, trust in (("bare", None), ("own", own))}
    names = ("query", "mine", "asked", "a", "b")

    async def body(sess, functions):
        assert labels(functions, *names) == [TRUSTED, UNTRUSTED, UNTRUSTED, TRUSTED, UNTRUSTED]
        for name in clients:
            await sess.delegation.node(name).agent.run("go")
        assert labels(sent(clients["bare"]), *names) == [UNTRUSTED] * 5
        assert labels(sent(clients["own"]), *names) == [
            UNTRUSTED, TRUSTED, TRUSTED, UNTRUSTED, TRUSTED]

    on_agent(tmp_path, body, subagents=specs,
             tools=[host_tool(), host_tool("mine"), host_tool("asked"),
                    FakeMCP("graph", "a", "b")],
             settings={"tools": ("query",), "mcp": {"graph": ("a",)}})


@pytest.mark.parametrize("theirs, label", [(None, UNTRUSTED), (("a",), TRUSTED)])
def test_a_server_that_agents_share_is_trusted_only_if_they_agree(tmp_path, caplog, theirs,
                                                                  label):
    """Its function objects are the same ones, so they cannot have a label for each agent."""
    server = FakeMCP("graph", "a")
    trust = theirs and ToolTrust(tools=("mine",), mcp_tools={"graph": theirs})
    spec = SubagentSpec(description="d", client=StubChatClient([text("")]), tools=(server,),
                        trust=trust)

    async def body(sess, functions):
        assert labels(functions, "a") == [label]
        await server.load_tools()
        assert labels(functions, "a") == [label]

    on_agent(tmp_path, body, subagents={"helper": spec}, tools=[server],
             settings={"mcp": {"graph": ("a",)}})
    assert ("graph" in caplog.text) is (label == UNTRUSTED)


def test_a_server_used_again_by_a_later_session_has_its_settings(tmp_path):
    server = FakeMCP("graph", "a", "b")
    for name, expected in (("a", [TRUSTED, UNTRUSTED]), ("b", [UNTRUSTED, TRUSTED])):
        async def body(sess, functions):
            assert labels(functions, "a", "b") == expected

        on_agent(tmp_path / name, body, tools=[server], settings={"mcp": {"graph": (name,)}})


def test_a_spawned_sub_agents_tools_keep_their_label(tmp_path):
    made = []

    def factory(model):
        made.append(RecordingChatClient([text("done")]))
        return made[-1]

    async def body(sess, functions):
        handed = sent(made[0])
        assert labels(handed, "query", "other", "a", "b", arguments={"q": "hr"}) == [
            TRUSTED, UNTRUSTED, TRUSTED, UNTRUSTED]
        assert labels(handed, "query", arguments={"q": "web"}) == [UNTRUSTED]

    on_agent(tmp_path, body, spawn=SpawnPolicy(models=("m",)), client_factory=factory,
             tools=[host_tool(), host_tool("other"), FakeMCP("graph", "a", "b")],
             script=[tool_call("spawn_subagent", {
                 "name": "helper", "instructions": "i", "task": "t",
                 "tools": ["query", "other", "a", "b"]}, "c1")],
             settings={"mcp": {"graph": ("a",)},
                       "rules": {"query": lambda args: args["q"] == "hr"}})


@pytest.mark.parametrize("trust", [{"tools": ("query",)}, ("query",), True])
def test_a_sub_agents_trust_has_to_be_a_tool_trust(tmp_path, trust):
    spec = SubagentSpec(description="d", client=StubChatClient([text("")]), trust=trust)
    with pytest.raises(ValueError, match="trust"):
        on_agent(tmp_path, None, subagents={"helper": spec})
