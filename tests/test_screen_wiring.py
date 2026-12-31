"""The content screen over whole runs: on which agents the gate is, and what a run tells of it."""

import asyncio
import hashlib
import json
import logging
import re
import sys
import types

import pytest
from agent_framework import ContextProvider, FunctionMiddleware, tool

import sheath as package
from profile_helpers import write_profile
from sheath import (Conversation, Session, Sheath, SheathConfig, SpawnPolicy, SubagentSpec,
                    solve)
from sheath.behaviors import Behaviors
from sheath.config import SandboxConfig, ScreenConfig
from sheath.profiles import ProfileError, load_profile
from sheath.prompts import FRAGMENTS, Override, PromptOverrides
from sheath.screen import (FLAGGED_NOTICE, UNCHECKED_NOTICE, WITHHELD_NOTICE, ScreenState,
                           ScreenUnavailable, Verdict)
from sheath.testing import RecordingChatClient, StubChatClient, text, tool_call
from test_screen_gate import BAD, Fake
from test_spawn import spawn
from test_spawn_nesting import Queue
from test_subagents import record, results, start, wait

FRAGMENT = FRAGMENTS["screen"].default


@pytest.fixture(autouse=True)
def containers(monkeypatch):
    """The container tier with no runtime: only there does a new workspace start clean."""
    import sheath.container_runtime as cr
    monkeypatch.setattr(cr, "require_usable_runtime", lambda override, **kw: "podman")
    monkeypatch.setattr(cr, "detect_runtime", lambda override, **kw: "podman")


@pytest.fixture
def fake():
    return Fake()


def config(tmp_path, *, enabled=True, transcript="full", **screen):
    return SheathConfig(root_dir=tmp_path / "r", sandbox=SandboxConfig(backend="container"),
                        transcript=transcript, screen=ScreenConfig(enabled=enabled, **screen))


def mail() -> str:
    """Read the mail."""
    return BAD


def run(cfg, script, *, screen=None, client=None, on_status=None, session=None, **kw):
    """What the top agent's model was given, by call id, and the session, after one run."""
    got = {}
    client = client or StubChatClient([*script, record(got)])

    async def main():
        async with Session.create(cfg, screen=screen, **(session or {})) as sess:
            if on_status is not None:
                sess.subscribe(on_status)
            kw.setdefault("bundles", ("files",))
            agent = await sess.create_agent(client, **kw)
            await agent.run("go", session=agent.create_session())
            return sess

    return got, asyncio.run(asyncio.wait_for(main(), 10))


def lines(sess, event):
    path = sess.root / ".sheath" / "transcript.jsonl"
    return [x for x in map(json.loads, path.read_text().splitlines()) if x["event"] == event]


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


# --- off --------------------------------------------------------------------------------------

def test_with_the_gate_off_the_model_is_sent_what_it_was(tmp_path, fake):
    def requests(name, cfg, *, screen=None, **session):
        client = RecordingChatClient([
            tool_call("mail", call_id="m"), tool_call("big", call_id="b"),
            tool_call("inspect_handle", {"handle_id": "h1"}, "i"), text("done")])
        run(cfg(tmp_path / name), [], client=client, tools=[mail, big], screen=screen,
            session=session, bundles=("code", "files", "web"))
        return [(r.instructions, r.tools, [(c.type, str(c.result)) for m in r.messages
                                           for c in m.contents]) for r in client.requests]

    def big() -> str:
        """Large."""
        return BAD * 1000

    plain = requests("a", lambda path: SheathConfig(
        root_dir=path / "r", sandbox=SandboxConfig(backend="container")))
    off = requests("b", lambda path: config(path, enabled=False), screen=fake,
                   trust_rules={"mail": lambda args: False})
    assert plain == off and fake.batches == []
    assert "Content screen" not in json.dumps(plain) and '"trust"' not in json.dumps(plain)


@pytest.mark.parametrize("enabled", [False, True])
def test_the_gate_is_there_only_if_it_is_on(tmp_path, fake, enabled):
    async def main():
        async with Session.create(config(tmp_path, enabled=enabled), screen=fake) as sess:
            agent = await sess.create_agent(StubChatClient([text("x")]))
            return sess, [p.source_id for p in agent.context_providers]

    sess, providers = asyncio.run(main())
    assert (sess.screen_state is not None) is enabled
    assert ("sheath_screen" in providers) is enabled
    if enabled:
        assert providers[-1] == "sheath_screen"      # nothing adds middleware after it


def test_a_trusted_only_session_never_calls_the_screen(tmp_path, fake):
    fake.load = lambda: pytest.fail("the model was loaded")
    got, sess = run(config(tmp_path, trusted_tools=("mail",)),
                    [tool_call("mail", call_id="m"), tool_call("list_files", {}, "l")],
                    screen=fake, tools=[mail])
    assert got["m"] == BAD and fake.batches == [] and not sess.mark.marked
    assert lines(sess, "screen") == []


# --- the gate is the innermost ----------------------------------------------------------------

class See(FunctionMiddleware):
    """Keeps what each call left, as middleware outside the gate gets it."""

    def __init__(self, name, seen):
        self.name, self.seen = name, seen

    async def process(self, context, call_next):
        await call_next()
        self.seen[self.name] = context.result[0].text


def test_all_other_middleware_sees_the_result_after_the_gate(tmp_path, fake):
    seen = {}

    class Provider(ContextProvider):
        async def before_run(self, *, agent, session, context, state):
            context.extend_middleware(self.source_id, [See(self.source_id, seen)])

    client = StubChatClient([tool_call("mail", call_id="m"), text("done")])
    client.function_middleware.append(See("client", seen))

    async def main():
        async with Session.create(config(tmp_path), screen=fake) as sess:
            agent = await sess.create_agent(client, tools=[mail], middleware=[See("agent", seen)],
                                            context_providers=[Provider("provider")])
            await agent.run("go", middleware=[See("run", seen)])
            return sess

    sess = asyncio.run(main())
    assert seen == dict.fromkeys(("client", "agent", "run", "provider"), FLAGGED_NOTICE + BAD)
    [recorded] = lines(sess, "tool_result")
    assert recorded["result"] == FLAGGED_NOTICE + BAD
    assert fake.batches == [[BAD]]


def test_a_tool_that_a_provider_adds_is_gated(tmp_path, fake):
    """Here the framework's own provider of the tools for sub-agents."""
    sub = SubagentSpec(description="d", client=StubChatClient([text(BAD)]))
    got, sess = run(config(tmp_path), [tool_call("mail", call_id="m"), start("a", 1),
                                       wait([1], 1), results(1, 1)],
                    screen=fake, tools=[mail], subagents={"a": sub})
    assert got["r1"].startswith(FLAGGED_NOTICE) and BAD in got["r1"]


def test_a_tool_the_user_approved_is_gated(tmp_path, fake):
    """The AG-UI side adds middleware of its own to that run."""
    pytest.importorskip("agent_framework_ag_ui", reason="needs the agui extra")
    from test_agui_approvals import ASK, ask, history, interrupts, reply

    seen = {}

    @tool(approval_mode="always_require")
    def delete_it() -> str:
        """Delete it."""
        return BAD

    h = Sheath(config(tmp_path), tools=[delete_it], bundles=(), screen=fake,
               client=StubChatClient([tool_call("delete_it", call_id="d"), record(seen)]))

    async def main():
        try:
            first = await ask(h, ASK)
            [pending] = interrupts(first)
            return await ask(h, history(first), resume=[reply(pending, True)])
        finally:
            await h.aclose_sessions()

    events = asyncio.run(main())
    assert seen["d"] == FLAGGED_NOTICE + BAD
    [shown] = [e["content"] for e in events if e["type"] == "TOOL_CALL_RESULT"]
    assert shown == FLAGGED_NOTICE + BAD


# --- sub-agents -------------------------------------------------------------------------------

def test_every_agent_is_gated_with_one_state(tmp_path, fake):
    """Declared, spawned and nested, with nothing set for sub-agents."""
    declared, lead, child = {}, {}, {}

    def reads(got, *more):
        return [tool_call("mail", call_id="m"), *more, record(got, lambda m: text("fine"))]

    factory = Queue([spawn("child", 1, tools=["mail"]), wait([3], 1), *reads(lead)],
                    reads(child))
    subagents = {"declared": SubagentSpec(description="d", tools=[mail],
                                          client=StubChatClient(reads(declared)))}
    script = [start("declared", 1), wait([1], 1),
              spawn("lead", 2, tools=["mail", "spawn_subagent"]), wait([2], 2),
              tool_call("mail", call_id="m")]
    got, sess = run(config(tmp_path), script, screen=fake, tools=[mail], subagents=subagents,
                    spawn=SpawnPolicy(models=("m",)), client_factory=factory)
    assert [x["m"] for x in (got, declared, lead, child)] == [FLAGGED_NOTICE + BAD] * 4
    assert sum(batch.count(BAD) for batch in fake.batches) == 1     # one cache
    assert sess.mark.marked
    flagged = [x["agent"] for x in lines(sess, "screen")
               if (x["action"], x["tool"]) == ("flagged", "mail")]
    assert sorted(flagged, key=str) == [None, "declared", "lead", "lead/child"]


def test_every_agent_is_told_what_the_gate_says(tmp_path, fake):
    declared, spawned = (RecordingChatClient([text("fine")]) for _ in range(2))
    client = RecordingChatClient([start("declared", 1), wait([1], 1), spawn("s", 2),
                                  wait([2], 2), text("done")])
    for enabled in (True, False):
        run(config(tmp_path / str(enabled), enabled=enabled), [], screen=fake, client=client,
            subagents={"declared": SubagentSpec(description="d", client=declared)},
            spawn=SpawnPolicy(models=("m",)), client_factory=lambda model: spawned)
        for each in (client, declared, spawned):
            assert (FRAGMENT in each.requests[0].instructions) is enabled
            each.requests.clear()
            each._turn = 0


# --- the screen -------------------------------------------------------------------------------

def test_without_a_screen_or_the_extra_nothing_is_created(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sheath.screen_local", None)     # it cannot be imported
    monkeypatch.chdir(tmp_path)
    cfg = config(tmp_path)
    with pytest.raises(ScreenUnavailable, match=r"sheath\[screen\].*screen="):
        Session.create(cfg)
    cfg.root_dir = None
    with pytest.raises(ScreenUnavailable):
        Sheath(cfg, client=StubChatClient([text("x")])).solve("go")
    assert list(tmp_path.iterdir()) == []


def test_the_default_screen_is_used_when_there_is_none(tmp_path, monkeypatch, fake):
    monkeypatch.setitem(sys.modules, "sheath.screen_local",
                        types.SimpleNamespace(LocalScreen=lambda: fake))
    got, _ = run(config(tmp_path), [tool_call("mail", call_id="m")], tools=[mail])
    assert got["m"] == FLAGGED_NOTICE + BAD and fake.batches == [[BAD]]


class NoName:
    def screen(self, texts):
        return []


class NoScreen:
    name = "x"


@pytest.mark.parametrize("bad", [NoName(), NoScreen(), Fake, "x", lambda texts: []],
                         ids=["no name", "no screen", "a class", "text", "function"])
@pytest.mark.parametrize("enabled", [True, False])
def test_what_is_not_a_screen_is_refused_early(tmp_path, bad, enabled):
    cfg = config(tmp_path, enabled=enabled)
    for create in (lambda: Sheath(cfg, screen=bad), lambda: Session.create(cfg, screen=bad)):
        with pytest.raises(TypeError, match="screen must be"):
            create()
    assert list(tmp_path.iterdir()) == []


def test_trust_rules_are_checked_early():
    with pytest.raises(ValueError, match="must be callable"):
        Sheath(trust_rules={"query": True})


def test_a_session_made_by_hand_does_not_run_unscreened(tmp_path):
    made = Session.create(config(tmp_path, enabled=False))
    by_hand = Session(root=made.root, store=made.store, sandbox=made.sandbox,
                      config=config(tmp_path))
    with pytest.raises(RuntimeError, match="Session.create"):
        asyncio.run(by_hand.create_agent(StubChatClient([text("x")])))


def test_closing_the_session_closes_the_state(tmp_path, fake):
    _, sess = run(config(tmp_path), [], screen=fake)
    with pytest.raises(RuntimeError, match="closed"):
        sess.screen_state._threads.submit(print)
    by_hand = Session.create(config(tmp_path / "b"), screen=fake)
    by_hand.cleanup()
    with pytest.raises(RuntimeError, match="closed"):
        by_hand.screen_state._threads.submit(print)


# --- longer runs ------------------------------------------------------------------------------

def given(client, call_id):
    """What each request of ``client`` said that the call returned, in order."""
    return [[str(c.result) for m in r.messages for c in m.contents
             if c.type == "function_result" and c.call_id == call_id] for r in client.requests]


@pytest.mark.parametrize("stream", [False, True])
def test_a_run_that_a_loop_repeats_has_one_scan_and_one_notice(tmp_path, fake, stream):
    """With todos and verify on, the agent is run again until its todos are closed."""
    client = RecordingChatClient([
        tool_call("todos_add", {"todos": [{"title": "a"}]}, "t1"), tool_call("mail", call_id="m1"),
        text("early"), tool_call("mail", call_id="m2"), text("early again"),
        tool_call("todos_complete", {"items": [{"id": 1, "reason": "read"}]}, "t2"),
        text("final")])

    async def main():
        async with Session.create(config(tmp_path), screen=fake) as sess:
            agent = await sess.create_agent(client, bundles=("files",), tools=[mail],
                                            behaviors=Behaviors(todos=True, verify=True))
            if stream:
                updates = [u async for u in agent.run("go", session=agent.create_session(),
                                                      stream=True)]
                return sess, "".join(u.text for u in updates)
            return sess, (await agent.run("go", session=agent.create_session())).text

    sess, answer = asyncio.run(asyncio.wait_for(main(), 20))
    assert answer.endswith("final") and len(client.requests) == 7      # it was repeated
    for call_id, after in (("m1", 2), ("m2", 4)):
        assert given(client, call_id) == [[]] * after + [[FLAGGED_NOTICE + BAD]] * (7 - after)
    assert fake.batches == [[BAD]]
    assert [x["action"] for x in lines(sess, "screen")] == ["scanned", "flagged", "flagged"]


def test_a_second_turn_reads_the_history_without_another_scan_or_notice(tmp_path, fake):
    client = RecordingChatClient([
        tool_call("mail", call_id="m1"), text("one"), text("two"),
        tool_call("mail", call_id="m3"), text("three")])

    async def main():
        async with Session.create(config(tmp_path), screen=fake) as sess:
            agent = await sess.create_agent(client, bundles=("files",), tools=[mail])
            talk = agent.create_session()
            return [(await agent.run("go", session=talk)).text for _ in range(3)]

    assert asyncio.run(main()) == ["one", "two", "three"]
    assert given(client, "m1") == [[]] + [[FLAGGED_NOTICE + BAD]] * 4
    assert given(client, "m3") == [[]] * 4 + [[FLAGGED_NOTICE + BAD]]
    assert fake.batches == [[BAD]]


@pytest.mark.parametrize("reads", [False, True])
def test_a_reopened_conversation_keeps_its_labels_and_scans_again(tmp_path, reads):
    """``reads``: whether the mail was read before. If not, the workspace is still clean."""
    def turn(script):
        fake, got = Fake(), {}
        client = StubChatClient([*script, record(got)])

        async def main():
            h = Sheath(config(tmp_path, trusted_tools=("report",)), client=client, screen=fake,
                       tools=[mail, report])
            conv = await h.aopen("c", keep=True)
            result = await conv.aask("go")
            await h.aclose_sessions()
            return result, conv.session.mark.marked

        result, marked = asyncio.run(main())
        assert result.error is None and marked is reads
        return got, fake.batches

    def report() -> str:
        """A long report of the host's own."""
        return "PLANTED, but trusted. " * 1000

    first = [tool_call("report", call_id="r"),
             tool_call("write_file", {"path": "notes.txt", "content": BAD}, "w")]
    got, batches = turn([*first, *([tool_call("mail", call_id="m")] if reads else [])])
    handle = json.loads(got["r"])
    assert handle["trust"] == "trusted" and batches == ([[BAD]] if reads else [])
    got, batches = turn([tool_call("inspect_handle", {"handle_id": handle["id"]}, "h"),
                         tool_call("read_file", {"path": "notes.txt"}, "n")])
    assert json.loads(got["h"])["trust"] == "trusted"
    assert got["n"] == (FLAGGED_NOTICE + BAD if reads else BAD)
    assert batches == ([[BAD]] if reads else [])       # verdicts are not kept


def test_opening_a_conversation_without_the_extra_leaves_nothing(tmp_path, monkeypatch, fake):
    h = Sheath(config(tmp_path), client=StubChatClient([text("ok")]))

    async def main():
        with monkeypatch.context() as without:
            without.setitem(sys.modules, "sheath.screen_local", None)     # importing it fails
            for _ in range(2):
                with pytest.raises(ScreenUnavailable, match=r"sheath\[screen\]"):
                    await h.aopen("c")
        assert h._manager.get("c") is None
        assert not (tmp_path / "r" / ".sheath" / "sessions" / "c").exists()
        h._screen = fake
        assert (await (await h.aopen("c")).aask("go")).error is None      # nothing is stuck
        await h.aclose_sessions()

    asyncio.run(main())


# --- the settings get there -------------------------------------------------------------------

def host(seen, tmp_path, fake):
    """The keywords of a host whose rule trusts the mail in the inbox alone."""
    def box(name: str) -> str:
        """Read a mailbox."""
        return BAD

    return dict(config=config(tmp_path), tools=[box], screen=fake,
                trust_rules={"box": lambda args: args["name"] == "inbox"},
                client=StubChatClient([tool_call("box", {"name": "inbox"}, "a"),
                                       tool_call("box", {"name": "junk"}, "b"), record(seen)]))


@pytest.mark.parametrize("way", ["Sheath", "solve", "aopen", "acreate"])
def test_a_host_gives_the_screen_and_the_rules(tmp_path, fake, way):
    seen = {}
    given = host(seen, tmp_path, fake)

    async def conversation():
        conv = await Conversation.acreate(id="c", **given)
        await conv.aask("go")
        await conv.aclose()

    async def opened():
        h = Sheath(**given)
        await (await h.aopen("c")).aask("go")
        await h.aclose_sessions()

    if way == "solve":
        solve("go", **given)
    elif way == "Sheath":
        Sheath(**given).solve("go")
    else:
        asyncio.run(opened() if way == "aopen" else conversation())
    assert (seen["a"], seen["b"]) == (BAD, FLAGGED_NOTICE + BAD)
    assert fake.batches == [[BAD]]


def test_what_a_host_needs_is_exported():
    for name in ("ToolTrust", "ContentScreen", "Verdict", "ScreenUnavailable", "ScreenConfig"):
        assert name in package.__all__ and hasattr(package, name)


# --- detailed errors --------------------------------------------------------------------------

def detailed(script=()):
    client = StubChatClient([*script, text("done")])
    client.function_invocation_configuration["include_detailed_errors"] = True
    return client


def test_a_client_that_shows_the_text_of_errors_is_refused(tmp_path, fake):
    with pytest.raises(ValueError, match="include_detailed_errors"):
        run(config(tmp_path / "a"), [], screen=fake, client=detailed())
    with pytest.raises(ValueError, match="'helper'.*include_detailed_errors"):
        run(config(tmp_path / "b"), [], screen=fake,
            subagents={"helper": SubagentSpec(description="d", client=detailed())})
    got, sess = run(config(tmp_path / "c"), [spawn("s", 1)], screen=fake,
                    spawn=SpawnPolicy(models=("m",)), client_factory=lambda model: detailed())
    assert got["sp1"] == "Error: could not build sub-agent 's' (ValueError)."
    run(config(tmp_path / "d", enabled=False), [], client=detailed())     # as before


MISSES = [tool_call("inspect_handle", {"handle_id": "h99"}, "i"),
          tool_call("read_file", {"path": "no-such-file.txt"}, "r"),
          tool_call("edit_file", {"path": "agents/a/no.txt", "old": "a", "new": "b"}, "e"),
          tool_call("search", {"pattern": "x", "path": "no-such-folder"}, "s")]


@pytest.mark.parametrize("stream", [False, True])
def test_a_read_that_fails_tells_the_model_nothing_and_leaves_the_root_clean(
        tmp_path, fake, stream):
    """The model gets the framework's fixed text, so there is nothing to scan or to mark for.
    That holds for one that a sub-agent makes, and when the workspace is opened again."""
    got, inner = {}, {}
    client = StubChatClient([MISSES, start("a", 1), wait([1], 1), record(got)])
    sub = SubagentSpec(description="d", client=StubChatClient([MISSES, record(inner)]))

    async def main():
        async with Session.create(config(tmp_path), screen=fake) as sess:
            agent = await sess.create_agent(client, bundles=("files", "code"),
                                            subagents={"a": sub})
            if stream:
                async for _ in agent.run("go", session=agent.create_session(), stream=True):
                    pass
            else:
                await agent.run("go", session=agent.create_session())
            return sess

    sess = asyncio.run(asyncio.wait_for(main(), 20))
    for seen in (got, inner):
        assert {seen[c.call_id] for c in MISSES} == {"Error: Function failed."}
    assert not sess.mark.marked and fake.batches == []
    assert not Session.create(config(tmp_path), screen=fake).mark.marked


# --- what is recorded -------------------------------------------------------------------------

def scored(fake, tokens=7):
    fake.do = lambda texts: [Verdict("PLANTED" in t, 0.5, tokens) for t in texts]


@pytest.mark.parametrize("mode", ["full", "metadata"])
def test_each_scan_and_each_action_is_in_the_transcript(tmp_path, fake, mode):
    """A hash is there to be compared, so no redactor gets to change it."""
    scored(fake)
    events = []
    _, sess = run(config(tmp_path, on_flag="withhold", transcript=mode),
                  [tool_call("mail", call_id="m")], screen=fake, tools=[mail],
                  on_status=events.append, session={
                      "transcript_redact": lambda s: re.sub(r"[0-9a-f]{8,}", "[hex]", s),
                      "secrets": [sha(BAD)[:6]]})
    recorded = lines(sess, "screen")
    assert [x.pop("seconds") >= 0 for x in recorded] == [True] * 3
    common = {"v": 1, "event": "screen", "agent": None, "tool": "mail", "verdict": "flagged",
              "score": 0.5, "sha256": sha(BAD), "bytes": len(BAD), "screen": "fake"}
    for x in recorded:
        x.pop("ts")
    assert recorded == [common | {"action": "scanned", "tokens": 7},
                        common | {"action": "flagged"}, common | {"action": "withheld"}]
    assert "PLANTED" not in json.dumps(recorded) + repr(events)


def test_one_event_for_each_text(tmp_path, fake):
    def big() -> str:
        """Large."""
        return "word " * 3000

    def two() -> str:
        """The same and more."""
        return "more"

    both = [tool_call("big", call_id="b"), tool_call("two", call_id="t")]
    _, sess = run(config(tmp_path), [both], screen=fake, tools=[big, two])
    texts = [t for batch in fake.batches for t in batch]
    assert len(texts) == 2
    assert sorted(x["bytes"] for x in lines(sess, "screen")) == sorted(map(len, texts))
    assert {(x["action"], x["verdict"]) for x in lines(sess, "screen")} == {("scanned", "clean")}


def raises(texts):
    raise ConnectionError(BAD)


@pytest.mark.parametrize("screen, do, told", [
    ({}, None, ["content screen: result flagged"]),
    ({"on_flag": "withhold"}, None, ["content screen: result flagged, withheld"]),
    ({}, raises, ["warning: content screen: result not checked (ConnectionError), withheld"]),
    ({"on_error": "pass"}, raises,
     ["warning: content screen: result not checked (ConnectionError)"]),
    ({}, lambda texts: [Verdict(False)] * len(texts), []),
])
def test_one_status_event_tells_what_became_of_a_result(tmp_path, fake, screen, do, told):
    fake.do = do
    events = []
    run(config(tmp_path, **screen), [tool_call("mail", call_id="m")], screen=fake, tools=[mail],
        on_status=events.append)
    messages = [e.message for e in events if e.tool == "mail"]
    if screen.get("on_flag") == "withhold":
        assert not any(m.startswith("stored") for m in messages)
    assert len(messages) == len(told)
    for message, expected in zip(messages, told):
        assert message.startswith(expected)
    assert "PLANTED" not in repr(events)


def test_a_flag_and_a_failure_are_told_together(tmp_path, fake):
    """A file in the result cannot be read, and the text beside it is flagged."""
    from agent_framework import SKIP_PARSING, Content, FunctionTool

    items = [Content.from_text(BAD),
             Content("data", uri="data:text/plain;base64,@@@", media_type="text/plain")]
    files = FunctionTool(func=lambda: items, name="files", result_parser=SKIP_PARSING)
    events = []
    _, sess = run(config(tmp_path), [tool_call("files", call_id="f")], screen=fake, tools=[files],
                  on_status=events.append)
    [event] = [e for e in events if e.tool == "files"]
    assert event.message.startswith(
        "warning: content screen: result flagged, not checked in full (Unconvertible)")
    assert [(x["action"], x.get("error")) for x in lines(sess, "screen")] == [
        ("scanned", None), ("error", "Unconvertible"), ("flagged", None)]


def test_status_of_a_subagents_call_names_it(tmp_path, fake):
    events = []
    sub = SubagentSpec(description="d", tools=[mail],
                       client=StubChatClient([tool_call("mail", call_id="m"), text("fine")]))
    run(config(tmp_path), [start("a", 1), wait([1], 1)], screen=fake, subagents={"a": sub},
        on_status=events.append)
    assert [e.agent for e in events if e.message.startswith("content screen: ")] == ["a"]


def test_a_kind_of_failure_is_in_the_warnings_of_a_turn_once(tmp_path, fake, caplog):
    def other() -> str:
        """Another."""
        return "x"

    kinds = iter([ConnectionError, ConnectionError, KeyError, ConnectionError])

    def fail(texts):
        raise next(kinds)(BAD)

    fake.do = fail
    client = StubChatClient([
        tool_call("mail", call_id="1"), tool_call("mail", call_id="2"),
        tool_call("other", call_id="3"), text("done"), tool_call("mail", call_id="4"),
        text("done")])
    events = []

    async def main():
        h = Sheath(config(tmp_path), client=client, tools=[mail, other], screen=fake,
                   on_status=events.append)
        conv = await h.aopen("c")
        found = [(await conv.aask("go")).warnings for _ in range(2)]
        await h.aclose_sessions()
        return found

    first, second = asyncio.run(main())
    assert [w.split(",")[0] for w in first[:-1]] == [
        "mail: content screen: result not checked (ConnectionError)",
        "other: content screen: result not checked (KeyError)"]
    assert first[-1] == "content screen: 3 results withheld; tools: mail, other"
    [again, count] = second       # a turn forgets what the one before it listed
    assert again.startswith("mail: content screen: result not checked (ConnectionError)")
    assert count == "content screen: 1 result withheld; tools: mail"
    assert len([e for e in events if "content screen: " in e.message]) == 4
    assert "PLANTED" not in caplog.text + repr(events) + repr(first)


@pytest.mark.parametrize(("screen", "expected"), [
    ({}, "content screen: 3 results flagged; tools: mail, attachment"),
    ({"on_flag": "withhold"},
     "content screen: 3 results flagged, 3 results withheld; tools: mail, attachment")])
def test_a_turn_says_how_many_results_were_flagged_and_withheld(
        tmp_path, fake, caplog, screen, expected):
    """Also those of sub-agents, once for each turn. Nothing of the text is in it."""
    def fine() -> str:
        """Nothing planted."""
        return "hello"

    def attachment() -> str:
        """Read an attachment."""
        return BAD + " attached"

    sub = SubagentSpec(description="d", tools=[attachment],
                       client=StubChatClient([tool_call("attachment", call_id="x"), text("ok")]))
    client = StubChatClient([
        [tool_call("mail", call_id="1"), tool_call("fine", call_id="2")],
        tool_call("mail", call_id="3"), start("a", 1), wait([1], 1), results(1, 1),
        text("done"),
        tool_call("fine", call_id="4"), text("done"),
        tool_call("mail", call_id="5"), text("done")])

    async def main():
        h = Sheath(config(tmp_path, **screen), client=client, tools=[mail, fine], screen=fake,
                   subagents={"a": sub})
        conv = await h.aopen("c")
        found = [(await conv.aask("go")).warnings for _ in range(3)]
        recorded = [x["warnings"] for x in lines(conv.session, "result")]
        await h.aclose_sessions()
        return found, recorded

    found, recorded = asyncio.run(main())
    first, second, third = found
    assert first == [expected] and second == []
    one = expected.replace("3 results", "1 result").replace(", attachment", "")
    assert third == [one]
    assert recorded == found
    assert "PLANTED" not in repr(first) + caplog.text


def test_text_passed_unchecked_is_counted_as_neither(tmp_path, fake):
    fake.do = raises
    result = Sheath(config(tmp_path, on_error="pass"), tools=[mail], screen=fake,
                    client=StubChatClient([tool_call("mail", call_id="1"), text("done")])
                    ).solve("go")
    [warning] = result.warnings
    assert warning.startswith("mail: content screen: result not checked (ConnectionError)")


@pytest.mark.parametrize("score", [BAD, True, float("nan"), [BAD]])
def test_a_score_that_is_no_number_is_left_out(tmp_path, fake, score):
    """So no text gets into the transcript that way."""
    fake.do = lambda texts: [Verdict(True, score, score)] * len(texts)
    got, sess = run(config(tmp_path), [tool_call("mail", call_id="m")], screen=fake, tools=[mail])
    assert got["m"] == FLAGGED_NOTICE + BAD
    recorded = lines(sess, "screen")
    assert [x["action"] for x in recorded] == ["scanned", "flagged"]
    assert all("score" not in x and "tokens" not in x for x in recorded)


def test_recording_cannot_cost_the_result(tmp_path, fake, monkeypatch, caplog):
    def broken(*args, **kw):
        raise OSError(BAD)

    monkeypatch.setattr("sheath.transcript.Transcript.screened", broken)
    monkeypatch.setattr("sheath.status.StatusBus.emit", broken)
    with caplog.at_level(logging.DEBUG, logger="sheath.screen"):
        got, _ = run(config(tmp_path), [tool_call("mail", call_id="m")], screen=fake,
                     tools=[mail])
    assert got["m"] == FLAGGED_NOTICE + BAD
    assert "OSError" in caplog.text and "PLANTED" not in caplog.text


def test_a_failure_in_what_follows_a_scan_is_recorded_too(tmp_path, fake, monkeypatch):
    def broken(*args, **kw):
        raise MemoryError

    monkeypatch.setattr(ScreenState, "_keep", broken)
    events = []
    got, sess = run(config(tmp_path, on_flag="withhold"), [tool_call("mail", call_id="m")],
                    screen=fake, tools=[mail], on_status=events.append)
    assert "PLANTED" not in got["m"]
    last = lines(sess, "screen")[-1]
    assert (last["action"], last["verdict"], last["error"]) == ("withheld", "error", "MemoryError")
    [event] = [e for e in events if e.tool == "mail"]
    assert "result not checked (MemoryError), withheld" in event.message


def test_with_no_transcript_the_gate_works(tmp_path, fake):
    got, sess = run(config(tmp_path, transcript="off"), [tool_call("mail", call_id="m")],
                    screen=fake, tools=[mail])
    assert got["m"] == FLAGGED_NOTICE + BAD and sess.transcript is None


# --- the prompt fragment ----------------------------------------------------------------------

def test_the_fragment_names_the_fields_and_the_notices(tmp_path):
    for word in ("`trust`", "`screen`", "[Content screen", "never"):
        assert word in FRAGMENT
    for notice in (FLAGGED_NOTICE, UNCHECKED_NOTICE, WITHHELD_NOTICE):
        assert notice.startswith("[Content screen")
    assert FRAGMENTS["screen"].protective


def test_a_host_can_word_the_fragment(tmp_path, fake):
    client = RecordingChatClient([text("done")])
    run(config(tmp_path), [], screen=fake, client=client,
        prompt_overrides=PromptOverrides(fragments={"screen": Override(replace="MINE")}))
    assert "MINE" in client.requests[0].instructions
    assert FRAGMENT not in client.requests[0].instructions


PROFILE = """\
format = 1
[agent]
name = "t"
[model]
name = "m1"
"""


@pytest.mark.parametrize("files, extra", [
    ({"instructions/screen.md": " \n"}, ""),
    ({}, '[instructions.override]\nscreen = { replace = "" }\n'),
    ({"agents/a.toml": 'description = "x"\n[instructions.override]\nscreen = { replace = " " }\n'},
     ""),
], ids=["file", "table", "role"])
def test_a_profile_cannot_switch_the_fragment_off(tmp_path, files, extra):
    folder = write_profile(tmp_path, PROFILE + extra, files)
    with pytest.raises(ProfileError, match="(?s)screen.*cannot be empty"):
        load_profile(folder)


def test_a_profile_can_add_to_the_fragment(tmp_path):
    folder = write_profile(tmp_path, PROFILE, {"instructions/screen.append.md": "MORE"})
    profile = load_profile(folder)
    assert profile.prompt_overrides.text("screen") == FRAGMENT + "\n\nMORE"
    assert any("safety statement" in n.message for n in profile.notices)
