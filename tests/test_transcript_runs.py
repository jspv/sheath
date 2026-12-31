"""The session transcript of real runs: every agent, tool call, handle and outcome, once."""

import asyncio
import json
import os
import threading

import pandas as pd
import pytest
from agent_framework import (AgentMiddleware, ChatMiddleware, ChatResponse,
                             ChatResponseUpdate, FunctionMiddleware, FunctionTool, Message,
                             MiddlewareTermination, ResponseStream, tool)
from agent_framework._types import Content

from profile_helpers import write_profile
from sheath import Behaviors, Session, Sheath, SheathConfig, SpawnPolicy, SubagentSpec
from sheath import transcript as transcript_module
from sheath.config import ScreenConfig
from sheath.conversation import _LIMIT_REACHED, Conversation
from sheath.screen import Verdict
from sheath.status import bind_agent
from sheath.testing import RecordingChatClient, StubChatClient, text, tool_call
from sheath.transcript import CURRENT_CALL, transcript_middleware
from test_subagents import start, wait

SECRET = "zq-SECRET-value-99"


def _path(root):
    return root / ".sheath" / "transcript.jsonl"


def _lines(root):
    return [json.loads(line) for line in _path(root).read_text().splitlines()]


def _only(lines, event, agent=...):
    return [x for x in lines if x["event"] == event and agent in (..., x["agent"])]


def _events(lines):
    return [x["event"] for x in lines]


def _python(code, call_id="p"):
    return tool_call("run_python", {"code": code}, call_id)


def _solve(tmp_path, script, *, client=None, config=None, **kw):
    """(result, transcript lines) of a one-shot run whose workspace is kept."""
    kw.setdefault("bundles", ("code", "files"))
    h = Sheath(SheathConfig(root_dir=tmp_path / "r", **(config or {})),
               client=client or StubChatClient(script), **kw)
    result = h.solve("the task", keep=True)
    return result, _lines(tmp_path / "r")


async def _open(tmp_path, client, **kw):
    kw.setdefault("bundles", ("files",))
    config = kw.pop("config", {})
    return await Conversation.acreate(id="c", client=client, reap_on_close=False,
                                      config=SheathConfig(root_dir=tmp_path / "r", **config), **kw)


class _Usage(StubChatClient):
    """Reports token use with each response, streamed as the providers do."""

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        made = super()._inner_get_response(messages=messages, stream=stream, options=options,
                                           **kwargs)
        usage = {"input_token_count": 7, "output_token_count": 3}
        if stream:
            async def updates():
                async for update in made:
                    yield update
                yield ChatResponseUpdate(role="assistant",
                                         contents=[Content("usage", usage_details=usage)])
            return self._build_response_stream(updates())

        async def respond():
            response = await made
            response.usage_details = usage
            return response
        return respond()


# --- one run -----------------------------------------------------------------------------------

def test_run_is_explained(tmp_path):
    def orders():
        """All orders."""
        return pd.DataFrame({"id": range(50_000)})

    result, lines = _solve(tmp_path, [
        tool_call("orders", call_id="a"),
        _python("from sheath_sandbox import load, save\nsave('late', load('h1').head(10))", "b"),
        text("ten are late")], client=None, tools=[orders])
    assert result.error is None
    assert _events(lines) == [
        "session", "turn_start",
        "model", "tool_call", "handle", "tool_result",
        "model", "tool_call", "handle", "tool_result",
        "model", "turn_end", "result"]
    assert {x["agent"] for x in lines} == {None}
    session, turn = lines[:2]
    assert session["sheath"] and session["model"] == "StubChatClient"
    model = lines[2]
    assert len(model["instructions_sha256"]) == len(model["tools_sha256"]) == 64
    assert "tools_sha256" not in session
    assert turn["task"] == "the task"
    first, second = _only(lines, "handle")
    assert (first["id"], first["n_rows"], first["created_by"]) == ("h1", 50_000, "a orders")
    assert (second["id"], second["n_rows"], second["created_by"]) == ("late", 10, "b run_python")
    call = _only(lines, "tool_call")[1]
    assert call["id"] == "b" and "load('h1')" in call["arguments"]["code"]
    assert call["handles"] == ["h1 (dataframe, 50,000 rows, from tool:orders)"]
    done_a, done_b = _only(lines, "tool_result")
    assert done_a["handles"] == call["handles"] and done_a["ok"] and done_a["seconds"] >= 0
    assert json.loads(done_a["result"])["id"] == "h1"
    assert [h.split(" ")[0] for h in done_b["handles"]] == ["late"]
    assert lines[-2]["answer"] == "ten are late" and lines[-2]["ok"] is True
    assert (lines[-1]["ok"], lines[-1]["error"], lines[-1]["warnings"]) == (True, None, [])


def test_result_is_what_the_model_received(tmp_path):
    seen = []

    class Rewrite(FunctionMiddleware):
        async def process(self, context, call_next):
            await call_next()
            context.result = [Content.from_text("rewritten"), Content.from_text("twice")]

    def see(messages):
        seen.extend(c.result for m in messages for c in m.contents if c.type == "function_result")
        return text("ok")

    def raw():
        """Raw."""
        return "raw"

    _, lines = _solve(tmp_path, [tool_call("raw"), see], tools=[raw],
                      agent_kwargs={"middleware": [Rewrite()]})
    assert [x["result"] for x in _only(lines, "tool_result")] == seen == ["rewritten\ntwice"]


def test_an_image_is_named_not_dumped(tmp_path):
    def chart():
        """A chart."""
        return [Content.from_text("see"),
                Content.from_data(data=b"\x89PNG" * 5000, media_type="image/png")]

    _, lines = _solve(tmp_path, [tool_call("chart"), text("ok")], tools=[chart])
    [done] = _only(lines, "tool_result")
    assert done["result"].startswith("see\n<image/png") and len(done["result"]) < 100


def test_failed_tool_and_failed_run(tmp_path):
    def broken():
        """Broken."""
        raise ValueError("no such table")

    class Boom(StubChatClient):
        def _inner_get_response(self, *, messages, stream, options, **kwargs):
            if self._turn == 1:
                raise RuntimeError("model boom")
            return super()._inner_get_response(messages=messages, stream=stream, options=options,
                                               **kwargs)

    result, lines = _solve(tmp_path, [], client=Boom([tool_call("broken")]), tools=[broken])
    [done] = _only(lines, "tool_result")
    assert done["ok"] is False and done["error"] == "ValueError: no such table"
    assert "model boom" in result.error
    failed = _only(lines, "model")[-1]
    assert "model boom" in failed["error"]
    [end] = _only(lines, "turn_end")
    assert end["ok"] is False and end["error"] == result.error and "answer" not in end
    assert lines[-1]["event"] == "result"
    assert (lines[-1]["ok"], lines[-1]["error"]) == (False, result.error)


def test_incomplete_and_warnings_are_recorded(tmp_path):
    def huge():
        """Too much."""
        return "x" * 5000

    result, lines = _solve(
        tmp_path, [tool_call("huge")] * 2 + [text("partial")], tools=[huge],
        config={"max_spill_bytes": 1000, "spill_threshold_bytes": 64,
                "tool_loop_max_iterations": 2})
    assert result.error == _LIMIT_REACHED
    [recorded] = _only(lines, "result")
    assert recorded["error"] == _LIMIT_REACHED and recorded["ok"] is False
    assert recorded["warnings"] == result.warnings and len(result.warnings) == 2


@pytest.mark.parametrize("name", ["missing_tool", "read_file"])
def test_calls_that_never_ran_are_recorded(tmp_path, name):
    """A tool that does not exist never reaches the function middleware."""
    _, lines = _solve(tmp_path, [tool_call(name, {"path": 5}, "x1"), text("sorry")])
    assert _events(lines)[2:6] == ["model", "tool_call", "tool_result", "model"]
    [call], [done] = _only(lines, "tool_call"), _only(lines, "tool_result")
    assert (call["id"], call["name"], call["arguments"]) == ("x1", name, {"path": 5})
    assert (done["id"], done["name"], done["ok"]) == ("x1", name, False)
    assert done["error"]


def test_a_call_left_to_the_host_is_recorded_without_a_result(tmp_path):
    client_side = FunctionTool(name="pick_colour", description="Asks the user.", func=None,
                               input_model={"type": "object", "properties": {}})
    _, lines = _solve(tmp_path, [tool_call("pick_colour", {}, "f1")], tools=[client_side])
    assert [x["id"] for x in _only(lines, "tool_call")] == ["f1"]
    assert _only(lines, "tool_result") == []
    assert _events(lines)[-3:] == ["tool_call", "turn_end", "result"]


def test_a_call_left_by_a_failed_turn_is_recorded_with_that_turn(tmp_path):
    class FailOnce(AgentMiddleware):
        failed = False

        async def process(self, context, call_next):
            await call_next()
            if not self.failed:
                self.failed = True
                raise PermissionError("not allowed")

    client_side = FunctionTool(name="pick", description="Asks the user.", func=None,
                               input_model={"type": "object", "properties": {}})

    async def run():
        conv = await _open(tmp_path, StubChatClient([tool_call("pick", {}, "k1"), text("fine")]),
                           tools=[client_side], agent_kwargs={"middleware": [FailOnce()]})
        assert "not allowed" in (await conv.aask("one")).error
        assert (await conv.aask("two")).error is None
        await conv.aclose()

    asyncio.run(run())
    assert _events(_lines(tmp_path / "r")) == [
        "session", "turn_start", "model", "tool_call", "turn_end", "result",
        "turn_start", "model", "turn_end", "result"]


# --- several agents ----------------------------------------------------------------------------

def test_subagents_are_tagged(tmp_path):
    def rows():
        """Rows."""
        return pd.DataFrame({"a": [1, 2]})

    # Both kinds of agent use the call id "same".
    script = [start("reader", 1),
              tool_call("spawn_subagent", {"name": "chaser", "instructions": "Chase.",
                                           "task": "chase it"}, "sp"),
              wait([1, 2], 1), wait([1], 2), wait([2], 3), tool_call("rows", call_id="same"),
              text("done")]
    result, lines = _solve(
        tmp_path, script, tools=[rows], bundles=("files",),
        subagents={"reader": SubagentSpec(
            description="reads", tools=[rows],
            client=StubChatClient([tool_call("rows", call_id="same"), text("read")]))},
        spawn=SpawnPolicy(models=("m-small",)),
        client_factory=lambda model: StubChatClient([tool_call("list_files", {}, "l"),
                                                     text("chased")]))
    assert result.error is None
    for path, task, used, answer in (("reader", "go", "rows", "read"),
                                     ("chaser", "chase it", "list_files", "chased")):
        own = [x for x in lines if x["agent"] == path]
        assert [e for e in _events(own) if e != "handle"] == [
            "session", "turn_start", "model", "tool_call", "tool_result", "model", "turn_end"]
        assert _only(own, "turn_start")[0]["task"] == task
        assert [x["name"] for x in _only(own, "tool_call")] == [used]
        assert _only(own, "turn_end")[0]["answer"] == answer
    made = {(x["agent"], x["created_by"]) for x in _only(lines, "handle")}
    assert made == {("reader", "same rows"), (None, "same rows")}
    assert len(_only(lines, "turn_start", None)) == len(_only(lines, "turn_end", None)) == 1
    assert len(_only(lines, "session", None)) == 1


def test_events_of_a_stream_read_elsewhere_keep_their_agent(tmp_path):
    def rows():
        """Rows."""
        return pd.DataFrame({"a": [1]})

    client_side = FunctionTool(name="pick", description="Asks the user.", func=None,
                               input_model={"type": "object", "properties": {}})

    async def run():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as session:
            agent = await session.create_agent(
                StubChatClient([tool_call("rows", {}, "k0"), tool_call("pick", {}, "k1")]),
                bundles=("files",), tools=[client_side, rows], _agent_path="reader")
            with bind_agent("reader"):
                stream = agent.run("go", stream=True, session=agent.create_session())
                await anext(stream)
            async for _ in stream:
                pass

    asyncio.run(run())
    lines = _lines(tmp_path / "r")
    assert _events(lines) == ["session", "turn_start", "model", "tool_call", "handle",
                              "tool_result", "model", "tool_call", "turn_end"]
    assert [(x["event"], x["agent"]) for x in lines if x["agent"] != "reader"] == []


def test_a_nested_session_has_its_own_agents(tmp_path):
    """One a sub-agent's tool opens: its top agent is not that sub-agent."""
    def rows():
        """Rows."""
        return pd.DataFrame({"a": [1]})

    async def ask_another():
        """Asks another sheath."""
        conv = await _open(tmp_path / "inner", StubChatClient([
            tool_call("rows", call_id="n1"), start("helper", 1), wait([1], 1), text("inner")]),
            tools=[rows], subagents={"helper": SubagentSpec(
                description="h", tools=[rows],
                client=StubChatClient([tool_call("rows", call_id="n2"), text("helped")]))})
        await conv.aadd_input(b"a\n1\n", input_id="u1", name="data.csv")
        answer = (await conv.aask("inner task")).final_text
        await conv.aclose()
        return answer

    _, outer = _solve(tmp_path, [start("reader", 1), wait([1], 1), text("done")],
                      bundles=("files",), subagents={"reader": SubagentSpec(
                          description="reads", tools=[ask_another],
                          client=StubChatClient([tool_call("ask_another", call_id="o1"),
                                                 text("read")]))})
    inner = _lines(tmp_path / "inner" / "r")
    assert {x["agent"] for x in outer} == {None, "reader"}
    assert {x["agent"] for x in inner} == {None, "helper"}
    assert len(_only(inner, "session", None)) == len(_only(inner, "session", "helper")) == 1
    assert [(x["agent"], x["created_by"]) for x in _only(inner, "handle")] == [
        (None, "host"), (None, "n1 rows"), ("helper", "n2 rows")]


# --- what each agent was sent --------------------------------------------------------------------

def _setups(lines, agent=...):
    """The digests recorded, in order: (instructions, tools)."""
    return [(x["instructions_sha256"], x["tools_sha256"]) for x in _only(lines, "model", agent)
            if "tools_sha256" in x]


def test_what_a_provider_adds_changes_the_digests(tmp_path):
    def spec():
        return {"reader": SubagentSpec(description="reads", client=StubChatClient([text("x")]))}

    seen = {}
    for name, kw in {"plain": {}, "todos": {"behaviors": Behaviors(todos=True)},
                     "declared": {"subagents": spec()},
                     "spawn": {"spawn": SpawnPolicy(models=("m",)),
                               "client_factory": lambda model: StubChatClient([text("x")])},
                     }.items():
        _, lines = _solve(tmp_path / name, [text("ok")], bundles=("files",), **kw)
        [seen[name]] = _setups(lines)
    assert len({i for i, _ in seen.values()}) == len({t for _, t in seen.values()}) == 4


def test_the_same_setup_has_the_same_digests_and_records_them_once(tmp_path):
    def rows():
        """Rows."""
        return pd.DataFrame({"a": [1]})

    folder = tmp_path / "tree"
    folder.mkdir()
    (folder / "a.txt").write_text("x")

    async def one(root, trees):
        script = [tool_call("rows", call_id="1"), text("a"), text("b")]
        conv = await _open(tmp_path / root, StubChatClient(script), tools=[rows],
                           agent_instructions=f"Work in {tmp_path / root / 'r'}.",
                           behaviors=Behaviors(todos=True))
        await conv.aask("one")
        if trees:   # announced in the instructions of each run from now on
            await conv.aadd_input_tree(folder, input_id="t1", description="files")
        await conv.aask("two")
        await conv.aclose()

    asyncio.run(one("w1", False))
    asyncio.run(one("w2", True))
    first, second = (_setups(_lines(tmp_path / w / "r")) for w in ("w1", "w2"))
    assert len(first) == 1 and first == second


def test_a_spent_spawn_budget_is_not_another_setup(tmp_path):
    """``spawn_subagent``'s description says how many are left. A new agent to delegate to is
    a change, but of the instructions, which name it."""
    script = [tool_call("spawn_subagent", {"name": "chaser", "instructions": "Chase.",
                                           "task": "go"}, "sp"), wait([1], 1), text("a"),
              text("b")]

    async def run():
        conv = await _open(tmp_path, StubChatClient(script), spawn=SpawnPolicy(models=("m",)),
                           client_factory=lambda model: StubChatClient([text("chased")]))
        await conv.aask("one")
        await conv.aask("two")
        await conv.aclose()

    asyncio.run(run())
    setups = _setups(_lines(tmp_path / "r"), None)
    assert len({tools for _, tools in setups}) == 1
    assert len(setups) == len({text_ for text_, _ in setups}) == 2


def test_a_tool_added_between_turns_records_new_digests(tmp_path):
    def extra():
        """Extra."""
        return "x"

    async def run():
        conv = await _open(tmp_path, StubChatClient([text("a"), text("b"), text("c")]))
        session = conv.agent.create_session()
        await conv.agent.run("one", session=session)
        await conv.agent.run("two", session=session, tools=[extra])
        await conv.agent.run("three", session=session, tools=[extra])
        await conv.aclose()

    asyncio.run(run())
    first, second = _setups(_lines(tmp_path / "r"))
    assert first[0] == second[0] and first[1] != second[1]


def test_digests_are_of_what_was_sent(tmp_path):
    """After a host's own middleware; and a request it answers itself was not sent."""
    class Edit(ChatMiddleware):
        async def process(self, context, call_next):
            context.options["instructions"] += f" {edit}"
            await call_next()

    class Answer(ChatMiddleware):
        async def process(self, context, call_next):
            raise MiddlewareTermination(result=ChatResponse(
                messages=[Message(role="assistant", contents=["cached"])]))

    setups = []
    for edit in ("one", "two"):
        _, lines = _solve(tmp_path / edit, [text("ok")], agent_kwargs={"middleware": [Edit()]})
        setups += _setups(lines)
    assert len(setups) == 2 and setups[0][0] != setups[1][0] and setups[0][1] == setups[1][1]
    _, lines = _solve(tmp_path / "c", [text("no")], agent_kwargs={"middleware": [Answer()]})
    assert _only(lines, "model") and _setups(lines) == []


def test_the_last_request_without_tool_choice_is_not_another_setup(tmp_path):
    _, lines = _solve(tmp_path, [tool_call("list_files", {}), text("partial")],
                      config={"tool_loop_max_iterations": 1})
    assert len(_only(lines, "model")) == 2 and len(_setups(lines)) == 1


@pytest.mark.parametrize("approved", [True, False])
def test_an_approval_decision_is_recorded(tmp_path, approved):
    @tool(approval_mode="always_require")
    def pay(amount: int) -> str:
        """Pay."""
        return "paid"

    async def run():
        conv = await _open(tmp_path, StubChatClient([tool_call("pay", {"amount": 1}, "k1"),
                                                     text("done")]), tools=[pay])
        session = conv.agent.create_session()
        [request] = (await conv.agent.run("pay it", session=session)).user_input_requests
        await conv.agent.run(Message(role="user", contents=[
            request.to_function_approval_response(approved)]), session=session)
        await conv.aclose()

    asyncio.run(run())
    lines = _lines(tmp_path / "r")
    assert len(_only(lines, "tool_call")) == 1
    [done] = _only(lines, "tool_result")
    assert (done["id"], done["name"], done["ok"]) == ("k1", "pay", approved)
    assert ("rejected" in done["result"]) is not approved


def test_parallel_calls_keep_their_own_ids(tmp_path):
    barrier = threading.Barrier(3, timeout=20)

    def slow(n: int):
        """Makes a handle in a worker thread, at the same time as the others."""
        barrier.wait()
        return pd.DataFrame({"n": [n] * 3})

    async def quick(n: int):
        """The same on the event loop."""
        await asyncio.sleep(0)
        return pd.DataFrame({"n": [n]})

    calls = [tool_call("slow", {"n": i}, f"s{i}") for i in range(3)]
    calls += [tool_call("quick", {"n": i}, f"q{i}") for i in range(3)]
    _, lines = _solve(tmp_path, [calls, text("ok")], tools=[slow, quick])
    made = {x["id"]: x["created_by"] for x in _only(lines, "handle")}
    assert sorted(made.values()) == [f"q{i} quick" for i in range(3)] + [
        f"s{i} slow" for i in range(3)]
    for done in _only(lines, "tool_result"):
        assert made[json.loads(done["result"])["id"]] == f"{done['id']} {done['name']}"


def test_nested_call_restores_the_outer_one(tmp_path):
    seen = []

    async def run():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as session:
            call = transcript_middleware(session)[2]

            class Context:
                def __init__(self, name):
                    self.function = type("F", (), {"name": name})
                    self.arguments, self.metadata, self.result = {}, {"call_id": name + "1"}, "r"

            async def inner():
                seen.append(CURRENT_CALL.get())

            async def outer():
                seen.append(CURRENT_CALL.get())
                await call(Context("inner"), inner)
                seen.append(CURRENT_CALL.get())

            await call(Context("outer"), outer)
            seen.append(CURRENT_CALL.get())

    asyncio.run(run())
    assert seen == [("outer1", "outer"), ("inner1", "inner"), ("outer1", "outer"), None]


def test_concurrent_conversations_do_not_mix(tmp_path):
    def rows():
        """Rows."""
        return pd.DataFrame({"a": [1]})

    h = Sheath(SheathConfig(root_dir=tmp_path, keep_conversation_workspaces=True),
               client=RecordingChatClient([tool_call("rows", call_id="k"), text("ok")] * 6),
               tools=[rows], bundles=("files",))

    async def run():
        async def one(i):
            conv = await h.aopen(f"c{i}")
            await conv.aask(f"question {i}")
        await asyncio.gather(*(one(i) for i in range(4)))
        await h.aclose_sessions()

    asyncio.run(run())
    for i in range(4):
        lines = _lines(tmp_path / ".sheath" / "sessions" / f"c{i}")
        assert [x["task"] for x in _only(lines, "turn_start")] == [f"question {i}"]
        assert len(_only(lines, "result")) == 1


# --- once, whatever wraps the run ----------------------------------------------------------------

def test_loop_and_retry_do_not_double(tmp_path):
    class Retry(ChatMiddleware):
        async def process(self, context, call_next):
            await call_next()
            await call_next()

    class RunAgain(AgentMiddleware):
        async def process(self, context, call_next):
            await call_next()
            await call_next()

    client = StubChatClient([text("one"), text("two"), text("three"), text("four")])
    result, lines = _solve(tmp_path, [], client=client,
                           agent_kwargs={"middleware": [RunAgain(), Retry()]})
    assert client._turn == 4 and result.final_text == "four"
    assert _events(lines) == ["session", "turn_start", "model", "model", "turn_end", "result"]
    assert [x["text"] for x in _only(lines, "model")] == ["two", "four"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_verification_gate_is_one_turn(tmp_path, stream):
    script = [tool_call("todos_add", {"todos": [{"title": "check"}]}, "t"), text("done early"),
              tool_call("todos_complete", {"items": [{"id": 1, "reason": "checked"}]}, "t2"),
              text("done")]

    async def run():
        conv = await _open(tmp_path, StubChatClient(script),
                           behaviors=Behaviors(todos=True, verify=True))
        session = conv.agent.create_session()
        if stream:
            async for _ in conv.agent.run("the task", stream=True, session=session):
                pass
        else:
            await conv.agent.run("the task", session=session)
        await conv.aclose()

    asyncio.run(run())
    lines = _lines(tmp_path / "r")
    assert [x["task"] for x in _only(lines, "turn_start")] == ["the task"]
    [end] = _only(lines, "turn_end")
    assert end["answer"] == "done"
    assert [x["text"] for x in _only(lines, "model")] == ["", "done early", "", "done"]


def test_a_host_loop_is_one_turn(tmp_path):
    passes = []

    def again(**kwargs):
        passes.append(1)
        return len(passes) < 3

    _, lines = _solve(tmp_path, [text("a"), text("b"), text("c")],
                      agent_kwargs={"loop_should_continue": again})
    assert len(passes) == 3
    assert len(_only(lines, "turn_start")) == len(_only(lines, "turn_end")) == 1
    assert len(_only(lines, "model")) == 3


def test_a_direct_run_is_recorded_once(tmp_path):
    async def run():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as session:
            agent = await session.create_agent(_Usage([text("hello")]), bundles=("files",))
            await agent.run("hi", session=agent.create_session())

    asyncio.run(run())
    lines = _lines(tmp_path / "r")
    assert _events(lines) == ["session", "turn_start", "model", "turn_end"]
    assert lines[2]["usage"] == {"input_token_count": 7, "output_token_count": 3}


def test_an_early_end_by_middleware_is_recorded_and_passed_on(tmp_path):
    class Stop(FunctionMiddleware):
        async def process(self, context, call_next):
            await call_next()
            raise MiddlewareTermination("enough", result="unused")

    class Answer(ChatMiddleware):
        async def process(self, context, call_next):
            raise MiddlewareTermination(result=ChatResponse(
                messages=[Message(role="assistant", contents=["cached"])]))

    def ping():
        """Ping."""
        return "pong"

    client = StubChatClient([tool_call("ping", call_id="p1"), text("never")])
    result, lines = _solve(tmp_path / "f", [], client=client, tools=[ping],
                           agent_kwargs={"middleware": [Stop()]})
    assert result.error is None and client._turn == 1
    [done] = _only(lines, "tool_result")
    assert (done["ok"], done["result"]) == (True, "pong")
    assert len(_only(lines, "turn_end")) == 1

    result, lines = _solve(tmp_path / "c", [text("never")],
                           agent_kwargs={"middleware": [Answer()]})
    assert result.final_text == "cached"
    assert [x["text"] for x in _only(lines, "model")] == ["cached"]
    assert _only(lines, "turn_end")[0]["answer"] == "cached"


# --- streams -----------------------------------------------------------------------------------

def _stream(tmp_path, client, consume, **kw):
    async def run():
        conv = await _open(tmp_path, client, **kw)
        stream = conv.agent.run("the task", stream=True, session=conv.agent.create_session())
        try:
            return await asyncio.wait_for(consume(stream), 20)
        finally:
            await conv.aclose()
    out = asyncio.run(run())
    return out, _lines(tmp_path / "r")


def test_streaming_is_recorded(tmp_path):
    def ping():
        """Ping."""
        return "pong"

    async def consume(stream):
        return [u.text async for u in stream]

    client = _Usage([[text("let me look"), tool_call("ping", call_id="p1")], text("the answer")])
    texts, lines = _stream(tmp_path, client, consume, tools=[ping])
    assert "".join(texts) == "let me lookthe answer"
    assert _events(lines) == ["session", "turn_start", "model", "tool_call", "tool_result",
                              "model", "turn_end"]
    assert [x["text"] for x in _only(lines, "model")] == ["let me look", "the answer"]
    assert [x["usage"] for x in _only(lines, "model")] == [
        {"input_token_count": 7, "output_token_count": 3}] * 2
    assert _only(lines, "turn_end")[0]["answer"] == "the answer"


def test_the_answer_is_recorded_after_the_hosts_transforms(tmp_path):
    class Mask(AgentMiddleware):
        async def process(self, context, call_next):
            def mask(response):
                response.messages[-1].contents[0].text = "masked"
                return response
            context.stream_result_transforms.append(mask)
            await call_next()

    async def consume(stream):
        return (await stream.get_final_response()).text

    answer, lines = _stream(tmp_path, StubChatClient([text("Jane Doe")]), consume,
                            agent_kwargs={"middleware": [Mask()]})
    assert answer == "masked"
    assert _only(lines, "turn_end")[0]["answer"] == "masked"


class _Slow(StubChatClient):
    """Streams "part one", then waits for ever, or fails."""

    def __init__(self, error=None):
        super().__init__([text("x")])
        self.error, self.closed, self.waiting = error, 0, asyncio.Event()

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        async def updates():
            try:
                yield ChatResponseUpdate(role="assistant", contents=[text("part one")])
                if self.error:
                    raise self.error
                self.waiting.set()
                await asyncio.Event().wait()
            finally:
                self.closed += 1
        return self._build_response_stream(updates())


def test_a_failing_stream_is_recorded(tmp_path):
    async def consume(stream):
        with pytest.raises(ConnectionError, match="line dropped"):
            async for _ in stream:
                pass

    client = _Slow(ConnectionError("line dropped"))
    _, lines = _stream(tmp_path, client, consume)
    assert client.closed == 1
    [model], [end] = _only(lines, "model"), _only(lines, "turn_end")
    assert (model["text"], model["error"]) == ("part one", "ConnectionError: line dropped")
    assert (end["ok"], end["error"]) == (False, "ConnectionError: line dropped")


@pytest.mark.parametrize("how", ["cancel", "close", "drop"])
def test_an_unfinished_stream_neither_hangs_nor_leaks(tmp_path, how):
    client = _Slow()

    async def consume(stream):
        if how == "cancel":
            async def read():
                async for _ in stream:
                    pass
            task = asyncio.create_task(read())
            await client.waiting.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert (await anext(stream)).text == "part one"
            if how == "close":
                await stream.close()
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

    _, lines = _stream(tmp_path, client, consume)
    if how != "drop":
        assert client.closed == 1
    [end] = _only(lines, "turn_end")
    assert end["ok"] is False
    assert end["error"].startswith("CancelledError" if how == "cancel" else "the stream was not")
    assert [x["text"] for x in _only(lines, "model")] == ["part one"]


def test_an_abandoned_stream_that_is_read_on_is_not_recorded_twice(tmp_path):
    async def run():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as session:
            agent = await session.create_agent(StubChatClient([text("hello")]),
                                               bundles=("files",))
            with session.streams_end_here():
                stream = agent.run("hi", stream=True, session=agent.create_session())
                await anext(stream)
            async for _ in stream:
                pass
            assert (await stream.get_final_response()).text == "hello"

    asyncio.run(run())
    lines = _lines(tmp_path / "r")
    assert _events(lines) == ["session", "turn_start", "model", "turn_end"]
    assert lines[-1]["error"] == "the stream was not read to its end"


def test_cancelled_turn_is_recorded(tmp_path):
    started = asyncio.Event()

    async def hang():
        """Hangs."""
        started.set()
        await asyncio.Event().wait()

    async def run():
        conv = await _open(tmp_path, StubChatClient([tool_call("hang", call_id="h")]),
                           tools=[hang])
        turn = asyncio.create_task(conv.aask("the task"))
        await started.wait()
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        await conv.aclose()

    asyncio.run(run())
    lines = _lines(tmp_path / "r")
    assert _events(lines)[-3:] == ["tool_result", "turn_end", "result"]
    assert all(x["ok"] is False and x["error"].startswith("CancelledError") for x in lines[-3:])


# --- the workspace -----------------------------------------------------------------------------

def test_second_turn_appends(tmp_path):
    async def session(question):
        conv = await _open(tmp_path, StubChatClient([text("a1"), text("a2")]))
        await conv.aask(question)
        await conv.aask(question + " again")
        await conv.aclose()

    asyncio.run(session("q1"))
    before = _path(tmp_path / "r").read_bytes()
    asyncio.run(session("q2"))
    assert _path(tmp_path / "r").read_bytes().startswith(before)
    lines = _lines(tmp_path / "r")
    assert [x["task"] for x in _only(lines, "turn_start")] == [
        "q1", "q1 again", "q2", "q2 again"]
    one = ["turn_start", "model", "turn_end", "result"]
    assert _events(lines) == (["session"] + one * 2) * 2


def test_kept_and_deleted_with_the_workspace(tmp_path):
    def solve(folder, **kwargs):
        h = Sheath(SheathConfig(root_dir=tmp_path / folder), client=StubChatClient([text("ok")]))
        return h.solve("x", **kwargs).session_dir

    assert _path(solve("kept", keep=True)).exists()
    assert _path(solve("kept")).exists()       # it was there before this run
    assert not solve("new").exists()


def test_idle_expiry(tmp_path):
    async def run(keep):
        h = Sheath(SheathConfig(root_dir=tmp_path / str(keep), idle_ttl_s=60,
                                keep_conversation_workspaces=keep),
                   client=StubChatClient([text("ok")]))
        conv = await h.aopen("t")
        await conv.aask("x")
        conv.last_activity -= 1000
        await h.sweep_sessions()
        conv.session.transcript.write("result", error="late")
        return conv.session.root

    kept = asyncio.run(run(True))
    assert _events(_lines(kept))[-1] == "result" and _lines(kept)[-1]["error"] is None
    assert not asyncio.run(run(False)).exists()


def test_events_after_the_close_are_dropped(tmp_path):
    """A sub-agent that outlives its conversation neither fails nor brings the file back."""
    async def run():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r", cleanup=True)) as session:
            agent = await session.create_agent(StubChatClient([text("ok")]), bundles=("files",))
        assert not (tmp_path / "r").exists()
        response = await agent.run("late", session=agent.create_session())
        assert response.text == "ok"

    asyncio.run(run())
    assert not (tmp_path / "r").exists()


def test_uploads_are_described(tmp_path):
    async def run():
        conv = await _open(tmp_path, StubChatClient([text("ok")]))
        await conv.aadd_input(b"a,b\n1,2\n", input_id="u1", name="data.csv")
        await conv.aask("x")
        await conv.aclose()

    asyncio.run(run())
    lines = _lines(tmp_path / "r")
    assert _events(lines)[:3] == ["session", "handle", "turn_start"]
    assert (lines[1]["created_by"], lines[1]["source"]) == ("host", "upload:data.csv")


# --- modes -------------------------------------------------------------------------------------

def test_off_writes_nothing(tmp_path):
    async def run():
        conv = await _open(tmp_path, StubChatClient([text("ok")]), config={"transcript": "off"})
        assert conv.session.transcript is None
        assert (await conv.aask("x")).error is None
        await conv.aclose()

    asyncio.run(run())
    assert (tmp_path / "r" / ".sheath").is_dir() and not _path(tmp_path / "r").exists()


def test_what_the_model_sees_is_unchanged(tmp_path):
    def rows():
        """Rows."""
        return pd.DataFrame({"a": [1]})

    def broken(n: int):
        """Broken."""
        raise ValueError("no")

    def requests(mode):
        client = RecordingChatClient([
            [tool_call("rows", call_id="1"), tool_call("broken", {"n": 1}, "2")],
            [tool_call("nope", call_id="3"), tool_call("broken", {"n": "x"}, "4")],
            tool_call("list_files", {}, "5"), text("done"), text("again")])

        async def run():
            conv = await _open(tmp_path / mode, client, tools=[rows, broken],
                               config={"transcript": mode})
            await conv.aask("first")
            await conv.aask("second")
            await conv.aclose()
        asyncio.run(run())
        return [(r.instructions, r.tools, [t.parameters for t in r.tool_list],
                 [(m.role, [(c.type, c.text, c.call_id, c.name, c.arguments, c.result, c.exception)
                            for c in m.contents]) for m in r.messages])
                for r in client.requests]

    assert requests("full") == requests("off") == requests("metadata")


class _Screen:
    """Finds nothing, or fails with SECRET in the error if SECRET is all there is."""
    name = "s"

    def screen(self, texts):
        if SECRET in texts:
            raise RuntimeError(SECRET)
        return [Verdict(False, 0.5, tokens=7)] * len(texts)


def _busy_run(tmp_path, mode):
    """Two turns, the second failing, that write every kind of event, with SECRET in all
    content."""
    conv = None

    def rows(q: str):
        """Rows."""
        return pd.DataFrame({SECRET: [SECRET] * 3})

    def broken():
        """Broken."""
        conv.session.warn_result("broken", SECRET)
        raise ValueError(SECRET)

    def plain():
        """Plain."""
        return SECRET

    def boom(messages):
        raise RuntimeError(SECRET)

    async def run():
        nonlocal conv
        conv = await _open(tmp_path, _Usage([
            [text(SECRET), tool_call("rows", {"q": SECRET}, "1"), tool_call("broken", {}, "2"),
             tool_call("plain", {}, "3")],
            text(SECRET), boom]), tools=[rows, broken, plain], screen=_Screen(), config={
                "transcript": mode, "screen": ScreenConfig(enabled=True, on_error="pass")})
        await conv.aadd_input(SECRET.encode(), input_id="u1", name="data.csv", description=SECRET)
        first, second = await conv.aask(SECRET), await conv.aask(SECRET)
        assert any(SECRET in w for w in first.warnings) and SECRET in second.error
        await conv.aclose()
    asyncio.run(run())
    return _lines(tmp_path / "r")


def test_every_field_is_a_declared_one(tmp_path):
    """Metadata mode drops a field under any other name, without a word."""
    declared, seen = transcript_module._EVENTS, {}
    for line in _busy_run(tmp_path, "full"):
        seen.setdefault(line["event"], set()).update(set(line) - {"v", "ts", "event", "agent"})
    assert set(seen) == set(declared)
    for event, fields in seen.items():
        assert fields <= set(declared[event]), event
        if event != "handle":
            assert fields == set(declared[event]), event


def test_metadata_holds_no_content(tmp_path):
    lines = _busy_run(tmp_path, "metadata")
    assert SECRET not in json.dumps(lines)
    [call, *_], results_ = _only(lines, "tool_call"), _only(lines, "tool_result")
    assert call["name"] == "rows" and call["id"] == "1"
    assert {x["id"]: x["ok"] for x in results_} == {"1": True, "2": False, "3": True}
    assert _only(lines, "model")[0]["usage"]["input_token_count"] == 7
    assert [x["ok"] for x in _only(lines, "result")] == [True, False]
    assert len(_setups(lines)) == 1


# --- secrets -----------------------------------------------------------------------------------

def test_declared_mcp_secret_is_redacted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CRM_LOGIN", "crm-login-value")
    (tmp_path / ".env").write_text("ERP_LOGIN=erp-login-value\n")
    folder = write_profile(tmp_path, """
        format = 1
        [agent]
        name = "t"
        bundles = ["files"]
        [model]
        name = "m"
        [mcp.crm]
        url = "https://bob:url-pass-value@crm.example.com/mcp"
        headers = { Authorization = { env = "CRM_LOGIN" }, X-Api-Key = "literal-value" }
        [mcp.erp]
        command = "erp"
        args = ["--password=arg-pass-value"]
        env = { LOGIN = { env = "ERP_LOGIN" } }
    """)
    secrets = ("crm-login-value", "erp-login-value", "url-pass-value", "literal-value",
               "arg-pass-value")

    def leak(q: str):
        """Leaks."""
        return pd.DataFrame({"v": list(secrets)})

    h = Sheath.from_profile(folder, tools=[leak], root_dir=tmp_path / "r", client=StubChatClient(
        [tool_call("leak", {"q": " ".join(secrets)}), text(" ".join(secrets))] * 2))
    h.solve(" ".join(secrets), keep=True)

    async def continuous():
        conv = await h.aopen("t", keep=True)
        await conv.aask(" ".join(secrets))
        await h.aclose_sessions()
        return conv.session.root

    for root in (tmp_path / "r", asyncio.run(continuous())):
        raw = _path(root).read_text()
        assert raw.count("[redacted]") > 10
        assert not [s for s in secrets if s in raw]


def test_an_unreadable_env_file_does_not_stop_a_run(tmp_path, monkeypatch):
    from sheath.lock_capture import redact_declared
    from sheath.profile_tools import EnvRef, McpSpec

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_bytes(b"A=\xff\xfe\n")
    server = McpSpec(name="a", transport="http", url="https://x.example/mcp",
                     headers={"X-Key": EnvRef("SHEATH_TEST_UNSET_VAR")})
    assert redact_declared("text", [server]) == "text"


def test_secrets_in_the_env_file_are_redacted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BOTH_TOKEN", "both-from-environment")
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-fake-abcdef\nexport crm_password='crm fake value'\n"
        "BOTH_TOKEN=both-from-file\nSHORT_SECRET=the\nEMPTY_TOKEN\nREGION_NAME=region-value\n")
    said = "the sk-fake-abcdef, crm fake value, both-from-environment, both-from-file, region-value"

    def fail():
        """Fails."""
        raise RuntimeError(said)

    h = Sheath(SheathConfig(root_dir=tmp_path / "r"), tools=[fail],
               client=StubChatClient([tool_call("fail", {}), text(said)]))
    h.solve(said, keep=True)
    lines = _lines(tmp_path / "r")
    shown = "the [redacted], [redacted], [redacted], [redacted], region-value"
    assert _only(lines, "turn_start")[0]["task"] == _only(lines, "turn_end")[0]["answer"] == shown
    assert shown in _only(lines, "tool_result")[0]["error"]
    assert "OPENAI_API_KEY" not in os.environ


@pytest.mark.parametrize("make", [
    lambda path: path.write_bytes(b"A_TOKEN=\xff\xfe\n"), lambda path: path.mkdir(), os.mkfifo,
    lambda path: (path.write_text("A_TOKEN=12345678"), path.chmod(0))],
    ids=["not UTF-8", "folder", "pipe", "no permission"])
def test_an_unusable_env_file_does_not_stop_a_session(tmp_path, monkeypatch, make):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SOME_VENDOR_TOKEN", "vendor-token-value")
    make(tmp_path / ".env")
    session = Session.create(SheathConfig(root_dir=tmp_path / "r"))
    session.transcript.write("turn_start", task="a vendor-token-value")
    assert _only(_lines(tmp_path / "r"), "turn_start")[0]["task"] == "a [redacted]"


def test_host_redactor_applies(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_VENDOR_TOKEN", "vendor-token-value")
    monkeypatch.setenv("SHORT_TOKEN", "the")
    config = SheathConfig(root_dir=tmp_path / "r")
    config.search.api_key = "tvly-value"
    h = Sheath(config, client=StubChatClient([text("Jane vendor-token-value tvly-value")]),
               transcript_redact=lambda s: s.replace("Jane", "[name]"))
    result = h.solve("the task", keep=True)
    assert result.final_text == "Jane vendor-token-value tvly-value"
    lines = _lines(tmp_path / "r")
    assert _only(lines, "model")[0]["text"] == "[name] [redacted] [redacted]"
    assert _only(lines, "turn_start")[0]["task"] == "the task"


def test_host_redactor_is_checked_when_the_sheath_is_built():
    with pytest.raises(TypeError, match="transcript_redact"):
        Sheath(SheathConfig(), client=object(), transcript_redact="no")


# --- it never gets in the way --------------------------------------------------------------------

def test_a_write_failure_is_one_warning(tmp_path):
    (tmp_path / "r" / ".sheath").mkdir(parents=True)
    _path(tmp_path / "r").mkdir()   # nothing can be written there

    async def run():
        conv = await _open(tmp_path, StubChatClient([text("one"), text("two")]))
        out = [await conv.aask("a"), await conv.aask("b")]
        await conv.aclose()
        return out

    first, second = asyncio.run(run())
    assert (first.final_text, first.error, second.final_text) == ("one", None, "two")
    assert len(first.warnings) == 1 and "transcript" in first.warnings[0]
    assert second.warnings == []


def test_a_recording_bug_does_not_reach_the_run(tmp_path, monkeypatch):
    def bug(*args, **kwargs):
        raise RuntimeError("a bug")

    for name in ("_task", "_shown", "_model", "_setup_digests"):
        monkeypatch.setattr(transcript_module, name, bug)
    monkeypatch.setattr(transcript_module.Transcript, "labels_for", bug)

    def ping():
        """Ping."""
        return "pong"

    result, _ = _solve(tmp_path, [tool_call("ping"), text("fine")], tools=[ping])
    assert (result.final_text, result.error) == ("fine", None)


def test_a_stream_that_takes_no_hook_is_passed_on(tmp_path, monkeypatch):
    take = ResponseStream.with_cleanup_hook

    def refuse(self, hook):
        if hook.__module__ == transcript_module.__name__:
            raise RuntimeError("sealed")
        return take(self, hook)

    async def consume(stream):
        monkeypatch.setattr(ResponseStream, "with_cleanup_hook", refuse)
        return "".join([u.text async for u in stream])

    answer, lines = _stream(tmp_path, StubChatClient([text("fine")]), consume)
    assert answer == "fine"
    assert _only(lines, "turn_end")[0]["ok"] is False   # its end was not seen


def test_host_middleware_sees_the_same_contexts(tmp_path):
    def seen(mode):
        out = []

        class Look(AgentMiddleware):
            async def process(self, context, call_next):
                out.append((dict(context.metadata), list(context.stream_result_transforms),
                            list(context.stream_cleanup_hooks)))
                await call_next()
                out.append(type(context.result))

        class LookAtCalls(FunctionMiddleware):
            async def process(self, context, call_next):
                out.append((sorted(context.metadata), context.arguments, sorted(context.kwargs)))
                await call_next()

        class LookAtRequests(ChatMiddleware):
            async def process(self, context, call_next):
                out.append((dict(context.metadata), sorted(context.options),
                            [m.role for m in context.messages], sorted(context.kwargs)))
                await call_next()

        async def run():
            conv = await _open(tmp_path / mode, StubChatClient([tool_call("list_files", {}),
                                                                text("ok")]),
                               config={"transcript": mode},
                               agent_kwargs={"middleware": [Look(), LookAtCalls(),
                                                            LookAtRequests()]})
            await conv.aask("x")
            await conv.aclose()
        asyncio.run(run())
        return out

    full = seen("full")
    assert len(full) == 5 and full == seen("off")


def test_lock_capture_writes_no_transcript(tmp_path, monkeypatch):
    from sheath.lock_capture import _no_sandbox_session

    session = _no_sandbox_session(tmp_path, SheathConfig())
    assert session.transcript is None and transcript_middleware(session) == []
