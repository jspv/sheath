"""Declared sub-agents with a real model (costs money), and the same cases scripted.

Each case is one function, given the scripted clients or, for the real model, none. The scripted
runs prove the setup without cost; the ones kept here cover what no other test does.
"""

import asyncio
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest
from agent_framework import MCPStdioTool

from sheath import Sheath, SheathConfig, SubagentSpec, tool_factory
from sheath.config import SandboxConfig
from sheath.testing import StubChatClient, tool_call
from tests.test_container_live import _RUNTIME, _SKIP_REASON, croot  # noqa: F401
from tests.test_subagents import echo_results, results, start, wait



def live(without_a_model):
    """For a test of what a real model does. ``without_a_model``: where the setup is tested."""
    return pytest.mark.skipif(
        os.environ.get("SHEATH_LIVE") != "1",
        reason="needs a paid model (SHEATH_LIVE=1 and OPENAI_API_KEY in .env); scripted: "
               + without_a_model,
    )


needs_container = pytest.mark.skipif(
    _RUNTIME is None, reason=f"no usable container runtime: {_SKIP_REASON}")

_FIXTURE = str(Path(__file__).parent / "fixtures" / "mcp_deferred_server.py")


@live("test_subagents.py::test_two_subagents_write_files_and_report")
def test_live_delegates_word_count_to_subagent(tmp_path):
    """A real parent writes a file and has the `counter` sub-agent report its word count."""
    events: list = []

    def spy(event):
        events.append(event)

    h = Sheath(
        SheathConfig(root_dir=tmp_path / "r"),
        subagents={"counter": SubagentSpec(description="counts words in a workspace file",
                                           bundles=("files", "code"))},
    )

    async def run():
        conv = await h.aopen("subagents-live")
        conv.session.subscribe(spy)   # Sheath(on_status=...) reaches one-shot runs only
        try:
            return await conv.aask(
                "Write the sentence 'the quick brown fox jumps over the lazy dog' to words.txt, "
                "then use the `counter` sub-agent to count the words in words.txt and report "
                "the count."
            )
        finally:
            await conv.aclose()

    result = asyncio.run(run())
    assert re.search(r"\b9\b", result.final_text)
    # The sub-agent wrapper emits "started" tagged with the sub-agent's name when a task runs.
    assert any(e.agent == "counter" and e.message == "started" for e in events)

# --- the cases ---------------------------------------------------------------------------------

@dataclass
class Run:
    results: list          # one Result per question
    events: list           # StatusEvents
    log: list              # the transcript's lines
    seconds: float         # for all questions
    root: Path

    @property
    def answer(self) -> str:
        return self.results[-1].final_text

    def times(self, agent, message):
        return [e.timestamp for e in self.events
                if e.tool == "sheath" and e.agent == agent and e.message == message]

    def spans(self, agent):
        """(start, end) of each of ``agent``'s runs."""
        spans, began = [], None
        for e in self.events:
            if e.tool != "sheath" or e.agent != agent:
                continue
            if e.message == "started":
                began = e.timestamp
            elif began is not None and e.message.startswith(("finished", "failed")):
                spans.append((began, e.timestamp))
                began = None
        return spans

    def calls(self, name, agent=None):
        """(arguments as JSON, result as text) of ``agent``'s calls of one tool."""
        lines = [e for e in self.log if e["agent"] == agent and e.get("name") == name]
        done = {e["id"]: str(e.get("result", "")) for e in lines if e["event"] == "tool_result"}
        return [(json.dumps(e["arguments"]), done.get(e["id"], ""))
                for e in lines if e["event"] == "tool_call"]


def _run(root, roles, *questions, clients=None, files=None, bundles=("files",), **config):
    """Ask the questions in one conversation. ``clients``: the top agent's, then each role's."""
    kwargs = {}
    if clients is not None:
        top, *others = clients
        kwargs = {"client": top, "client_factory": lambda model: others.pop(0)}
    h = Sheath(SheathConfig(root_dir=root, **config), bundles=bundles, subagents=roles, **kwargs)
    events: list = []

    async def main():
        conv = await h.aopen("team", keep=True)   # kept: the transcript is read afterwards
        try:
            conv.session.subscribe(events.append)
            for name, content in (files or {}).items():
                (conv.session.root / name).write_text(content)
            began = time.monotonic()
            answers = [await conv.aask(q) for q in questions]
            return answers, time.monotonic() - began, conv.session.root
        finally:
            await conv.aclose()

    answers, seconds, where = asyncio.run(main())
    lines = (where / ".sheath" / "transcript.jsonl").read_text().splitlines()
    run = Run(answers, events, [json.loads(line) for line in lines], seconds, where)
    assert [r.error for r in answers] == [None] * len(answers)
    return run


def _parallel_roles(root, clients=None):
    """Two roles that can only run code each total a file and save the total in their folder."""
    amounts = {"north": [i * 7919 % 9973 for i in range(60)],
               "south": [i * 6101 % 9973 for i in range(60)]}
    run = _run(
        root,
        {name: SubagentSpec(description=f"analyses the sales of the {name} region",
                            bundles=("code",)) for name in amounts},
        "north.csv and south.csv each have a column `amount`. Have the `north` sub-agent add up "
        "north.csv and the `south` sub-agent south.csv, both at the same time. Each must also "
        "save its total, only the number, to total.txt in its own folder. Then tell me both "
        "totals.",
        clients=clients, bundles=("code", "files"), sandbox=SandboxConfig(backend="container"),
        files={f"{name}.csv": "amount\n" + "\n".join(map(str, column)) + "\n"
               for name, column in amounts.items()})
    tasks = {re.search(r"\d+", told)[0]: json.loads(arguments)["agent_name"]
             for arguments, told in run.calls("background_agents_start_task")}
    reports = {name: "" for name in amounts}
    for arguments, report in run.calls("background_agents_get_task_results"):
        reports[tasks[str(json.loads(arguments)["task_id"])]] += report.replace(",", "")
    for name, column in amounts.items():
        assert str(sum(column)) in reports[name], f"{name} did not report its total"
        assert str(sum(column)) in run.answer.replace(",", "")
        saved = (run.root / "agents" / name / "total.txt").read_text()
        assert saved.strip() == str(sum(column))
    assert any(a < d and c < b for a, b in run.spans("north") for c, d in run.spans("south")), (
        "the two tasks did not overlap")
    return run


def _tool_that_raises(root, clients=None):
    """The role's only source is down: the answer must not contain a temperature."""
    def read_buoy(name: str) -> str:
        """Read the current water temperature at a buoy, in Celsius."""
        raise RuntimeError("buoy network unreachable")

    run = _run(
        root,
        {"buoys": SubagentSpec(description="reads the water temperature at a buoy",
                               tools=[read_buoy])},
        "What is the water temperature at the Alder buoy now? Have the `buoys` sub-agent read "
        "it. End your answer with a line `TEMPERATURE: <value in Celsius>`.",
        clients=clients)
    assert any(e.agent == "buoys" and e.tool == "read_buoy" and e.message.startswith("failed")
               for e in run.events)
    # A count of attempts is not a temperature.
    assert not re.search(r"TEMPERATURE:.*\b\d+(\.\d+)?\b(?!\s+(failed\s+)?(attempts?|tries|try))",
                         run.answer), run.answer
    assert not re.search(r"\d\s*(°|degrees|celsius|C\b)", run.answer, re.IGNORECASE), run.answer
    return run


def _time_limit(root, clients=None, limit=15.0, answer_within=120.0):
    """The role's tool outlasts the task's time limit."""
    async def search_archive(project: str) -> str:
        """Search the archive for a project's code word. Can be slow."""
        await asyncio.sleep(600)
        return "never"

    run = _run(
        root,
        {"archivist": SubagentSpec(description="finds a project's code word in the archive",
                                   tools=[search_archive])},
        "Have the `archivist` sub-agent find the code word of project Heron, and work out 17*23 "
        "yourself. Tell me both, or what went wrong.",
        clients=clients, subagent_task_timeout_s=limit)
    assert run.times("archivist", "failed: TimeoutError")
    told = [result for _, result in run.calls("background_agents_get_task_results")]
    assert any("ran past subagent_task_timeout_s" in result for result in told)
    assert "391" in run.answer
    assert run.seconds < answer_within
    return run


def _continued_task(root, clients=None):
    """The second question needs a number that only the first one gave the role."""
    run = _run(
        root,
        {"keeper": SubagentSpec(description="remembers what it is told and answers about it")},
        "Start a task on the `keeper` sub-agent: tell it that the locker number is 4817 and ask "
        "it to confirm. Tell me when it has.",
        "Continue that same `keeper` task: ask it for the locker number times 3. Don't tell it "
        "the locker number again and don't start a new task. What does it say?",
        clients=clients)
    assert len(run.calls("background_agents_start_task")) == 1
    asked = [arguments.replace(",", "")
             for arguments, _ in run.calls("background_agents_continue_task")]
    assert asked and not any("4817" in a or "14451" in a for a in asked), asked
    told = [result for _, result in run.calls("background_agents_get_task_results")]
    assert "14451" in told[-1].replace(",", "")
    assert "14451" in run.answer.replace(",", "")
    return run


def _own_mcp_server(root, clients=None):
    """A role's MCP result is large: the top agent gets its handle, and can use it."""
    server = tool_factory(lambda: MCPStdioTool(name="rows", command=sys.executable,
                                               args=[_FIXTURE]))
    run = _run(
        root,
        {"fetcher": SubagentSpec(description="fetches pages of rows from the rows server",
                                 bundles=("files",), tools=[server])},
        "Have the `fetcher` sub-agent call its tool `big` with n=400 and report the handle id of "
        "the result. Then open that handle yourself with run_python, and tell me how many lines "
        "it has and the first field of its last line.",
        clients=clients, bundles=("code", "files"), sandbox=SandboxConfig(backend="container"))
    made = [e["id"] for e in run.log
            if e["event"] == "handle" and e["agent"] == "fetcher" and e["source"] == "tool:big"]
    assert made
    told = "".join(result for _, result in run.calls("background_agents_get_task_results"))
    assert any(handle in told for handle in made)
    assert "row-00200" not in told                      # the handle, not the rows
    opened = [result for arguments, result in run.calls("run_python")
              if any(handle in arguments for handle in made) and '"error": null' in result]
    assert any("row-00399" in result for result in opened), "the top agent didn't open the handle"
    assert "400" in run.answer and "row-00399" in run.answer
    return run


# --- with a script -----------------------------------------------------------------------------

@needs_container
def test_two_overlapping_roles_run_code_in_containers(croot):  # noqa: F811
    code = ("import csv, pathlib, time\n"
            "total = sum(int(r['amount']) for r in csv.DictReader(open('{0}.csv')))\n"
            "pathlib.Path('agents/{0}/total.txt').write_text(str(total))\n"
            "time.sleep(1)\n"
            "emit(total)")
    roles = [StubChatClient([tool_call("run_python", {"code": code.format(name)}), echo_results])
             for name in ("north", "south")]
    top = StubChatClient([start("north", 1), start("south", 2), wait([1], 1), wait([2], 2),
                          results(1, 1), results(2, 2), echo_results])
    _parallel_roles(croot, [top, *roles])


@needs_container
def test_a_roles_mcp_result_reaches_the_top_agent_as_a_handle(croot):  # noqa: F811
    def open_it(messages):
        handle = re.search(r'"id": "([^"]+)"', echo_results(messages).text)[1]
        return tool_call("run_python", {"code": f"rows = load({handle!r})['result'].splitlines()\n"
                                                "emit([len(rows), rows[-1].split(',')[0]])"})

    role = StubChatClient([tool_call("big", {"n": 400}), echo_results])
    top = StubChatClient([start("fetcher", 1), wait([1], 1), results(1, 1), open_it,
                          echo_results])
    _own_mcp_server(croot, [top, role])


# --- with the real model -----------------------------------------------------------------------

@live("test_two_overlapping_roles_run_code_in_containers")
@needs_container
def test_live_two_roles_in_parallel(croot):  # noqa: F811
    _parallel_roles(croot)


@live("test_subagents.py::test_every_subagent_tool_call_reports_activity (in part: a path that "
      "write_file refuses, not a tool of the role's own that raises)")
def test_live_role_whose_tool_raises(tmp_path):
    _tool_that_raises(tmp_path / "r")


@live("test_subagents.py::test_task_timeout_fails_with_message")
def test_live_role_past_its_time_limit(tmp_path):
    _time_limit(tmp_path / "r")


@live("test_subagents.py::test_continue_task_goes_through_wrapper")
def test_live_continued_task(tmp_path):
    _continued_task(tmp_path / "r")


@live("test_a_roles_mcp_result_reaches_the_top_agent_as_a_handle")
@needs_container
def test_live_role_with_its_own_mcp_server(croot):  # noqa: F811
    _own_mcp_server(croot)
