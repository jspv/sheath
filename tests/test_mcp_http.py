"""MCP servers over HTTP: large results, progress, credentials, and servers that misbehave.

The server is a child process on loopback. Most tests run against both kinds of server: one
speaking the newest protocol, which has no sessions, and one that only knows the older one."""
import asyncio
import json
import os
import selectors
import subprocess
import sys
import traceback
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from agent_framework import MCPStreamableHTTPTool

from profile_helpers import write_profile
from sheath import Sheath, SheathConfig, tool_factory
from sheath.testing import RecordingChatClient, StubChatClient, text, tool_call

# The framework pings a server with sessions before each call, and the MCP SDK warns that newer
# servers have no ping.
pytestmark = pytest.mark.filterwarnings("ignore:ping is removed")

_FIXTURE = str(Path(__file__).parent / "fixtures" / "mcp_http_server.py")
_START_S = 60    # a loaded CI machine imports slowly
_RUN_S = 60      # the longest any run here may take before it counts as hung


class _HttpServer:
    def __init__(self, process: subprocess.Popen, seen: Path) -> None:
        self._process = process
        self._seen = seen
        self.url = ""

    def kill(self) -> None:
        self._process.kill()
        self._process.wait(timeout=30)

    def requests(self) -> list[dict[str, str]]:
        """The headers of every MCP request so far, names in lower case."""
        if not self._seen.exists():
            return []
        return [json.loads(line) for line in self._seen.read_text().splitlines()]


@contextmanager
def running_http_server(**env: str):
    """The fixture server in a child process, answering requests; always stopped on the way out."""
    with TemporaryDirectory() as folder:
        seen, log = Path(folder, "seen.jsonl"), Path(folder, "stderr.txt")
        with log.open("w") as stderr:
            process = subprocess.Popen(
                [sys.executable, _FIXTURE], env={**os.environ, "SEEN_FILE": str(seen), **env},
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr)
        server = _HttpServer(process, seen)
        try:
            port = _first_line(process.stdout, _START_S)
            assert port, f"the MCP server did not start:\n{log.read_text()}"
            base = f"http://127.0.0.1:{int(port)}"
            # The port is open before the app is up: this request waits for the app.
            with urllib.request.urlopen(f"{base}/ready", timeout=_START_S):
                server.url = f"{base}/mcp"
            yield server
        finally:
            server.kill()
            process.stdin.close()
            process.stdout.close()


def _first_line(stream, timeout: float) -> bytes:
    """The first line of ``stream``, or nothing if it ends or stays silent for ``timeout`` s."""
    with selectors.DefaultSelector() as selector:
        selector.register(stream, selectors.EVENT_READ)
        return stream.readline() if selector.select(timeout) else b""


@pytest.fixture(params=["newest protocol", "older protocol"])
def server(request):
    env = {"OLD_PROTOCOL": "1"} if request.param == "older protocol" else {}
    with running_http_server(**env) as running:
        yield running


def _web(server, **options) -> MCPStreamableHTTPTool:
    return MCPStreamableHTTPTool(name="web", url=server.url, **options)


def _run(tmp_path, tool, script, *, within=_RUN_S, on_status=None, **config):
    """(result, client) of a one-shot run, which must end ``within`` seconds."""
    client = RecordingChatClient(script)
    h = Sheath(SheathConfig(root_dir=tmp_path / "r", **config), client=client, tools=[tool],
               on_status=on_status)
    return asyncio.run(asyncio.wait_for(h.asolve("go", keep=True), within)), client


def _tool_results(client) -> list[str]:
    """What the model was given back for its tool calls, by its last turn."""
    return [str(c.result) for m in client.requests[-1].messages for c in m.contents
            if c.type == "function_result"]


def _transcript(root) -> str:
    return (Path(root) / ".sheath" / "transcript.jsonl").read_text()


def _check_failed_call(result, client, *, reason: str = "") -> None:
    """The model was told its call failed and went on; the transcript says why."""
    assert (result.final_text, result.error) == ("moving on", None)
    assert _tool_results(client) == ["Error: Function failed."]   # all the framework tells it
    [call] = [line for line in map(json.loads, _transcript(result.session_dir).splitlines())
              if line["event"] == "tool_result"]
    assert call["error"].startswith("ToolExecutionException: ") and reason in call["error"]


def test_a_large_result_over_http_becomes_a_handle(tmp_path, server):
    result, client = _run(tmp_path, _web(server), [tool_call("big", {"n": 2000}), text("done")],
                          spill_threshold_bytes=1024)
    assert (result.final_text, result.error) == ("done", None)
    [(handle_id, handle)] = result.handles.items()
    assert handle["source"] == "tool:big"
    stored = json.loads((result.session_dir / handle["path"]).read_text())
    assert "row-01999" in stored["result"]
    [seen] = _tool_results(client)
    assert handle_id in seen and "row-01000" not in seen


def test_progress_over_http_reaches_on_status(tmp_path, server):
    events = []
    _run(tmp_path, _web(server), [tool_call("count", {"n": 3}), text("done")],
         on_status=events.append)
    progress = [e for e in events if e.tool == "count" and e.current is not None]
    assert progress, f"no progress; got {[(e.tool, e.message) for e in events]}"
    assert progress[-1].current == progress[-1].total == 3


def test_a_tool_error_reaches_the_model_and_the_run_goes_on(tmp_path, server):
    result, client = _run(tmp_path, _web(server), [tool_call("boom"), text("moving on")])
    _check_failed_call(result, client, reason="Error executing tool boom")


def test_auth_headers_are_sent(tmp_path):
    with running_http_server(REQUIRE_TOKEN="right-token") as server:
        tool = _web(server, static_headers={"Authorization": "Bearer right-token"})
        result, client = _run(tmp_path, tool, [tool_call("count", {"n": 1}), text("done")])
        assert (result.final_text, result.error) == ("done", None)
        assert "counted to 1" in _tool_results(client)[0]
        assert {r.get("authorization") for r in server.requests()} == {"Bearer right-token"}


def test_a_refused_token_names_the_server_not_the_token(tmp_path, caplog):
    caplog.set_level("DEBUG")
    with running_http_server(REQUIRE_TOKEN="right-token") as server:
        tool = _web(server, static_headers={"Authorization": "Bearer wrong-token"})
        with pytest.raises(RuntimeError, match="failed to connect MCP server 'web'") as failure:
            _run(tmp_path, tool, [text("never reached")])
        assert server.requests()[0]["authorization"] == "Bearer wrong-token"
    # The SDK drops the status, so nothing says it was a 401.
    assert "Server returned an error response" in str(failure.value)
    assert "wrong-token" not in "".join(traceback.format_exception(failure.value)) + caplog.text


def test_a_server_that_dies_mid_call_is_a_tool_error(tmp_path, server):
    result, client = _run(tmp_path, _web(server), [tool_call("die"), text("moving on")], within=20)
    _check_failed_call(result, client)   # worded by how far the reply got


def test_a_server_that_is_gone_by_the_next_turn_is_a_tool_error(tmp_path, server):
    client = RecordingChatClient([text("hello"), tool_call("count", {"n": 1}), text("moving on")])
    h = Sheath(SheathConfig(root_dir=tmp_path), client=client, tools=[_web(server)])

    async def run():
        conv = await h.aopen("t", keep=True)
        try:
            await conv.aask("hi")
            server.kill()
            return await conv.aask("go")
        finally:
            await h.aclose_sessions()

    result = asyncio.run(asyncio.wait_for(run(), _RUN_S))
    _check_failed_call(result, client)


def test_a_slow_server_times_out(tmp_path, server):
    # The limit also covers connecting, so it leaves a busy machine some room.
    result, client = _run(tmp_path, _web(server, request_timeout=3),
                          [tool_call("slow", {"seconds": 30}), text("moving on")], within=20)
    _check_failed_call(result, client, reason="timed out")


def test_two_conversations_at_once_do_not_share_a_session(tmp_path):
    def ask_then_answer(messages):
        """Calls whoami, then answers with what it returned."""
        last = messages[-1].contents[-1]
        return text(str(last.result)) if last.type == "function_result" else tool_call("whoami")

    with running_http_server(OLD_PROTOCOL="1") as server:
        h = Sheath(SheathConfig(root_dir=tmp_path), client=StubChatClient([ask_then_answer]),
                   tools=[tool_factory(lambda: _web(server))])

        async def run():
            try:
                one, two = await asyncio.gather(h.aopen("one"), h.aopen("two"))
                first = await asyncio.gather(one.aask("who?"), two.aask("who?"))
                await one.aclose()
                return [r.final_text for r in (*first, await two.aask("still there?"))]
            finally:
                await h.aclose_sessions()

        one, two, two_again = asyncio.run(asyncio.wait_for(run(), _RUN_S))
        known = {r["mcp-session-id"] for r in server.requests() if "mcp-session-id" in r}
    ids = [json.loads(answer)["result"] for answer in (one, two, two_again)]
    assert set(ids) == known and len(known) == 2
    assert ids[1] == ids[2]


def test_a_profile_loads_an_http_server(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WEB_LOGIN", "Bearer right-token")
    with running_http_server(REQUIRE_TOKEN="right-token") as server:
        folder = write_profile(tmp_path, f"""
            format = 1
            [agent]
            name = "t"
            bundles = ["files"]
            [model]
            name = "m"
            [mcp.web]
            url = "{server.url}"
            headers = {{ Authorization = {{ env = "WEB_LOGIN" }} }}
        """)
        client = RecordingChatClient([tool_call("count", {"n": 1}), text("I used right-token")])
        h = Sheath.from_profile(folder, client=client, root_dir=tmp_path / "r")
        result = asyncio.run(asyncio.wait_for(h.asolve("go", keep=True), _RUN_S))
    assert result.error is None
    assert "counted to 1" in _tool_results(client)[0]
    transcript = _transcript(result.session_dir)
    assert "I used [redacted]" in transcript
    assert "right-token" not in transcript
