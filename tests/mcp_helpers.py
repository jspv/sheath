"""Run an MCP server in a child process, and one-shot runs that call its tools."""
import asyncio
import json
import os
import selectors
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from sheath import Sheath, SheathConfig
from sheath.testing import RecordingChatClient

START_S = 60    # a loaded CI machine imports slowly
RUN_S = 60      # the longest any run here may take before it counts as hung


@contextmanager
def loopback_server(command: list[str], **env: str):
    """(process, base URL) of a server that prints the loopback port it chose as its first line
    and exits when its stdin closes; always stopped on the way out."""
    with TemporaryDirectory() as folder:
        log = Path(folder, "stderr.txt")
        with log.open("w") as stderr:
            process = subprocess.Popen(
                command, env={**os.environ, **env},
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr)
        try:
            port = _first_line(process.stdout, START_S)
            assert port, f"the MCP server did not start:\n{log.read_text()}"
            yield process, f"http://127.0.0.1:{int(port)}"
        finally:
            process.kill()
            process.wait(timeout=30)
            process.stdin.close()
            process.stdout.close()


def _first_line(stream, timeout: float) -> bytes:
    """The first line of ``stream``, or nothing if it ends or stays silent for ``timeout`` s."""
    with selectors.DefaultSelector() as selector:
        selector.register(stream, selectors.EVENT_READ)
        return stream.readline() if selector.select(timeout) else b""


def run_tool(tmp_path, tool, script, *, within=RUN_S, on_status=None, **config):
    """(result, client) of a one-shot run, which must end ``within`` seconds."""
    client = RecordingChatClient(script)
    h = Sheath(SheathConfig(root_dir=tmp_path / "r", **config), client=client, tools=[tool],
               on_status=on_status)
    return asyncio.run(asyncio.wait_for(h.asolve("go", keep=True), within)), client


def tool_results(client) -> list[str]:
    """What the model was given back for its tool calls, by its last turn."""
    return [str(c.result) for m in client.requests[-1].messages for c in m.contents
            if c.type == "function_result"]


def transcript(root) -> str:
    return (Path(root) / ".sheath" / "transcript.jsonl").read_text()


def check_failed_call(result, client, *, reason: str = "") -> None:
    """The model was told its call failed and went on; the transcript says why."""
    assert (result.final_text, result.error) == ("moving on", None)
    assert tool_results(client) == ["Error: Function failed."]   # all the framework tells it
    [call] = [line for line in map(json.loads, transcript(result.session_dir).splitlines())
              if line["event"] == "tool_result"]
    assert call["error"].startswith("ToolExecutionException: ") and reason in call["error"]
