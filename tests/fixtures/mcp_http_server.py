"""An MCP server over streamable HTTP, with tools that misbehave on request.

Listens on a free 127.0.0.1 port and prints it. Every MCP request's headers are appended to the
file ``SEEN_FILE``, one JSON object a line. With ``REQUIRE_TOKEN`` set, a request without
``Authorization: Bearer <token>`` gets 401. With ``OLD_PROTOCOL`` set, it refuses the 2026-07-28
protocol, so clients fall back to the one with sessions, which most servers still speak. Exits
when its stdin closes, so it cannot outlive the test run that started it.
"""
import json
import os
import socket
import threading

import anyio
import uvicorn
from mcp.server.mcpserver import Context, MCPServer
from mcp_types.version import MODERN_PROTOCOL_VERSIONS

mcp = MCPServer("httpfixture")


@mcp.tool()
def whoami(ctx: Context) -> str:
    """The id of the session this call came in on (the newest protocol has none)."""
    return ctx.request_context.request.headers.get("mcp-session-id", "no session")


@mcp.tool()
def big(n: int) -> str:
    """Return a large page of rows."""
    return "\n".join(f"row-{i:05d},{'x' * 40}" for i in range(n))


@mcp.tool()
async def slow(seconds: float) -> str:
    """Answer after a while."""
    await anyio.sleep(seconds)
    return "finally"


@mcp.tool()
def boom() -> str:
    """Always fails."""
    raise ValueError("the kettle is empty")


@mcp.tool()
def die() -> str:
    """Take the whole server down in the middle of the call."""
    os._exit(1)


@mcp.tool()
async def count(n: int, ctx: Context) -> str:
    """Count to n, reporting progress as it goes."""
    for i in range(n):
        await ctx.report_progress(i + 1, n, f"step {i + 1}")
        await anyio.sleep(0.02)
    return f"counted to {n}"


def _guarded(app, *, token: str | None, old_protocol: bool, seen_file: str):
    async def guarded(scope, receive, send):
        if scope["type"] != "http":
            return await app(scope, receive, send)
        if scope["path"] == "/ready":
            return await _answer(send, 200)
        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        with open(seen_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(headers) + "\n")
        if token and headers.get("authorization") != f"Bearer {token}":
            return await _answer(send, 401)
        if old_protocol and headers.get("mcp-protocol-version") in MODERN_PROTOCOL_VERSIONS:
            return await _answer(send, 400)
        return await app(scope, receive, send)

    return guarded


async def _answer(send, status: int) -> None:
    await send({"type": "http.response.start", "status": status, "headers": []})
    await send({"type": "http.response.body", "body": b""})


def _exit_with_the_parent() -> None:
    os.read(0, 1)
    os._exit(0)


if __name__ == "__main__":
    threading.Thread(target=_exit_with_the_parent, daemon=True).start()
    listener = socket.create_server(("127.0.0.1", 0))
    print(listener.getsockname()[1], flush=True)
    app = _guarded(mcp.streamable_http_app(), token=os.environ.get("REQUIRE_TOKEN"),
                   old_protocol=bool(os.environ.get("OLD_PROTOCOL")),
                   seen_file=os.environ["SEEN_FILE"])
    uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])
