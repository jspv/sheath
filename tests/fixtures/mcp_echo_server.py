"""An MCP server with a tool that returns the arguments it got, but not those left at their default.

Some of its parameters have names the client framework keeps for itself.
"""
import json
from typing import Any

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("echofixture")


@mcp.tool()
def ask(site_id: str = "", conversation_id: str = "", session: str = "", ctx: str = "",
        since: float | None = None, where: dict[str, Any] | None = None) -> str:
    """Return the arguments."""
    got = {"site_id": site_id, "conversation_id": conversation_id, "session": session,
           "ctx": ctx, "since": since, "where": where}
    return json.dumps({name: value for name, value in got.items() if value})


if __name__ == "__main__":
    mcp.run()
