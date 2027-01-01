# MCP servers

Give sheath an MCP server and the agent can call its tools. Large results are saved as
[handles](handles.md), like those of any other tool.

Pass a Microsoft Agent Framework (MAF) `MCPTool` — stdio, Streamable-HTTP, or WebSocket — in the same `tools=[…]` list as your functions. sheath connects each server and closes it when the run ends, even after an error.

```python
from agent_framework import MCPStdioTool
from sheath import Sheath, SheathConfig

# A stdio MCP server, launched however your other MCP clients launch it.
# (If the server resolves its config/credentials relative to a directory, launch it
#  from there, e.g. command="sh", args=["-c", "cd /path/to/server && exec uv run its-cmd"].)
mcp = MCPStdioTool(name="msgraph", command="uv", args=["run", "msgraph-mcp"])

h = Sheath(SheathConfig(model="gpt-6.1-sol"))
result = h.solve("List the subjects of my 5 most recent emails.", tools=[mcp])
print(result.final_text)
```

MAF also keeps a raw copy of every MCP result, up to the tool's `max_host_payload_size_bytes` (1 MiB by default), beside the content the model sees. Compaction counts that copy, so a page sheath spilled to a short handle summary would still weigh as much as the raw page. When a tool still has MAF's default, sheath sets it to 1 byte, the smallest MAF accepts, so no copy is kept, and logs MAF's resulting per-call "Omitting MCP ..." notice at debug level. Set your own `max_host_payload_size_bytes` on the tool to keep copies; sheath leaves it alone.

A remote server works the same way:

```python
from agent_framework import MCPStreamableHTTPTool

mcp = MCPStreamableHTTPTool(
    name="my-service",
    url="https://example.com/mcp",
    header_provider=lambda _: {"Authorization": f"Bearer {token}"},  # if it needs auth
)
result = h.solve("…", tools=[mcp])
```

MCP support needs the `mcp` SDK, which is a declared dependency, so `uv sync` already installs it.

## When a server fails

- **It can't be reached, or refuses the connection:** the run fails with `failed to connect MCP server '<name>': ...`. A refused token looks the same as any other error (`Server returned an error response`): nothing says 401, so check the credentials first.
- **A call fails, or the server goes away during one:** the run goes on, but the model sees only `Error: Function failed.`, or `Error: Argument parsing failed.` if its arguments don't fit the tool's schema. The reason is in the [session transcript](transcript.md).
- **A server that speaks an older version of the protocol** can print `MCPDeprecationWarning: ping is removed as of 2026-07-28`. It is harmless.

## Large servers: progressive disclosure

A server with a hundred-odd tools can spend tens of thousands of tokens on schemas in every model call. MAF's progressive disclosure (`use_progressive_disclosure=True, always_load=[...]` on the `MCPTool`, marked experimental by MAF) shows the model only a core set plus `list_mcp_tools` / `load_tool` / `unload_tool`. Sheath wires every allowed tool when the server connects, so a tool the model loads mid-run spills to handles and reports progress just like one visible from the start. If a future MAF version removes the seam this relies on, connecting fails rather than letting deferred tools skip the spill.

## Reconnects and changing tool lists

MAF reconnects a dropped server on its own and reloads the tool list when a server sends `tools/list_changed`. Sheath re-wires after every reload, so progress reporting survives a reconnect and a tool the server adds mid-session spills like the rest.

## Serving many conversations: `tool_factory`

A single live `MCPTool` is fine for one run, but it is owned and closed by whichever session finishes first, and every conversation would share its connection. For a host serving many conversations (AG-UI, CopilotKit), wrap the construction so each conversation builds and connects its own server:

```python
from sheath import Sheath, tool_factory
from agent_framework import MCPStdioTool

h = Sheath(tools=[tool_factory(lambda: MCPStdioTool(name="msgraph", command="uv",
                                                    args=["run", "msgraph-mcp"]))])
```

`tool_factory` takes a zero-argument callable; it is called once per conversation. Only MCP-shaped objects are cleaned up on teardown: a session recognizes them by duck-typing on `connect`, `close`, and `.functions`, and closes the ones it connected. If your factory returns some other stateful object (a database client, say), sheath will not close it — manage its lifecycle yourself.

## On result size

Spilling is lossless — a large page is preserved whole as a handle, so an MCP server's pagination cursor survives and the agent can fetch the next page. A result over `max_spill_bytes` is refused instead of stored, and the model is told to ask for a smaller page; see [Large results and handles](handles.md).
