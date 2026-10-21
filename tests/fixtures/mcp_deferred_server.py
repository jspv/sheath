"""A tiny FastMCP server for progressive disclosure: one core tool, more loaded on demand.

``enable_extra`` registers a further large-result tool at runtime, as a server whose tool list
changes mid-session would.
"""
import anyio
from mcp.server.fastmcp import Context, FastMCP

mcp = FastMCP("deferredfixture")


@mcp.tool()
def ping() -> str:
    """A small core tool, visible from the start."""
    return "pong"


@mcp.tool()
def big(n: int) -> str:
    """Return a large page of rows."""
    return "\n".join(f"row-{i:05d},{'x' * 40}" for i in range(n))


@mcp.tool()
async def slow(n: int, ctx: Context) -> str:
    """Process n items, reporting progress as it goes."""
    for i in range(n):
        await ctx.report_progress(i + 1, n, f"step {i + 1}")
        await anyio.sleep(0.02)
    return f"done: {n} items"


def extra(n: int) -> str:
    """Return a large page of rows (registered at runtime)."""
    return "\n".join(f"extra-{i:05d},{'x' * 40}" for i in range(n))


@mcp.tool()
async def enable_extra(ctx: Context) -> str:
    """Register the extra tool and tell the client its tool list changed."""
    mcp.add_tool(extra)
    await ctx.session.send_tool_list_changed()
    return "enabled"


if __name__ == "__main__":
    mcp.run()
