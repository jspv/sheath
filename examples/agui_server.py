"""Serve the sheath to an AG-UI client (e.g. CopilotKit) over SSE.

Run with the agui extra installed:
    uv sync --prerelease=allow --extra agui
    uv run uvicorn examples.agui_server:app --reload
Point your AG-UI client's runtime URL at  http://localhost:8000/agent
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from ag_ui.encoder import EventEncoder
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from sheath import Sheath

sheath = Sheath()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # Each threadId keeps its conversation open between requests. Close them at shutdown: an
    # MCP server still connected when the event loop closes keeps the process from exiting.
    await sheath.aclose_sessions()


app = FastAPI(lifespan=lifespan)


@app.post("/agent")
async def agent(request: Request) -> StreamingResponse:
    input_data = await request.json()          # AG-UI RunAgentInput (messages, threadId, runId, tools, state)
    encoder = EventEncoder()

    async def sse():
        async for event in sheath.agui_stream(input_data):
            yield encoder.encode(event)         # -> "data: {json}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")
