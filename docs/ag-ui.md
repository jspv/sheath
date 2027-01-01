# AG-UI and CopilotKit

A sheath run can drive an [AG-UI](https://docs.ag-ui.com/) client such as [CopilotKit](https://docs.copilotkit.ai/) — streamed answer text, live tool-call visibility, and the status feed above — all as AG-UI events. Install the optional extra:

```bash
uv sync --extra agui
```

`Sheath.agui_stream(input_data)` yields AG-UI events for one request; encode them as SSE from your endpoint:

```python
from ag_ui.encoder import EventEncoder
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from sheath import Sheath

app, sheath = FastAPI(), Sheath()

@app.post("/agent")
async def agent(request: Request):
    input_data = await request.json()                 # AG-UI RunAgentInput
    encoder = EventEncoder()
    async def sse():
        async for event in sheath.agui_stream(input_data):
            yield encoder.encode(event)
    return StreamingResponse(sse(), media_type="text/event-stream")
```

Point your AG-UI client at this endpoint. sheath reuses the official `agent-framework-ag-ui` converter, so **frontend/generative-UI tools** (defined in the request), **shared state** (`state_schema`/`predict_state_config`, forwarded as keyword args to `agui_stream`), **human-in-the-loop** through frontend tools, and **multi-turn history** all work — with the sheath's own progress feed overlaid as `sheath.status` `CUSTOM` events (whose value includes an `agent` key when a [sub-agent](sub-agents.md) produced it). A runnable version is in [`examples/agui_server.py`](../examples/agui_server.py).

## Tool approvals

A tool with `approval_mode="always_require"` pauses the run: the `RUN_FINISHED` event lists one interrupt per call, and the tool runs only after the client's next request on the same `threadId` approves it with a `resume` entry (`{"interruptId": ..., "status": "resolved", "payload": {"approved": true}}`; `editedArgs` in the payload replaces the arguments). That request must answer every pending approval, or cancel it with `"status": "cancelled"`. Only `resume` approves: a tool result never does, whatever it says, since a tool's output may come from the model or the web. (An output with a top-level `accepted` key, which the framework would take for an answer, reaches the model as `{"result": <output>}`, and the client sees it that way in later message snapshots.) A request without `resume` that ends with a new user message cancels all that is pending and goes on; the model is told so, and a later approval is refused. Any other request without `resume` ends in a `RUN_ERROR`. CopilotKit's client does not send a message while it lists a pending approval, so show the user the request, with a way to reject it. The stream also carries a `confirm_changes` tool call for clients that draw a dialog from it; a tool result for that call is not taken as an answer. Pending approvals are kept in memory with the conversation, so a restart, or closing the conversation (the idle timeout included), loses them. The same goes for a confirmation of predicted state that the user has not answered yet. Only an AG-UI client can approve: with `solve()`, `aask()` or `sheath run`, a run that calls such a tool ends there, the tool does not run, and `Result.error` says which one it was. A sub-agent can't ask for approval, over AG-UI either: its task fails, and its parent is told why.

Each request is one conversation turn: turns on the same `threadId` are serialized, and a turn counts as activity for `idle_ttl_s`. Close the event stream on client disconnect (Starlette's `StreamingResponse` does) so the conversation is released for the next turn; a stream a server never closes keeps the conversation busy, and therefore exempt from the idle TTL. Behind CopilotKit, closing the page does not stop a run: its runtime keeps the stream open until the run ends, and the thread is busy until then. The chat's Stop button does stop it. While a stream is open, sync `Conversation.add_input` raises — use `aadd_input`, which waits for the turn. The `threadId` selects the workspace, so authenticate and authorize it in your endpoint before calling `agui_stream`.
