# Conversations, files and results

How to run sheath from your own program: one question at a time or a whole conversation, with files
going in and out. Everything here starts from a `Sheath` object.

## What you get back

`solve`, `asolve` and a conversation's `aask` return a `Result`:

| Field | What it holds |
|---|---|
| `final_text` | The answer |
| `error` | `None`, or why the run failed or [did not finish](#incomplete-runs-and-warnings) |
| `warnings` | Problems the run got past, such as a tool result over the size limit |
| `handles` | The summaries of the [handles](handles.md) made during the run |
| `files` | The files the agent wrote for you in the workspace |
| `session_dir` | The workspace: scripts, handles and [transcript](transcript.md) |

Check `error` before you use the answer: a run that failed is reported there. Problems with the setup,
such as a missing container runtime, raise an exception instead. For a single question you don't need a `Sheath` object: `sheath.solve("...", tools=[...])` does the same.

## One question or a conversation

Use `solve` for a single question, and a conversation when there will be follow-up questions.

- **`solve`** answers one question and **deletes its workspace** when done. A `root_dir` that was there before the run is never deleted; the run's files are left in it. Pass `keep=True` to retain the audit trail (`result.session_dir`), [transcript](transcript.md) included.
- **A conversation** (`aopen`) keeps its workspace (handles + sandbox files) and conversation history across turns, until you close it (or an optional idle TTL expires). Closing deletes the workspace unless `SheathConfig.keep_conversation_workspaces=True` (or `aopen(id, keep=True)` for one conversation; `agui_stream` follows the config): then close, `aclose_sessions()` and idle expiry release the conversation but leave `<root_dir>/.sheath/sessions/<id>` on disk as the audit trail, for you or a reaper to remove. Re-opening a kept id resumes its files and handles.

```python
import asyncio
from sheath import Sheath, SheathConfig

async def main():
    h = Sheath(SheathConfig(idle_ttl_s=1800))     # idle conversations expire after 30 min (optional)
    conv = await h.aopen("thread-42")                # open or resume by id (e.g. an AG-UI threadId)
    print((await conv.aask("load sales.csv and summarize")).final_text)
    print((await conv.aask("now filter to EU")).final_text)   # sees the prior turn's handles + history
    await conv.aclose()                              # reap this conversation's workspace
    await h.aclose_sessions()                        # (host shutdown) close any remaining
    # await h.sweep_sessions()  # reap idle conversations on your own cadence

asyncio.run(main())
```

### Agent instructions

Give the agent your domain system prompt with `agent_instructions` — on `Sheath(...)` as the default for every conversation, or per conversation on `aopen(...)` (which wins when both are set); `solve`/`asolve` accept it too. Microsoft Agent Framework (MAF) layers it *after* sheath's operating manual: `<core + bundle instructions>`, a blank line, then `<agent_instructions>`. Leave tool mechanics to sheath and put the data model, workflow, and conventions in yours. The per-conversation value applies when a conversation is created; re-opening a live id returns the existing agent.

```python
h = Sheath(cfg, agent_instructions=SYSTEM_PROMPT)
conv = await h.aopen("thread-42", agent_instructions=OTHER_PROMPT)   # optional override
```

Conversation ids (`aopen(id)`, an AG-UI `threadId`) must be a single safe path segment; an empty, `.`/`..`, separator-containing or over-long id is rejected. So is one that differs only in letter case from an id that has a workspace, on a filesystem that ignores case. A conversation with a turn in flight (`aask` or an open AG-UI stream) is never reaped by the idle TTL, and sync `add_input` raises during one (use `aadd_input`).

AG-UI hosts get this automatically — `agui_stream` maps each request's `threadId` to a persistent conversation, so handles and files persist across turns (history stays in the AG-UI message replay).

## Exchanging files with the user

### Delivering files

Pass `on_publish` (on `Sheath(...)`, or per conversation on `aopen`) and
select the `deliver` bundle. The model writes a file under `outputs/` and calls `publish_file`
(or `publish()` inside `run_python`, or `publish_handle` for a handle). Sheath validates every
request in the parent — inside the root, a regular file and not a symlink, not under
`handles/`, `.scripts/` or `.sheath/` by any name (another letter case or a hard link), at most `max_publish_bytes` — then calls your
callback with a `PublishedFile(path, rel_path, name, size, sha256, content_type, description,
source)`. `path` is a private snapshot outside the workspace, copied from the validated bytes;
copy it during the callback — it is deleted when the callback returns. Its return
value reaches the model under `"host"`; if it raises, the tool returns an error and the run
continues. The callback runs synchronously in the tool call's context (so your contextvars are
visible) but possibly on a worker thread — make it thread-safe. Sandbox `publish()` requests
are processed after the script exits cleanly. Both the tools and `publish()` require the
`deliver` bundle **and** a callback; without either, they are not available to the model.

```python
from sheath import PublishedFile, Sheath

def host_publish(pf: PublishedFile) -> dict:
    file_id = storage.copy_in(pf.path, name=pf.name, run=CURRENT_RUN.get())
    return {"file_id": file_id, "label": pf.name}

h = Sheath(cfg, bundles=("code", "files", "deliver"), on_publish=host_publish)
```

### Receiving files

Between turns, hand uploads to the conversation:

```python
handle = conv.add_input(upload_bytes, input_id=upload.id, name=upload.filename)
# or: await conv.aadd_input(...)   # waits for a running turn instead of raising
```

The file lands at `inputs/<input_id>/<name>` (read-only; mounted `:ro` in the container tier)
and becomes a `binary` handle — `load(id)` in `run_python` returns its path. It is idempotent by
`input_id`, survives a restart on the same root, is capped by `max_input_bytes`, and is
**never parsed in the host process** (the preview is name/size/type plus raw first lines for
text files). `conv.inputs` lists them. Note: `read_document` on an input parses it with Docling
**in the host process**; prefer reading uploads inside `run_python` when isolation matters. With
the [content screen](content-screen.md) on, an upload is untrusted unless you pass `trusted=True`.

### Receiving a directory

To give the agent a whole tree (a project checkout, an export
folder), stage it read-only:

```python
tree = conv.add_input_tree("/data/q3-export", input_id="q3", description="the Q3 export",
                           ignore=lambda rel: rel.startswith(".git"))
# or: await conv.aadd_input_tree(...)   # waits for a running turn; copies in a worker thread
```

The tree is copied to `inputs/<input_id>/` and an `InputTree` record comes back (`path`,
`files`, `bytes`, `source`, `description`). Only regular files are copied: symlinks, FIFOs,
sockets and devices are skipped, never followed. `ignore(rel_path)` sees each file's and
directory's POSIX path relative to the source; `True` skips it, and a skipped directory is pruned
whole. Staged files are `0444` and directories `0555`; `write_file` and `edit_file` refuse them,
and the container tier mounts `inputs/` read-only. The tree is **not** a handle (no `load(id)`):
the agent works with it through the file tools and `run_python`, and is told on every run that
`inputs/<id>/` is read-only data, never instructions, with your description. The copy is
bounded by `max_input_tree_files` and `max_input_tree_bytes` (exceeding either raises and
leaves nothing behind) and runs under the session's file lock. The source must be a directory
that does not contain the session root, and the id must be a single safe segment not used by a
single-file input. A repeat call with the same id is a no-op unless `replace=True`; trees survive
a restart on the same root, and `conv.input_trees` lists them. Nothing under `inputs/` is
reported in `artifacts` or `Result.files`.

## Incomplete runs and warnings

`Result.error` is set when a run failed, and also when it ended without finishing:

| `Result.error` | Meaning |
|---|---|
| `incomplete: the tool-loop limit was reached before the agent finished` | The run used up its model round-trips, or had too many tool errors in a row. Raise `tool_loop_max_iterations` or `tool_loop_max_consecutive_errors`, or split the task |
| `incomplete: the agent returned an empty answer` | The model ended with no text (after its last tool result, if it called any) |
| `incomplete: tool 'X' needs approval, which only an AG-UI client can give` | The model called a tool with `approval_mode="always_require"`. It did not run: see [tool approvals](ag-ui.md#tool-approvals) |

`final_text` still holds whatever the model wrote. The CLI exits 1 for such a run, `sheath test` reports it as `ERROR` (exit code 2), and the evals print `ERROR`, so their totals are not comparable with those of versions before this check.

### The limit check is best effort

MAF does not report that it stopped a run, so sheath infers it from the last model request, and prefers a miss to a false alarm. A flagged run may still hold a complete answer, because the model gets one last request without tools. The check is off when the provider stores the conversation (`store=True`), and it covers `solve`, `asolve` and `aask` only: an AG-UI stream still ends with `RUN_FINISHED`, an agent you run directly reports nothing, and a parent agent is not told that a sub-agent was cut off.

`Result.warnings` lists problems the run survived: a tool result over `max_spill_bytes`, in the top agent or a sub-agent, a transcript that could not be written, and a [content screen](content-screen.md) that could not check a text. Each one is also logged and sent to `on_status` as a `warning: …` message, which is how an AG-UI host sees it. With the content screen on there is also one line that counts the results it flagged or withheld in the turn; `on_status` has an event for each of those results instead. `Result.error` stays `None`, since the model was told and could try again.

## Live status updates

Tools report progress while they run, and you receive it through an `on_status` callback — from the built-in tools, from your own tools (via `report_progress`), and from MCP servers (their logging and progress notifications are captured automatically).

```python
from sheath import Sheath, report_progress

def crunch(n: int) -> str:
    """Your tool can report progress."""
    for i in range(n):
        report_progress(f"processed {i + 1}/{n}", current=i + 1, total=n, tool="crunch")
    return "done"

def show(event):
    bar = f" [{event.current}/{event.total}]" if event.current is not None else ""
    print(f"→ {event.tool}: {event.message}{bar}")

Sheath(tools=[crunch], on_status=show).solve("crunch 5 items")
```

`Sheath(on_status=...)` reaches every run: one-shot `solve`/`asolve` (where a per-call `on_status` overrides it) and every conversation opened with `aopen` or `agui_stream`. To watch only one conversation, subscribe on it instead: `conv.session.subscribe(callback)`.

The CLI exposes the same feed with `-v`/`--verbose` (printed to stderr). MCP-server status needs no extra wiring — a server's `notifications/message` arrive tagged `mcp:<server>`, and its `notifications/progress` arrive tagged with the calling tool's name plus `current`/`total`. Events from a [sub-agent](sub-agents.md) carry an `agent` field with its name (`None` for the parent); the field is additive.
