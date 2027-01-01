# Session transcript

Each workspace holds a log of what its agents did, `.sheath/transcript.jsonl`, **written by default**. It explains how an answer was produced; it cannot be used to resume a conversation. Choose what it records with `SheathConfig.transcript`, or in a [profile](customizing.md):

```toml
[agent]
name = "my-agent"
transcript = "metadata"     # "full" (the default), "metadata" or "off"
```

- `full` records the content too. A long text keeps its first and last 5,000 characters.
- `metadata` leaves out the task, the model's text, arguments, results, answers, error and warning texts, previews, notes and column names. It keeps names, ids, sizes, row counts, timings, token counts and handle sources, with a URL cut to its host. A script chooses the ids and sources of the handles it saves, so those can still carry content.
- `off` writes no file.

There is one JSON object per line, each with `v` (the format, 1), `ts` (UTC), `event` and `agent` (`null` for the top agent, else the sub-agent's path):

| Event | Records |
|---|---|
| `session` | An agent at work: the sheath version and the model |
| `turn_start` | `task` |
| `model` | One model reply: `text`, token `usage`, `seconds`; `error` if it failed. `instructions_sha256` and `tools_sha256`, digests of what the request carried, on an agent's first request and whenever either changes |
| `tool_call` | `id`, `name`, `arguments` |
| `tool_result` | `id`, `name`, `result` as the model got it, `seconds`, `ok`. `ok` is false when the tool raised (`error` holds the exception, whose text the model may not have seen) or the user rejected the call. A tool that returns its failure as text, as sheath's own do, has `ok` true |
| `handle` | A handle was created, by a tool, a script, a sub-agent or an upload: its summary, and `created_by` (`"<call id> <tool>"`, or `"host"`) |
| `screen` | The content screen scanned a text or acted on a tool result: `tool`, `action` (`scanned`, `flagged`, `error`, `withheld`), `verdict`, `score`, `sha256` and `bytes` of the text, `screen`, `tokens`, `seconds`, and `error`, the type of a failure |
| `turn_end` | `answer` or `error`, `seconds`, `ok` |
| `result` | `Result.error` and `Result.warnings`, after `solve`, `asolve` and `aask` only: an AG-UI turn or a direct `agent.run` has no `Result` |

Every `tool_call` and `tool_result` also has `handles`, a list of labels such as `h1 (dataframe, 48,210 rows, from tool:orders)` for the handles it names, `[]` when it names none.

## Following an answer back to its source

Start at the answer in `turn_end` and read the tool calls before it. The `handles` of a `run_python` call name the data it used; the `handle` event with that id gives `created_by`, the call that made it; repeat until you reach a tool, a URL or an upload. This prints those links for a run:

```python
import json
from sheath import Sheath

result = Sheath().solve("Total EU revenue in 2025?", keep=True)   # keep=True keeps the workspace
with open(result.session_dir / ".sheath" / "transcript.jsonl") as f:
    for event in map(json.loads, f):
        if event["event"] == "tool_call":
            print(event["id"], event["name"], "used", event["handles"])
        elif event["event"] == "handle":
            print(event["id"], "from", event["source"], "made by", event["created_by"])
```

## Where it lives

The file is readable and writable by its owner only (mode 0600), and is kept or deleted with its workspace: `solve()` deletes both unless `keep=True` or the folder was there before the run, the CLI keeps both, and closing a conversation deletes both unless its workspace is kept. Later turns, and a reopened workspace, add to the same file, which has no size limit. The file tools do not show it to the model, but code in `run_python` can read it, and on the `local` tier change it. If it cannot be written, the run goes on, one entry in `Result.warnings` says so and recording stops. A streaming `agent.run` that you drop before its end is recorded when the session closes.

## Secrets: redaction is best effort, so treat the file as sensitive

These values are replaced by `[redacted]`:

- the secrets a profile's MCP servers declare (a referenced variable, a literal header, an `env`, `args` or URL value that looks like a credential) and its `[model] api_key`, if at least 4 characters long;
- `search.api_key` (`TAVILY_API_KEY`, also from `./.env`);
- variables in the environment or in `./.env` whose names end in `_API_KEY`, `_TOKEN`, `_SECRET` or `_PASSWORD`, if the value has at least 8 characters. `./.env` is read when the workspace is opened; other names in it are not covered.

Nothing recognizes a secret it was not told about, such as a password in a fetched page or a credential you pass to a client or MCP server in Python, and nothing removes personal data. A known secret can also survive in part where a preview cuts through it, or when it was quoted or escaped more than once. Add your own rule with `transcript_redact`, a function applied to each recorded string after the built-in redaction; if it raises, `[redaction failed]` is written in place of the text:

```python
import re
from sheath import Sheath

h = Sheath(transcript_redact=lambda s: re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", s))
```

It changes the transcript only: handles, scripts and other files in the workspace keep the original data. Use `metadata` or `off` where content must not be logged.
