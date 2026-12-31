# sheath

> A reusable Python substrate for building autonomous data-gathering and data-integration agents — a single-agent-loop ("coding agent") harness on the [Microsoft Agent Framework](https://github.com/microsoft/agent-framework) (MAF).

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![Built on Microsoft Agent Framework](https://img.shields.io/badge/Built%20on-Microsoft%20Agent%20Framework-512BD4)

You give it a task and a set of tools (or MCP servers). It fetches data from links and tools, keeps large datasets **out of the model's context** as typed *handles*, and uses a **sandboxed Python environment** to write and run code that analyzes that data — returning a trustworthy answer plus a re-openable audit trail of every script and artifact.

This is **v1: the general substrate**. Specific problems plug in later as user-supplied tools / MCP servers.

## Key features

- **References, not payloads.** Large returns from tools, MCP servers, and URLs, and every DataFrame, spill to typed **handles** (JSON / text / Parquet / binary) *before* they reach the model — typically ~200 tokens stand in for megabytes.
- **A computer for the agent.** A sandboxed `run_python` speaks the same handle store (`load(id)` / `save(id, obj)`), so the agent writes and runs code to do the real work; only what it deliberately returns flows back into context.
- **MAF-native.** Builds a standard MAF agent (`create_harness_agent`) you can run, stream, compose into workflows, or use as a sub-agent — with any MAF chat client (OpenAI by default; Azure, Foundry, or your own).
- **One-shot and continuous.** Ephemeral, self-cleaning `solve()` for one-shots; a persistent multi-turn `Conversation` (workspace + history) with an optional idle TTL for continuous use.
- **Tools and MCP, auto-handled.** Plain Python callables and MCP servers (stdio / HTTP / WebSocket) drop into one `tools=[…]` list; spill handling and server lifecycle are managed for you.
- **Live status.** Built-in, developer (`report_progress`), and MCP-server progress all stream through one `on_status` feed, `--verbose`, or AG-UI events.
- **An audit log by default.** Each workspace gets a [session transcript](#session-transcript): every model reply, tool call and handle, so an answer can be followed back to its source.
- **AG-UI / CopilotKit.** Stream answer text, tool-call visibility, and status as AG-UI events; frontend tools (human-in-the-loop ones included), shared state, and multi-turn history all work.
- **Confined by construction.** One session root holds everything; every model-supplied path passes through a single `safe_path` chokepoint, and the container sandbox tier (real isolation) is the default, and parent-side fetches are filtered against internal address space.
- **A filter for planted instructions (opt-in).** The [content screen](#content-screen) scans text from sources you don't trust, such as mail and web pages, before the model reads it. Text from sources you trust is not scanned.
- **Profiles, pinned and tested.** A profile folder (`sheath.toml` plus Markdown) defines one agent without code, `sheath lock` pins what it turns into, so every run reports any drift, and `sheath test` runs the test cases kept in the folder. The guide is [`docs/customizing.md`](docs/customizing.md).

## Table of contents

- [How it works](#how-it-works)
- [Getting started](#getting-started)
  - [Installation](#installation)
  - [API keys](#api-keys)
  - [Quickstart: CLI](#quickstart-cli)
  - [Quickstart: library](#quickstart-library)
- [Examples and samples](#examples-and-samples)
- [Guides](#guides)
  - [Profiles: configure sheath without code](#profiles-configure-sheath-without-code)
  - [Use it as a MAF agent](#use-it-as-a-maf-agent)
  - [Bring your own model client](#bring-your-own-model-client)
  - [Sessions: one-shot vs continuous](#sessions-one-shot-vs-continuous)
  - [Exchanging files with the user](#exchanging-files-with-the-user)
  - [MCP servers](#mcp-servers)
  - [Content screen](#content-screen)
  - [Large results and handles](#large-results-and-handles)
  - [Incomplete runs and warnings](#incomplete-runs-and-warnings)
  - [Session transcript](#session-transcript)
  - [Live status updates](#live-status-updates)
  - [Planning, todos and verification](#planning-todos-and-verification)
  - [Customizing sheath's instructions](#customizing-sheaths-instructions)
  - [AG-UI and CopilotKit](#ag-ui-and-copilotkit)
  - [Sub-agents](#sub-agents)
  - [Runtime sub-agents and messaging (experimental)](#runtime-sub-agents-and-messaging-experimental)
- [Reference](#reference)
  - [Tool surface](#tool-surface)
  - [Security and confinement](#security-and-confinement)
  - [Sandbox tiers](#sandbox-tiers)
  - [Configuration](#configuration)
- [Development](#development)
- [Project layout](#project-layout)
- [Roadmap](#roadmap)

## How it works

The central design move is keeping large data out of context. When a tool, MCP server, or URL returns something big, or a DataFrame of any size, a **"spill" middleware** intercepts it *before it reaches the model* and writes it to disk as a typed **handle** (JSON, text, binary, or a dataframe stored as Parquet). The model only ever sees a compact summary:

```json
{ "id": "h1", "kind": "dataframe", "path": "handles/h1.parquet",
  "source": "tool:query_sales", "bytes": 18402211,
  "preview": "date,units,revenue\n2025-01-01,12,840.0\n... (5 of 480000 rows)",
  "schema": {"date": "datetime64[us]", "units": "int64", "revenue": "float64"},
  "n_rows": 480000, "n_cols": 3 }
```

A summary like this is ~200 tokens, standing in for 18 MB; none is longer than 4,000 characters (see [Large results and handles](#large-results-and-handles)). To actually work with the data, the agent is given a **computer**: it writes `.py` scripts and runs them in a sandbox that speaks the same handle store (`load(id)` / `save(id, obj)`). Only the small value it deliberately prints/returns flows back into context; derived data becomes new handles. The loop follows a **search → read → analyze** triad: `search` to locate, `read_file` to load the right slice, `run_python` to analyze. A turn's loop ends when the model answers, or after 40 model round-trips or 3 tool errors in a row (MAF's limits; the run is then reported as [incomplete](#incomplete-runs-and-warnings)). Raise them with `SheathConfig.tool_loop_max_iterations` and `tool_loop_max_consecutive_errors`; MAF reads them only from the chat client, so sheath sets them there, and every agent sharing that client gets them.

## Getting started

### Installation

Requires **Python 3.12**. Install from PyPI:

```bash
pip install sheath                # or: uv add sheath
pip install "sheath[agui]"        # + AG-UI / CopilotKit streaming
pip install "sheath[docling]"     # + document ingestion (read_document)
pip install "sheath[screen]"      # + the content screen's local classifier
```

To work on sheath itself, clone the repository and use [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

Built on Microsoft Agent Framework `agent-framework-core>=1.29.0,<1.30` and `agent-framework-openai>=1.19.1` (and `agent-framework-ag-ui>=1.9.0,<1.10` for the AG-UI extra), with MCP SDK 2.x (`mcp>=2.2.0,<3`); the test suite and live tests pass on core 1.29. sheath uses a few private names of `agent-framework-core` and `agent-framework-ag-ui`, so their upper bounds are raised only after a new minor has been tested. The lock includes a few prerelease transitive dependencies, so `pyproject.toml` sets `prerelease = "allow"` for `uv` — no flag is needed.

In a checkout, the optional extras are:

```bash
uv sync --extra docling   # document ingestion (read_document)
uv sync --extra agui      # AG-UI / CopilotKit streaming
uv sync --extra screen    # the content screen's local classifier
```

`uv sync` makes the environment match exactly what you ask for, so it **uninstalls an extra you leave off**. Name every extra you want each time, e.g. `uv sync --extra agui --extra docling`.

Document ingestion uses [Docling](https://github.com/DS4SD/docling), which downloads its models on first use. To pay that cost up front (e.g. at deploy time) instead of on the first `read_document` call, prefetch them:

```bash
sheath-prefetch-docling          # add --ocr to also fetch OCR models (scanned documents)
```

OCR is **off by default** — born-digital PDFs/Office files get their tables and structure without it. Set `SheathConfig.documents.ocr = True` for scanned/image documents.

### API keys

Create a `.env` in the project root:

```bash
OPENAI_API_KEY=sk-...        # required by the default OpenAI client (see "Bring your own model client" to use another provider)
TAVILY_API_KEY=tvly-...      # optional — enables web_search / web_extract
```

`TAVILY_API_KEY` is read from the environment, then from `./.env` in the current working directory. Constructing a `Sheath` does not export `.env` into the process environment; the built-in OpenAI client reads `./.env` itself when the file exists, and otherwise only the environment (so exporting `OPENAI_API_KEY` works without a `.env`).

### Quickstart: CLI

```bash
uv run sheath "What is the total EU revenue in 2025, excluding invalid rows?"
```

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `gpt-6.1-sol` | Model for the built-in OpenAI client (reads `OPENAI_API_KEY`, or `AZURE_OPENAI_*` for Azure routing). The CLI uses that client; for other providers drive the sheath from Python with your own client — see [Bring your own model client](#bring-your-own-model-client) |
| `--root` | a fresh session dir | Workspace root (the confinement boundary) |
| `-v`, `--verbose` | off | Print live tool status to stderr as the task runs (see [Live status updates](#live-status-updates)) |

The CLI prints the answer and keeps the run's workspace, printing its path last as `[session: …]`: the directory holding every script, handle, and artifact, and the [session transcript](#session-transcript), for inspection. It exits 1 if the run failed or was [incomplete](#incomplete-runs-and-warnings), and prints warnings to stderr. Without `--root`, each run gets a fresh `./.sheath/runs/run-XXXXXXXX` under the current directory; these accumulate, so delete old ones with `rm -rf .sheath/runs`.

To run with a [profile](#profiles-configure-sheath-without-code) (a folder that pins the model, tools and instructions), use the subcommands:

```bash
uv run sheath init my-agent                # create a starter profile
uv run sheath validate my-agent            # check it, offline
uv run sheath run my-agent "<task>"        # run one task with it (-v, --root as above)
uv run sheath test my-agent                # run its test cases, tests/*.toml (--model, -j, --json)
uv run sheath lock my-agent                # pin it: write my-agent/sheath.lock (--check, --diff, --static, --probe)
uv run sheath schema                       # print the JSON Schema for sheath.toml (--role for role files)
```

### Quickstart: library

```python
from sheath import Sheath, SheathConfig, solve

# One-shot convenience
result = solve("Summarize the latest figures from https://example.com/report.pdf")
print(result.final_text)

# Reusable sheath with your own tools
def query_sales(region: str) -> list[dict]:
    """Return sales rows for a region."""
    ...

# With no client passed, the sheath builds the default OpenAI client (reads OPENAI_API_KEY).
# `model` configures ONLY that default client — to use Azure / Foundry / any other provider,
# pass your own MAF chat client (see "Bring your own model client"); `model` is then ignored.
h = Sheath(SheathConfig(model="gpt-6.1-sol"))
result = h.solve(
    "Total EU revenue in 2025, excluding invalid rows?",
    tools=[query_sales],          # plain Python callables; auto-wrapped + spill-handled
)

result.final_text   # the answer
result.handles      # dict of handle summaries produced during the run
result.files        # user-meaningful files written under the session root
result.session_dir  # the workspace: scripts, handles, transcript (solve() deletes it unless keep=True or it was there before)
result.error        # None, or a string if the run failed or did not finish
result.warnings     # problems the run survived, e.g. a tool result over the size limit
```

Your tools are wrapped as MAF agent tools automatically, and their returns pass through the same spill middleware — so tool-produced and code-produced data are identical kinds of handle.

## Examples and samples

The quickstarts above and the guides below are each worked examples. Four runnable samples ship in the repo:

| Sample | Shows |
|---|---|
| [`examples/copilotkit/`](https://github.com/jspv/sheath/tree/main/examples/copilotkit) | **Full end-to-end app:** a CopilotKit chat UI + a FastAPI AG-UI backend with an **MCP server** wired in — ask a data question and watch the agent call the MCP tool, spill the result to a handle, and run sandboxed Python to answer |
| [`examples/agui_server.py`](https://github.com/jspv/sheath/blob/main/examples/agui_server.py) | The minimal AG-UI backend: a FastAPI endpoint that streams a sheath run as SSE |
| [`examples/profiles/csv-analyst/`](https://github.com/jspv/sheath/tree/main/examples/profiles/csv-analyst) | A working profile: an analyst for CSV files the user supplies, with plan/todos/verify on, one local tool, a tool-description override, its `sheath.lock` and two test cases on a fixture CSV |
| [`examples/content_screen.py`](https://github.com/jspv/sheath/blob/main/examples/content_screen.py) | The [content screen](#content-screen) for a Microsoft Graph MCP server: mail is scanned, the files of one site are trusted by a rule. Also a smaller classifier, and a screen of your own that asks a served model |
| [Use it as a MAF agent](#use-it-as-a-maf-agent) | Building and driving the agent with the ordinary MAF agent surface (`run` / streaming / threads / workflows) |
| [Bring your own model client](#bring-your-own-model-client) | Injecting an Azure / Foundry / custom-auth chat client |
| [Sessions: one-shot vs continuous](#sessions-one-shot-vs-continuous) | Persistent multi-turn conversations with a shared workspace |
| [Exchanging files with the user](#exchanging-files-with-the-user) | Delivering output files to a host and ingesting uploads |
| [MCP servers](#mcp-servers) | Plugging in stdio / remote MCP servers |
| [Live status updates](#live-status-updates) | Streaming tool progress to a callback or the CLI |
| [Planning, todos and verification](#planning-todos-and-verification) | Opt-in plan, todo list and a gate that keeps the agent working while todos are open |
| [Customizing sheath's instructions](#customizing-sheaths-instructions) | Append to or replace named instruction fragments and built-in tool descriptions |
| [Profiles: configure sheath without code](#profiles-configure-sheath-without-code) | A version-controlled folder that pins an agent's model, tools and instructions, and its `sheath.lock` |

## Guides

### Profiles: configure sheath without code

A **profile** is a folder (`sheath.toml` plus Markdown) that defines one agent: model, bundles, behaviors, limits, tools, MCP servers, instruction overrides and sub-agent roles. Keep it in version control and every run gets the same model, instructions and tools. Unknown keys are errors that name the file, the key and the fix; paths stay inside the folder. Reference secrets as `{ env = "NAME" }`: an MCP server's `env` and `headers` also accept a literal value, and `sheath validate` prints a notice for one that looks like a credential.

```bash
sheath init my-agent              # sheath.toml, instructions.md, AGENTS.md, .gitignore, sheath.schema.json
sheath validate my-agent          # offline: imports no tool code, starts no server, calls no model
sheath run my-agent "Total EU revenue in 2025, excluding invalid rows?"
sheath test my-agent              # run the test cases in my-agent/tests/ against the real model
sheath lock my-agent              # pin what the folder turns into: writes sheath.lock
```

```toml
#:schema ./sheath.schema.json
format = 1

[agent]
name = "my-agent"
instructions = "instructions.md"      # the domain prompt
bundles = ["code", "files"]

[model]
name = "gpt-6.1-sol"

[behaviors]
verify = true

[tools]
python = ["tools.stats:percent_change"]   # the profile's own tools/ package
```

From Python, `Sheath.from_profile` builds the same agent, and accepts any `Sheath(...)` keyword for what only a host can supply (`on_publish`, `on_status`, a ready `client`, `subagent_middleware`, `transcript_redact`, extra `agent_kwargs`):

```python
from sheath import Sheath, load_profile

profile = load_profile("my-agent")        # offline; raises ProfileError listing every problem
agent = Sheath.from_profile(profile, on_status=print)
result = agent.solve("Total EU revenue in 2025, excluding invalid rows?")
```

**Pinning a profile.** `sheath lock <dir>` writes `sheath.lock`: the versions, the effective configuration, the full text of every instruction each agent is sent, every tool's description and schema, and a digest of the profile's code. Commit it with the profile. A sheath upgrade that changes a prompt or tool, an MCP server that adds a tool, or an edit to `tools/` then shows up as drift: `sheath lock <dir> --check` exits 1 on it (`--static` checks without starting MCP servers or needing secrets, for CI), `--diff` shows the text, and security-relevant changes are listed first, marked `!`. Every run built from a profile (`sheath run`, `Sheath.from_profile`) compares itself with the lock and reports drift once per conversation as a `SheathDriftWarning` and a status event; drift never stops the run unless the host escalates it with `warnings.filterwarnings("error", category=SheathDriftWarning)`. What the host adds in Python is not locked. How to use it, read a report and run it in CI: [Pinning a profile: sheath.lock](docs/customizing.md#11-pinning-a-profile-sheathlock).

**Testing a profile.** A test case is `tests/<name>.toml` in the profile: a task, optional input files from the folder, and deterministic checks on the run (`answer_contains`, `answer_not_contains`, `answer_matches`, `tool_called`, `tool_not_called`, `file_exists`, `handle_kind`); no model grades the answer. `sheath test <dir> [case ...]` runs each case in its own conversation with the real model and tools, and reports pass or fail per check, the answer, the tools used, the lock check's report and the kept workspace. It exits 0 when every case passes, 1 on a failed check and 2 on a run error; `--json` prints one JSON document for a coding agent or CI, `--model` runs the top agent on another model to compare, and `-j N` runs cases at once. Drift is reported, never failed. Tests run the profile for real, tools' side effects included, and cost money. From Python: `sheath.test_profile(...)`. See [Testing a profile: sheath test](docs/customizing.md#12-testing-a-profile-sheath-test).

Profile tools are trusted host code: every tool a profile names is imported into the host process and runs outside the sandbox when the model calls it. The full guide, including the instruction fragments, tools, MCP servers, sub-agents, model providers, the lock, profile tests, the hazards to know and how to move a workload from a coding-agent session, is [`docs/customizing.md`](docs/customizing.md). A worked example is [`examples/profiles/csv-analyst/`](examples/profiles/csv-analyst/).

### Use it as a MAF agent

`solve()` and `Conversation` are conveniences over a plain Microsoft Agent Framework agent. When you want the agent **itself** — to drive it directly, stream it, give it a multi-turn thread, or drop it into a MAF workflow as a node/sub-agent — build it with `Session.create_agent()` and then use the ordinary MAF agent surface:

```python
import asyncio
from agent_framework.openai import OpenAIChatClient
from sheath import Session, SheathConfig

async def main():
    # The two-step (open a workspace, then build the agent over it) is the only sheath-specific
    # part — it binds the agent to one session root + sandbox. The build call itself is standard MAF.
    async with Session.create(SheathConfig()) as session:
        agent = await session.create_agent(
            OpenAIChatClient(model="gpt-6.1-sol", env_file_path=".env"),
            agent_instructions="Reconcile EU sales and flag anomalies.",  # your task prompt
            tools=[query_sales, mcp],          # plain callables + MCPTools, spill-handled for you
            bundles=("code", "files", "web"),  # which built-in tool families to include
        )

        # `agent` is a MAF `Agent` — the usual interface, nothing sheath-specific from here:
        reply = await agent.run("Which regions look anomalous?")
        print(reply.text)

        # Multi-turn over a MAF AgentSession (history threads across calls):
        thread = agent.create_session()
        await agent.run("Now compare against last quarter.", session=thread)

        # Streaming:
        async for update in agent.run("Summarize the findings.", stream=True):
            print(update.text, end="")

asyncio.run(main())
```

Because the returned object is a standard MAF `Agent`, it composes anywhere a MAF agent is expected — as a workflow node, a sub-agent, or behind the AG-UI wrapper (`agui_stream` does exactly this with `conv.agent`). Construction goes through MAF's own `create_harness_agent(client, …)` factory, so apart from the workspace two-step and the spill-wrapping of your tools, you are building and running an ordinary MAF agent.

**Tool errors the model sees.** When a tool raises, MAF tells the model only `Error: Function failed.`, hiding the exception text. sheath's own tools (`read_file`, `write_file`, `edit_file`, `list_files`, `search`, `run_python`, `read_document`) instead return their refusals as `Error: <message>`: the messages are written for the model and name only what it passed in, so it can correct course. Other exceptions stay opaque. MAF's `include_detailed_errors` on your client's `function_invocation_configuration` would show every exception's text, from your tools and MCP servers too, which can carry host paths or URLs with credentials; prefer returning an error string from your own tools. It is refused while the [content screen](#content-screen) is on, as nothing would scan that text.

**Defaults `create_agent` sets.** Sheath turns off the framework's built-in mode, file-memory and web-search providers (the agent's tools come from the bundles you select, not from MAF), and the framework's tool-approval middleware (it would raise unless every `run()` is given an `AgentSession`; sheath handles approvals only [over AG-UI](#ag-ui-and-copilotkit), so the returned agent can be `run()` bare). Todos are off unless you ask for them with `behaviors=Behaviors(todos=True)` (see [Planning, todos and verification](#planning-todos-and-verification)), which gives the agent the framework's `todos_*` tools, with sheath's wording, over a store on the sheath workspace session. It also sends `store=False` with every request — see [Model-provider storage](#security-and-confinement). You can override `default_options` (your other options are kept; `{"store": True}` opts back in), `disable_tool_auto_approval`, and the token budgets `max_context_window_tokens` / `max_output_tokens` by passing them to `create_agent`. Unless you pass your own `before_compaction_strategy` / `after_compaction_strategy` (or `disable_compaction=True`), sheath builds MAF's context-window compaction with `preserve_first_user_group=True`, so truncation never drops the original request, and `keep_last_tool_call_groups` from `SheathConfig`; the provider switches (`disable_todo`, `disable_mode`, `disable_file_memory`, `disable_web_search`) are fixed, and passing one raises `TypeError`, as does `todo_provider` (before, it was silently ignored). `shell_executor`, `file_access_store` and `background_agents` are refused with `TypeError` too: each would give the model a shell, files or other agents outside the sandbox, `safe_path` and egress checks. Other framework options (for example `skills_provider`) pass through. On the one-shot and conversation paths, pass the same options as `agent_kwargs`: on `Sheath(...)` as the default, or per conversation on `aopen(...)` / per call on `solve`/`asolve`, which win key by key (`default_options` merge one level down). `agui_stream` uses the `Sheath` default.

**Compaction log noise.** When the context fills up, MAF compacts it before each model call (older tool results collapse into short summaries, then the oldest turns are dropped). On every compacted call MAF also logs "Rejected N compaction summary message(s)…", with or without an `AgentSession`: its compaction runs inside a per-call history middleware whose summaries the outer pipeline cannot trace. Nothing is lost, because compaction is deterministic and recomputed on the next call, so `create_agent` installs a filter on the `agent_framework` logger that drops only that message.

### Bring your own model client

The convenience entry points (`solve`, `Sheath(...)` with no `client`) use MAF's OpenAI client by default — following [MAF's own Python convention](https://github.com/microsoft/agent-framework/blob/main/python/README.md) (`OPENAI_API_KEY` present → OpenAI). The sheath is **not** OpenAI-only: it needs only an object implementing MAF's chat-client protocol (`SupportsChatGetResponse`), and never authenticates one for you when you supply it. The same client is reused across one-shots and every continuous conversation. Whatever client you supply, `create_agent` applies the defaults in [Use it as a MAF agent](#use-it-as-a-maf-agent), including `store=False` for connectors that have that option (see [Model-provider storage](#security-and-confinement)). Two injection points:

```python
# High-level facade — your client flows to solve / aopen / agui_stream
h = Sheath(SheathConfig(), client=my_client)

# Composable path — pass it straight to create_agent
agent = await session.create_agent(my_client, agent_instructions="…", tools=[…])
```

MAF's `OpenAIChatClient` already does Azure routing. For Azure with a **refreshing token provider**:

```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from agent_framework.openai import OpenAIChatClient
from sheath import Sheath, SheathConfig

token_provider = get_bearer_token_provider(      # fresh bearer token per call → handles refresh
    DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")

client = OpenAIChatClient(
    azure_endpoint="https://my-resource.openai.azure.com",
    api_version="2024-10-21",
    credential=token_provider,
    model="my-deployment",                       # Azure deployment name
)
h = Sheath(SheathConfig(), client=client)      # config.model is ignored; the client carries it
```

If you already hold a fully-built MAF chat client (your own custom-auth Azure / Foundry / OpenAI-compatible client), skip all of the above and just pass it: `Sheath(SheathConfig(), client=that)`.

### Sessions: one-shot vs continuous

The sheath serves both one-shot and continuous (multi-turn) interactions from any frontend.

- **One-shot** (`solve`) is ephemeral — it runs and **cleans up its workspace** when done. A `root_dir` that was there before the run is never deleted; the run's files are left in it. Pass `keep=True` to retain the audit trail (`result.session_dir`), [transcript](#session-transcript) included.
- **Continuous** keeps a persistent workspace (handles + sandbox files) and conversation history across turns, until you close it (or an optional idle TTL expires). Closing deletes the workspace unless `SheathConfig.keep_conversation_workspaces=True` (or `aopen(id, keep=True)` for one conversation; `agui_stream` follows the config): then close, `aclose_sessions()` and idle expiry release the conversation but leave `<root_dir>/.sheath/sessions/<id>` on disk as the audit trail, for you or a reaper to remove. Re-opening a kept id resumes its files and handles.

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

**Agent instructions.** Give the agent your domain system prompt with `agent_instructions` — on `Sheath(...)` as the default for every conversation, or per conversation on `aopen(...)` (which wins when both are set); `solve`/`asolve` accept it too. MAF layers it *after* sheath's operating manual: `<core + bundle instructions>`, a blank line, then `<agent_instructions>`. Leave tool mechanics to sheath and put the data model, workflow, and conventions in yours. The per-conversation value applies when a conversation is created; re-opening a live id returns the existing agent.

```python
h = Sheath(cfg, agent_instructions=SYSTEM_PROMPT)
conv = await h.aopen("thread-42", agent_instructions=OTHER_PROMPT)   # optional override
```

Conversation ids (`aopen(id)`, an AG-UI `threadId`) must be a single safe path segment; an empty, `.`/`..`, separator-containing or over-long id is rejected. So is one that differs only in letter case from an id that has a workspace, on a filesystem that ignores case. A conversation with a turn in flight (`aask` or an open AG-UI stream) is never reaped by the idle TTL, and sync `add_input` raises during one (use `aadd_input`).

AG-UI hosts get this automatically — `agui_stream` maps each request's `threadId` to a persistent conversation, so handles and files persist across turns (history stays in the AG-UI message replay).

### Exchanging files with the user

**Delivering files.** Pass `on_publish` (on `Sheath(...)`, or per conversation on `aopen`) and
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

**Receiving files.** Between turns, hand uploads to the conversation:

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
the [content screen](#content-screen) on, an upload is untrusted unless you pass `trusted=True`.

**Receiving a directory.** To give the agent a whole tree (a project checkout, an export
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

### MCP servers

Pass a MAF `MCPTool` — stdio, Streamable-HTTP, or WebSocket — in the same `tools=[…]` list. The sheath connects each server, **owns its lifecycle** (closing it when the run ends, even on error), and attaches the same spill handling to every tool the server exposes — so a large MCP return (a long message list, a big query result) lands as a clean typed handle instead of flooding context.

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

**When a server fails.**

- **It can't be reached, or refuses the connection:** the run fails with `failed to connect MCP server '<name>': ...`. A refused token looks the same as any other error (`Server returned an error response`): nothing says 401, so check the credentials first.
- **A call fails, or the server goes away during one:** the run goes on, but the model sees only `Error: Function failed.`, or `Error: Argument parsing failed.` if its arguments don't fit the tool's schema. The reason is in the [session transcript](#session-transcript).
- **A server that speaks an older version of the protocol** can print `MCPDeprecationWarning: ping is removed as of 2026-07-28`. It is harmless.

**Large servers: progressive disclosure.** A server with a hundred-odd tools can spend tens of thousands of tokens on schemas in every model call. MAF's progressive disclosure (`use_progressive_disclosure=True, always_load=[...]` on the `MCPTool`, marked experimental by MAF) shows the model only a core set plus `list_mcp_tools` / `load_tool` / `unload_tool`. Sheath wires every allowed tool when the server connects, so a tool the model loads mid-run spills to handles and reports progress just like one visible from the start. If a future MAF version removes the seam this relies on, connecting fails rather than letting deferred tools skip the spill.

**Reconnects and changing tool lists.** MAF reconnects a dropped server on its own and reloads the tool list when a server sends `tools/list_changed`. Sheath re-wires after every reload, so progress reporting survives a reconnect and a tool the server adds mid-session spills like the rest.

**Serving many conversations: `tool_factory`.** A single live `MCPTool` is fine for one run, but it is owned and closed by whichever session finishes first, and every conversation would share its connection. For a host serving many conversations (AG-UI, CopilotKit), wrap the construction so each conversation builds and connects its own server:

```python
from sheath import Sheath, tool_factory
from agent_framework import MCPStdioTool

h = Sheath(tools=[tool_factory(lambda: MCPStdioTool(name="msgraph", command="uv",
                                                    args=["run", "msgraph-mcp"]))])
```

`tool_factory` takes a zero-argument callable; it is called once per conversation. Only MCP-shaped objects are cleaned up on teardown: a session recognizes them by duck-typing on `connect`, `close`, and `.functions`, and closes the ones it connected. If your factory returns some other stateful object (a database client, say), the sheath will not close it — manage its lifecycle yourself.

**On result size.** Spilling is lossless — a large page is preserved whole as a handle, so an MCP server's pagination cursor survives and the agent can fetch the next page. A result over `max_spill_bytes` is refused instead of stored, and the model is told to ask for a smaller page; see [Large results and handles](#large-results-and-handles).

### Content screen

An agent that reads mail, web pages or documents reads text that anyone may have written, and some of it can hold instructions meant for the agent. The content screen scans such text before the model gets it, with a small classifier that runs on your machine. It is off by default.

**It is a filter, not a security boundary.** It guesses: in our measurement it missed about one planted instruction in seven, and nobody there wrote instructions to get past it. Keep the sandbox, give the agent only the tools it needs, and treat the screen as one more layer.

```bash
pip install "sheath[screen]"
sheath-prefetch-screen          # once: downloads the classifier, about 142 MB; a session never downloads anything
```

```python
from agent_framework import MCPStreamableHTTPTool
from sheath import ScreenConfig, Sheath, SheathConfig, tool_factory

h = Sheath(
    SheathConfig(screen=ScreenConfig(
        enabled=True,
        trusted_tools=("query_sales",),                            # your own functions, by name
        trusted_mcp_tools={"graph": ("sharepoint_get_file",)})),   # MCP tools: server, then the server's names
    tools=[query_sales,
           tool_factory(lambda: MCPStreamableHTTPTool(name="graph", url="https://mcp.example.com"))],
    trust_rules={("graph", "graph_request"): files_of_our_site})   # a function of yours, asked for each call
```

**A tool that nobody marked is untrusted**, so the mail tools of this Microsoft Graph server need no line: mail and attachments are scanned. `sharepoint_get_file` is trusted, and never scanned. `graph_request` can read both, so a rule, a function of yours, looks at the arguments of each call: only `True` means trusted. [Copy the one in the details page](docs/content-screen.md#2-say-what-you-trust), since a wrong rule lets text through unscanned. (The tool names are invented; use those of your server.) A name that no tool has gives a warning, not an error. Trust is what you declare, and sheath does not check it, so name narrow sources whose content only people you trust can write.

Uploads are untrusted unless you pass `trusted=True` to `add_input` or `add_input_tree`, and fetched pages unless they come over `https` from a host in `FetchConfig.trusted_hosts`. What a script prints counts as untrusted once anything untrusted is in the workspace. Sub-agents are covered too.

**What happens on a hit.** By default the model gets the text with a notice in front that says to treat it as data. `on_flag="withhold"` holds the text back and keeps it in a handle. Text that could not be checked is withheld (`on_error="pass"` lets it through with a notice). You see each case through `on_status` and in the [transcript](#session-transcript), `Result.warnings` counts the flagged and withheld results of a turn, and a missing model is an error when a session is created. A model file with a wrong checksum shows only at the first untrusted text, which then counts as not checked.

**Which screen.** Measured on 2026-12-31 on 314 planted instructions and 400 harmless texts, on one Apple M5 Max:

| Screen | Found | False alarms | Time | Memory, download |
|---|---|---|---|---|
| The default, Wolf small | 86% | 1.5% | 0.27 s for 8 KiB (95th percentile 0.36 s) | 1.1 GB, 142 MB |
| [Wolf edge with a threshold of 0.1](docs/content-screen.md#wolf-edge-smaller-and-faster) | 84% | 3.0% | 0.21 s for 8 KiB (0.27 s) | 0.8 GB, 79 MB |
| [`JudgeScreen`](docs/content-screen.md#the-model-judge-nothing-to-download) with `gpt-5.4-mini`, on 178 of the texts | 90% | 5% | 0.75 s and about $0.0014 for a text | none; **sends the text to the model's provider** |

The default is provisional, and misses our target of 0.3 s. It was not run on real x86 hardware, only under emulation. A screen of your own is any object with a `name` and a `screen(texts)` method.

**What it does not do.** Images, audio, other binary files and links are not scanned. Nor are user messages, messages between agents, and results of AG-UI frontend tools. **Nor are the names, descriptions and parameters of tools that an MCP server sends**, which reach the model with every request: connect only servers whose operator you trust. Text hidden from the classifier or written against it can pass, and so can an instruction split over several reads.

More: [`docs/content-screen.md`](docs/content-screen.md) has every setting, how rules and labels work, a copy of the model for offline machines, the full list of limits, and the licences (the weights are Apache-2.0, and sheath does not bundle them). For a profile, see [the profile guide](docs/customizing.md#13-the-content-screen).

### Large results and handles

A successful result from one of your tools or an MCP server reaches the model as text only up to `spill_threshold_bytes` (8,192). Anything larger becomes a handle, whatever its Python type:

| The tool returns | Stored as |
|---|---|
| DataFrame (always a handle, even a small one), Series, pandas index or extension array, 1-D, 2-D or structured NumPy array | `dataframe` (Parquet). An array has no column names, so its columns are `value`, or `"0"`, `"1"`, … |
| dict, list, tuple, set, dataclass, named tuple, Pydantic model, generator or other iterator, larger-dimensional array, and any nesting of these | `json`. MCP text that holds a JSON object or list is stored as JSON too |
| str | `text` |
| bytes, and MCP data that is not an image | `binary` |
| anything else | what its `to_dict()` gives, else its `.text`, else `str()` |

An image goes to the model as an image, at any size.

**What can change on the way.** When a value was converted, the handle's `note` says how; a small converted result carries it as a last line, `[note: …]`.

- Inside JSON, dates become ISO 8601 text; `Decimal`, `UUID`, paths and complex numbers become text; bytes become base64 text; and dict keys become strings.
- Pydantic writes its own models, so its exclusions and serializers apply, and fields that only a subclass declares are left out.
- A frame that Parquet cannot hold (a column of mixed types, duplicate column names, over 100,000 columns) is stored as JSON, and the note says how to rebuild it, usually `pd.DataFrame(**load(id))`.
- Parquet gives nested values in a column one type: the lists `[1, 2.5]` and `[3]` come back as floats, and of the dicts `{"a": 1}` and `{"b": "x"}` each comes back with both keys, the missing one `None`. No note mentions this.
- A value that contains itself, or is nested more than 100 levels deep, has a marker in that place.

A value that cannot be converted at all, such as a generator that raises partway, gives the model `Error: <tool> returned a <type> that could not be read.`

**Previews and summaries.** A JSON or text handle's preview holds up to 2,000 characters whole; of a longer value it holds the first and last 1,000, with a count of the bytes left out. A dataframe's holds its first 5 rows, cut at 800 characters. A summary is at most 4,000 characters of JSON: long source and note texts are cut first, then columns are dropped from the end (`schema_omitted` counts them) and the preview is shortened. `inspect_handle` shows more.

**In `run_python`.** `save(id, obj)`, `emit(obj)` and a script's last expression convert the same types, and `load(id)` gives the converted value back; bytes are saved as base64 text, but a small emitted bytes value is shown as `b'...'`. A small DataFrame that is emitted comes back as row records and a larger one as a handle, so no row is lost. When a script prints more than `sandbox.max_output_bytes` (10,000) to `stdout` or `stderr`, the model sees the first and last halves, the whole stream becomes a text handle, and the text ends with `[sheath: full stdout saved as h4]`.

**Limits.** A result over `max_spill_bytes` (100 MiB; for a frame, its size in memory counts too) is not stored. The model gets

```text
Error: query_sales returned more than the 104857600-byte limit (max_spill_bytes). Ask for a smaller page or add a filter, then call it again.
```

and the host gets a [warning](#incomplete-runs-and-warnings). A generator is stopped at the limit, but only between items. Saved script output is cut to the same limit, and its handle's note says so; `max_spill_bytes = 0` discards the output that is not shown. Each result is limited, not their sum: nothing caps the disk space a workspace takes over many calls.

**Reading a handle in the host.** `conv.session.store.get("h1")` returns the value, or a path for a `binary` handle. A dataframe may have been written by sandboxed code, so a separate process loads it first, and `get()` loads it only if that worked. A file that crashes that process, needs more than 4 GiB of memory, or takes over 5 seconds (plus 1 second per 50 MB on disk, 60 at most) raises an error, a `ValueError`, instead. Your thread waits meanwhile, so call `get()` from a worker thread in an async host. See [Security and confinement](#security-and-confinement) for what this does not protect against.

**Known issue: a hang at exit.** A program that ends within milliseconds of reading Parquet with pandas can hang while exiting. This is a pyarrow bug, seen on macOS with pyarrow 24 and Python 3.12. sheath's own reads (`load(id)`, `get()`) avoid it; a script or host that calls `pd.read_parquet(path)` itself does not. There, pass `pa.OSFile(path)` in place of the path.

### Incomplete runs and warnings

`Result.error` is set when a run failed, and also when it ended without finishing:

| `Result.error` | Meaning |
|---|---|
| `incomplete: the tool-loop limit was reached before the agent finished` | The run used up its model round-trips, or had too many tool errors in a row. Raise `tool_loop_max_iterations` or `tool_loop_max_consecutive_errors`, or split the task |
| `incomplete: the agent returned an empty answer` | The model ended with no text (after its last tool result, if it called any) |
| `incomplete: tool 'X' needs approval, which only an AG-UI client can give` | The model called a tool with `approval_mode="always_require"`. It did not run: see [tool approvals](#ag-ui-and-copilotkit) |

`final_text` still holds whatever the model wrote. The CLI exits 1 for such a run, `sheath test` reports it as `ERROR` (exit code 2), and the evals print `ERROR`, so their totals are not comparable with those of versions before this check.

**The limit check is best effort.** MAF does not report that it stopped a run, so sheath infers it from the last model request, and prefers a miss to a false alarm. A flagged run may still hold a complete answer, because the model gets one last request without tools. The check is off when the provider stores the conversation (`store=True`), and it covers `solve`, `asolve` and `aask` only: an AG-UI stream still ends with `RUN_FINISHED`, an agent you run directly reports nothing, and a parent agent is not told that a sub-agent was cut off.

`Result.warnings` lists problems the run survived: a tool result over `max_spill_bytes`, in the top agent or a sub-agent, a transcript that could not be written, and a [content screen](#content-screen) that could not check a text. Each one is also logged and sent to `on_status` as a `warning: …` message, which is how an AG-UI host sees it. With the content screen on there is also one line that counts the results it flagged or withheld in the turn; `on_status` has an event for each of those results instead. `Result.error` stays `None`, since the model was told and could try again.

### Session transcript

Each workspace holds a log of what its agents did, `.sheath/transcript.jsonl`, **written by default**. It explains how an answer was produced; it cannot be used to resume a conversation. Choose what it records with `SheathConfig.transcript`, or in a [profile](#profiles-configure-sheath-without-code):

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

**Following an answer back to its source.** Start at the answer in `turn_end` and read the tool calls before it. The `handles` of a `run_python` call name the data it used; the `handle` event with that id gives `created_by`, the call that made it; repeat until you reach a tool, a URL or an upload. This prints those links for a run:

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

**Where it lives.** The file is readable and writable by its owner only (mode 0600), and is kept or deleted with its workspace: `solve()` deletes both unless `keep=True` or the folder was there before the run, the CLI keeps both, and closing a conversation deletes both unless its workspace is kept. Later turns, and a reopened workspace, add to the same file, which has no size limit. The file tools do not show it to the model, but code in `run_python` can read it, and on the `local` tier change it. If it cannot be written, the run goes on, one entry in `Result.warnings` says so and recording stops. A streaming `agent.run` that you drop before its end is recorded when the session closes.

**Secrets: redaction is best effort, so treat the file as sensitive.** These values are replaced by `[redacted]`:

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

### Live status updates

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

The CLI exposes the same feed with `-v`/`--verbose` (printed to stderr). MCP-server status needs no extra wiring — a server's `notifications/message` arrive tagged `mcp:<server>`, and its `notifications/progress` arrive tagged with the calling tool's name plus `current`/`total`. Events from a [sub-agent](#sub-agents) carry an `agent` field with its name (`None` for the parent); the field is additive.

### Planning, todos and verification

Three opt-in behaviors, all off by default (a profile made with `sheath init` turns them on in `[behaviors]`), turned on with `Behaviors`:

```python
from sheath import Behaviors, Sheath

h = Sheath(behaviors=Behaviors(plan=True, todos=True, verify=True))
```

- `plan` adds instructions to plan before acting.
- `todos` gives the agent a todo list: the framework's `todos_add`, `todos_complete`, `todos_remove`, `todos_get_remaining` and `todos_get_all` tools, with sheath's own wording, over a store on the sheath workspace session (never a file store).
- `verify` adds instructions to check the work before finishing. With `todos` also on, it becomes a gate: while any todo is open, the agent is run again with a nudge that lists the open items. The gate shares one loop with the wait-for-sub-agents loop. `verify` without `todos` only adds the instruction text.

`behaviors=` is accepted by `Session.create_agent`, `Sheath(...)`, `aopen`, `asolve`, `solve` and the module-level `solve`. `agui_stream` uses the `Sheath` default. A per-call value that is not `None` replaces the default whole.

**Where the list lives.** The top agent has one list per conversation: it survives turns and AG-UI requests. It is held in memory, so it is lost when the process restarts. A sub-agent has one list per task: a new task starts empty, `continue_task` keeps it, and concurrent tasks do not share one, and clearing a task with `background_agents_clear_completed_task` drops its list. A [declared role](#sub-agents) takes its own `SubagentSpec(behaviors=...)` and inherits nothing; a sub-agent the model spawns inherits its creator's behaviors exactly (the model cannot set them).

**Limits of the gate.**
- It is bounded. The top agent stops after `loop_max_iterations` (pass it in `agent_kwargs`; the framework default is 10). A sub-agent gets the framework's default of 10 passes (the host value does not reach sub-agents); each pass has a fresh `max_round_trips` budget, and `subagent_task_timeout_s` caps the wall time. Open todos left when the bound is hit nudge the next turn, and the todos wording tells the agent to remove stale items.
- A host-supplied `loop_should_continue` in `agent_kwargs` replaces sheath's loop, so the gate is off. Sheath emits a `UserWarning` when that happens.
- On a `run()` without an `AgentSession`, nothing keeps the history between passes, so sheath sends each re-run the original request and the earlier passes ahead of the nudge; a streamed reply does not repeat them.
- The gate is a nudge to the model, not a guarantee that the work is correct. Nothing it does widens what the agent may touch.

`todo_provider`, `disable_todo`, `disable_mode`, `disable_file_memory` and `disable_web_search` in `agent_kwargs` raise `TypeError`; use `behaviors=Behaviors(todos=True)` instead.

### Customizing sheath's instructions

The agent's instructions are built from named fragments. `FRAGMENTS` lists them (each is a `Fragment`):

| Fragment | What it says |
|---|---|
| `core` | Working method and rules (protective) |
| `bundle.code`, `bundle.files`, `bundle.web`, `bundle.deliver` | How to use each tool family |
| `subagent` | A sub-agent's brief; placeholders `<path>` and `<grants>` (protective) |
| `delegation.provider` | How to delegate to sub-agents |
| `delegation.top_messaging` | Messaging rules for the top agent (protective) |
| `input_trees` | How to read staged input trees; placeholder `<trees>` (protective) |
| `screen` | What the notices of the content screen mean; sent only while it is on (protective) |
| `behavior.plan`, `behavior.todos`, `behavior.verify` | The text each behavior adds |

Change them with `PromptOverrides`. Each `Override` takes exactly one of `append=` (joined to the fragment after a blank line) or `replace=`. `tool_descriptions` replaces the description the model sees for a built-in tool:

```python
from sheath import Override, PromptOverrides, Sheath

h = Sheath(prompt_overrides=PromptOverrides(
    fragments={
        "core": Override(append="Quote every figure with its source."),
        "bundle.web": Override(replace="Search only when the workspace has no answer."),
    },
    tool_descriptions={"fetch_url": "Download one page as markdown. Prefer web_search first."},
))
```

Validation fails early: an unknown fragment or tool name, a `replace` that drops a placeholder the fragment needs, an empty tool description, or an `Override` with both or neither of `replace` and `append` raises an error. `overrides.protective_overrides()` returns the names of the overridden fragments that are protective, so a host can log or refuse them.

A [profile](#profiles-configure-sheath-without-code) sets the same overrides from files: `instructions/<fragment>.md` replaces a fragment, `instructions/<fragment>.append.md` appends to it, `[instructions.override]` in `sheath.toml` does either, and `[tool_descriptions]` replaces a built-in tool's description; see [`docs/customizing.md`](docs/customizing.md).

`prompt_overrides=` is accepted in the same places as `behaviors=`, with the same rules: a per-call value that is not `None` replaces the default whole, a declared sub-agent role takes only its own `SubagentSpec(prompt_overrides=...)`, and a spawned sub-agent inherits its creator's.

**Limits.**
- Tool-description overrides cover the built-in tools only: `inspect_handle`, `run_python`, `read_file`, `write_file`, `edit_file`, `list_files`, `search`, `fetch_url`, `web_search`, `web_extract`, `read_document`, `publish_file` and `publish_handle`. They do not cover the delegation and messaging tools or the framework's todo tools, and per-parameter descriptions cannot be changed.
- **Prompt text never changes what code enforces.** `safe_path`, the sandbox, the egress filter and sub-agent write scopes do not read the instructions. Overriding a protective fragment can make the agent easier to manipulate by fetched content, but it cannot let the agent escape those checks.

### AG-UI and CopilotKit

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

Point your AG-UI client at this endpoint. The sheath reuses the official `agent-framework-ag-ui` converter, so **frontend/generative-UI tools** (defined in the request), **shared state** (`state_schema`/`predict_state_config`, forwarded as keyword args to `agui_stream`), **human-in-the-loop** through frontend tools, and **multi-turn history** all work — with the sheath's own progress feed overlaid as `sheath.status` `CUSTOM` events (whose value includes an `agent` key when a [sub-agent](#sub-agents) produced it). A runnable version is in [`examples/agui_server.py`](https://github.com/jspv/sheath/blob/main/examples/agui_server.py).

**Tool approvals.** A tool with `approval_mode="always_require"` pauses the run: the `RUN_FINISHED` event lists one interrupt per call, and the tool runs only after the client's next request on the same `threadId` approves it with a `resume` entry (`{"interruptId": ..., "status": "resolved", "payload": {"approved": true}}`; `editedArgs` in the payload replaces the arguments). That request must answer every pending approval, or cancel it with `"status": "cancelled"`. Only `resume` approves: a tool result never does, whatever it says, since a tool's output may come from the model or the web. (An output with a top-level `accepted` key, which the framework would take for an answer, reaches the model as `{"result": <output>}`, and the client sees it that way in later message snapshots.) A request without `resume` that ends with a new user message cancels all that is pending and goes on; the model is told so, and a later approval is refused. Any other request without `resume` ends in a `RUN_ERROR`. CopilotKit's client does not send a message while it lists a pending approval, so show the user the request, with a way to reject it. The stream also carries a `confirm_changes` tool call for clients that draw a dialog from it; a tool result for that call is not taken as an answer. Pending approvals are kept in memory with the conversation, so a restart, or closing the conversation (the idle timeout included), loses them. The same goes for a confirmation of predicted state that the user has not answered yet. Only an AG-UI client can approve: with `solve()`, `aask()` or `sheath run`, a run that calls such a tool ends there, the tool does not run, and `Result.error` says which one it was. A sub-agent can't ask for approval, over AG-UI either: its task fails, and its parent is told why.

Each request is one conversation turn: turns on the same `threadId` are serialized, and a turn counts as activity for `idle_ttl_s`. Close the event stream on client disconnect (Starlette's `StreamingResponse` does) so the conversation is released for the next turn; a stream a server never closes keeps the conversation busy, and therefore exempt from the idle TTL. Behind CopilotKit, closing the page does not stop a run: its runtime keeps the stream open until the run ends, and the thread is busy until then. The chat's Stop button does stop it. While a stream is open, sync `Conversation.add_input` raises — use `aadd_input`, which waits for the turn. The `threadId` selects the workspace, so authenticate and authorize it in your endpoint before calling `agui_stream`.

### Sub-agents

A parent can delegate to named sub-agents that run as background tasks, each with its own client, instructions, bundles and tools. sheath runs delegation with its own provider, which keeps the tool names and return strings of MAF's background-agents provider. Sub-agents you declare are a supported feature; [runtime sub-agents and messaging](#runtime-sub-agents-and-messaging-experimental), which `can_spawn` and `message_to` turn on, are still experimental.

```python
from sheath import Sheath, SubagentSpec

sheath = Sheath(subagents={
    "researcher": SubagentSpec(
        description="reads sources and writes findings to the workspace",
        instructions="You are a careful researcher. Cite what you read.",
        bundles=("files", "web"),
        model="gpt-6.1-sol",
    ),
    "skimmer": SubagentSpec(
        description="cheap first pass: counts, lists, quick lookups",
        bundles=("files", "code"),
        model="gpt-5-mini",
        max_round_trips=8,
    ),
})
result = sheath.solve("Find and compare the three most recent filings; have a sub-agent do the reading.")
```

The parent starts and collects tasks through MAF's `background_agents_*` tools (`start_task`, `wait_for_first_completion`, `continue_task`, and so on). `SubagentSpec` fields:

| Field | Notes |
|---|---|
| `description` | Required, not blank. Shown to the parent model; it is how the parent chooses between sub-agents |
| `instructions` | The sub-agent's domain prompt (like `agent_instructions`) |
| `bundles` | Capability bundles; `None` uses the parent's selection. A bundle outside the parent's selection raises `ValueError` |
| `tools` | Extra callables, `ToolFactory`s or MCP tools for this sub-agent |
| `model` | Model for a client sheath builds; `None` uses `config.model` |
| `client` | A ready client of its own, used instead of `model`; setting both raises `ValueError` |
| `max_round_trips` | Per-task tool-loop budget, an integer of at least 1 |
| `timeout_s` | Seconds of working time per task, on the same clock as `subagent_task_timeout_s` (see Limits). `None` (the default) uses that setting; a value, longer or shorter, replaces it for this sub-agent and caps the ones it spawns |
| `can_spawn` | Experimental. Give it `spawn_subagent` (see below). Needs `spawn=SpawnPolicy(...)` on the same call, or `ValueError`; with `max_depth=1` there is no level beneath it and it gets no tool |
| `message_to` | Experimental. Agents it may message besides its creator (needs a `SpawnPolicy`) |
| `write_to` | Workspace files or folders it may write besides its own folder `agents/<name>/` |

A role file (`agents/<name>.toml`) in a [profile](#profiles-configure-sheath-without-code) takes the same names. A value that cannot work is refused when the agent is created (`ValueError`, naming the sub-agent and the field), or by the profile loader.

**Clients.** Every sub-agent gets its own client: `SubagentSpec.client`, else `client_factory(spec.model or config.model)`. Pass `Sheath(client_factory=...)` to build them (Azure, Foundry, a different provider). Without a factory: if you injected no `client`, the built-in OpenAI client is built for the given model; if you did inject one and a spec has no client of its own, a `ValueError` asks for `client_factory` or `SubagentSpec(client=...)`. Sub-agents may use different models or providers from the parent. MAF's `start_task` takes only an agent name, so the parent picks a model by picking a named sub-agent: declare one per role and model and describe each well.

**What a sub-agent inherits.** `agent_kwargs` (`middleware`, `context_providers`, `default_options`, `skills` and the rest) apply to the parent only. A sub-agent gets sheath's own guards (workspace confinement, spill, status) and the tools its spec names. For a host's policy or audit middleware, pass `subagent_middleware=` (on `Sheath(...)`, the module-level `solve` or `Session.create_agent`): a callable taking a sub-agent's path (`researcher`, `lead/child`) and returning its own list of middleware. It is called once for every sub-agent, declared and spawned at any depth, so each gets fresh instances; sheath's own middleware runs first. Without it, a model could do in a sub-agent what the parent's middleware forbids, so `create_agent` warns when the parent has middleware, there are sub-agents or a spawn policy, and no `subagent_middleware`. A factory that raises or returns something other than a list or tuple raises at `create_agent` for declared roles and refuses a spawn. One per session.

**MCP tools.** Every agent, the parent and each sub-agent, needs its own MCP tool instance: the same MCP object placed in both the parent's `tools` and a spec's `tools` is attached twice. Wrap the server in `tool_factory` (see [MCP servers](#mcp-servers)) so each agent builds its own.

**Precedence.** `subagents=` is accepted by `Sheath(...)`, `aopen`, `asolve`, `solve` and the module-level `solve`. A per-call value that is not `None` replaces the `Sheath` default whole (as with `agent_instructions`); `{}` means no sub-agents.

**Limits.** `SheathConfig.subagent_max_concurrent` (default `2`) bounds sub-agents actively working at once per session; `subagent_task_timeout_s` (default `600`, `None` for no bound) bounds one task's own working time, measured from when it gets a slot; a sub-agent's `timeout_s` replaces it for that one. A task that runs past its limit fails with an error that names the setting and the number. Code that several sub-agents of one session run with `run_python` runs one script at a time, while their model calls overlap. With runtime sub-agents, an agent waiting on its own sub-agents gives up its slot and its clock pauses (see below).

**Waiting and cancelling.** A parent that tries to finish while tasks it started are still running is re-run by sheath (MAF's loop middleware, at most 10 runs; override with `loop_max_iterations` in `agent_kwargs`; a `loop_should_continue` you supply replaces sheath's loop). Any task still running when a turn ends is cancelled, and tasks are cancelled before a workspace is closed or reaped. Hosts with long sub-agent tasks should set generous parent limits: `SheathConfig.tool_loop_max_iterations` and `loop_max_iterations`, because each wait call is one model round-trip and blocks up to 300 s by default (MAF's `background_agents_wait_timeout_seconds`, also passable in `agent_kwargs`).

**Status.** A sub-agent's events carry `agent=<name>`: `started`; per tool call `running`, then `done` or `failed: <ExceptionType>`; and at the end `finished` or `failed: <ExceptionType>`. Failure events carry only the exception type, never its message, because the message can echo untrusted content; the full error reaches the parent model through the task's result.

**AG-UI.** Delegation streams as ordinary tool calls (`background_agents_start_task` and friends), and sub-agent activity streams as `sheath.status` `CUSTOM` events whose value includes `agent`. Status is delivered live, including while the parent is waiting, and the loop's re-run nudges are kept out of the chat stream. Task state lives in the conversation's workspace session, not in the per-request `AgentSession`, so `continue_task` can continue a task from an earlier request on the same thread, and task ids keep counting up across requests.

### Runtime sub-agents and messaging (experimental)

Instead of (or as well as) declaring roles up front, a host can let the agent create sub-agents itself. Pass a `SpawnPolicy` and a way to build clients; the agent then gets a `spawn_subagent` tool, plus `send_message`, `wait_for_message` and `set_message_permissions`. With no policy there are no spawn or messaging tools. The feature is experimental and the surface may change.

```python
from sheath import Sheath, SpawnPolicy

sheath = Sheath(spawn=SpawnPolicy(models=("gpt-5-mini", "gpt-6.1-sol"), default_model="gpt-5-mini"))
result = sheath.solve("Split this research into two leads, run them in parallel, and merge the answers.")
```

`SpawnPolicy(models, default_model=None, max_subagents=8, max_depth=3, max_messages=200, max_message_chars=4000)`. `spawn=` is accepted by `Session.create_agent`, `Sheath(...)`, `aopen`, `asolve`, `Sheath.solve` and the module-level `solve` (a per-call value replaces the default whole); the module-level `solve` also takes `client_factory=`. Every sub-agent gets its own client from `client_factory(model)`; the built-in OpenAI client is the default factory. `ValueError` is raised for an invalid policy, a policy without a client factory, a second different policy or factory on one session, a declared role's `message_to` without a policy or `can_spawn` without `spawn=`, and a declared name used twice on one session.

**The tool.** `spawn_subagent(name, instructions, task, model=None, tools=None, bundles=None, message_to=None, write_to=None, description="", timeout_s=None, max_round_trips=None, max_subagents=None, max_depth=None)`. `model` must be one of the policy's `models`. `tools` names the creator's own host and MCP tools, and `spawn_subagent` itself: handing it down lets the sub-agent spawn too (nesting), refused beyond `max_depth`. `bundles` default to the creator's; a bundle the creator lacks is refused, and so is `bundles=[]`. A refused call returns an `Error: ...` string naming the rule, and nothing is created.

**Limits only tighten.** Omitted values inherit. An omitted `max_subagents` is the creator's remaining allowance after counting the new sub-agent; `max_depth` is at most the creator's remaining depth minus one. `max_subagents` is a cap on the sub-agent's whole subtree, not a reservation; a spawn counts against every ancestor and the conversation total.

**Reach.** Each agent's delegation tools see only the sub-agents it spawned and the tasks it started; the top agent also sees declared roles. Status paths for nested sub-agents read `lead/child`.

**Working while sub-agents run.** Starting or spawning returns at once, so the creator can keep working. When a task finishes, a short notice (not the result) is injected into the creator's next step. A creator cannot finish its turn while tasks it started are running or finished but unread. An agent waiting on its own sub-agents gives up its concurrency slot and its task clock pauses, so `subagent_max_concurrent` counts agents actively working. When a sub-agent's run ends in any way, every task that run started and that is still running is cancelled, recursively.

**Messaging.** `send_message(to, text)` delivers `[message from <sender>] <text>` at the recipient's next step (if running) or next task (if idle), and wakes a recipient that is waiting; sending to an idle agent says so in the reply. `wait_for_message(timeout_s)` blocks until a message arrives (at once if one is already queued), for an agent whose work depends on one: at most `background_agents_wait_timeout_seconds` (300 by default) per call, with the sub-agent's slot freed and its clock paused meanwhile. Permissions: the top agent may message anyone; a creator may always message the sub-agents it created; a sub-agent may message its creator (unless denied) and the names in its `message_to`. Grants come from `spawn_subagent(message_to=...)` or `set_message_permissions(agent, allow, deny)`, only for names the granter may message itself, and are re-checked along the whole chain at send time, so a deny holds down the tree. `max_message_chars` caps one message and `max_messages` the count per conversation. Each delivered message emits `StatusEvent(tool="sheath", message="message to <recipient>", agent=<sender path>)`, with `agent=None` when the top agent sent it; the text never appears in status.

**Shared workspace.** Every sub-agent, spawned or declared, has a folder `agents/<path>/`, and writes only there (its own sub-agents' folders, which sit inside it, included) and in the paths its creator granted with `write_to`; it reads the whole workspace. A spawned sub-agent's grants must lie within what its creator may write (the top agent may grant any path, `"."` for the whole workspace); a declared role's come from the host. `write_file`, `edit_file` and `publish_handle` (which writes `outputs/<name>`) refuse a path outside that scope, checked on the resolved path, so `..` and symlinks cannot leave it; the refusal names where the agent may write. The top agent is unaffected. Within what an agent may write, `write_file` and `edit_file` still refuse to overwrite a file another agent wrote unless the caller has read its current content, and `write_file` is atomic; that guards against accidental lost updates on shared paths, not against an adversary (files written by `run_python` are not tracked, and case or Unicode aliases and hard links are not normalized).

An agent sees, beside each sub-agent it can start that has the `files` or `code` bundle or a grant, where that sub-agent may write, and is told to give full paths from the workspace root. If a role's own instructions name a file, write its path that way too: `agents/researcher/notes.md`, not `notes.md`.

**`run_python` keeps to the same scope** with the `container` sandbox: a sub-agent's code sees the workspace read-only, apart from its folder and grants, and `HOME` is `/tmp`. The `local` sandbox can't enforce this, so there withhold the `code` bundle from sub-agents whose writes must be confined. Things to know:

- A granted path that doesn't exist is made for each run, as a file if its name has a suffix and as a folder if not, and removed afterwards if still empty.
- A granted single file can be written in place but not replaced by a rename, and no file can be renamed or hard-linked between two granted paths (`shutil.move` copies instead).
- `run_python` returns an error, and runs nothing, if the folder or a grant is or goes through a symbolic link, is neither a file nor a folder, or has a colon, comma, quote, backslash or control character in its name.
- Sessions can share a root. A sub-agent's run waits until no script of another session is running there, up to `sandbox.timeout_s` plus 30 seconds, then returns an error; other sessions' runs that start after it wait in turn, until its container is set up (with Docker, until it ends). Otherwise, runs of top agents don't wait for each other. A session with the `local` sandbox takes no part in this, so don't let one share a root with sub-agents that must be confined. The lock is a file in `.sheath/locks/`, which sandboxed code can't open, so a filesystem without file locks refuses a sub-agent's run. If a host process forks during a run and is then killed, the lock stays taken until the forked child ends.
- The host's own tools (`read_file`, `list_files`, `write_file`, `edit_file`, `search`, `read_document`, `publish_file`, `publish_handle`) open each folder of a path in turn without following links. So a script of another session on the root can't lead them out of the workspace by swapping a folder for a link; at worst the tool returns an error. It can still change every file in the workspace outside the protected folders.
- When two sessions write the same newly granted file, one's output can be lost: a session removes the file it made for a grant if it finds it empty after the run, and the other may be writing it just then.
- `search` uses ripgrep, which opens folders by name, only while it can keep the scripts of all sessions on the root from running; a script that is to start then waits for it (at most 30 seconds). Otherwise it uses the slower Python scan at once: while another session's script runs, after a session's process was killed during a run (until a sub-agent's next `run_python` clears its record in `.sheath/locks/`), or on a filesystem without file locks. The two differ in some regular expressions and in a `glob` with a `/`.
- Don't put a session's root inside another session's root. A script of the outer one can swap the inner root itself, or a folder above it, for a link. That would lead the inner session's own file tools, `search` and publishing out of the workspace, and also the mounts of its containers. The conversations' own roots, `<root_dir>/.sheath/sessions/<id>`, are safe from this below a `root_dir` that is itself in use, as scripts in the `container` sandbox can't change `.sheath/`.
- Hard links made earlier are not followed up: if the top agent's code linked a file into a sub-agent's folder, the sub-agent can change that file.
- With Podman on a Mac, a run can start about 5 seconds late if a granted path was replaced or made again just before, because Podman's virtual machine takes that long to notice. For the same reason, if you find a symbolic link in a workspace and move it away by hand, wait 5 seconds before running a sub-agent there.
- A sandbox of your own (`SandboxExecutor`) must apply `delegation.write_scope()` itself. Like the `local` sandbox it takes no part in the lock, so if sessions with one share a root, ripgrep must not be on the `PATH` of the programs that open them.

**Limits to know.** A tool call running in parallel with a wait in the same run (for example `run_python` or a fetch) can run without a concurrency slot until the wait ends. MCP progress from a handed-down MCP server keeps the server's own tag rather than the sub-agent's path. `continue_task` works across AG-UI requests on one thread.

## Reference

### Tool surface

The agent gets a small, fixed set of root-confined tools (listed below; the web and document tools activate when their key/extra is present). Domain data sources are *your* tools/MCP servers, auto-handled by spill.

| Tool | Purpose |
|---|---|
| `write_file(path, content)` | Write a file (root-jailed) |
| `edit_file(path, old, new, replace_all=False)` | Replace exact text in a file; `old` must be unique unless `replace_all`. Atomic, keeps line endings and permissions, refuses the same directories as `write_file`; files up to 10 MiB |
| `read_file(path, start_line=1, limit=2000, line_numbers=False)` | Bounded, paginated text; `start_line` is 1-based, the same numbering as `search` hits; `line_numbers` prefixes each line with its number. Refuses sheath's own state (`.sheath/`) and [altered handle files](#security-and-confinement) |
| `list_files(path=".", pattern=None)` | Recursive file listing, optionally filtered by a glob (`**/*.csv`) |
| `search(pattern, …, context=0, output="hits")` | ripgrep over files/handles, with a Python-regex fallback (run in a bounded child process), also used while another session's script runs in the root. Searches what `list_files` lists: hidden and `.gitignore`d paths included (a `.git/` directory too), the root's `.sheath/` never. Hits give a 1-based `line`; `context` (max 10) adds `before`/`after` neighbouring lines; `output="files"` or `"count"` returns matching files or per-file matching-line counts instead. A file with matches that is an altered handle file, or could not be checked, is listed first as `{file, error}` without them |
| `run_python(code=None, path=None, args=[])` | Run a script in the sandbox → `{stdout, stderr, result, error, exit_code, new_handles, killed_by, published}`. An emitted result whose JSON exceeds `spill_threshold_bytes` comes back as `{"spilled": true, "note": …, "handle": {…}}` and is stored as a handle, and so is [long output](#large-results-and-handles) |
| `fetch_url(url)` | Fetch a URL → typed handle; HTML is cleaned to Markdown (trafilatura) |
| `inspect_handle(id, rows=20, stats=False)` | Deeper on-demand look at a handle: up to 100 preview lines / head rows, read raw and bounded (JSON is not pretty-printed); `stats=True` adds per-column min/max/null_count for dataframes from the parquet footer (min/max are null when any non-empty row group lacks them); a first row group over 16 MiB yields no head rows (`head_omitted`), and a file that cannot be read safely yields an `error` |
| `web_search(query, max_results=5)` | Tavily web search (needs `TAVILY_API_KEY`) |
| `web_extract(url)` | Tavily clean-content extraction (needs `TAVILY_API_KEY`) |
| `read_document(source)` | A workspace path or URL → clean markdown handle (tables preserved) via Docling; needs the `docling` extra. A URL download over `FetchConfig.max_bytes` is refused, not truncated; a workspace path is copied privately and capped at `SheathConfig.max_input_bytes` |
| `publish_file(path, name=None, description=None)` | Deliver a workspace file to the host (`deliver` bundle; only with `on_publish`) |
| `publish_handle(handle_id, format=None, name=None)` | Deliver a handle as csv/xlsx/parquet/json (`deliver` bundle; only with `on_publish`) |
| `todos_add`, `todos_complete`, `todos_remove`, `todos_get_remaining`, `todos_get_all` | The agent's todo list (`behaviors=Behaviors(todos=True)` only; see [Planning, todos and verification](#planning-todos-and-verification)) |

### Security and confinement

Every session has one **root directory**; everything — handles, agent-written scripts, reads/writes, the sandbox `cwd` — lives under it.

- **Layer 1 — Tool path-jail (guaranteed).** All model-supplied paths route through one chokepoint, `safe_path(root, p)`, which resolves symlinks *before* checking and rejects any path outside the root (blocks `..`, absolute paths, symlink escapes). It's the most heavily tested code in the project. The checked path is then opened folder by folder without following links, so a script of another session on the same root can't change where it leads. Two limits: a root must not lie inside another session's root, and scripts in the `local` tier are not confined at all (see [Runtime sub-agents](#runtime-sub-agents-and-messaging-experimental)).
- **Layer 2 — Executed code.** `run_python` runs in the **container** tier by default: a hardened Podman/Docker container (network off, read-only root filesystem, dropped capabilities, your own uid rather than the container's root, memory/cpu/pid limits) — see [Sandbox tiers](#sandbox-tiers). If no usable container runtime is present, building the sandbox is a hard error (`SandboxRuntimeUnavailable`) that names the `local` opt-out; it never falls back silently. **The `local` tier is not a security boundary**: the code runs as the host user, with that user's file and network access, in a scrubbed-env subprocess with `resource` rlimits and a wall-clock timeout. Use it only when you have chosen that deliberately. A host that must not be able to opt out sets `SandboxConfig.require_isolation=True`, which refuses the local tier however it was selected — see [Sandbox tiers](#sandbox-tiers).
- **Workspace trust zones.** The session root is bind-mounted into the sandbox, so the harness never trusts what it finds directly under it. Four directories are owned by the harness and mounted **read-only** into the container: `handles/` (handle files), `inputs/` (uploads), `.scripts/` (inline scripts) and `.sheath/` (the manifest, the [session transcript](#session-transcript), scratch files and per-run exchange directories). Sandboxed code can neither write inside them nor replace them, and `write_file` and `edit_file` refuse paths that resolve into them. Sandboxed code can read all four, the transcript included, apart from `.sheath/locks/`, the locks sessions on one root share; `read_file` and `search` leave `.sheath/` out, also through a hard link. Each run gets one writable exchange directory (`/sheath-run`): `save()`, `emit()` and `publish()` write there, and the harness reads it back by fixed file name with no-follow, regular-file-only, size-capped opens, then **moves** saved payloads into `handles/` itself. Nothing sandboxed code wrote is ever followed: a `publish()` request's path is joined to the root lexically and then opened component by component, refusing any link, and the harness's own `outputs/`, `.sheath/tmp/` and `.sheath/runs/` are required to be real directories (a link planted at `outputs/` is replaced by a real directory, never written through). Before and after every run the harness checks that the four directories, `.sheath/tmp/` and `.sheath/runs/` are still real directories and raises `WorkspaceTamperedError` otherwise.
- **Orphan quarantine.** If a container-tier run times out and the runtime cannot confirm the container was removed, it may still be writing in the root. The session is then quarantined: every later `run_python` call and every file tool (`read_file`, `write_file`, `edit_file`, `list_files`, `search`, `publish_file`, `publish_handle`, `read_document` on a workspace path, `add_input`) first retries `<runtime> rm -f <that exact container>` and, until the runtime confirms it is gone, refuses with `SandboxQuarantinedError` (the publish and document tools return it as an `error`) without touching the root. Only the recorded container names are ever removed. Closing or reaping a quarantined workspace removes what it can but may leave directories the sandboxed code made unreadable (`chmod 000`); the warning names the workspace and the container, and once the container is removed the leftover workspace directory can be deleted.
- **Bounded search fallback.** Without ripgrep, `search` scans in a separate Python process that is killed after 30 s (like the ripgrep path), so a catastrophic model-supplied regex cannot freeze the host process.
- **Layer 3 — Egress.** The model chooses the URLs the harness fetches, so egress is filtered. `fetch_url` and `read_document(url)` deny loopback, private, link-local, reserved, multicast and unspecified addresses by default, plus `100.64.0.0/10` (RFC 6598 carrier-grade NAT), which no standard `ipaddress` flag reports as private and so is denied explicitly. The harness follows redirects itself (`follow_redirects=False` is forced on every request), so **every hop is re-validated**, including its scheme against `FetchConfig.allowed_schemes`. Bodies are streamed: reading stops at the byte limit, a model-supplied `max_bytes` is clamped to `FetchConfig.max_bytes_ceiling`, and the whole fetch is bounded by `FetchConfig.total_timeout_s`. `read_document` downloads through the same guard and hands Docling a local path, never a URL, so Docling cannot follow its own redirects outside policy. To reach an internal data source, name it in `FetchConfig.allow_private_hosts` (hostnames or CIDRs).
  - **Cloud metadata endpoints are denied unconditionally and cannot be allowlisted.** `allow_private_hosts` cannot open them, by design: `169.254.169.254`, `169.254.170.2`, `168.63.129.16`, `100.100.100.200`, `192.0.0.192` and `fd00:ec2::254`. Note `168.63.129.16` (Azure's wireserver) is a *public* address that nothing else would block; Azure users should expect it to be refused.
  - Known residual: the total deadline is enforced by a watchdog that shuts down the connections opened during the call; on expiry `guarded_fetch` raises `FetchDeadlineExceeded` (an `httpx.HTTPError`). It does **not** bound DNS resolution inside `validate_url`, and the TCP/TLS connect is bounded only by the client's per-phase timeout (`FetchConfig.timeout_s`).
  - Known residual: the host is resolved for validation and then resolved again by the HTTP client, so a DNS-rebinding race is not closed (IP pinning is on the [roadmap](https://github.com/jspv/sheath/blob/main/docs/ROADMAP.md)). `web_search` / `web_extract` call a fixed Tavily endpoint and are not filtered; an MCP server you install makes its own network calls, which the harness cannot filter.
- **Handle integrity.** Metadata the model sees for a handle (schema, row count, preview) is derived by the harness from the bytes on disk **when the handle is created**, never reported by the sandboxed code that wrote them — and it is re-derived, not believed, when a manifest is rehydrated onto a root that outlived its process. The handle **record** is immutable: reusing an existing id is refused and reported. In the container tier the handle **bytes** are immutable too, because `handles/` is a read-only mount. As defence in depth (and as the only tamper signal in the `local` tier), a content digest is recorded when the metadata is derived and checked whenever the harness reads the handle; a mismatch raises `HandleTamperedError`. The tools that take a path check too: `read_file`, `read_document` and `edit_file` refuse a handle file that changed, and `search` reports it with an `error` in place of its matches. Code in `run_python` reads files without this check. The digest (sha256, version-tagged) covers the file's length, its first 64 KiB and its last 64 KiB: a file up to 128 KiB is covered whole, and a change in the middle of a larger one that keeps its length is not noticed. Handle ids chosen by sandboxed code must match `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`. The parent↔sandbox exchange is bounded (1 MiB emit payload, 8 MiB control file, 256 handle records per run, refused ones included, and about 30 s to check them; see the configuration table).
- **Bounded results and reads.** Every built-in tool result has a ceiling: `run_python` keeps the head and tail of `stdout`/`stderr` (`SandboxConfig.max_output_bytes` each) and stores the whole of a longer stream, and a large emitted result, as a handle; `inspect_handle`, `read_file`, `edit_file`, `list_files` and `search` cap what they return. The harness reads sandbox-written and fetched data with bounded memory: files are streamed, only regular files are opened (a FIFO cannot block it), sheath's tools never load a whole dataframe handle in the host process (previews read one record batch, `inspect_handle(stats=True)` reads footer statistics, and `publish_handle` converts inside the sandbox; only your own `store.get()` loads one), and HTTP bodies are streamed up to the byte limit under a total deadline. Document inputs are bounded too: a `read_document` URL download is capped at `FetchConfig.max_bytes` and refused, not truncated, when larger, and a workspace path is copied privately and capped at `SheathConfig.max_input_bytes`. A dataframe whose first row group exceeds 16 MiB gets no head rows or preview (`head_omitted` / "preview omitted"), because Arrow would decode the whole group.
- **Parquet files from the sandbox.** A malformed Parquet file can crash the library that reads it, so the host opens a file sandboxed code wrote only after a separate reader process has. That process has 10 s and 1 GiB per file for a preview or `inspect_handle`, more for [`get()`](#large-results-and-handles). A file that crashes it or exceeds a limit is refused, and the host carries on. The process starts on first use and stops after 30 idle seconds or when the session closes. Each open store (one per session or conversation) has its own, which holds about 100 to 120 MiB of memory after small files, more after wide or large ones, and is stopped at once if it still holds over 384 MiB. It can import only the standard library and the copies of pandas, pyarrow and their requirements that the host has loaded. If a script could change those, sheath or Python itself, the process does not start: dataframes from scripts are not kept, `get()` of a dataframe raises, and one log warning says to move `root_dir`. That is so when the workspace holds the environment they are installed in (possible only with `allow_importable_root`), a link on the way to one of them, or a hard link to the host's code (see the next item).
  - **When it looks.** A session looks for all this when it opens and again whenever the process starts. It looks into every folder, however deep. Opening a session waits for the search, and `aopen` blocks the event loop meanwhile: about 0.04 s for 20,000 files, and at most about 10 s for a huge or hostile workspace, each time it is opened.
  - **If the search takes over 10 s or fails,** the process does not start either, though the session opens. It fails for example when a script closed a folder or, in a tree over 64 levels deep, moved or removed one that was still being searched.
  - **How long a refusal holds.** If the session opened, it holds for that workspace until the program ends, even if the link is gone, as a script may have used it by then. If the search failed for a reason that has nothing to do with the workspace, such as too many open files, it holds only for the session, and only if the workspace had not passed before.
- **Hard links to the host's code.** A hard link is the same file under a second name, so a script that writes to it changes what the host runs next. A session therefore does not open on a workspace with a hard link to the Python program itself or to a file of sheath or of the packages above (pandas, pyarrow and their requirements): a one-shot run, a `Session` or a conversation raises `UnsafeRootError`, which names the package and the file in the workspace. Such a link can come from a virtual environment inside the workspace, if the installer linked it and the host's environment to one cache. Some installers do that, such as `uv` on many Linux disks (those without copy-on-write), but `uv` does not by default on a Mac.
  - **The fix.** Use another `root_dir`, or make the installer copy. For `uv`, set `link-mode = "copy"` under `[tool.uv]` in `pyproject.toml`, or as a line in `~/.config/uv/uv.toml` for all projects (`UV_LINK_MODE=copy` does it for one command). An environment that exists then has to be reinstalled once, as a plain `uv sync` or `uv pip install` keeps the links: run `uv sync --reinstall`, or, if it was made with `uv venv` and `uv pip`, `uv pip install --reinstall` with all its packages (for example `-r` and a file made by `uv pip freeze`). The program need not be restarted then, unless a session was open on that workspace before: dataframes from scripts are not kept until it is.
  - **The override.** To accept the risk set `allow_importable_root=True`: the session opens, and dataframes from scripts are not kept.
  - **Not detected.** **Hard links to Python's standard library and to the host's other libraries are not looked for**, so keep virtual environments out of the workspace, or install them with copies. A search that fails does not keep a session from opening. **A hard link inside a folder that sheath can't open is therefore not reported:** the session opens, without dataframes from scripts, and the log warning says that the folder may hide one. Also not noticed: a change that a script made in an earlier run of the program, through another workspace, or in such a session; a hard link that a script of another session on the root moves about during the search; and, if the host itself runs in a container, one made there to a file that comes from the container's image: the file system may show the two as different files.
- **Residual risks.** The Parquet reader process contains crashes and memory use but is not a sandbox: it runs as the host user, so a file that exploits a bug in the library to run code would have that user's access; and `store.get()` loads the file in the host itself after the trial load. Container-tier disk use is unbounded (`max_file_size_mb` applies to the `local` tier only). DNS rebinding between validation and connect is not closed, and the fetch deadline does not cover DNS resolution (see Layer 3). The `local` tier provides none of the guarantees in this section.
- **The content screen** ([opt-in](#content-screen)) scans untrusted tool results for planted instructions. It is a filter that guesses, not a security boundary, and none of the guarantees in this section rests on it.
- **The transcript** records content by default and redacts secrets on a best-effort basis only; see [Session transcript](#session-transcript).
- **Model-provider storage.** The built-in OpenAI client stores conversations at OpenAI by default. Because this agent sends fetched web pages, documents and workspace data to the model, `create_agent` sends `store=False`, so conversation history is kept in-process and OpenAI is asked not to retain it for later retrieval. That is a request to the provider, not a guarantee of zero retention: the provider's own logging and your account's data controls still apply, and the content is still sent to the model. Opt back in per agent with `default_options={"store": True}`. Connectors without the option are not sent it: clients from `agent_framework_anthropic` (including your subclasses of them) are exempt automatically, because that connector forwards every option to its SDK, which rejects `store`. For any other connector that lacks it, pass `default_options={"store": None}`, which removes the key; it survives the merge across `Sheath(...)`, `aopen(...)` and `solve`/`asolve`.
- **Sub-agents.** A sub-agent can do nothing the parent could not: it gets a workspace-confined session of the parent's (same root, `safe_path`, sandbox tier, egress guard and spill), a bundle selection limited to the parent's, and the tools its spec names, and it cannot start tasks of its own unless the host's `SpawnPolicy` is on and the creator handed it `spawn_subagent` (see [Runtime sub-agents](#runtime-sub-agents-and-messaging-experimental)); then it may spawn only within the policy's models, depth and count limits, with bundles and tools no wider than its creator's. Agents share the workspace, so treat messages and files from other agents as data. Residual risk: a sub-agent's report is model text that the parent reads, so it is treated as data, like fetched content; it can be wrong or carry injected instructions.
- **Tool isolation.** Wrap stateful tools such as MCP servers in `tool_factory` so each conversation gets its own instance (see [MCP servers](#mcp-servers)).

> The **container tier** is the default and provides real isolation. Select `local` explicitly with `SheathConfig.sandbox.backend = "local"` (or `SHEATH_SANDBOX_BACKEND=local`) to opt out; both sit behind the same `SandboxExecutor` interface.

### Sandbox tiers

`run_python` executes model-authored code; two backends are chosen by `SheathConfig.sandbox.backend`. **`container` is the default**; `local` is an explicit opt-out.

- **`container`** (default) — runs the code in a hardened OCI container (Podman preferred, Docker supported; auto-detected). Network **off by default**, read-only root filesystem, `--cap-drop ALL`, and memory/cpu/pid limits. The code runs with the uid and gid of the user who started sheath, so it is non-root only if that user is. The session root is bind-mounted to `/workspace` (read-only for a [sub-agent](#runtime-sub-agents-and-messaging-experimental), apart from where it may write) with `handles/`, `inputs/`, `.scripts/` and `.sheath/` overlaid read-only, plus one writable per-run exchange directory at `/sheath-run`; a script that writes into `handles/` directly gets a read-only error — use `save(id, obj)`. If no usable runtime is found (a binary on `PATH` is not enough — the check probes liveness with `<runtime> info`), building the sandbox raises `SandboxRuntimeUnavailable`, with a message naming the `local` opt-out.
- **`local`** (explicit opt-out) — a scrubbed-env subprocess with `resource` rlimits, a wall-clock timeout, and the path-jail. When a run ends (normally or by timeout) the harness kills the child's whole process group, so background processes a script starts do not outlive the run. Fast, no dependencies, but **no isolation**: the code runs as the host user and can read or write anything that user can, and use the network. Selecting it emits `NoSandboxIsolationWarning`; filter it with `warnings.filterwarnings("ignore", category=sheath.NoSandboxIsolationWarning)` once you have decided deliberately (CI, tests).

```python
from sheath import Sheath, SheathConfig
from sheath.config import SandboxConfig

cfg = SheathConfig(sandbox=SandboxConfig(
    backend="container",           # the default; "local" opts out of isolation
    network=False,                 # opt-in with True if sandbox code must reach the network
    pip_packages=("rich",),        # provisioned into a mounted layer (network only during provisioning)
))
Sheath(cfg).solve("…")
```

**Requiring isolation.** The container tier is already the default, so `require_isolation=True` is the stricter assertion on top of it: it refuses the local tier *however it was selected* — an explicit `backend="local"`, or `SHEATH_SANDBOX_BACKEND=local` in the environment — with `SandboxRuntimeUnavailable` at `Session.create`, not on first use. A missing runtime or image raises; sheath never falls back to the local tier. Set it on any host where no deployment mistake may quietly turn isolation off.

**Image readiness.** Runtime liveness and image readiness are different questions. Selecting the container tier probes the runtime with `<runtime> info` and raises `SandboxRuntimeUnavailable` if it is absent or not responding; whether the *image* is built is checked separately. By default the image (Python + `preinstalled` libraries) and any `pip_packages` layer are **built on first use** and cached — which, with `container` as the default backend, is what an out-of-the-box run does. `build_on_demand` controls this; its default (`None`) means "build unless `require_isolation`", so a host that demands isolation is also required to pre-build rather than discover a build on the first request. With builds disabled, a missing image makes `run_python` fail immediately with `SandboxImageMissing`, naming the exact command to run. Builds that do run are bounded by `build_timeout_s` (`SandboxImageError` on expiry); it is one
budget for the image build and the pip layer together. A timed-out pip-layer container is
removed, but a timed-out image build may finish in the runtime's background. Pre-build exactly what a host will ask for, and gate startup on a non-mutating preflight:

```bash
sheath-build-sandbox --preinstalled pandas pyarrow numpy httpx --pip rich   # build image + layer
sheath-build-sandbox --pip rich --check                                    # report only; exit 1 on problems
```

```python
from sheath import sandbox_preflight
from sheath.config import SandboxConfig

cfg = SandboxConfig(backend="container", require_isolation=True)   # build_on_demand -> False
report = sandbox_preflight(cfg)        # never builds; `image inspect` is time-bounded
if not report.ok:
    raise RuntimeError("; ".join(report.problems))
```

Notes: on macOS the runtime runs in a Linux VM, so the session root must sit under a VM-shared path (the default root is under the current directory, so run from somewhere inside your home directory, or set `root_dir`); the container tier does not enforce `max_file_size_mb` (memory/pid/cpu/network are enforced instead). The explicit `network=True` option exposes the container to the network; the egress guard applies to the harness's own fetches, not to code running in the sandbox.

### Configuration

`SheathConfig` (see `sheath/config.py`) is a plain dataclass:

| Field | Default | Notes |
|---|---|---|
| `model` | `"gpt-6.1-sol"` | Used only by the built-in OpenAI client; ignored when you inject a `client` |
| `spill_threshold_bytes` | `8192` | A tool return whose text is larger than this becomes a handle. See [Large results and handles](#large-results-and-handles) |
| `max_spill_bytes` | `100 MiB` | A tool return larger than this is not stored: the model gets an error and the host a warning. Also caps each saved `stdout` / `stderr` stream, which is cut to it; `0` saves none |
| `max_context_window_tokens` | `128_000` | Fed to MAF compaction; the input budget is this minus `max_output_tokens` |
| `max_output_tokens` | `4096` | |
| `keep_last_tool_call_groups` | `4` | Compaction: past 50% of the input budget, tool-call groups older than the newest N are collapsed to summaries; past 80%, the oldest groups are dropped, never the first user message (the task) |
| `tool_loop_max_iterations` | `None` | Model round-trips per turn before the loop stops; `None` keeps the client's setting (MAF default 40). Applied to the chat client |
| `tool_loop_max_consecutive_errors` | `None` | Tool errors in a row before the loop stops; `None` keeps the client's setting (MAF default 3). Applied to the chat client |
| `transcript` | `"full"` | What the [session transcript](#session-transcript) records: `"full"`, `"metadata"` or `"off"` |
| `root_dir` | `None` | `None` → a fresh one-shot dir `./.sheath/runs/run-XXXXXXXX`; continuous conversations use `./.sheath/sessions/<id>`. When set, a one-shot run works in that folder itself and conversations in `<root_dir>/.sheath/sessions/<id>`. Some folders are refused: see `allow_importable_root` |
| `allow_importable_root` | `False` | A one-shot run or `Session` whose `root_dir` holds code this Python program loads (a folder it imports from, its environment, its own package) raises `UnsafeRootError`, because what the model writes there could run outside the sandbox. So does any workspace, a conversation's too, with a hard link to the Python program itself or a file of sheath or of a package that reads dataframes. `True` accepts both risks; with such a link, dataframes from scripts are still not kept. See [Security and confinement](#security-and-confinement) |
| `idle_ttl_s` | `None` | Continuous-session idle TTL; `None` → never expire |
| `keep_conversation_workspaces` | `False` | Leave a continuous conversation's workspace on disk when it closes or expires; `aopen(..., keep=)` overrides it per conversation |
| `max_publish_bytes` | `100 MiB` | Largest file `publish_file` / `publish()` will deliver |
| `max_input_bytes` | `100 MiB` | Largest upload `add_input` will accept |
| `max_input_tree_files` | `50_000` | Most files `add_input_tree` will stage |
| `max_input_tree_bytes` | `1 GiB` | Most bytes `add_input_tree` will stage; counted during the copy |
| `sandbox` | `SandboxConfig()` | `backend` (`container` by default; `local` = no isolation), `container_runtime`, timeout, limits, network, `pip_packages`, preinstalled libs, `require_isolation` (`False` — refuses a non-container backend however it was selected), `build_on_demand` (`None` → build unless isolation is required), `build_timeout_s` (`900`). **`max_file_size_mb` is enforced by the `local` tier only** — under the default `container` backend it has no effect (memory/cpu/pid limits and the network setting apply instead) |
| `fetch` | `FetchConfig()` | `max_bytes`, timeout, allowed URL schemes |
| `sandbox.max_output_bytes` | `10000` | Bytes of `stdout` and of `stderr` shown from a `run_python` call (first and last halves; the gap is reported). A longer stream is also saved whole as a handle, up to `max_spill_bytes` |
| `fetch.total_timeout_s` | `120` | Wall-clock bound on one fetch, all redirect hops included |
| `fetch.max_bytes_ceiling` | `100 MB` | Upper bound on the per-call `max_bytes` the model may pass to `fetch_url` |
| `fetch.allow_private_hosts` | `()` | Hostnames or CIDRs exempted from the internal-address denylist, for internal data sources. Cloud metadata endpoints cannot be allowlisted |
| `fetch.trusted_hosts` | `()` | Exact hostnames whose pages, on any port and path, the [content screen](#content-screen) does not scan if they come over `https`. Not the same as `allow_private_hosts`: it does not let a fetch reach a host |
| `fetch.max_redirects` | `5` | Redirect hops followed (each re-validated); more raises an error |
| `max_emit_bytes` | `1 MiB` | Cap on a sandbox emit payload, checked before parsing |
| `max_control_bytes` | `8 MiB` | Read cap on the sandbox's new-handles control file |
| `max_new_handles` | `256` | Handle records processed per `run_python` call, refused ones included |
| `subagent_max_concurrent` | `2` | Sub-agents actively working at once per session; the rest queue. An agent waiting on its own sub-agents gives up its slot |
| `subagent_task_timeout_s` | `600.0` | Bound on each sub-agent task's own working time, from when it gets a slot, unless the sub-agent sets its own `timeout_s`; time spent waiting on its own sub-agents is excluded. `None` = no bound |
| `behaviors=` (not a config field) | `None` | `Behaviors(plan=False, todos=False, verify=False)`; on `Sheath(...)`, `aopen`, `solve`, `asolve` and `create_agent`. See [Planning, todos and verification](#planning-todos-and-verification) |
| `prompt_overrides=` (not a config field) | `None` | `PromptOverrides(fragments=..., tool_descriptions=...)`; same places. See [Customizing sheath's instructions](#customizing-sheaths-instructions) |
| `spawn=` (not a config field) | `None` | `SpawnPolicy(models, default_model, max_subagents=8, max_depth=3, max_messages=200, max_message_chars=4000)`; none means no spawn or messaging tools |
| `transcript_redact=` (not a config field) | `None` | A function applied to every string the transcript records; on `Sheath(...)`, `Sheath.from_profile` and `Session.create`. See [Session transcript](#session-transcript) |
| `screen` | `ScreenConfig()` | The [content screen](#content-screen), off by default: `enabled`, `on_flag` (`"annotate"` or `"withhold"`), `on_error` (`"withhold"` or `"pass"`), `scan_whole_bytes` (`32768`), `timeout_s` (`5.0`), `trusted_tools`, `trusted_mcp_tools`, `trust_inputs`. See [the settings](docs/content-screen.md#4-settings) |
| `trust_rules=`, `screen=` (not config fields) | `None` | Functions that decide per call whether a tool's result is trusted, and what scans the rest (`None`: the local classifier); on `Sheath(...)`, `sheath.solve` and `Session.create`. See [Content screen](#content-screen) |
| `search` | `SearchConfig()` | Tavily provider, key, `max_results` |
| `documents` | `DocumentConfig()` | Docling ingestion: `ocr` (off by default) |

**`SHEATH_SANDBOX_BACKEND`.** An environment variable that overrides the default of `SandboxConfig.backend`. It selects the **tier** (`container` or `local`), *not* the container runtime — use `SandboxConfig.container_runtime` to choose podman or docker. Setting it to `local` opts out of isolation; that is intended for CI and test environments that have made the choice deliberately. An explicit `SandboxConfig(backend=...)` always wins over the variable. Any value other than exactly `local` or `container` is an error (`ValueError`), not a silent fallback.

## Development

```bash
uv sync --extra agui --extra docling --extra screen   # the extras the full suite exercises
uv run pytest                          # full suite — no network or API keys required
uv run ruff check .
```

With every extra installed, a few tests still skip: the three `search` tests that exercise ripgrep skip when `rg` is not on `PATH`, and the container-tier tests skip when no container runtime is usable. Without the `agui` extra the AG-UI tests skip too, and without `screen` some tests of the content screen.

CI (`.github/workflows/tests.yml`) runs lint and the suite, split into four parallel parts, on every push and pull request. It also runs the checks below that need no API key (the newest packages, the MCP test server, `run.sh` and `browser.sh scripted`) and the container-tier tests with Docker; the suite's own jobs run those with Podman. Publishing requires all of it. [`docs/RELEASING.md`](docs/RELEASING.md) lists what CI can't cover and has to be run by hand before a release.

**The newest packages.** `uv.lock` pins what the suite runs with, but a new install gets the newest versions that `pyproject.toml` allows. This runs the suite with those, in a temporary environment; it needs the network to install them, and takes `SHEATH_TEST_PART` and pytest arguments:

```bash
bash scripts/test-newest.sh
```

**The official MCP test server.** `tests/test_mcp_everything.py` runs sheath against `@modelcontextprotocol/server-everything`, over stdio and streamable HTTP, with a scripted model. It needs Node 24 or later; without the server installed the tests skip, and `SHEATH_REQUIRE_INTEGRATION=1` makes them fail instead:

```bash
(cd tests/integration/mcp && npm ci --ignore-scripts)
uv run pytest tests/test_mcp_everything.py
```

**The CopilotKit example** has an end-to-end test that drives its built frontend with CopilotKit's own client and a scripted model. It needs Node and npm and installs packages from the public registry, but costs nothing. Run it with the versions in the example's `package-lock.json` and with the newest ones:

```bash
bash tests/integration/copilotkit/run.sh locked
bash tests/integration/copilotkit/run.sh latest
```

`browser.sh`, beside it, uses the example's page in a headless browser (Playwright's, which it downloads), approval prompt included. Run `live` before a release:

```bash
bash tests/integration/copilotkit/browser.sh scripted   # a scripted model; add `latest` for the newest versions
bash tests/integration/copilotkit/browser.sh live       # the real model: costs money, needs OPENAI_API_KEY and a container runtime
```

Testing is a first-class principle: **tests are written before implementation for every unit** (TDD). The fast suite runs deterministically against a stub chat client (no API cost); live tests are opt-in and gated by environment variables. `safe_path` and the spill logic are held to the highest bar.

**Live tests** run against real services and are skipped unless you opt in:

| Variable | Needs | Cost |
|---|---|---|
| `SHEATH_LIVE=1` | `OPENAI_API_KEY` (and `TAVILY_API_KEY` for the web test) in `.env` | paid model calls |
| `SHEATH_LIVE_AGUI=1` | the `agui` extra and `OPENAI_API_KEY` | paid model calls |
| `SHEATH_LIVE_DOCLING=1` | the `docling` extra (models download on first use) | local, no API cost |
| `SHEATH_LIVE_SCREEN=1` | the `screen` extra and `sheath-prefetch-screen` | local, no API cost |

```bash
SHEATH_LIVE=1 SHEATH_LIVE_AGUI=1 SHEATH_LIVE_DOCLING=1 SHEATH_LIVE_SCREEN=1 uv run pytest
```

Live tests that run code (`run_python`) use the default container sandbox, so they also need a usable container runtime.

**Evals** run the agent on 10 find-and-analyze tasks (some fetch live web pages, so answers vary) and write each task's final answer, any error, the tools used and the status events as JSON. They do not grade the answers, so read them. `SHEATH_EVAL_MODEL` picks the model (default: the shipped default) and `SHEATH_EVAL_OUT` picks where `results/` and `runs/` go, so runs for different models do not overwrite each other:

```bash
SHEATH_EVAL_MODEL=gpt-5-mini SHEATH_EVAL_OUT=/tmp/evals/gpt-5-mini uv run python evals/run_evals.py [task_id ...]
```

Design specs and phased implementation plans for each feature live under [`docs/superpowers/`](https://github.com/jspv/sheath/tree/main/docs/superpowers).

## Project layout

```
sheath/
  config.py      SheathConfig / SandboxConfig / FetchConfig / SearchConfig / DocumentConfig / ScreenConfig
  paths.py       safe_path() — the single security chokepoint
  workspace.py   trust zones: protected dirs, per-run exchange dir, bounded no-follow reads
  procio.py      child-process runner with bounded output capture
  handles.py     Handle + HandleStore (json / text / dataframe / binary persistence)
  parquet_worker.py  separate process that opens Parquet files sandboxed code wrote
  sandbox.py     SandboxExecutor protocol + LocalSubprocessSandbox
  sandbox_container.py  hardened OCI-container backend (podman/docker)
  root_lock.py   lock and container records shared by sessions on one root
  container_runtime.py  runtime detection, image build, package layer
  session.py     Session — root dir + store + sandbox for one run
  conversation.py  persistent multi-turn Conversation (workspace + MAF AgentSession)
  manager.py       SessionManager: continuous-session registry + lazy TTL
  spill.py       large tool & MCP returns of any type → handles (MAF result_parser)
  transcript.py  the session transcript: events, redaction, the middleware that records runs
  status.py      StatusEvent / StatusBus: the live status feed
  mcp_status.py  MCP server logging + progress notifications → status events
  publish.py     publishing workspace files to the host: types and parent-side validation
  agui.py        AG-UI event stream (status overlay over agent-framework-ag-ui)
  bundles.py     capability bundles (code / files / web) + their instructions
  egress.py      egress policy: internal-address denylist + redirect re-validation
  trust.py       trust labels: which tool results are trusted, and the workspace's mark
  screen.py      the content screen: scans untrusted results, adds the notice or withholds
  screen_local.py, screen_judge.py  what scans: the local classifier, a hosted model
  testing.py     StubChatClient: a deterministic chat client for tests (no API)
  tools/         the agent's tools (files, search, fetch, code, inspect, web, documents, deliver);
                 registry.py wraps the Session-bound implementations as agent-ready callables
  runtime/       in-sandbox helpers (load/save/emit/publish), the type converter the host shares,
                 the script runner and the Containerfile
  prompts.py     named instruction fragments (FRAGMENTS) and PromptOverrides
  behaviors.py   opt-in plan / todos / verify
  profiles.py    load_profile(): a profile folder -> a checked, frozen Profile (offline)
  profile_*.py   profile key tables, tools/MCP, roles, overrides, JSON Schema, build, tests
  lock*.py       sheath.lock: the lock format and comparison, its capture, the run-time check
  templates/profile/  what `sheath init` writes
  api.py         Sheath / solve() / Result / Sheath.from_profile
  cli.py         thin streaming CLI, plus init / validate / run / test / lock / schema
docs/customizing.md  the customization guide (profiles)
docs/content-screen.md  the content screen in full
docs/superpowers/  design specs + phased implementation plans
examples/          runnable samples (minimal AG-UI server; full CopilotKit + MCP app; content screen; profiles/)
evals/             10-task eval harness for comparing models (see Development); the content screen's measurement
tests/             mirror of the package (unit + integration + security tests)
```

## Roadmap

**Implemented:** foundation (handles, sandbox, path-jail); the agent loop + tool surface; the `Sheath`/`solve()` API + CLI; web research (Tavily search/extract, Markdown fetch); **document ingestion** (`read_document` via Docling — PDF/spreadsheet → Markdown with tables); **live status updates** (built-in, developer, and MCP tools → an `on_status` feed / `--verbose`); an **AG-UI / CopilotKit** integration (`Sheath.agui_stream`); a **container sandbox tier** (hardened Podman/Docker isolation behind `SandboxExecutor`); a **session lifecycle** model (ephemeral one-shot `solve`; persistent continuous `aopen`/`aask`/`aclose` with optional idle TTL); **handles for every result type**, incomplete-run detection and the **session transcript**; the opt-in **content screen**; and **agent profiles** (named instruction fragments with overrides, opt-in plan/todos/verify, a version-controlled profile folder with `sheath init` / `validate` / `run` / `schema` and `Sheath.from_profile`, the **profile lock**: `sheath lock` and a drift check on every run, and **profile tests**: `sheath test`).

The **security-hardening phase** (zero-trust handle metadata, container-by-default, egress guard, per-conversation tools) and the **workspace trust zones** work (read-only harness state in the sandbox, per-run exchange directory, bounded tool results and reads) are delivered; see [`docs/ROADMAP.md`](https://github.com/jspv/sheath/blob/main/docs/ROADMAP.md) for residuals.

**Planned** (documented under [`docs/superpowers/`](https://github.com/jspv/sheath/tree/main/docs/superpowers)):

- **Micro-VM sandbox tier** — gVisor / Firecracker, behind the same `SandboxExecutor` interface.
- **MAF skills + memory providers** (v1.1) and a MAF Workflow durability / HITL outer shell.

**Out of scope for now:** headless-browser/JS rendering, a full search-provider abstraction, and alternative document backends.
