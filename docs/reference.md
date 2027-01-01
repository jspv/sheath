# Reference

Installation options, the command line, the tools the agent gets, and every setting.

## Installation

```bash
pip install sheath                # or: uv add sheath
pip install "sheath[agui]"        # + chat interfaces over AG-UI, such as CopilotKit
pip install "sheath[docling]"     # + reading PDF and Office files (read_document)
pip install "sheath[screen]"      # + the content screen's local classifier
```

Combine them as `"sheath[agui,docling]"`.

## Command line

```bash
uv run sheath "What is the total EU revenue in 2025, excluding invalid rows?"
```

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `gpt-6.1-sol` | Model for the built-in OpenAI client (reads `OPENAI_API_KEY`, or `AZURE_OPENAI_*` for Azure routing). The CLI uses that client; for other providers drive sheath from Python with your own client — see [Bring your own model client](agent-framework.md#bring-your-own-model-client) |
| `--root` | a fresh session dir | Workspace root (the confinement boundary) |
| `-v`, `--verbose` | off | Print live tool status to stderr as the task runs (see [Live status updates](conversations.md#live-status-updates)) |

The CLI prints the answer and keeps the run's workspace, printing its path last as `[session: …]`: the directory holding every script, handle, and artifact, and the [session transcript](transcript.md), for inspection. It exits 1 if the run failed or was [incomplete](conversations.md#incomplete-runs-and-warnings), and prints warnings to stderr. Without `--root`, each run gets a fresh `./.sheath/runs/run-XXXXXXXX` under the current directory; these accumulate, so delete old ones with `rm -rf .sheath/runs`.

To run with a [profile](customizing.md) (a folder that pins the model, tools and instructions), use the subcommands:

```bash
uv run sheath init my-agent                # create a starter profile
uv run sheath validate my-agent            # check it, offline
uv run sheath run my-agent "<task>"        # run one task with it (-v, --root as above)
uv run sheath test my-agent                # run its test cases, tests/*.toml (--model, -j, --json)
uv run sheath lock my-agent                # pin it: write my-agent/sheath.lock (--check, --diff, --static, --probe)
uv run sheath schema                       # print the JSON Schema for sheath.toml (--role for role files)
```

## API keys

Create a `.env` in the project root:

```bash
OPENAI_API_KEY=sk-...        # required by the default OpenAI client (see "Bring your own model client" to use another provider)
TAVILY_API_KEY=tvly-...      # optional — enables web_search / web_extract
```

`TAVILY_API_KEY` is read from the environment, then from `./.env` in the current working directory. Constructing a `Sheath` does not export `.env` into the process environment; the built-in OpenAI client reads `./.env` itself when the file exists, and otherwise only the environment (so exporting `OPENAI_API_KEY` works without a `.env`).

## Document ingestion

Document ingestion uses [Docling](https://github.com/DS4SD/docling), which downloads its models on first use. To pay that cost up front (e.g. at deploy time) instead of on the first `read_document` call, prefetch them:

```bash
sheath-prefetch-docling          # add --ocr to also fetch OCR models (scanned documents)
```

OCR is **off by default** — born-digital PDFs/Office files get their tables and structure without it. Set `SheathConfig.documents.ocr = True` for scanned/image documents.

## Tool surface

These are the tools sheath gives the agent, besides yours. They work only inside the workspace. The search and document tools appear once their key or extra is there.

| Tool | Purpose |
|---|---|
| `write_file(path, content)` | Write a file (root-jailed) |
| `edit_file(path, old, new, replace_all=False)` | Replace exact text in a file; `old` must be unique unless `replace_all`. Atomic, keeps line endings and permissions, refuses the same directories as `write_file`; files up to 10 MiB |
| `read_file(path, start_line=1, limit=2000, line_numbers=False)` | Bounded, paginated text; `start_line` is 1-based, the same numbering as `search` hits; `line_numbers` prefixes each line with its number. Refuses sheath's own state (`.sheath/`) and [altered handle files](security.md#handle-integrity) |
| `list_files(path=".", pattern=None)` | Recursive file listing, optionally filtered by a glob (`**/*.csv`) |
| `search(pattern, …, context=0, output="hits")` | ripgrep over files/handles, with a Python-regex fallback (run in a bounded child process), also used while another session's script runs in the root. Searches what `list_files` lists: hidden and `.gitignore`d paths included (a `.git/` directory too), the root's `.sheath/` never. Hits give a 1-based `line`; `context` (max 10) adds `before`/`after` neighbouring lines; `output="files"` or `"count"` returns matching files or per-file matching-line counts instead. A file with matches that is an altered handle file, or could not be checked, is listed first as `{file, error}` without them |
| `run_python(code=None, path=None, args=[])` | Run a script in the sandbox → `{stdout, stderr, result, error, exit_code, new_handles, killed_by, published}`. An emitted result whose JSON exceeds `spill_threshold_bytes` comes back as `{"spilled": true, "note": …, "handle": {…}}` and is stored as a handle, and so is [long output](handles.md) |
| `fetch_url(url)` | Fetch a URL → typed handle; HTML is cleaned to Markdown (trafilatura) |
| `inspect_handle(id, rows=20, stats=False)` | Deeper on-demand look at a handle: up to 100 preview lines / head rows, read raw and bounded (JSON is not pretty-printed); `stats=True` adds per-column min/max/null_count for dataframes from the parquet footer (min/max are null when any non-empty row group lacks them); a first row group over 16 MiB yields no head rows (`head_omitted`), and a file that cannot be read safely yields an `error` |
| `web_search(query, max_results=5)` | Tavily web search (needs `TAVILY_API_KEY`) |
| `web_extract(url)` | Tavily clean-content extraction (needs `TAVILY_API_KEY`) |
| `read_document(source)` | A workspace path or URL → clean markdown handle (tables preserved) via Docling; needs the `docling` extra. A URL download over `FetchConfig.max_bytes` is refused, not truncated; a workspace path is copied privately and capped at `SheathConfig.max_input_bytes` |
| `publish_file(path, name=None, description=None)` | Deliver a workspace file to the host (`deliver` bundle; only with `on_publish`) |
| `publish_handle(handle_id, format=None, name=None)` | Deliver a handle as csv/xlsx/parquet/json (`deliver` bundle; only with `on_publish`) |
| `todos_add`, `todos_complete`, `todos_remove`, `todos_get_remaining`, `todos_get_all` | The agent's todo list (`behaviors=Behaviors(todos=True)` only; see [Planning, todos and verification](instructions.md#planning-todos-and-verification)) |

## Configuration

`SheathConfig` and its parts. Pass it as `Sheath(SheathConfig(...))`.

`SheathConfig` (see `sheath/config.py`) is a plain dataclass:

| Field | Default | Notes |
|---|---|---|
| `model` | `"gpt-6.1-sol"` | Used only by the built-in OpenAI client; ignored when you inject a `client` |
| `spill_threshold_bytes` | `8192` | A tool return whose text is larger than this becomes a handle. See [Large results and handles](handles.md) |
| `max_spill_bytes` | `100 MiB` | A tool return larger than this is not stored: the model gets an error and the host a warning. Also caps each saved `stdout` / `stderr` stream, which is cut to it; `0` saves none |
| `max_context_window_tokens` | `128_000` | Fed to Microsoft Agent Framework (MAF) compaction; the input budget is this minus `max_output_tokens` |
| `max_output_tokens` | `4096` | |
| `keep_last_tool_call_groups` | `4` | Compaction: past 50% of the input budget, tool-call groups older than the newest N are collapsed to summaries; past 80%, the oldest groups are dropped, never the first user message (the task) |
| `tool_loop_max_iterations` | `None` | Model round-trips per turn before the loop stops; `None` keeps the client's setting (MAF default 40). Applied to the chat client |
| `tool_loop_max_consecutive_errors` | `None` | Tool errors in a row before the loop stops; `None` keeps the client's setting (MAF default 3). Applied to the chat client |
| `transcript` | `"full"` | What the [session transcript](transcript.md) records: `"full"`, `"metadata"` or `"off"` |
| `root_dir` | `None` | `None` → a fresh one-shot dir `./.sheath/runs/run-XXXXXXXX`; continuous conversations use `./.sheath/sessions/<id>`. When set, a one-shot run works in that folder itself and conversations in `<root_dir>/.sheath/sessions/<id>`. Some folders are refused: see `allow_importable_root` |
| `allow_importable_root` | `False` | A one-shot run or `Session` whose `root_dir` holds code this Python program loads (a folder it imports from, its environment, its own package) raises `UnsafeRootError`, because what the model writes there could run outside the sandbox. So does any workspace, a conversation's too, with a hard link to the Python program itself or a file of sheath or of a package that reads dataframes. `True` accepts both risks; with such a link, dataframes from scripts are still not kept. See [Security and confinement](security.md) |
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
| `fetch.trusted_hosts` | `()` | Exact hostnames whose pages, on any port and path, the [content screen](content-screen.md) does not scan if they come over `https`. Not the same as `allow_private_hosts`: it does not let a fetch reach a host |
| `fetch.max_redirects` | `5` | Redirect hops followed (each re-validated); more raises an error |
| `max_emit_bytes` | `1 MiB` | Cap on a sandbox emit payload, checked before parsing |
| `max_control_bytes` | `8 MiB` | Read cap on the sandbox's new-handles control file |
| `max_new_handles` | `256` | Handle records processed per `run_python` call, refused ones included |
| `subagent_max_concurrent` | `2` | Sub-agents actively working at once per session; the rest queue. An agent waiting on its own sub-agents gives up its slot |
| `subagent_task_timeout_s` | `600.0` | Bound on each sub-agent task's own working time, from when it gets a slot, unless the sub-agent sets its own `timeout_s`; time spent waiting on its own sub-agents is excluded. `None` = no bound |
| `behaviors=` (not a config field) | `None` | `Behaviors(plan=False, todos=False, verify=False)`; on `Sheath(...)`, `aopen`, `solve`, `asolve` and `create_agent`. See [Planning, todos and verification](instructions.md#planning-todos-and-verification) |
| `prompt_overrides=` (not a config field) | `None` | `PromptOverrides(fragments=..., tool_descriptions=...)`; same places. See [Customizing sheath's instructions](instructions.md#customizing-sheaths-instructions) |
| `spawn=` (not a config field) | `None` | `SpawnPolicy(models, default_model, max_subagents=8, max_depth=3, max_messages=200, max_message_chars=4000)`; none means no spawn or messaging tools |
| `transcript_redact=` (not a config field) | `None` | A function applied to every string the transcript records; on `Sheath(...)`, `Sheath.from_profile` and `Session.create`. See [Session transcript](transcript.md) |
| `screen` | `ScreenConfig()` | The [content screen](content-screen.md), off by default: `enabled`, `on_flag` (`"annotate"` or `"withhold"`), `on_error` (`"withhold"` or `"pass"`), `scan_whole_bytes` (`32768`), `timeout_s` (`5.0`), `trusted_tools`, `trusted_mcp_tools`, `trust_inputs`. See [the settings](content-screen.md#5-settings) |
| `trust_rules=`, `screen=` (not config fields) | `None` | Functions that decide per call whether a tool's result is trusted, and what scans the rest (`None`: the default classifier); on `Sheath(...)`, `sheath.solve` and `Session.create`. See [Content screen](content-screen.md) |
| `search` | `SearchConfig()` | Tavily provider, key, `max_results` |
| `documents` | `DocumentConfig()` | Docling ingestion: `ocr` (off by default) |

### `SHEATH_SANDBOX_BACKEND`

An environment variable that overrides the default of `SandboxConfig.backend`. It selects the **tier** (`container` or `local`), *not* the container runtime — use `SandboxConfig.container_runtime` to choose podman or docker. Setting it to `local` opts out of isolation; that is intended for CI and test environments that have made the choice deliberately. An explicit `SandboxConfig(backend=...)` always wins over the variable. Any value other than exactly `local` or `container` is an error (`ValueError`), not a silent fallback.

## Supported versions

Built on Microsoft Agent Framework `agent-framework-core>=1.29.0,<1.30` and `agent-framework-openai>=1.19.1` (and `agent-framework-ag-ui>=1.9.0,<1.10` for the AG-UI extra), with MCP SDK 2.x (`mcp>=2.2.0,<3`); the test suite and live tests pass on core 1.29. sheath uses a few private names of `agent-framework-core` and `agent-framework-ag-ui`, so their upper bounds are raised only after a new minor has been tested. The lock includes a few prerelease transitive dependencies, so `pyproject.toml` sets `prerelease = "allow"` for `uv` — no flag is needed.
