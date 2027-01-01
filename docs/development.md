# Working on sheath

Clone the repository and use [`uv`](https://docs.astral.sh/uv/).

In a checkout, the optional extras are:

```bash
uv sync --extra docling   # document ingestion (read_document)
uv sync --extra agui      # AG-UI / CopilotKit streaming
uv sync --extra screen    # the content screen's local classifier
```

`uv sync` makes the environment match exactly what you ask for, so it **uninstalls an extra you leave off**. Name every extra you want each time, e.g. `uv sync --extra agui --extra docling`.

## Tests

```bash
uv sync --extra agui --extra docling --extra screen   # the extras the full suite exercises
uv run pytest                          # full suite — no network or API keys required
uv run ruff check .
```

With every extra installed, a few tests still skip: the three `search` tests that exercise ripgrep skip when `rg` is not on `PATH`, and the container-tier tests skip when no container runtime is usable. Without the `agui` extra the AG-UI tests skip too, and without `screen` some tests of the content screen.

CI (`.github/workflows/tests.yml`) runs lint and the suite, split into four parallel parts, on every push and pull request. It also runs the checks below that need no API key (the newest packages, the MCP test server, `run.sh` and `browser.sh scripted`) and the container-tier tests with Docker; the suite's own jobs run those with Podman. Publishing requires all of it. [`docs/RELEASING.md`](RELEASING.md) lists what CI can't cover and has to be run by hand before a release.

### The newest packages

`uv.lock` pins what the suite runs with, but a new install gets the newest versions that `pyproject.toml` allows. This runs the suite with those, in a temporary environment; it needs the network to install them, and takes `SHEATH_TEST_PART` and pytest arguments:

```bash
bash scripts/test-newest.sh
```

### The official MCP test server

`tests/test_mcp_everything.py` runs sheath against `@modelcontextprotocol/server-everything`, over stdio and streamable HTTP, with a scripted model. It needs Node 24 or later; without the server installed the tests skip, and `SHEATH_REQUIRE_INTEGRATION=1` makes them fail instead:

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

**Write the test before the code**, for every change. The suite uses a stub chat client, so it costs nothing and always gives the same result. Take the most care with `safe_path` and with the code that saves large results.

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
