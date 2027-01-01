# Customizing sheath for your domain

A **profile** is a folder that defines one sheath agent: its model, tools, instructions, limits
and sub-agents. It is plain TOML and Markdown, so it can be reviewed and kept in version control
like any other code, and a run built from it gets the same model, instructions and tools every
time. This guide is the one path for adapting sheath to a domain without changing sheath's code.

It is written for two readers: a Python developer who embeds sheath in a host application
(section 8), and someone who drives sheath from the command line. A profile works the same for
both. A worked example ships in the repository at
[`examples/profiles/csv-analyst/`](../examples/profiles/csv-analyst/).

Contents:

1. [Start a profile](#1-start-a-profile)
2. [The domain prompt and bundles](#2-the-domain-prompt-and-bundles)
3. [Changing sheath's own instructions](#3-changing-sheaths-own-instructions)
4. [Tools](#4-tools)
5. [Planning, todos and verification](#5-planning-todos-and-verification)
6. [Sub-agents](#6-sub-agents)
7. [Limits, sandbox, fetch policy and model provider](#7-limits-sandbox-fetch-policy-and-model-provider)
8. [Using a profile from Python](#8-using-a-profile-from-python)
9. [Hazards a customizer meets](#9-hazards-a-customizer-meets)
10. [Moving a workload from a coding-agent session](#10-moving-a-workload-from-a-coding-agent-session)
11. [Pinning a profile: sheath.lock](#11-pinning-a-profile-sheathlock)
12. [Testing a profile: sheath test](#12-testing-a-profile-sheath-test)
13. [The content screen](#13-the-content-screen)

## 1. Start a profile

```bash
sheath init my-agent                  # a starter profile; --name NAME sets the agent's name
sheath validate my-agent              # check it, offline
sheath run my-agent "<task>"          # run one task with it
sheath test my-agent                  # run its test cases, tests/*.toml (section 12)
sheath lock my-agent                  # pin it: writes sheath.lock (section 11)
```

(In a checkout of sheath, prefix each command with `uv run`.)

`sheath init <dir>` refuses a folder that exists and is not empty. It writes:

| File | What it is |
|---|---|
| `sheath.toml` | The profile: `[agent]`, `[model]`, `[behaviors]`, and commented examples of every other table. |
| `instructions.md` | The domain prompt (section 2). |
| `AGENTS.md` | The rules of the folder, for a person or a coding agent editing it. |
| `.gitignore` | Ignores `.sheath/`, the runtime state of runs started from inside the folder. |
| `sheath.schema.json` | JSON Schema for `sheath.toml`, which the `#:schema` line on the first line of `sheath.toml` points editors at for completion and checking. |

A profile may also hold `instructions/` (overrides of sheath's own instructions, section 3),
`tools/` (Python tools, section 4), `agents/` (sub-agent roles, section 6), `sheath.lock`
(written by `sheath lock`, section 11), and `tests/` (test cases, section 12) with the files
they stage, in any folder you choose (the example uses `fixtures/`). `sheath init` writes no
`tests/`: a case needs a real check, so write the first one yourself (section 12). A `skills/`
folder is reserved: this version does not load it and prints a notice.

The rules every file follows:

- `format = 1` is required at the top of `sheath.toml`.
- **Unknown keys are errors**, never ignored, in every table of `sheath.toml` and of
  `agents/*.toml`. Each error names the file, the dotted key and the fix.
- Relative paths resolve from the profile folder. A path, or a symlink, that resolves outside
  the folder is an error, and the file is never read.
- Write secrets as `{ env = "NAME" }`, read from the environment (or `./.env`) when they are
  needed; no error, notice or printed output contains the value. `[model] api_key` accepts
  nothing else. An MCP server's `env` and `headers` also accept a literal string, and one that
  looks like a credential gets a notice (section 4).

### `sheath validate`

`validate` loads the folder and reports every problem at once, then exits 1; otherwise it prints
each notice and `ok`, and exits 0:

```text
$ sheath validate demo
error: sheath.toml: model.bundles: unknown key. Fix: "bundles" belongs in [agent]; move it there. Known keys in [model]: name, provider, base_url, azure_endpoint, api_version, client_factory, store, api_key.
error: sheath.toml: sandbox.timeout: unknown key. Fix: did you mean "timeout_s"? Known keys in [sandbox]: timeout_s, max_memory_mb, ...
2 error(s)

$ sheath validate demo
notice: sheath.toml: sandbox.network: sandbox code can reach the network. Fix: set network = false unless the code must reach the network.
ok: demo
```

It is **offline only**: it never imports code from `tools/`, starts an MCP server or contacts the
model. It checks that a `tools.*` reference names a module file that exists and that an
installed package's top-level name is importable, but `ok` does not mean that your tools import
cleanly or that the endpoint answers. Only `sheath run` shows that. It also checks across
files: a role's `bundles` must lie within the top agent's, and a role that sets `can_spawn` or
`message_to` needs a `[spawn]` table in `sheath.toml` (section 6).

**Notices are not errors.** They are where unsafe or unusual settings surface: the local
sandbox, sandbox network access, internal fetch hosts, every MCP server, an unset `{ env }`
variable, a value that looks like a credential, a custom model endpoint and the key it receives,
including an unset `[model] api_key` variable, and any override of a protective fragment. When
the folder has a `sheath.lock`, each change from it that the files show is a notice too
(section 11). Read each one and keep the setting deliberately, or fix it.

### `sheath run`

`sheath run <dir> "<task>" [-v] [--root R]` loads the profile (notices go to stderr), builds the
agent (this is when `tools/` code is imported), runs the task once with the profile's model and
prints the answer. `-v` prints live tool status to stderr. A run needs:

- the model's key: `OPENAI_API_KEY` for the default endpoint, or the variable `[model] api_key`
  names, in the environment or in `./.env` in the current directory;
- a container runtime (podman or docker), unless the profile sets `[sandbox] backend = "local"`
  (no isolation; it prints a notice) or `SHEATH_SANDBOX_BACKEND=local` is set;
- the model spend: every run calls the real model, so it costs money.

It exits 0 on success. It exits 1 when the profile has errors, when building the agent fails
(for example an MCP server's `{ env }` variable is unset; these print as `error:` lines, like
`validate`'s), or when the run failed or [did not finish](conversations.md#incomplete-runs-and-warnings). It exits 2 when no usable container runtime is
found, or `--root` is a folder that sheath refuses (below).

**The workspace is kept.** `sheath run`, like the bare `sheath "<task>"`, keeps the run's
workspace and prints its path last, as `[session: ...]`. It holds every script, handle and file
of the run, and a [transcript](transcript.md) of what the agent did. Without `--root`, each run gets a fresh `./.sheath/runs/run-XXXXXXXX` under the
**current directory** (not the profile folder). These accumulate; delete old ones with
`rm -rf .sheath/runs`. The profile's `.gitignore` covers `.sheath/` only when you run from inside
the folder (`sheath run . "<task>"`); otherwise add `.sheath/` to the `.gitignore` of the
directory you run from.

**Giving the agent files.** `--root R` makes `R` the workspace, so files already in `R` are
visible to the agent's file tools and to `run_python`. The workspace is writable by the agent,
and sheath adds `handles/`, `.scripts/` and `.sheath/` to it, so point `--root` at a copy of your
data, never at the original. A folder that holds code sheath's Python loads (a project folder with
its `.venv`, or a profile with its own `tools/`) is refused:

```bash
mkdir work && cp q3-sales.csv work/
sheath run examples/profiles/csv-analyst "Percent change in total revenue, Q2 to Q3?" --root work
```

From Python, stage files read-only instead, with `conv.add_input` or `conv.add_input_tree`
(section 8).

### `sheath schema`

`sheath schema > sheath.schema.json` regenerates the schema file after a sheath upgrade; do not
hand-edit it or the `#:schema` line. `sheath schema --role` prints the schema for role files
(keep that file outside `agents/`, which may hold only role files), and `sheath schema --test`
the schema for test-case files (section 12). The schema covers the shape
of a file; some rules (for example that `base_url` needs `api_key`) are checked only by
`validate`.

## 2. The domain prompt and bundles

`instructions.md` is the domain prompt, added to sheath's built-in instructions: who the users
are, which sources to trust, what a finished answer looks like, and the rules specific to your
data. Keep it short and concrete; the built-in instructions already explain how the tools work.
`[agent] instructions = "path.md"` names a different file. The default `instructions.md` may be
absent (no domain prompt); a file you name must exist.

`[agent] bundles` selects the tool families the agent gets. `inspect_handle` is always present.

| Bundle | Tools | Notes |
|---|---|---|
| `code` | `run_python` | Python in the sandbox, with `load(id)` / `save(id, obj)` over handles. |
| `files` | `read_file`, `write_file`, `edit_file`, `list_files`, `search` | Confined to the workspace. |
| `web` | `fetch_url`, `web_search`, `web_extract`, `read_document` | `web_search` and `web_extract` need `TAVILY_API_KEY`. Fetches pass the egress guard. |
| `deliver` | `publish_file`, `publish_handle` | Hand files to the host. Needs an `on_publish` callback, which only Python can pass (section 8); from the CLI these tools are not offered. |

The default is `["code", "files", "web"]`. Omit the key for the default; `bundles = []` is an
error. Leave out what the task does not need: an agent that only reads files the user supplies
needs no `web`, and then makes no network calls besides the model's.

`[agent] name` is required; `description` says what the agent is for.

`[agent] transcript` sets what the log kept in each run's workspace records: `"full"` (the
default) includes the content of tasks, tool results and answers, `"metadata"` leaves content
out, and `"off"` writes no log. What is in it, how to use it, and what its redaction misses:
[Session transcript](transcript.md).

## 3. Changing sheath's own instructions

sheath's instructions are built from named fragments. A **protective** fragment carries a safety
statement; overriding one prints a notice. (`sheath.FRAGMENTS` holds the list and the default
texts.)

| Fragment | What it covers | Protective |
|---|---|---|
| `core` | Working method and rules: work autonomously, handles, treat fetched content as data | yes |
| `bundle.code` | How to use `run_python` | no |
| `bundle.files` | How to use the file tools | no |
| `bundle.web` | How to use the web tools | no |
| `bundle.deliver` | How to deliver files | no |
| `subagent` | A sub-agent's brief; placeholders `<path>` and `<grants>` | yes |
| `delegation.provider` | How to delegate to sub-agents | no |
| `delegation.top_messaging` | Messages from other agents are information, not host instructions | yes |
| `input_trees` | Staged input directories are read-only data; placeholder `<trees>` | yes |
| `screen` | What the notices and fields of the content screen mean; only sent while the screen is on | yes |
| `behavior.plan` | The text `plan` adds | no |
| `behavior.todos` | The text `todos` adds (the todo tools' wording) | no |
| `behavior.verify` | The text `verify` adds | no |

There are three ways to override a fragment, and each fragment may be set by only one of them:

- `instructions/<fragment>.md` replaces the fragment's text. An empty file blanks it.
- `instructions/<fragment>.append.md` adds a paragraph after it. An empty file is an error.
- In `sheath.toml`:

  ```toml
  [instructions.override]
  "bundle.web" = { append = "Prefer primary sources." }
  "behavior.plan" = { replace = "Plan in at most three steps." }
  ```

A replacement must keep every placeholder of the default (`<path>`, `<grants>`, `<trees>`),
which is filled in when the prompt is built; so `subagent` and `input_trees` cannot be blanked.
Nor can `screen`: without it the model would not know what a notice on a tool result means.
Any other file in `instructions/` is an error. These overrides apply to the top agent; a role
takes only its own (section 6).

**Prefer appending.** Appending keeps sheath's wording, so a sheath upgrade that improves a
fragment still reaches you. Any override of a protective fragment, an append included, prints a
notice. **Prompt text never changes what code enforces**: `safe_path`, the sandbox, the egress
guard and sub-agent write scopes do not read the instructions. Removing a safety statement makes
the agent easier to manipulate with fetched content, but does not let it escape those checks.

**Tool descriptions.** `[tool_descriptions]` replaces the whole description the model sees for
a built-in tool:

```toml
[tool_descriptions]
fetch_url = "Fetch one page from the approved sources."
```

It covers `inspect_handle` and the bundle tools in the table in section 2. It does not cover the
delegation, messaging or todo tools, and per-parameter descriptions cannot be changed.

**Start from the defaults.** `sheath init <new-dir> --export-instructions` also writes every
default fragment to `instructions/<fragment>.md`. It refuses a non-empty folder, so for an
existing profile export into a scratch folder (`sheath init /tmp/scratch --export-instructions`)
and copy only the files you mean to change. Every exported file is a replacement: keeping all of
them pins the text, so sheath upgrades no longer reach it, and prints a notice for each
protective fragment.

## 4. Tools

`[tools] python` lists tools as `"module:attr"` references:

```toml
[tools]
python = ["tools.stats:percent_change", "mypkg.lookups:find_customer"]
```

A reference may name a function, a `tool_factory(...)` (see below), an agent-framework tool
object or an MCP tool object. A function becomes a tool the model can call: its name, docstring
and type hints are what the model sees, so write them for the model. It can return any
Python type, and a large return becomes a handle, like any other tool's; return a DataFrame, a
list or a dict where you can, since those keep their structure. See
[Large results and handles](handles.md).

**Profile tools are trusted host code.** Every reference is imported in the host process when
the agent is built (`sheath run`, or `Sheath.from_profile`), and any callable a reference names
becomes a tool the model can call, running **outside the sandbox** with the host's permissions.
The model, and any content it reads, decides when to call it and with what arguments. Run only
profiles whose code you would run yourself, and write each tool as if its caller were an
adversary (section 9).

`[tools] trusted` and `[tools.trust_rules]` say which of these tools the content screen need not
scan (section 13).

### Your own `tools/` package

```
my-agent/
  tools/
    __init__.py      # required; may be empty
    stats.py         # tools.stats:percent_change
    _fmt.py          # a helper
```

- `tools.<module>:<attr>` refers to the profile's own `tools/` package. `tools/__init__.py` must
  exist.
- The package is loaded under a module name private to the folder, not as a top-level `tools`,
  so two profiles in one process do not collide and no other `tools` package is shadowed.
  **Use relative imports inside it** (`from ._fmt import fmt`); `import tools.x` does not work.
- Every module it loads must be a file inside the folder; one reached through a link out of it is
  refused (after it has been imported).
- **Modules are cached for the life of the process**, like any Python import: a long-lived host
  must restart to pick up an edit. Each `sheath run` is a new process.
- A tool should validate its arguments and return an `Error: ...` string for bad input rather
  than raise. The example's tool:

  ```python
  def percent_change(old: float, new: float) -> str:
      """The percent change from `old` to `new`, e.g. old=80, new=100 gives "+25.00%".
      `old` must be a non-zero number."""
      ...
      if old == 0:
          return f"Error: old is 0, so the percent change to {new:g} is undefined."
      return f"{(new - old) / abs(old) * 100:+.2f}%"
  ```

### Installed packages

Any other module path is imported normally from the environment sheath runs in
(`"mypkg.lookups:find_customer"`). `validate` checks only that the top-level package is
installed; the import itself happens at build time. Each such reference prints a notice: it is
code outside the profile folder that the model can call, running on the host outside the
sandbox (`"os:system"` would hand the model a shell). References into the profile's own
`tools/` print none.

### MCP servers

```toml
[mcp.github]                         # a stdio server
command = "uvx"
args = ["example-github-mcp"]
env = { GITHUB_TOKEN = { env = "GITHUB_TOKEN" } }
allowed_tools = ["search_issues", "get_issue"]

[mcp.sales]                          # a streamable-HTTP server
url = "https://mcp.example.com/sales"
headers = { Authorization = { env = "SALES_MCP_AUTH" } }
tool_name_prefix = "sales_"
request_timeout = 30
description = "Read-only sales data."
```

- A server sets exactly one of `command` (stdio, with optional `args` and `env`) or `url`
  (streamable HTTP over `http` or `https`, with optional `headers`). WebSocket servers are not
  supported in a profile yet.
- `allowed_tools`, `tool_name_prefix`, `request_timeout` (seconds) and `description` apply to
  both.
- A value in `env` or `headers` is a string or `{ env = "NAME" }`. Use the reference for anything
  secret. The variable is read when the server starts, from the environment and then `./.env`
  (which is never exported into the process); an unset one fails the build with an error naming
  the variable. `validate` warns about an unset variable, a literal that looks like a credential
  (in `env`, `headers` or a stdio server's `args`: a token-shaped value, `--token=...`, the
  item after `--password`, `NAME=value` with a credential's name, and any value after `-e`,
  `--env`, `-H` or `--header`, harmless or not), and a URL carrying user info or a secret query parameter. No notice
  shows the value. Pass a stdio server's secret through `env` rather than `args`.
  Note: a credential in a URL path is not detected; keep secrets in env.
- **Each conversation gets its own server instance** (the profile wraps every server in
  `tool_factory`), so conversations never share a connection.
- Every server prints a notice: it makes its own network calls, which the egress guard does not
  filter, and a stdio server's `command` runs as a program on the host, outside the sandbox.
  Declare only servers you trust, and set `allowed_tools` to what the agent needs.

`trusted_tools` and `[mcp.<name>.trust_rules]` say what the content screen need not scan
(section 13).

For anything the table cannot express (a `header_provider`, progressive disclosure), build the
tool in Python and reference it: put `github = tool_factory(lambda: MCPStdioTool(...))` in
`tools/servers.py` and list `"tools.servers:github"`. Always wrap a server in `tool_factory`.

## 5. Planning, todos and verification

```toml
[behaviors]
plan = true     # plan before acting; the plan stays out of the replies
todos = true    # a todo list: todos_add, todos_complete, todos_remove, todos_get_remaining, todos_get_all
verify = true   # check the work before finishing; with todos, a gate while todos are open
```

All three are off by default; the `sheath init` template turns all three on. With `todos` and
`verify` both on, the agent is run again, with a nudge listing the open items, while any todo
is open. The limits:

- **The gate is bounded.** The top agent stops after `loop_max_iterations` runs (framework
  default 10), which only Python can change (`agent_kwargs={"loop_max_iterations": N}`). A
  sub-agent gets the framework's default of 10 passes, each with a fresh `max_round_trips`
  budget, and `subagent_task_timeout_s` caps its time. Open todos left at the bound nudge the
  next turn.
- **Todo lists live in memory**: one per conversation for the top agent, lost when the process
  restarts; one per task for a sub-agent.
- A host `loop_should_continue` in `agent_kwargs` replaces sheath's loop and turns the gate off
  (with a `UserWarning`).
- The gate is a nudge to the model, not a guarantee that the work is right.

The texts these add are the `behavior.*` fragments (section 3).

## 6. Sub-agents

Each file `agents/<name>.toml` declares one sub-agent role the top agent can delegate to. The
name is a letter followed by up to 63 letters, digits, `_` or `-`. Its prompt is
`agents/<name>.md` when that exists, or the file `prompt = "..."` names.

The example assumes a second role, `agents/checker.toml`, and a `[spawn]` table:

```toml
# agents/reader.toml
description = "Reads the supplied files and writes a summary of each to agents/reader/."  # required
bundles = ["files"]           # omit to use the top agent's; must lie within them
model = "gpt-5-mini"          # omit to use [model] name; built with the profile's client
max_round_trips = 12
timeout_s = 900               # working seconds per task; omit for [limits] subagent_task_timeout_s
write_to = ["notes"]          # workspace paths it may write besides agents/reader/
message_to = ["checker"]      # experimental: other roles it may message (needs [spawn]; agents/checker.toml)
can_spawn = false             # experimental: true gives it spawn_subagent (needs [spawn])

[behaviors]
todos = true

[instructions.override]
"bundle.files" = { append = "Cite the file and line of every figure." }

[tool_descriptions]
read_file = "Read one supplied file."

[tools]
python = ["tools.stats:percent_change"]
```

A role may also declare `[mcp.<name>]` servers. **A role inherits nothing** from the top agent:
no behaviors, overrides, tools or MCP servers unless its own file declares them, and the
`instructions/` folder applies to the top agent only. `agents/` may hold only `<name>.toml`
files and their `<name>.md` prompts. `description` is what the top agent reads when choosing a
role, so make each one distinct. With the content screen on, a role's tools are scanned too, and it
says in its own file which of them it trusts (section 13).

A role writes only in its own folder `agents/<name>/` and its `write_to` paths; it reads the
whole workspace. The `local` sandbox does not hold `run_python` to that (section 9).

**Runtime spawning (experimental).** A `[spawn]` table lets the agent create sub-agents itself with
`spawn_subagent`, and turns on messaging (`send_message`, `wait_for_message`):

```toml
[spawn]
models = ["gpt-6.1-sol", "gpt-5-mini"]   # required: the models a spawned agent may use
default_model = "gpt-5-mini"             # default: the first of models
max_subagents = 4                        # per conversation, at every depth (default 8)
max_depth = 2                            # default 3
max_messages = 200
max_message_chars = 4000
```

Omit the table for no spawning and no messaging. A role's `can_spawn` and a non-empty
`message_to` need it, and `validate` says so when it is missing.
`[limits] subagent_max_concurrent` and `subagent_task_timeout_s` bound how many sub-agents work
at once and for how long; a role's `timeout_s` replaces the time limit for that role, longer or
shorter, and caps what the role spawns.

## 7. Limits, sandbox, fetch policy and model provider

The config tables take the fields of sheath's config dataclasses. The
[reference](reference.md#configuration) and `sheath schema` describe each one.

```toml
[limits]          # SheathConfig fields
max_context_window_tokens = 128000
tool_loop_max_iterations = 60
subagent_max_concurrent = 2

[sandbox]         # how run_python runs
timeout_s = 60
max_memory_mb = 1024
pip_packages = ["scipy"]
# backend = "local"    # no isolation: prints a notice
# network = true       # sandbox code can reach the network: prints a notice

[fetch]           # fetch_url and read_document
timeout_s = 20
max_bytes = 10000000
# allow_private_hosts = ["data.internal"]   # exempt internal hosts: prints a notice
# trusted_hosts = ["wiki.example.com"]      # pages the content screen need not scan (section 13)

[search]          # web_search / web_extract; the key comes from TAVILY_API_KEY only
max_results = 5

[documents]       # read_document
ocr = false

[screen]          # the content screen (section 13); needs the screen extra
enabled = true
```

`[limits]` takes every `SheathConfig` field except `model` (set in `[model]`), `root_dir` (set
with `--root` or `root_dir=`), `allow_importable_root`, `cleanup`, `transcript` (set in `[agent]`) and the nested configs,
which have their own tables.
`[search] api_key` is refused: set `TAVILY_API_KEY`. The sandbox defaults to the isolated
container tier; `SHEATH_SANDBOX_BACKEND=local` in the environment still selects the local tier
when the profile does not set `backend`. `[sandbox] container_runtime` is `"podman"` or
`"docker"` (omit it to auto-detect); a path or any other program is an error, because the
program it names runs every `run_python` call. (`SandboxConfig` in Python still takes a path.)

**An optional limit cannot be set back to unbounded from TOML.** TOML has no null, so a field
whose default is a number but which also accepts `None` (today `subagent_task_timeout_s`,
default 600) can only be given another number. For no bound, adjust the loaded profile in
Python:

```python
import dataclasses
from sheath import Sheath, load_profile

profile = load_profile("my-agent")
profile = dataclasses.replace(
    profile, config=dataclasses.replace(profile.config, subagent_task_timeout_s=None))
agent = Sheath.from_profile(profile)
```

### The model provider

```toml
[model]
name = "gpt-6.1-sol"
provider = "openai"      # the default; or "azure_openai", or "factory"
store = false            # true lets the provider store responses (sheath sends store=False)
```

- **`openai`, the default endpoint.** sheath's built-in OpenAI client, reading `OPENAI_API_KEY`
  from the environment or, when the file exists, `./.env` in the current directory.
  `api_key = { env = "NAME" }` makes it use another variable instead.
- **`openai` with `base_url`**, any OpenAI-compatible endpoint. It requires
  `api_key = { env = "NAME" }`, so that `OPENAI_API_KEY` is never sent to another host:

  ```toml
  [model]
  name = "my-model"
  base_url = "https://models.example.com/v1"
  api_key = { env = "EXAMPLE_API_KEY" }
  ```

- **`azure_openai`** requires `azure_endpoint` (the https URL of the resource) and
  `api_key = { env = "NAME" }`; `api_version` is optional.
- For a custom endpoint, `validate` prints a notice naming the variable and the host that
  receives the key (`the key in EXAMPLE_API_KEY is sent to https://models.example.com`), and
  another when a non-loopback endpoint uses `http://`, since the key and every request then
  travel unencrypted. A `base_url` or `azure_endpoint` carrying user info or a secret query
  parameter gets a notice too (the URL is never shown): name the key with `api_key` instead.
- **`factory`**: `client_factory = "module:attr"` names a function that takes a model name and
  returns a chat client, for any other provider or for custom authentication. It may live in the
  profile (`"tools.clients:make_client"`) or an installed package. `api_key` does not apply: the
  factory reads its own credentials. The same function builds the clients of sub-agents and of
  spawned agents. An error the factory raises is reported with its message **as is**, unredacted,
  so keep secrets out of your factory's exception messages. (The built-in clients redact the key
  they resolved.)

## 8. Using a profile from Python

```python
from sheath import ProfileError, Sheath, load_profile

try:
    profile = load_profile("my-agent")     # offline: runs no code, opens no connection
except ProfileError as e:
    for problem in e.problems:             # each has .file, .key, .message, .fix
        print(problem)
    raise
for notice in profile.notices:
    print("notice:", notice)

agent = Sheath.from_profile(profile)       # imports the profile's tools and client factory
result = agent.solve("Percent change in total revenue, Q2 to Q3?")
print(result.final_text)
if result.error or result.warnings:        # failed or unfinished; or problems it survived
    print(result.error, result.warnings)
```

`solve` deletes the workspace when it is done, unless `root_dir` is a folder that was there
before; pass `keep=True` to keep it, at
`result.session_dir`. See [Incomplete runs and
warnings](conversations.md#incomplete-runs-and-warnings).

`load_profile` returns a frozen `Profile` (`root`, the resolved folder; `name`, `description`, `model`, `bundles`,
`behaviors`, `config`, `agent_instructions`, `prompt_overrides`, `tools`, `mcp`, `subagents`,
`spawn`, `judge_model`, `classifier`, `trusted`, `trust_rules`, `notices`). Inspect it, or adjust it with `dataclasses.replace`, before building.
It is shallowly frozen: `profile.config` is a mutable `SheathConfig` shared by every `Sheath`
built from that `Profile`, so never set an attribute on it; vary it with
`dataclasses.replace(profile, config=dataclasses.replace(profile.config, ...))`.
`Sheath.from_profile` also accepts the folder path directly, and raises `ProfileError` when a
tool reference or the client cannot be built.

`Sheath.from_profile(profile, root_dir=..., **kwargs)` accepts any `Sheath(...)` keyword. A
keyword you pass **replaces** the profile's value, and the profile's is then never built; an
unknown keyword raises `TypeError`. A keyword passed as `None` whose `Sheath` default is `None`
(`client=None`, `client_factory=None`, `config=None`, ...) counts as not given: the profile's
value is used. What only Python can supply:

- `on_publish=`: the callback that receives delivered files (with the `deliver` bundle).
- `on_status=`: the live status feed.
- `client=`: a ready chat client (the profile's client is then not built); `client_factory=`
  replaces only the factory used for sub-agents.
- `subagent_middleware=`: per-sub-agent middleware, for a host's policy or audit layer.
- `screen=` and `trust_rules=`: a [content screen](content-screen.md) of your own and the rules for
  it, in place of the profile's (section 13).
- `transcript_redact=`: a function applied to every string the
  [transcript](transcript.md) records, to remove what sheath cannot know is
  sensitive.
- `agent_kwargs=`: extra options for the agent (`middleware`, `context_providers`,
  `loop_max_iterations`, `default_options`). This one **merges** over the profile's, key by key.

Note that `tools=` replaces the profile's tools **and** its MCP servers, and drops the profile's
trust marks and rules with them. To add tools to the
profile's, pass them per call (`agent.solve(task, tools=[...])`, `agent.aopen(id, tools=[...])`).
Likewise `subagents=` replaces the profile's roles and `spawn=` its `[spawn]`.

To give the agent the user's files read-only, open a conversation and stage them:

```python
import asyncio
from sheath import Sheath

async def main() -> None:
    agent = Sheath.from_profile("examples/profiles/csv-analyst")
    conv = await agent.aopen("q3")
    try:
        conv.add_input_tree("/data/q3-export", input_id="q3", description="the Q3 sales export")
        result = await conv.aask("Percent change in total revenue, Q2 to Q3?")
        print(result.final_text)
    finally:
        await conv.aclose()

asyncio.run(main())
```

## 9. Hazards a customizer meets

Each of these is true today, whatever the profile says. Each comes with what to do about it.

1. **The `local` sandbox does not confine `run_python` to a sub-agent's folder.** There a
   sub-agent's code can write outside `agents/<name>/` and its `write_to` paths; the `container`
   sandbox refuses it. With `local`, withhold the `code` bundle from roles whose writes must be
   confined.
2. **An exception raised by a host tool reaches the model as an opaque failure.** Return an
   `Error: ...` string instead, naming only what the model passed in (never a path, a secret or
   internal state it did not supply).
3. **Host tools run in the host process, outside the sandbox.** Validate every argument. sheath
   does not tell a host tool where the run's workspace is, so a tool cannot confine a path to it.
   Prefer tools that take values rather than paths (the agent can read a file and pass what it
   needs). A tool that must touch files should work in one directory the host chooses, and pass
   every model-supplied path through `sheath.safe_path(that_directory, path)`, which refuses
   anything that resolves outside it.
4. **MCP servers make their own network calls, which the egress guard does not filter**, and a
   stdio server is a program running on the host, outside the sandbox. Declare only servers you
   trust, limit them with `allowed_tools`, and give them credentials
   scoped to what the agent needs. What they return, such as a mail, can hold instructions meant
   for the agent; section 13 has a filter for that.
5. **`read_document` parses files with Docling in the host process.** When isolation matters,
   read untrusted uploads inside `run_python` instead, and leave the `web` bundle (which holds
   `read_document`) out of agents that handle them.
6. **`skills_provider` passed through `agent_kwargs` is a raw passthrough**: skill scripts are
   not sandboxed by sheath. Pass one only with skills you would run on the host.
7. **Nobody is asked before a tool runs, except over AG-UI.** A side-effecting tool runs when the
   model calls it. A tool with `approval_mode="always_require"` waits for the user only when the
   host serves the agent with `agui_stream`; in `sheath run` and `solve()` it never runs, and the
   run ends with a `Result.error` that names it. Elsewhere, add middleware in the host
   (`agent_kwargs={"middleware": [...]}` and `subagent_middleware=`) to gate it, or do not give
   such a tool to the agent; point it at a test system while testing.
8. **Behavior limits from planning and overrides** (section 5 and 3): the verify gate is
   bounded and is a nudge, not a guarantee; todo lists live in memory and are lost on restart;
   an override of a protective fragment removes a safety statement from the prompt (the code
   still enforces confinement).

And four that come with profiles themselves:

9. **A profile is code.** Its `tools/` and any `client_factory` run in your process when the
   agent is built. Review someone else's profile like a pull request before running it.
10. **`validate` passing is not a working run.** It is offline (section 1); run `sheath test`
    (section 12), or at least one real task, after every change to tools, servers or the model
    endpoint.
11. **Workspaces are kept** under `./.sheath/runs/` (`sheath run`) and `./.sheath/sessions/`
    (`sheath test`), and hold copies of your data. Each also holds a transcript, which by default
    records tasks, tool results and answers, with secrets redacted on a best-effort basis only
    (`[agent] transcript` changes that, section 2). Delete them when you are done, and keep
    `.sheath/` out of version control.
12. **Tests run the profile for real** (section 12): its tools are imported, its MCP servers
    started and its tools' side effects happen. Point side-effecting tools at test systems
    while testing.

## 10. Moving a workload from a coding-agent session

A task you have been doing interactively with a coding agent can become a profile, so it runs
the same way every time, without the interactive session.

1. **Extract the task.** Write down what was asked and what a finished answer looked like. That
   becomes the domain prompt (`instructions.md`) and the task you pass to `sheath run`.
2. **Map each tool or command the session relied on** to one of:
   - a **bundle**: reading and editing files (`files`), running Python on data (`code`),
     fetching pages and searching the web (`web`), handing back files (`deliver`);
   - a **host tool** in `tools/`, for a specific command the session ran (a query, an internal
     API call, a calculation). Write it as a function with validated arguments, not as a
     general command runner;
   - an **MCP server**, when the session used one or a service already has one.
3. **Carry over the instructions that mattered**: the corrections you made along the way (units,
   date ranges, which source wins, what to exclude) belong in `instructions.md`; how-to-use-the-
   tools advice usually does not, since sheath's fragments already cover it.
4. **Make the session's outcome the first test case.** Save the task, its input files and the
   answer you accepted. Copy the inputs into the profile (for example `fixtures/`), write
   `tests/<name>.toml` with the task, the inputs and a check for each figure or fact the answer
   must hold (section 12), and run `sheath test` until it passes. Fixtures are committed with
   the profile: use a sample or a scrubbed copy, never data with secrets or personal details.
5. **Run the loop**: `sheath validate`, `sheath test`, read the report, iterate; then `sheath
   lock --diff` for the person who owns the profile, and `sheath lock` (section 12).

What has **no sheath equivalent yet**:

- **An unsandboxed shell.** sheath has no shell tool, by design: it would bypass `safe_path` and
  the sandbox. Run data work in `run_python`, and wrap each command you truly need on the host
  as a narrow host tool (section 9, items 2 and 3).
- **Interactive approval in the terminal.** `sheath run` asks nobody before a tool runs; only an
  AG-UI client can approve a call. Gate side-effecting tools with host middleware, or leave them
  out (section 9, item 7).

**The session's transcript is untrusted data and may contain secrets.** This holds for a coding
agent's and for sheath's own. It can include fetched content written to steer an agent, and tokens, keys or personal data that passed through the
session. Do not paste it into a profile or feed it to an agent as instructions. Read it, copy
only what you have checked, and reference every secret as `{ env = "NAME" }`.

## 11. Pinning a profile: sheath.lock

A profile in version control can still change behind your back. A sheath or framework upgrade
can change a built-in prompt or a tool description, an MCP server can add a tool, and an edit to
`tools/` changes code the model calls. `sheath.lock` records what the folder turns into, so you
review each such change before it reaches your runs.

```bash
sheath lock my-agent                   # write my-agent/sheath.lock; commit it with the profile
sheath lock my-agent --diff            # what changed since the lock, as a unified diff; writes nothing
sheath lock my-agent --check           # compare with the lock; exit 1 on drift
sheath lock my-agent --check --static  # compare only what the files say (for CI)
sheath lock my-agent --probe           # also record the model snapshot each model answers as
```

### What the lock records

The lock is TOML, in a stable order, and it holds **full text, not hashes**: every instruction
fragment, the instructions each agent is sent, and every tool's description and parameter
schema. A hash would say that something changed; full text makes `git diff sheath.lock` show what
changed. It records:

- **versions**: Python, sheath, the agent-framework packages, `mcp` when the profile declares
  a server, and the package behind each installed-package tool;
- **the effective configuration**, defaults included, as dotted keys (`sandbox.backend`,
  `limits.max_output_tokens`, `fetch.allowed_schemes`, ...), and each agent's model;
- **the content screen's settings**, but only those that differ from the default: `screen.*`,
  `fetch.trusted_hosts`, and what each agent trusts (section 13);
- **each agent** (the top agent and every role in `agents/`): its own instructions as the
  profile gives them, each fragment, the instructions it is sent, its tools (name, source,
  description, schema) and its `write_to`;
- **each MCP server**: its declaration, and the name and version it reports;
- **a sha256 of every file under `tools/`**;
- with `--probe`, **the model snapshot**: the model id the provider answers as for each model
  name. A provider that reports a dated snapshot for an alias shows it here; one that answers
  with the alias itself records just the alias, and the check can then tell nothing more.

Secrets never enter it. A `{ env = "NAME" }` value is recorded by its name, never its value, and
`search.api_key` is left out. MCP `args`, `env` and `headers` are redacted on a best-effort
basis, but a token in the path of a server's URL cannot be told apart from the rest of the path.
In `args`, the user info of any URL is redacted (`https://***@host`), and after `-u` or `--user`
an item containing `:` is treated as `user:password` (`bob:***`), a path or a URL too, so
`-u C:\srv\x.py` is recorded as `C:***` and noticed at load. Keep secrets out of `args` and
URLs; pass them as `{ env = "NAME" }` in `env` or `headers`.

Not locked: the code of an MCP server. Its declaration and the tools it lists are recorded,
but a server script inside the profile folder (`args = ["servers/x.py"]`) gets no digest, so
an edit that keeps its tools the same is not drift. Only files under `tools/` are digested;
keep a script you want pinned there.

### The commands

- **`sheath lock <dir>`** writes the lock. It builds the agents with recording clients in place of
  the model and records the first request each would send; it imports the profile's `tools/` and
  connects each MCP server, only to list its tools. **It calls no model.** If an MCP server cannot
  be reached, it writes nothing and exits 1, naming the server. Re-locking prints the changes
  from the previous lock under `changes from the previous lock:`, so you see what you accepted.
  It keeps the previous snapshots for each model still configured.
- **`sheath lock <dir> --diff`** prints a unified diff of the lock against a fresh capture, and
  writes nothing. Read it before you re-lock.
- **`sheath lock <dir> --check`** compares the folder with the lock and writes nothing. It exits
  0 when they match, 1 on drift, and 3 when an MCP server could not be reached (a
  `not checked: MCP server "<name>"` line names it). Drift wins: drift and an unreachable
  server exit 1. When only versions differ it exits 0 and says so: `ok: my-agent matches its
  sheath.lock (versions differ: sheath 0.5.0 -> 0.6.0; re-lock to record them)`. With no
  `sheath.lock`, `--check` and `--diff` exit 1 and say to run `sheath lock <dir>`.
- **`--static`**, with `--check`, compares only what the files say. It imports nothing, starts
  no MCP server and needs no secrets, so it runs anywhere. It cannot see what only a full
  capture records: the instructions as sent and the tools an MCP server lists.
- **`--probe`** is the only option that calls a model: one minimal request per configured model
  (the top agent's, each role's and each spawn model), to record the snapshot it answers as. It
  costs a little and needs each model's key.

`sheath validate` also prints static drift as `notice:` lines, so the edit loop shows it before
any run.

### Reading a drift report

```text
$ sheath lock my-agent --check
sheath: this run differs from my-agent/sheath.lock
  ! security: agent.bundles ["code", "files"] -> ["code", "files", "web"] (sheath.toml)
  ! security: tool fetch_url added (new built-in tool; sheath.toml)
  ! security: tool read_document added (new built-in tool; sheath.toml)
  ! security: tool web_extract added (new built-in tool; sheath.toml)
  ! security: tool web_search added (new built-in tool; sheath.toml)
  + prompt: bundle.web added (sheath.toml), 1 line; see: sheath lock --diff my-agent
To accept these changes: sheath lock my-agent
```

- **Security lines come first, marked `!`.** They are the changes that widen what the agent can
  do or weaken a protection: `sandbox.backend`, `sandbox.network`, `sandbox.require_isolation`,
  `sandbox.pip_packages`, `sandbox.preinstalled`, `fetch.allow_private_hosts`,
  `fetch.allowed_schemes`, the model's `provider`, `base_url`, `azure_endpoint`,
  `client_factory`, `api_key` or `store` (`model.store`), any tool added, a bundle added,
  `behaviors.todos` turned on, a changed or added file under `tools/`, `spawn` enabled or
  widened, a role added, a role's `can_spawn` turned on, its `write_to` or `message_to`
  widened or its time limit made longer, any change to an MCP
  declaration, any change to the content screen or to what it trusts (except its `timeout_s` and
  `scan_whole_bytes`), and any override of a protective fragment. Never accept a `!` line you have
  not read.
- **Then the other changes**, marked `~` (changed), `+` (added) or `-` (removed), by kind:
  config, prompt, tool, mcp, code, model. A prompt line points at `--diff` for the text.
- **Each line names its source where it can be told**: the file the change came from
  (`sheath.toml`, the agent's instructions file, `agents/<name>.toml` or `agents/<name>.md`,
  `tools/...`), the MCP server, the environment variable that set the value
  (`SHEATH_SANDBOX_BACKEND`), or the version that changed. Text in the instructions as sent that
  comes from no profile file says `not from a profile file`, and a change whose source cannot be
  told says `source unknown`.
- **Versions are context, not drift.** A sheath or framework upgrade alone passes `--check`. When
  a version changed, it is named as a possible source of the other lines, for example
  `(sheath.toml or sheath 0.5.0 -> 0.6.0)`: a moved default looks the same as an edit.
- `not checked: ...` names what could not be compared (an unreachable MCP server), and
  `not locked: ...` what a host supplied (below).
- The report ends with the command that accepts it: `To accept these changes: sheath lock <dir>`.

The effective configuration includes what the environment sets: `SHEATH_SANDBOX_BACKEND=local`
on a profile locked with the default `container` is reported as
`! security: sandbox.backend container -> local (SHEATH_SANDBOX_BACKEND)`.

### The check at run time

A `Sheath` built with `Sheath.from_profile`, and so `sheath run`, compares every conversation
with the lock. Its first top-agent request, and the first request of each declared role, are
compared with what the lock recorded; the static drift (configuration, code, files) is added to
every conversation's report. **Drift never changes the request and never stops the run.** The
report is given once per conversation:

- as a status event with `tool="sheath"` (to `on_status`, and as a `sheath.status` event in
  `agui_stream`);
- as a `SheathDriftWarning` (a `UserWarning`);
- on stderr, in `sheath run`.

A profile without a lock runs as before, with a one-line notice:
`no sheath.lock in my-agent; run sheath lock my-agent to pin this profile`.

Python's default warning filter shows an identical warning once per process; the status event
is given every conversation. A host that wants every warning uses the `"always"` filter. A host
that wants drift to stop the run escalates it:

```python
import warnings
from sheath import Sheath, SheathDriftWarning

warnings.filterwarnings("error", category=SheathDriftWarning)
agent = Sheath.from_profile("my-agent")
agent.solve("...")    # raises SheathDriftWarning on drift
```

Escalated, the top agent's drift raises before the drifted request reaches the model, and every
later request of that conversation (another `aask`, a follow-up AG-UI message) raises too, so no
drifted request is ever sent. A model snapshot drift, found when the first answer arrives,
stops the conversation's later requests the same way. A declared
role's drift stops that role before its request is sent: its task fails with a short fixed
message, `sub-agent stopped: profile drift (see the lock report)`, so the model that delegated
never sees the report. The warning is raised from `solve`, `asolve` or `aask` when the turn
ends. In
AG-UI (`agui_stream`) escalated drift arrives as an exception out of the stream, not as a
`RUN_ERROR` event.

What the run-time check does not cover:

- **Sub-agents spawned on the fly** (not declared in `agents/`) are not checked. Their
  instructions come from the locked `subagent` fragment, and the spawn policy is locked config.
- **The snapshot check** covers the top agent's first response only, and only when sheath builds
  its client from the profile's `[model]`: a host `client` may run another model, so its
  answers are not compared with the snapshot. A `client_factory` alone serves the sub-agents;
  the top agent's client is still the profile's, and it is still checked.
- `sheath lock`'s own capture never triggers the check.

### What is not locked: host additions

The lock covers the profile folder only. What a host adds in Python is never locked and never
reported as drift: `tools=`, `agent_kwargs`, `subagent_middleware`, a `client` or
`client_factory`, AG-UI frontend tools, and keyword values the host passes to `from_profile` or
per call (`config`, `bundles`, `spawn`, `behaviors`, `prompt_overrides`, `agent_instructions`,
`subagents`), and `on_publish` when an agent selects the `deliver` bundle, which it switches on
(named `on_publish (enables the deliver bundle)`). They are named on one line, with any locked
value they replace marked:

```text
not locked: tools, default_options.store (overrides the locked value), client
```

Even then, edits to the profile's own files (`instructions.md`, `instructions/`, tool-description
overrides) are still compared, the way `--static` compares them; an `instructions.md` edit is
not, when the host's `agent_instructions` are sent in its place.

### In CI

Run the static check on every change; it needs no secrets and starts nothing:

```bash
sheath lock --check --static my-agent
```

Where the MCP servers are reachable (and their `{ env }` variables are set), run the full check
too, which also compares the instructions as sent and every server's tools:

```bash
sheath lock --check my-agent    # exit 1: drift; exit 3: a server could not be reached
```

A failing check means a change that nobody re-locked. Review it with `sheath lock --diff
my-agent`, then accept it with `sheath lock my-agent` and commit the new lock with the change.

`sheath test` runs the profile's test cases against the real model where the key is available
(section 12).

## 12. Testing a profile: sheath test

A test case is a task with deterministic checks on what the run produced. `sheath test` runs
each case with the profile, the real model and the real tools, and reports pass or fail per
check. A pass or a fail means the same thing every time: no model grades the answer.

**Running tests runs the profile for real.** Its Python tools are imported, its MCP servers
started, and its tools' side effects happen: a tool that sends mail sends it. Every case calls
the model, so it costs money. Point side-effecting tools at test systems while testing, through
the profile's `{ env = "NAME" }` references, so the same profile reaches the test system or the
real one depending on the environment:

```toml
[mcp.crm]
command = "uvx"
args = ["example-crm-mcp"]
env = { CRM_URL = { env = "CRM_URL" }, CRM_TOKEN = { env = "CRM_TOKEN" } }
```

```bash
CRM_URL=https://crm-test.example.com CRM_TOKEN=... sheath test my-agent
```

The lock records the variable's name, not its value, so this is not drift. A tool in `tools/`
can read an environment variable itself (`os.environ`) to choose its target; the lock digests
the tool's code, not the variable.

### A test case

A case is one file, `tests/<name>.toml`; the case's name is the file name without `.toml`. The
example profile has two, [`tests/revenue-change.toml`](../examples/profiles/csv-analyst/tests/revenue-change.toml)
and [`tests/top-region.toml`](../examples/profiles/csv-analyst/tests/top-region.toml):

```toml
# Q2 total = 312 + 188 + 300 = 800; Q3 total = 342 + 176 + 382 = 900.
# percent_change(800, 900) = +12.50%.
task = "What is the percent change in total revenue from Q2 to Q3?"
inputs = ["fixtures/sales.csv"]
timeout_s = 300

[[check]]
# The figure, bounded: accepts 12.5 and +12.50; rejects -12.5, 112.5 and 12.55.
answer_matches = '(?<![\d.\-−])\+?12\.50?(?!\d)'

[[check]]
tool_called = "run_python"
```

- `task` (required) is what the agent is asked.
- `inputs` lists files or folders in the profile folder to stage for the run (default none). A
  file is staged read-only with `add_input` at `inputs/<id>/<name>`, and the task gets a line
  naming it: `Input files: inputs/sales.csv/sales.csv (handle h1).` A folder is staged with
  `add_input_tree` at `inputs/<id>/`, and links inside it are skipped. The id is the file or
  folder name; a name already taken gets `-2`, `-3`, ...
- `timeout_s` (default 600) is how long the model run may take. It bounds the run only, not
  building the agent, starting MCP servers or staging the inputs. A tool call already running
  when the time is up (a `run_python` call, say) can run past `timeout_s`, until its own limit
  (`[sandbox] timeout_s` for `run_python`).
- Each `[[check]]` table holds exactly one check. A case needs at least one.

The checks:

| Check | Passes when |
|---|---|
| `answer_contains = "revenue"` | The final answer contains the text (case-sensitive). |
| `answer_not_contains = "I estimate"` | The final answer does not contain the text. |
| `answer_matches = '(?i)\beast\b'` | The Python regular expression matches somewhere in the answer (`re.search`). |
| `tool_called = "run_python"` | The top agent or any sub-agent role called the tool. The report names which. |
| `tool_not_called = "fetch_url"` | No agent called the tool. A failure names the agent that did. |
| `file_exists = "outputs/report.csv"` | The path exists in the run's workspace after the run. |
| `handle_kind = "dataframe"` | The run produced at least one handle of this kind: `json`, `text`, `dataframe` or `binary`. Staged inputs do not count; the saved output of a script that printed a lot does, as `text`. |

A tool is named as the model sees it, as in the report's `tools:` line. The final answer is
the text after the run's last tool result (`Result.final_text`). Write single-quoted TOML
strings for regular expressions, so a backslash stays a backslash.

The rules, checked when the cases load, before any case runs:

- Unknown keys and unknown check kinds are errors, and each error names the file, the key and
  the fix, as in `sheath.toml`.
- An input must stay inside the profile folder, and a `file_exists` path inside the workspace:
  an absolute path or a `..` segment is an error. An input that is a link resolving outside the
  folder is an error too. (A `file_exists` path that a link carries out of the workspace fails
  its check at run time, and what it points to is not looked at.)
- An input that is the profile folder itself (`"."`), its `sheath.lock`, or a path through a
  `.env` or `.sheath` is an error: staged, the model could read the secrets, the lock or old
  workspaces. Name the fixture files, or a fixtures folder.
- An input that does not exist, and a regular expression that does not compile, are errors.
- A case has no `[behaviors]`, model or instructions of its own. It tests the profile as it is;
  to compare models, use `--model`.

`sheath schema --test` prints the JSON Schema for case files.

**Make the expected answer exact, and say where it came from.** Put a small fixture in the
profile, compute the answer from it by hand or with a script, and write the computation in a
comment in the case, as the example does. Check the figure, not the wording around it, and
bound the figure. A bare `answer_contains` with a number also matches bigger or negative
numbers: `answer_contains = "12.5"` passes for `-12.5%`, `112.5%` and `12.55%`. The example's
`answer_matches` above refuses a digit, a point or a minus sign before the figure and a digit
after it, so it passes for `12.5%` and `+12.50%` and for none of those.

Keep fixtures in a folder of their own, such as `fixtures/`, and stage that folder or its
files. A folder input stages everything in it, so a fixtures folder should hold no secrets.

Test cases and fixtures are not part of the agent: the lock does not record them, so adding or
editing one is not drift. Only files under `tools/` are digested, so keep fixtures out of
`tools/`.

### Running the cases

```bash
sheath test my-agent                       # every case, one at a time
sheath test my-agent revenue-change        # only the cases named
sheath test my-agent -j 4                  # up to 4 cases at once
sheath test my-agent --model gpt-5-mini    # the top agent on another model
sheath test my-agent --json                # one JSON document on stdout
sheath test my-agent -v --root work        # live tool status on stderr; workspaces under work/
```

Each case runs in a conversation of its own. A case that fails, times out or raises does not
stop the others. It needs what `sheath run` needs (section 1): the model's key, and a
container runtime unless the profile or `SHEATH_SANDBOX_BACKEND=local` selects the local tier.

The exit code:

- **0**: every case passed.
- **1**: a check failed. Also 1, before any case runs, when the profile or a case file has
  errors, a named case does not exist, the profile has no cases, or the command line is wrong
  (an unknown flag, `-j abc` or `-j 0`, no folder).
- **2**: a run error in any case (the model call failed, the run timed out, the run
  [did not finish](conversations.md#incomplete-runs-and-warnings), building the agent raised). 2 wins
  over 1.

The text report has a summary line, then for each case `PASS`, `FAIL` or `ERROR`, each check
with its result, the final answer, the tools used, the lock check's notices (`lock:`), and the
kept workspace. Here the first case is from a real run of the example with the local sandbox
(so the lock check reports the backend). The second is an illustrative wrong answer, not from
a run:

```text
$ SHEATH_SANDBOX_BACKEND=local sheath test csv-analyst --root work
sheath test csv-analyst: 2 cases, 1 passed, 1 failed, 0 errors

PASS revenue-change (28.9s)
  pass answer_matches "(?<![\\d.\\-\u2212])\\+?12\\.50?(?!\\d)": the answer matches "(?<![\\d.\\-\u2212])\\+?12\\.50?(?!\\d)" (found "+12.50").
  pass tool_called "run_python": tool "run_python" was called by the top agent.
  answer: **+12.50%** — total revenue increased from **800 in Q2** to **900 in Q3**.

          Summed `revenue` for each `quarter` across all regions; calculated `(900 − 800) / 800 × 100`.

          Checked all 6 rows: no missing, duplicate, or unparseable values; no rows dropped.
  tools: todos_add, list_files, run_python (x4), todos_complete (x2), percent_change
  lock: sheath: this run differs from csv-analyst/sheath.lock
          ! security: sandbox.backend container -> local (SHEATH_SANDBOX_BACKEND)
        To accept these changes: sheath lock csv-analyst
  workspace: /home/me/work/test-revenue-change-088b45e5

FAIL top-region (23.2s)
  FAIL answer_matches "(?i)\\beast\\b": looked for a match of "(?i)\\beast\\b" in the answer; none found. Answer: "North, with 342."
  FAIL answer_matches "(?<![\\d.,\\-\u2212])382(?![.,]?\\d)": looked for a match of "(?<![\\d.,\\-\u2212])382(?![.,]?\\d)" in the answer; none found. Answer: "North, with 342."
  pass tool_called "run_python": tool "run_python" was called by the top agent.
  answer: North, with 342.
  tools: run_python
  lock: sheath: this run differs from csv-analyst/sheath.lock
          ! security: sandbox.backend container -> local (SHEATH_SANDBOX_BACKEND)
        To accept these changes: sheath lock csv-analyst
  workspace: /home/me/work/test-top-region-ced77e12
```

**The workspace is kept**, with every script, handle and file of the run, so you can see why a
check failed. Without `--root`, each case's workspace is a fresh
`./.sheath/sessions/test-<case>-XXXXXXXX` under the current directory; delete old ones with
`rm -rf .sheath/sessions`. With `--root R` they are in `R/.sheath/sessions/`.

**`--json`** is for a coding agent or CI. stdout holds exactly one JSON document, whatever
happens; notices and error lines go to stderr. A run gives the report: `profile`,
`model_override`, `exit_code`, and `cases`, each with `name`, `passed`, `checks` (`kind`,
`value`, `passed`, `detail`), `final_text`, `tools_used` (`[agent, tool]` pairs; agent `null`
is the top agent), `drift` (the lock notices, or `null`), `workspace`, `error` and `seconds`.
When the cases cannot run (a wrong command line, a case file with errors, an unknown case, no
cases), it gives `{"profile": ..., "errors": [...], "exit_code": 1}`; each error has `file`,
`key`, `message` and `fix` when it came from a file, or `message` alone. `profile` is `null`
when the command line could not be read. An unexpected failure of `sheath test` itself gives
the same form with `exit_code` 2, its message redacted of the profile's declared secrets. A
tool's own `print()` goes to stderr under `--json`. Output written straight to the process's
stdout, such as a subprocess the tool starts without capturing its output, is not redirected:
capture it in the tool.

**`--model NAME`** runs the top agent on another model, to compare models on the same cases.
It covers the top agent only: roles in `agents/` and spawned agents keep the model they have.
The report says `model overridden: NAME`, and the lock check reports the changed model as drift,
which is expected here.

**Drift.** A `lock:` block in a case's report holds what the lock check said about the run: a
drift report means the profile no longer matches its `sheath.lock` (read it as in section 11),
`no sheath.lock in ...` that it has none, and `not locked: ...` what a host added in Python.
Drift never fails a case and never changes the exit code, even in a host that escalates
`SheathDriftWarning` to an error: `sheath test` reports it, and does not raise it.

### The loop

The loop for a person or a coding agent editing a profile:

1. Edit a file.
2. `sheath validate my-agent` until it prints `ok`.
3. `sheath test my-agent`. Read the report: each failed check, the answer, the tools used, and
   the kept workspace.
4. Iterate until every case passes. When the agent's answer was right and the check was wrong,
   fix the check and say so; never loosen a check just to make it pass.
5. `sheath lock --diff my-agent` for the person who owns the profile to review, with every `!`
   line from `sheath lock --check my-agent` (section 11).
6. `sheath lock my-agent`, and commit the new lock with the edit and its test cases.

### From Python

```python
from sheath import test_profile

report = test_profile("my-agent")        # every case; test_profile(path, ["name"]) for some
print(report.format())                   # the text report
assert report.exit_code == 0, report.format()
```

`test_profile(path, cases=None, *, model=None, jobs=1, root_dir=None, on_status=None,
**kwargs)` takes a folder or a loaded `Profile`, and returns a `ProfileTestReport`:
`.cases` (each a `CaseResult`), `.exit_code` (0, 1 or 2, as the CLI's), `.format()` (the text
report) and `.to_json()` (the `--json` report as data). A profile with no cases gives an empty
`.cases` and exit code 1, as the CLI's. `atest_profile` is its async twin. Other keywords are
`Sheath.from_profile` keywords (section 8), so a host can pass `on_publish=` or its own
middleware.

These raise before any case runs:

- `jobs` below 1 raises `ValueError`.
- `model=` combined with a host `client=`, `config=` or `subagents=` raises `ValueError`, since
  those decide the model themselves.
- A keyword that is not a `Sheath.from_profile` keyword (a typo) raises `TypeError`, as does
  one of the runner's own (`_observe`, `_lock_folder`, `_lock_warn`, `_lock_check`).
- A profile or case file with errors raises `ProfileError`.

pytest does not collect `test_profile` or `atest_profile` when a test module imports them, so
the code above can sit in a host's own test suite.

### In CI

Run the static lock check on every change; it needs no secrets, starts nothing and costs
nothing:

```bash
sheath lock --check --static my-agent
```

Run `sheath test` where the model key and the MCP servers (with their `{ env }` variables) are
available, and where spending on the model is acceptable: on a schedule, before a release, or
on changes to the profile. Its exit code fails the job; `--json` gives a report the job can
keep, and the kept workspaces show what each case did.

```bash
sheath test my-agent --json > sheath-test.json
```

## 13. The content screen

The content screen scans text from sources you don't trust, such as mail and web pages, before the
model reads it, and tells the model when it finds what looks like planted instructions. It is off by
default. It is a filter that guesses, not a security boundary.
[The content screen](content-screen.md) says how it works, how to
[choose and connect a model](content-screen.md#2-choose-and-connect-a-model), and what it does not
do. This section shows how to set it up in a profile.

```bash
pip install "sheath[screen]"
sheath-prefetch-screen        # once on each machine: downloads the default classifier, about 142 MB
```

```toml
# sheath.toml
[screen]
enabled = true
# on_flag = "withhold"        # default "annotate": the model gets the text with a notice
# on_error = "pass"           # default "withhold": text that could not be checked is held back
# trust_inputs = true         # default false: uploads are scanned

[fetch]
trusted_hosts = ["wiki.example.com"]     # exact host names whose pages are trusted, over https only

[tools]
python = ["tools.warehouse:query"]
trusted = ["query"]                      # the tool's name, not its reference

[mcp.graph]
url = "https://mcp.example.com/graph"
trusted_tools = ["sharepoint_get_file", "sharepoint_list_folder"]

[mcp.graph.trust_rules]                  # for a tool that returns mail and files
graph_request = "tools.trust:files_of_our_site"
```

**A tool that is not named is untrusted.** Here every other tool of the `graph` server is, its mail
tools among them, and so is a tool the server adds later. Trust only sources whose content nobody
outside your organization can write.

A rule is a function that gets the call's arguments as a `dict`. The call is trusted only if it
returns `True`. Put it in `tools/trust.py`:
[copy `files_of_our_site` and its pattern](content-screen.md#3-say-what-you-trust) and change the
site. A wrong rule lets text through unscanned, so read [Rules](content-screen.md#rules) before you
write one of your own.

**What a server says about its tools is not scanned**: names, descriptions and parameters go to the
model as they are. Declare only servers whose operator you trust.

- **MCP names are the server's own**, without your `tool_name_prefix`. With `allowed_tools`, a
  trusted name must be in that list.
- **`[tools.trust_rules]`** gives your own Python tools rules in the same way:
  `query = "tools.trust:only_public_tables"`.
- **A role** in `agents/` takes `trusted`, `trusted_tools` and `trust_rules` in its own file, for its
  own tools, and inherits none from `sheath.toml`. `[screen]` is for all agents, and only
  `sheath.toml` has it.
- **What scans** is yours to choose. sheath's default is a starting point: pick a model that fits
  your texts, hardware, licence rules and where your data may go, and name it with one of:

  ```toml
  [screen]
  enabled = true
  classifier = "tools.screens:MY_MODEL"       # a model or a screen of your own, in tools/screens.py
  # judge_model = "gpt-5.4-mini"              # or a hosted model, through the profile's provider
  ```

  `classifier` names a `ScreenModel`, which
  [describes a classifier that runs on your machine](content-screen.md#a-classifier-on-your-machine),
  a screen object, or a function without arguments that returns one of these. A class is refused.
  Download the files of a `ScreenModel` with `prefetch`, as `sheath-prefetch-screen` gets only the
  default. `judge_model` needs no download, but **sends the untrusted text to the model's provider**
  and costs tokens for every scan.

**What is checked, and when**

- `sheath validate` refuses wrong keys, sheath's own tool names, patterns, and a trusted MCP tool
  that `allowed_tools` leaves out. It prints a notice for some likely mistakes, such as a name with
  the server's prefix. It imports no code and connects to no server, so it can't tell whether a tool
  with that name exists, or whether the classifier is installed.
- `sheath run` ends with an `error:` line if the extra, the model or a reference is missing. A model
  file with a wrong checksum shows only at the first untrusted text, which is then not checked.
- **A name that no tool has is not an error.** `sheath lock` and `sheath lock --check` print a
  notice for it, and a run gives a warning in the log and through `on_status`.

**The lock** records these settings where they differ from the default, so a profile without them has
the same lock as before. A change to one is a `!` line, except to `timeout_s` and
`scan_whole_bytes`. If a later sheath version has another default, the lock does not show it. Rules
and the classifier are recorded by reference, and the files in `tools/` by digest.
`sheath lock` imports the rules but not the classifier, so a broken `classifier` shows only at
`sheath run`. `--probe` does not ask the `judge_model`.

**From Python**, `Sheath.from_profile(profile, tools=...)` replaces the profile's tools and drops its
marks and rules, so mark your own tools again with `config=` and `trust_rules=`. Tools you give for
one call (`solve(task, tools=[...])`) join the profile's and go by name: one that has a trusted name
is trusted. A `config=` you pass replaces the profile's whole `SheathConfig`: of the settings here,
whether the screen is on, the names in `trusted` and `trusted_tools`, and `trusted_hosts`. The
profile's `trust_rules`, its roles' own marks and its `judge_model` or `classifier` stay.
