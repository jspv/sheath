# Changelog

0.2.0 is a breaking release: the project was renamed, the default model and several defaults
changed, and the minimum framework versions rose. Entries marked **Breaking** or
**Behavior change** need action when upgrading from `tether-harness` 0.1.x.

0.3.0 breaks one call: `read_file` takes a 1-based `start_line` in place of the 0-based `offset`.

0.4.0 adds sub-agents, runtime sub-agents and messaging (all experimental) and caps
`agent-framework-core` below 1.25.

0.4.1 confines sub-agent writes to their folder and granted paths (a behavior change for
sub-agents that wrote elsewhere) and adds `wait_for_message` and `subagent_middleware`.

0.5.0 moves to `agent-framework-core` 1.29 and MCP SDK 2.x (both now required, with
`tenacity`), keeps MCP progress and logging reaching `on_status` under MCP 2.x and across
reconnects, and requires hosts to close conversations that hold an MCP server before the event
loop ends.

0.5.1 fixes `@tool`-decorated tools, which reached the model under the name `tool`.

0.6.0 adds agent profiles (a folder that defines an agent, with a lock file and tests), handles for
results of any type, and a session transcript that is **on by default**. When upgrading:
- A conversation's workspace moved from `<root_dir>/<id>` to `<root_dir>/.sheath/sessions/<id>`.
  Move the ones you kept.
- A `root_dir` for one-shot runs that holds code your program loads is refused.
- `SpillLimitExceeded` is gone: read `Result.warnings`. An unfinished run now sets `Result.error`.
- If the transcript must not hold content, set `SheathConfig(transcript="metadata")` or `"off"`.

0.6.1 fixes tool approvals over AG-UI, keeps the host's file tools and sub-agents' scripts inside
the paths they may use when sessions share a workspace, and refuses a workspace that shares files
with the host's Python. Sub-agents that you declare are no longer experimental. Read "When
upgrading" below: some setups that worked now raise.

0.7.0 adds the content screen, off by default: it scans text from sources you don't trust for
planted instructions before the model reads it. It also fixes runs with the Ollama client, which
always failed.

## 0.7.0 — 2027-01-01

When upgrading:
- Nothing has to change. The content screen is off by default, and with it off the model reads what it
  read before, apart from the fix for malformed data URIs below.
- To use the screen, install the new extra `sheath[screen]`, run `sheath-prefetch-screen` once, and
  set `SheathConfig(screen=ScreenConfig(enabled=True))`. See
  [Content screen](docs/content-screen.md).
- A workspace that was used with the screen off, or by an older version, counts as holding untrusted
  text once the screen is on. More is scanned there, and nothing else differs.

### Documentation
- The README is now a short introduction. Its guides and reference tables are pages in
  [`docs/`](docs/), one for each topic.
- The package metadata says Linux and macOS. It said that any system would do, but sheath does not
  start on Windows, as it uses Unix file locks.

### Model providers
- **Fix:** every run with MAF's Ollama client (`agent_framework_ollama`) failed, as sheath sent it the
  option `store`, which it does not have. It is left out now, as it is for the Anthropic client.

### Content screen
- **New:** the content screen, an opt-in filter for planted instructions. Each tool result is trusted
  or untrusted by what you declare, before the tool runs. Untrusted text is scanned when it is about
  to reach the model. What is flagged reaches the model with a notice in front, or is withheld
  (`on_flag="withhold"`); what could not be checked is withheld, or passed with a notice
  (`on_error="pass"`). It covers sub-agents too. It guesses, and is not a security boundary.
- **New:** a tool that nobody marked is untrusted. Mark your own tools with
  `ScreenConfig.trusted_tools`, tools of MCP servers with `ScreenConfig.trusted_mcp_tools`, web pages
  with `FetchConfig.trusted_hosts` (only over `https`), and uploads with `trusted=True` on
  `add_input` and `add_input_tree` (and their async forms) or with `ScreenConfig.trust_inputs`.
  `trust_rules=` takes a function that decides from the arguments of each call. A sub-agent you
  declare has its own marks, `SubagentSpec.trust`.
- **New:** you choose what scans, with `screen=`: a classifier on your machine (`LocalScreen` with a
  `ScreenModel` that describes it), a hosted model (`JudgeScreen`, which sends the text to its
  provider), or an object of your own. The default is a small local classifier to start with; it needs
  the extra and one download of about 142 MB.
  [Choose and connect a model](docs/content-screen.md#2-choose-and-connect-a-model) shows how, and
  what we measured.
- **New:** profiles have a table `[screen]`, the keys `trusted` and `trusted_tools`, and tables
  `trust_rules`. `sheath.lock` records them where they differ from the default, so existing locks stay
  as they are. See [the profile guide](docs/customizing.md#13-the-content-screen).
- **New names** in `sheath`: `ScreenConfig`, `ToolTrust`, `ContentScreen`, `Verdict`, `JudgeScreen`
  and `ScreenUnavailable`. New keywords `screen=` and `trust_rules=` on `Sheath`, `solve` and
  `Session.create`. A new command, `sheath-prefetch-screen`, with `--path` for a copy of your own. A
  new instruction fragment `screen`, sent only while the screen is on. New transcript event `screen`.
- While the screen is on, a chat client with `include_detailed_errors` is refused with `ValueError`:
  the text of a tool's exception would reach the model unscanned.
- **New:** an example, [`examples/content_screen.py`](examples/content_screen.py), for a Microsoft
  Graph MCP server.

### Also with the screen off
- **Fix:** a tool result with a malformed data URI (no comma, or its first comma inside a quoted name)
  now gives the model `Error: <tool> returned a <type> that could not be read.` Before, sheath stored
  an empty or damaged handle for it.
- Handle records in `.sheath/` have two more fields, `trust` and `digest`, and each workspace has a
  small state file `.sheath/trust`. `InputTree` has a field `trusted`, and `sheath.FRAGMENTS` one more
  entry. The model sees none of this.

## 0.6.1 — 2026-12-29

When upgrading:
- Stop programs that still use sheath 0.6.0 on a workspace, and remove any `sheath-...` container
  they left running there. Sub-agents' runs can't detect those containers or keep them out.
- If a profile with sub-agent roles or `[spawn]` has a `sheath.lock`, run `sheath lock <dir>`
  again: sheath's own instructions to the agent changed, so the old lock reports drift.
- A workspace with a hard link to the host's Python program, sheath or its dataframe packages is
  refused. Use another `root_dir`, reinstall the environment in it with copies, or accept the risk
  with `allow_importable_root=True`: see "MCP, containers and dataframes" below.
- Some sub-agent settings that were accepted or ignored now raise: see "Sub-agents" below.

### Sub-agents
- Sub-agents that you declare (`SubagentSpec`, or role files `agents/<name>.toml`) are no longer
  experimental. Runtime sub-agents (`spawn_subagent`) and messaging still are, and so are the
  role fields that turn them on, `can_spawn` and `message_to`.
- New: `timeout_s` on `SubagentSpec` and in role files gives one sub-agent its own limit on a
  task's working time, longer or shorter than `subagent_task_timeout_s`. What it spawns can't go
  above it. `sheath.lock` records it when set, and lists a longer limit as a security change.
- **Behavior change:** `can_spawn=True` without `spawn=SpawnPolicy(...)` on the same call was
  ignored and now raises `ValueError`. Pass a policy, or set `can_spawn=False`.
- **Behavior change:** these were accepted and are now refused:

  | Refused | Write instead |
  |---|---|
  | `description` that is blank or not a string (also in a role file) | say what the sub-agent is for |
  | `max_round_trips` such as `2.5` or `True` | an integer of at least 1, or leave it out |
  | `subagent_task_timeout_s` of `nan`, `inf` or `True` | a number above 0, or `None` for no bound |
  | `subagent_max_concurrent` such as `1.5` or `True` | an integer of at least 1 |
  | `tools` that is not a tuple or list, such as a set | `tools=(a, b)` |

  With `spawn=` alone, 0 and negative values of `subagent_max_concurrent` and
  `subagent_task_timeout_s` are now refused too, as they already were with `subagents=`.

- **Behavior change:** with the `container` sandbox, code that a sub-agent runs with `run_python`
  can write only in its own folder and the paths granted with `write_to`, as its file tools
  already did. The rest of the workspace is read-only to it, and `HOME` is `/tmp`. If a sub-agent's
  scripts write elsewhere, grant those paths. The `local` sandbox does not enforce this. See
  [Runtime sub-agents and messaging](docs/sub-agents.md#runtime-sub-agents-and-messaging-experimental).
- **Behavior change:** when several sessions share one `root_dir`, a sub-agent's `run_python`
  waits for the other sessions' scripts to end. After `sandbox.timeout_s` plus 30 seconds it gives
  up with an error that says another session is running there. The other sessions' scripts that
  start after it wait in turn, with the same limit and error: with Podman until its container is
  set up, with Docker until its script ends. Conversations each have a workspace
  of their own, so this concerns only one-shot runs and `Session`s that you give the same root.
- **Behavior change:** an agent is now told where each of its sub-agents may write, and to give
  them full paths from the workspace root.
- **Behavior change:** a sandbox of your own (`SandboxExecutor`) must accept a keyword argument
  `writable` in `run_code`: sheath passes it when a sub-agent that may not write everywhere calls
  `publish_handle`. To confine sub-agents' code, it must also apply `delegation.write_scope()`.

### AG-UI and CopilotKit
- **Fix:** tool approvals work over AG-UI. For a tool with `approval_mode="always_require"`, the
  user's reply used to fail with "No pending approval interrupt found". Now a `resume` entry
  approves, rejects or cancels the call, and can change its arguments. Only `resume` approves; a
  tool result does not. A new user message without `resume` cancels what is pending. Pending
  approvals are lost when the conversation closes or the program restarts. See
  [AG-UI and CopilotKit](docs/ag-ui.md).
- **Behavior change:** outside AG-UI, a run that calls a tool with `approval_mode="always_require"`
  has a `Result.error` that names the tool. Before, it ended with an empty answer and no error. When
  a sub-agent calls such a tool, its task fails, and its parent is told why.
- **Fix:** a tool output with a top-level `accepted` key no longer gets lost on the next turn. The
  model, and the client in later message snapshots, see it as `{"result": <output>}`.
- **Behavior change:** a replayed tool result goes to the nearest call before it with its id, and
  is dropped if there is none. Before, it could go to a later call.
- **Fix:** the CopilotKit example runs again: its MCP server did not start with MCP SDK 2.x.
- **New:** the example has a tool that needs approval, and a prompt with Approve and Reject.
- **Behavior change:** the `agui` extra requires `agent-framework-ag-ui` below 1.10. sheath uses
  private parts of it, so each new minor version is tested first.

### Workspaces that sessions share
- **Fix (security):** when two sessions used the same `root_dir`, a script of one could swap a
  folder for a symbolic link just when a tool of the other used it, and so make the host write,
  read or publish files outside the workspace. Now `read_file`, `list_files`, `write_file`,
  `edit_file`, `search`, `read_document`, `publish_file`, `publish_handle`, the folders made for
  sub-agents, `Result.files` and the removal of a workspace never follow a link put there
  meanwhile. Conversations each have a workspace of their own, so this concerned only one-shot runs
  and `Session`s given the same root. Still don't put one session's root inside another's.
- **Behavior change:** `search` uses its slower Python scan while another session's script runs in
  the workspace, or where file locks don't work. While ripgrep runs, a script of another session
  that is to start waits. Without ripgrep, a `glob` that ends in `**` now finds files.
- **Behavior change:** `list_files`, `Result.files` and the Python scan of `search` go 64 folders
  deep and leave out paths over 1024 bytes. The two tools say how many they left out;
  `Result.files` leaves out the deeper ones without saying so.
- **Behavior change (security):** a handle's file must be in `handles/` or `inputs/`, as sheath's
  own are. A manifest record with another file is not restored, and that file is not looked at.
  `HandleStore.register`, `adopt` and `put_input` raise `ValueError` for one.
- **Fix (security):** `search` ignores the host's ripgrep settings file (`RIPGREP_CONFIG_PATH`).
  With `--follow` in it, a link in the workspace led the search outside.

### MCP, containers and dataframes
- **Fix:** the error for an MCP server that can't be connected gives the server's name (before,
  only a Python object's address).
- **Fix:** interrupting a run, for example with Ctrl-C, removes its container. Before, the script
  could go on running in it.
- **Fix:** Docker and Podman no longer keep a copy of what a script prints in a log of their own.
  Podman's could outlast the container, and Docker's has no size limit by default. So `docker logs`
  and `podman logs` can't read the output of sheath's containers.
- **Fix:** a script that fails without writing to stderr, as with `sys.exit(1)`, now has an `error`
  with its exit code. Before, `error` was empty. That message also says so if the script's output
  could not be read in full; the one for a script that crashed or was killed does not.
- **Behavior change (security):** a workspace that holds a hard link to the Python program itself, or
  to a file of sheath or of a package that reads dataframes (pandas, pyarrow and what they need), is
  refused: a one-shot run, a `Session` or a conversation raises `UnsafeRootError`. A script could
  change through it what the host runs next. The link can come from a virtual environment inside the
  workspace: some installers make hard links, such as `uv` on many Linux disks, though not by default
  on a Mac. Use another `root_dir`, or set `link-mode = "copy"` for `uv` (under `[tool.uv]` in
  `pyproject.toml`, or in `~/.config/uv/uv.toml` for all projects) and reinstall that environment
  once: `uv sync --reinstall`, or `uv pip install --reinstall` with all its packages if it was made
  with `uv venv`. To accept the risk, set `SheathConfig(allow_importable_root=True)`, which now
  counts for conversations too: the session opens, but dataframes from its scripts are not kept. Hard
  links to the standard library or to other libraries of the host are not detected.
- **Behavior change (security):** the host no longer reads dataframes from a workspace that holds the
  Python program or a link on the way to it, to sheath or to the packages that read them. The session
  opens, but dataframes from its scripts are not kept, and a log warning says why. Use another
  `root_dir` and restart the program. The same goes, until the program ends, for a workspace so large
  that the search for such links takes over 10 s.
- **Fix:** two sessions that open the same new `root_dir` at the same time no longer fail, and
  one that can't open no longer removes a root that another session has written to.

## 0.6.0 — 2026-12-28

### Large results, incomplete runs and the session transcript
See [Large results and handles](docs/handles.md), [Incomplete runs and
warnings](docs/conversations.md#incomplete-runs-and-warnings) and [Session
transcript](docs/transcript.md).

- **Breaking:** `sheath.spill.SpillLimitExceeded` is removed. A tool result over
  `max_spill_bytes` raises nothing: the model gets an error that names the limit and asks for a
  smaller page, and the host gets an entry in `Result.warnings`, a log warning and a status event.
  Delete any import of the exception and read `Result.warnings` instead.
- **Behavior change:** every workspace now gets a log of the run, `.sheath/transcript.jsonl`,
  **on by default and with content**: tasks, tool arguments and results, and answers. It is kept
  or deleted with the workspace. Known secrets are redacted on a best-effort basis only. Set
  `SheathConfig(transcript="metadata")` to leave content out, or `"off"` for no file.
- **Behavior change:** a run that stopped at the tool-loop limit, or ended with an empty answer,
  now has a `Result.error` starting with `incomplete:` (before, `None`). `final_text` is still
  returned. The CLI exits 1 for it, and the evals print `ERROR`, so their totals are not
  comparable with older ones. The limit check is best effort and does not cover AG-UI turns or
  sub-agents.
- **Behavior change:** a tool result of any Python type becomes a handle when it is over
  `spill_threshold_bytes`. Before, only DataFrames, text, bytes, dicts and lists did, and the
  rest went into the conversation whole or cut short. Small results that were plain JSON, text or
  bytes look the same as before; the other types now reach the model as JSON, or as text for an
  object that has no other form, with a note. Large MCP data that is not an image, and content
  items made by a tool's own result parser, are stored too.
- **Behavior change:** `save(id, obj)` in `run_python` keeps the structure of more types, so
  `load(id)` gives back a list for a tuple or set, a number for a number, and `None` for `None`
  (before, their `str()`). Bytes are saved as base64 text (before, as text like `b'...'`). Text
  keeps its line endings.
- **Behavior change:** `emit()` and a last expression convert the same types (before, `str()` for
  anything JSON has no type for); a DataFrame gives row records, or a handle when it is large.
- **Behavior change:** `sandbox.max_output_bytes` defaults to 10,000 (was 8,192). Output longer
  than that is also saved whole as a text handle, up to `max_spill_bytes`, so a script that prints
  a lot now adds to `new_handles` and `Result.handles`.
- **Behavior change:** previews of JSON and text handles are longer: up to 2,000 characters whole,
  otherwise the first and last 1,000 (was the first 800). A summary is at most 4,000 characters,
  so a wide frame's shows fewer columns, with the number left out in `schema_omitted`.
- **Behavior change:** `read_file` and `read_document` refuse everything under `.sheath/`, by any
  name. They also refuse a handle's file that changed after it was created, and `search` lists such a file with an `error` in place of its
  matches. `publish_file` and `publish()` refuse sheath's own directories in another letter case
  or through a hard link too.
- **Behavior change:** the host opens a Parquet file that sandboxed code wrote only after a
  separate process has read it safely, since a malformed one can crash the library that reads it.
  `HandleStore.get()` of a dataframe takes longer, since the file is loaded twice, and raises a `ValueError` for a
  file that crashes the reader, needs over 4 GiB of memory or takes too long. `inspect_handle`
  reports such a file as an `error`. That process does not start, and a log warning says why, if
  Python, sheath or pandas is installed inside the workspace, where a script could change it
  (possible only with `allow_importable_root`).
- **Behavior change:** `max_new_handles` counts the records a script's run tried to add, refused
  ones included, and checking them stops after about 30 seconds.
- **Behavior change:** a `sheath.lock` written before these changes reports drift: the new
  `agent.transcript`, `sandbox.max_output_bytes`, and the description of `search`. Run
  `sheath lock <dir>` again. A host that turns `SheathDriftWarning` into an error cannot run the
  profile until then.
- **New:** `Result.warnings`, a list of problems the run survived. The CLI prints them to stderr.
- **New:** `SheathConfig.transcript`, `[agent] transcript` in a profile, and `transcript_redact=`
  on `Sheath(...)` and `Session.create`, a function applied to every recorded string.
- **New:** a handle's `note` says how the stored value differs from what was returned. A
  DataFrame that Parquet cannot hold (mixed types in a column, duplicate column names) is stored
  as JSON with a note on rebuilding it (before, the call failed).
- **Fix:** a script killed by a signal without writing to stderr, for example when out of memory,
  now has an `error` that says so (before, `null`). The message on refused handle records names
  the reasons.
- **Fix:** a script that ended just after `load()` of a dataframe could hang until its time limit,
  through a pyarrow bug. A direct `pd.read_parquet(path)` still can; see
  [Large results and handles](docs/handles.md#known-issue-a-hang-at-exit).

### Where workspaces are
- **Breaking (security):** with `root_dir` set, a conversation's workspace is
  `<root_dir>/.sheath/sessions/<id>` (was `<root_dir>/<id>`). A client that chose the id could
  name a folder of yours in `root_dir`, which the model could then change and which was deleted
  when the conversation closed, or a package that the host would import from there, outside the
  sandbox. Opening an id whose kept workspace is at the old path raises a `ValueError` that says
  where to move it.
- **Breaking (security):** a one-shot run or `Session` whose `root_dir` holds code that the Python
  program loads (a folder it imports from, its environment, its own package) raises
  `sheath.workspace.UnsafeRootError`; the CLI exits 2. Use a folder of its own, or accept the risk
  with `SheathConfig(allow_importable_root=True)`.
- **Behavior change:** `solve()` / `asolve()` and `SheathConfig(cleanup=True)` no longer delete a
  `root_dir` that was there before the run, with everything in it. The run's own files stay in it
  too. A folder that the run made is still deleted unless `keep=True`.
- **Fix (security):** conversation ids that differ only in letter case shared one workspace on
  filesystems that ignore case, such as the macOS default. The second is now refused.

### Handles, containers and `.env`
- **Fix:** where the filesystem ignores letter case, such as the macOS default, a handle that a
  script saved as `H1` was overwritten by the next automatic `h1`. Automatic ids now step over it,
  and `HandleStore.put(id=...)` raises `HandleIdReuseError` for an id that differs only in letter
  case from another handle's. A script cannot save such an id either, on any system.
- **Fix:** when replacing a handle with `put(id=...)` failed, for example on a full disk, its old
  data was lost. It is now put back.
- **Fix:** with podman, `run_python` often failed when two containers started at once ("container
  uses ID mappings ... doesn't map GID"). The container is now set up before the script
  starts, and that step is tried up to 3 more times. The script itself is started once.
- **Fix:** with podman, a script that ran past `timeout_s` was stopped 10 seconds late. It is now
  killed at once.
- **Fix:** `Sheath(...)` and profiles no longer wait for ever when `./.env` is a named pipe.
  Anything but a regular file is skipped, with a warning to use environment variables.
- **Fix:** with pyarrow 27, storing a DataFrame with 50 or more lists inside each other failed. It
  is stored as JSON.
- **Fix:** `httpx` is capped below 1.0, which sheath cannot be imported with. Installing with
  pre-releases allowed picked it.

### Planning, todos, verification and instruction overrides
- **New:** `Behaviors(plan, todos, verify)`, all off by default, on `Session.create_agent`,
  `Sheath(...)`, `aopen`, `asolve`, `solve` and `SubagentSpec`. `todos` gives the agent the
  framework's `todos_*` tools with sheath's wording over a store on the workspace session; the
  top agent has one list per conversation (in memory, lost on process restart) and a sub-agent
  one per task. `verify` with `todos` re-runs the agent with a nudge while todos stay open,
  bounded by `loop_max_iterations` (top agent) or the framework's default passes (sub-agent); a
  host `loop_should_continue` replaces sheath's loop, turns the gate off and warns.
- **New:** `PromptOverrides` and `Override` (with `FRAGMENTS`, the list of fragments, and
  `PromptOverrides.protective_overrides()`) and `prompt_overrides=` in the same places: append to or replace any of 12 named instruction
  fragments, and replace the description of a built-in tool. Overrides are validated (unknown
  names, dropped placeholders, empty descriptions). A spawned sub-agent inherits its creator's
  behaviors and overrides; a declared role uses only its own. Prompt text never changes what
  code enforces (`safe_path`, sandbox, egress, write scopes).
- **Behavior change:** `todo_provider` in `agent_kwargs` or to `create_agent` now raises
  `TypeError` (it was silently ignored), as do `disable_todo`, `disable_mode`,
  `disable_file_memory` and `disable_web_search`. Use `behaviors=Behaviors(todos=True)`.

### Agent profiles and the CLI subcommands
- **New:** profiles, a folder (`sheath.toml` plus Markdown) that defines one agent: `[agent]`
  (name, description, domain prompt, bundles), `[model]`, `[behaviors]`, `[limits]`,
  `[sandbox]`, `[fetch]`, `[search]`, `[documents]`, `[spawn]`, `[tools]` (Python tools from the
  profile's own `tools/` package or installed packages), `[mcp.<name>]` (stdio or streamable-HTTP
  servers, each built per conversation), `[instructions.override]`, `[tool_descriptions]`,
  `instructions/<fragment>.md` / `.append.md`, and sub-agent roles in `agents/<name>.toml`.
  `format = 1` is required; unknown keys are errors; every error names the file, the dotted key
  and the fix; paths that leave the folder are refused unread; secrets are written as
  `{ env = "NAME" }`, which `[model] api_key` requires (an MCP server's `env` and `headers` also
  accept literals). Load-time notices flag the local sandbox, sandbox network access, internal
  fetch hosts, every MCP server (a stdio one as a program running on the host, outside the
  sandbox), every Python tool reference outside the profile's own `tools/` package (host code
  the model can call), unset or literal-looking secrets (in MCP `env`, `headers` and stdio
  `args`; an unset `[model] api_key` variable included; `./.env` is read with python-dotenv, as
  at build time), a URL with user info or a secret query parameter (MCP `url`, `[model]
  base_url` and `azure_endpoint`), overrides of protective fragments, and a custom model
  endpoint (naming the key variable and the host it is sent to). `[sandbox] container_runtime`
  is `"podman"` or `"docker"` only. An `agents/` or `instructions/` folder that links out of the
  profile is one error, and nothing in it is listed. A role whose bundles are outside the top
  agent's, or that sets `message_to` without a `[spawn]` table, is an error at load.
- **New:** `load_profile(path)` (offline: runs no code, opens no connection) returning a frozen
  `Profile`, or raising `ProfileError` with every problem; `Sheath.from_profile(profile_or_path,
  root_dir=None, **kwargs)`, where any `Sheath(...)` keyword replaces the profile's value
  (`agent_kwargs` merges); a keyword passed as `None` whose `Sheath` default is `None`
  (`client=None`, `client_factory=None`, `config=None`, ...) counts as not given, so the
  profile's value (its `[model]` client included) is used. `sheath run` builds the top agent's
  client from the profile's `[model]` (its endpoint, key variable or factory). Profile tools are trusted host code: they are imported into the host
  process and run outside the sandbox.
- **New:** a non-default model endpoint (`[model] base_url`, or `provider = "azure_openai"`,
  which also requires `azure_endpoint`) requires `api_key = { env = "NAME" }`, so
  `OPENAI_API_KEY` is never sent to another host. `provider = "factory"` names a
  `client_factory`.
- **New:** CLI subcommands `sheath init <dir> [--name] [--export-instructions]`,
  `sheath validate <dir>` (offline), `sheath run <dir> "<task>" [-v] [--root]` and
  `sheath schema [--role]` (JSON Schema for `sheath.toml` and role files, generated from the
  loader's key table). A profile or setup mistake in `sheath run` (including an unset MCP
  `{ env }` variable) prints as `error:` lines with exit 1, never a traceback. The bare
  `sheath "<task>"` form keeps working with its defaults.
- **New:** the customization guide, `docs/customizing.md`, and a worked example profile,
  `examples/profiles/csv-analyst/`.
- **Fix:** the built-in OpenAI client (the default path, for the top agent and for sub-agents)
  no longer requires a `./.env` file: it reads `./.env` when the file exists, and otherwise only
  the environment. Before, a missing `./.env` raised `FileNotFoundError` even with
  `OPENAI_API_KEY` exported.
- **Behavior change:** the bare `sheath "<task>"` now keeps the run's workspace and prints its
  path as `[session: ...]` (before, it deleted the workspace and then printed the deleted
  path). `sheath run` does the same. Without `--root`, workspaces accumulate under
  `./.sheath/runs/`; delete old ones with `rm -rf .sheath/runs`.

### The profile lock
- **New:** `sheath lock <dir>` writes `sheath.lock`, a TOML record of what a profile folder turns
  into: versions, the effective configuration (defaults included), each agent's model, each
  agent's own instructions, fragments, the instructions it is sent and its tools (description
  and schema in full text, never hashes), each MCP server's declaration and reported version,
  and a sha256 of every file under `tools/`. It builds the agents with recording clients and
  connects MCP servers only to list their tools; it calls no model. Secrets never enter it:
  `{ env }` values are recorded by name, `search.api_key` is left out, and MCP `args`, `env`,
  `headers` and URL credentials (user info; a query parameter named for a credential, or `key`,
  `code`, `sig` or `signature`, or whose value looks like one) are redacted on a best-effort
  basis (a token in a URL path cannot be detected). An MCP server's code is not digested
  unless it lives under `tools/`. Re-locking prints the changes from the previous lock.
- **New:** `sheath lock <dir> --check` (exit 0 clean, naming any version difference on its
  `ok:` line; 1 drift; 3 an MCP server could not be reached; drift wins), `--check --static`
  (files only: no imports, no MCP servers, no secrets, for CI), `--diff` (a unified diff
  against a fresh capture, writing nothing) and `--probe` (records the model id each
  configured model answers as, spawn models included: one minimal call per model, the only
  path that calls a model). `sheath validate` also prints static drift as notices.
- **New:** drift reports list security-relevant changes first, marked `!` (`sandbox.backend`,
  `sandbox.network`, `sandbox.require_isolation`, `sandbox.pip_packages`,
  `sandbox.preinstalled`, `fetch.allow_private_hosts`, `fetch.allowed_schemes`, `model.store`,
  `model.provider`, `model.base_url`, `model.azure_endpoint`, `model.client_factory`,
  `model.api_key`; an added tool or bundle, `behaviors.todos` turned on, a code digest, spawn
  and role widening, any MCP declaration change, a protective-fragment override), then the
  other changes by kind; each line names its source where it can be told (the profile file,
  the environment variable, or the version that changed; otherwise it says so), and the report
  ends with `To accept these changes: sheath lock <dir>`. A version change alone is not drift:
  it is context, named as the possible source of the other lines.
- **New:** every conversation of a `Sheath` built with `Sheath.from_profile` (and so every
  `sheath run`) is compared with the lock: the top agent's first request, each declared role's
  first request, the static drift and the top agent's model snapshot. Drift never changes the
  request or stops the run; it is reported once per conversation as a status event
  (`tool="sheath"`), a `SheathDriftWarning` (a `UserWarning`) and, in the CLI, on stderr.
  `warnings.filterwarnings("error", category=SheathDriftWarning)` escalates it: the top agent's
  drift raises before the request reaches the model, and again on every later request of that
  conversation; a role's stops that role and is raised when the turn ends. A profile without a
  lock runs with a one-line notice. What a host adds in Python (tools, `agent_kwargs`,
  middleware, a client, AG-UI frontend tools, keyword overrides, `on_publish` with the deliver
  bundle) is never locked and is named on one `not locked: ...` line; with a host `client` the
  model snapshot is not compared (a `client_factory` alone serves the sub-agents, so it still
  is). Sub-agents spawned at run time are not checked.
- **New:** `lock_profile`, `check_profile`, `diff_profile`, `Lock`, `LockError`, `DriftReport`
  and `SheathDriftWarning` in the Python API; the guide's section 11, "Pinning a profile:
  sheath.lock"; and `examples/profiles/csv-analyst/sheath.lock`. The profile template's
  `AGENTS.md` loop now ends with `sheath lock --diff` and `sheath lock`.

### Profile tests
- **New:** test cases kept in the profile, `tests/<name>.toml`: a `task`, `inputs` (files or
  folders in the profile, staged read-only with `add_input` or `add_input_tree`; the task is
  given a line naming each staged file), `timeout_s` (default 600; it bounds the model run,
  not building the agent or staging) and one or more `[[check]]` tables, each holding one of
  `answer_contains`, `answer_not_contains`, `answer_matches` (`re.search`), `tool_called`,
  `tool_not_called` (by the top agent or any role), `file_exists` (under the run's workspace)
  and `handle_kind`. Checks are deterministic; no model grades. Unknown keys, unknown checks,
  paths leaving the folder or workspace, missing inputs and bad regular expressions are errors
  at load, naming the file, the key and the fix. So is an input that would show the model the
  profile's own files: the folder itself, its `sheath.lock`, or a path through a `.env` or
  `.sheath`. A case has no behaviors or model of its own.
  `sheath schema --test` prints the case schema.
- **New:** `sheath test <dir> [case ...] [--model NAME] [-j N] [--json] [-v] [--root DIR]` runs
  each case in its own conversation with the real model and tools, keeps each workspace, and
  reports pass or fail per check, the answer, the tools used, the lock check's notices and the
  workspace. Exit 0 all pass, 1 a failed check (and for usage errors, case-file errors, unknown
  cases or no cases), 2 a run error; 2 wins. With `--json`, stdout is exactly one JSON document, error
  paths included: a tool's `print()` goes to stderr, and an unexpected failure is an error
  document with exit code 2. `--model` replaces the top agent's model only (roles keep theirs), and the
  report says so. Drift is reported, never failed, even when a host escalates
  `SheathDriftWarning`. One case's error or timeout does not stop the others.
- **New:** `test_profile`, `atest_profile`, `ProfileTestReport` and `CaseResult` in the Python
  API. A report with no cases has exit code 1, as the CLI's. A keyword that is not a
  `Sheath.from_profile` keyword raises `TypeError` before any case runs. pytest does not
  collect `test_profile` or `atest_profile` when a test module imports them.
- **New:** the guide's section 12, "Testing a profile: sheath test", and two test cases with a
  fixture CSV in `examples/profiles/csv-analyst/`. The profile template's `AGENTS.md` loop now
  runs `sheath test` between `sheath validate` and `sheath lock`; `sheath init` writes no
  `tests/` folder (a case needs a real check). Test cases and fixtures are not locked, so
  adding them is not drift.

### Changed
- **Behavior change:** `Result.final_text` (from `solve`, `asolve` and `aask`, and so what
  `sheath run` prints) is the answer only: the text after the run's last tool result. Before,
  it also held any text the model wrote beside a tool call ("I'll fetch both pages first"),
  since the framework's `response.text` joins every message of the run. A run with no tool
  call gives all of its text, as before; AG-UI streaming is unchanged.

### Fixed
- **Fix:** a run's error (`Result.error`) of a `Sheath` built from a profile has every secret
  the profile's MCP servers declare redacted, as the lock check's messages do.
- **Fix:** tool descriptions are the same text on every Python version (3.13 strips docstring
  indentation), so a lock written on one version checks clean on another; the descriptions sent
  to the model on 3.12 lose their docstring indentation.

## 0.5.1 — 2026-12-27

### Fixed
- **Fix:** an agent-framework `FunctionTool` given as a tool (for example a `@tool`-decorated
  function in `tools=`) now reaches the model under its own name, description and parameter
  schema, and runs as itself (its own result parser first); sheath only adds the spill of a
  large return. Before, it was sent as `tool`, described by the framework's class docstring.
- A spilling copy is made per conversation, so a `FunctionTool`'s `max_invocations` now counts
  per conversation instead of across every conversation built from the same tool object.

## 0.5.0 — 2026-12-26

### Agent Framework 1.29 and MCP SDK 2.x
- **Packaging:** requires `agent-framework-core>=1.29.0,<1.30`, `agent-framework-openai>=1.19.1`,
  `mcp>=2.2.0,<3` and `tenacity>=9.1.4,<10` (and `agent-framework-ag-ui>=1.9.0` for the AG-UI
  extra). Core 1.29 lists `mcp` and `tenacity` only under its `[all]` extra, but its MCP clients
  need both to connect, so sheath depends on them directly. The suite and live tests pass on 1.29.
- **Fix:** under MCP SDK 2.x, MCP progress and logging no longer reached `on_status`. 2.x hands
  over notifications without the 1.x `.root` wrapper and names the field `progress_token`; and
  since the 2026-07-28 protocol a server sends log messages only for a request that carries a log
  level, which MAF does not set. sheath now asks for `debug` and above on each MCP tool call (a
  level already in the tool's call meta is kept). The MCP spec has deprecated logging, so expect
  servers to stop sending it; progress is unaffected.
- **Behavior change (from MAF):** a framework-owned MCP request now times out after 30 s by
  default, and tool discovery stops at 100 pages / 1,000 tools. Pass `request_timeout=` (or
  `None`) and `max_discovery_items=` to the MCP tool to change them.
- **Behavior change (from MAF), for hosts that use MAF's own endpoint helper:**
  `add_agent_framework_fastapi_endpoint` now needs `authorization_scope_resolver=`, or
  `single_user=True` when every caller is the same principal. `Sheath.agui_stream` does not go
  through it and is unaffected.
- **Behavior change (from MAF):** an MCP server still connected when the event loop closes now
  keeps `asyncio.run` from returning: MAF's MCP lifecycle and catalog-subscription tasks do not
  finish on the loop's final cancel. Close what you opened before the loop ends: `conv.aclose()`,
  or `aclose_sessions()` at host shutdown (already the documented contract). `solve` closes its
  own. `examples/agui_server.py` now closes its sessions in a FastAPI lifespan hook.
- **Test servers** written for MCP 1.x must move from `mcp.server.fastmcp.FastMCP` to
  `mcp.server.mcpserver.MCPServer`.

### MCP reconnects and changing tool lists
- **Fix:** a reconnect (which MAF does on its own when a connection drops) cleared the progress
  tokens, so a server's progress stopped reaching `on_status`; and a tool a server added
  mid-session (`tools/list_changed`) never got the spill parser, so under progressive disclosure
  its result went straight into the conversation. Sheath now re-wires after every reload.

### Compaction warning silenced
- MAF logs "Rejected N compaction summary message(s)…" on every compacted model call, with or
  without an `AgentSession`. It is noise (compaction is deterministic and recomputed on the next
  call), so `create_agent` filters exactly that record from the `agent_framework` logger.

## 0.4.1 — 2026-11-05

### Waiting for a message
- **New:** `wait_for_message(timeout_s=None)`, offered with `send_message`. It blocks until
  another agent messages the caller, returning at once if one is already queued, and otherwise
  after `timeout_s` (at most, and by default, `background_agents_wait_timeout_seconds`, 300 s).
  A waiting sub-agent frees its concurrency slot and its task clock pauses. Before, a sub-agent
  told to wait for a message had no tool to wait with and could end its task before the
  message arrived.
- `send_message` to an agent that is not running, and has no task starting, now replies
  `Message sent to <path>. <path> is not running: it will see the message when it next runs.`

### Sub-agents write only to their folder and granted paths
- **Behavior change:** a sub-agent, declared or spawned, writes only under `agents/<path>/`
  (its own sub-agents' folders included) and the paths in its new `write_to`
  (`spawn_subagent(write_to=[...])`, within what its creator may write; `SubagentSpec.write_to`
  from the host). `write_file`, `edit_file` and `publish_handle` enforce it on the resolved
  path; reads are unchanged, and so is the top agent. Sub-agents that wrote elsewhere need a
  grant.
- **Known issue:** `run_python` is not confined: the sandbox mounts the whole workspace
  read-write, so code a sub-agent runs can still write anywhere in it.

### `subagent_middleware`
- **New:** `subagent_middleware=` on `Sheath(...)`, the module `solve` and
  `Session.create_agent`: called with each sub-agent's path (declared and spawned, at every
  depth), it returns that sub-agent's own middleware. Before, a host's middleware applied to the
  parent only, so a spawned sub-agent could do what it forbade. `create_agent` warns when the
  parent has middleware, there are sub-agents or a spawn policy, and no factory.

### Tool refusals reach the model
- **Fix:** sheath's own tools raised their refusals, and MAF showed the model only
  `Error: Function failed.`, so messages such as "read_file it first" or "binary file; open it
  in run_python" never arrived. `read_file`, `write_file`, `edit_file`, `list_files`, `search`,
  `run_python` and `read_document` now return them as `Error: <message>`; activity status still
  reports such a call as `failed: <type>`. Other exceptions stay opaque.

## 0.4.0 — 2026-11-05

### `agent-framework-core` is capped below 1.25
- **Packaging:** the requirement is now `agent-framework-core>=1.22.0,<1.25`. sheath imports
  private names from core (the message-injection lock and queue helpers, `Content`), which a new
  minor may move or change. The suite and live tests pass on 1.22, 1.23 and 1.24; the bound is
  raised after each new minor is tested.

### Runtime sub-agents and messaging (experimental)
- **New:** `SpawnPolicy(models, default_model, max_subagents=8, max_depth=3, max_messages=200,
  max_message_chars=4000)` and `spawn=` on `Session.create_agent`, `Sheath`, `aopen`, `asolve`,
  `solve` and the module `solve` (which also gains `client_factory=`). The agent gets
  `spawn_subagent`, `send_message` and `set_message_permissions`; without a policy none exist.
- Limits only tighten and nesting is bounded by `max_depth`; each agent sees only its own
  sub-agents and tasks. Creators keep working while sub-agents run and get completion notices; a
  waiting agent frees its concurrency slot; ending a run cancels the tasks it started.
- Messaging with chain-checked permissions; delivered messages emit a status event with the
  sender's path and never the text.
- Shared workspace: per-agent `agents/<path>/` folders, and `write_file`/`edit_file` refuse to
  overwrite another agent's file unless it was read first (`write_file` is now atomic).
- `continue_task` works across AG-UI requests. sheath owns the provider, so MAF's experimental
  warning no longer appears.

### Sub-agents (experimental)
- **New:** `subagents={name: SubagentSpec(...)}` on `Sheath`, `aopen`, `asolve` and `solve` gives the
  parent named sub-agents that run as background tasks (delegated through sheath's own provider).
  Each has its own client (`SubagentSpec.client`, or
  `client_factory(spec.model or config.model)`), instructions, bundles and tools, and is confined
  to the parent's workspace and capabilities. `Sheath(client_factory=...)` is new.
- Parents wait for their running tasks (re-run, cap 10, `loop_max_iterations`); tasks still
  running at turn end are cancelled, and before a workspace closes.
- `SheathConfig.subagent_max_concurrent` (`2`) and `subagent_task_timeout_s` (`600.0`).
- **Additive:** `StatusEvent.agent` names the sub-agent that produced an event (`None` for the
  parent); AG-UI `sheath.status` values include it. Sub-agent failure events carry only the
  exception type.
- AG-UI streams sub-agent status live, including during waits, and keeps the loop's re-run
  nudges out of the chat.
- **Behavior change:** removing a workspace root (`SheathConfig.cleanup`, or reaping a
  conversation) runs under the workspace lock and first resets directory permissions, so a
  directory sandboxed code made unreadable (`chmod 000`) is removed too (the reset is skipped
  while the sandbox is quarantined, as a container may still be writing, and the warning then
  names the container and the command to remove it before deleting the leftover root). An entry that still
  cannot be removed no longer stops the walk, and a root left behind is logged as a warning.
  `Session.aclose` used to raise on the first error.
- A `client_factory` that returns the parent's client, or one client for two sub-agents, raises
  `ValueError`.

### `Sheath(on_status=...)` reaches conversations
- **Fix:** the callback reached only one-shot `solve`/`asolve` runs. Conversations opened with
  `aopen`, and so `agui_stream`, never received it, and a host had to call
  `conv.session.subscribe(...)` itself. Each new conversation now subscribes it once.

### `search` sees exactly what `list_files` lists
- **Behavior change:** ripgrep ran with its defaults, so hidden paths and anything a `.gitignore`
  or `.ignore` in the workspace named were invisible to `search` while `read_file` and
  `list_files` showed them; the Python fallback, the other way round, searched `.sheath/`.
  Both backends now search every regular file under the path, hidden and ignore-listed ones
  included (a `.git/` directory too), and never the root's `.sheath/`, with or without an
  include `glob` and when `path` points into it.

### `store=False` goes only to connectors that have the option
- **Fix:** `create_agent` sent `store=False` to every chat client. The Anthropic connector
  forwards every non-`None` option to its SDK, which rejects `store`, so an agent on an
  Anthropic client failed on its first request. Clients from `agent_framework_anthropic`
  (or subclasses of them) are no longer sent `store` unless you set it.
- `default_options={"store": None}` removes the key for any client, at any level
  (`Sheath(...)`, `aopen(...)`, `solve`/`asolve`), for connectors sheath does not know.

### Compaction never drops the original request
- **Fix:** MAF's default context-window compaction removes the oldest non-system messages once
  a conversation passes 80% of the input budget. In a one-shot task that is the task itself,
  so a long run carried on without knowing what it was asked. `create_agent` now builds the
  strategy with `preserve_first_user_group=True` unless you pass your own.
- New `SheathConfig.keep_last_tool_call_groups` (default 4, MAF's default): how many recent
  tool-call groups stay verbatim when older ones are collapsed to summaries.
- The core instructions tell the model that older tool results may be collapsed, and to keep
  important intermediate findings in a handle or a workspace file.

### Hidden raw MCP results no longer count toward compaction
- **Fix:** MAF keeps a raw copy of every MCP result (up to 1 MiB by default) in the result's
  `additional_properties`. The model never sees it, but compaction's token estimate counts it,
  so a result spilled to a short handle summary still weighed tens of thousands of tokens and
  compaction fired every few calls. When an MCP tool has MAF's default limit, sheath now sets
  `max_host_payload_size_bytes` to 1 byte, so no copy is kept, and downgrades MAF's resulting
  per-call warning to debug. A limit you set on the tool is left alone and warns as before.

### Tool-loop limits are sheath settings
- New `SheathConfig.tool_loop_max_iterations` and `tool_loop_max_consecutive_errors`. MAF
  ends a turn after 40 model round-trips and after 3 tool errors in a row; long tool-driven
  tasks need more. MAF reads both only from the chat client's
  `function_invocation_configuration`, so `create_agent` sets them there: every agent sharing
  the client gets them. `None` (the default) leaves the client's own setting, so a host that
  already set them on its client is unaffected. A limit on a client without a tool loop, or
  out of range, raises `ValueError`.

### Keep a conversation's workspace after it closes
- New `SheathConfig.keep_conversation_workspaces` (default `False`) and `aopen(..., keep=)`
  to override it per conversation. With it set, closing a conversation,
  `aclose_sessions()` and idle expiry release it but leave `<root>/<id>` on disk, so the
  workspace can serve as the audit trail; re-opening the id resumes its files and handles.
  `agui_stream` follows the config. The one-shot path already had `keep=True`.

### Stage a directory as read-only input
- New `Session.add_input_tree(source, *, input_id, description=None, ignore=None,
  replace=False)`, with `Conversation.add_input_tree` / `aadd_input_tree` and
  `input_trees`, returning an exported `InputTree` record. The tree is copied to
  `inputs/<input_id>/` (regular files only, links never followed), made read-only, refused by
  `write_file` and `edit_file`, bounded by the new `max_input_tree_files` and
  `max_input_tree_bytes`, and announced to the model on every run as read-only data.
- **Behavior change:** `artifacts` and `Result.files` no longer list anything under `inputs/`.
  Single-file uploads were listed as output before.
- `add_input` refuses an id already used by an input tree.

## 0.3.0 — 2026-11-01

### `search` and `read_file` share 1-based line numbers
- **Breaking:** `read_file(path, offset=0, limit)` is now `read_file(path, start_line=1,
  limit)`, and `start_line` is 1-based. `offset` was 0-based while `search` reports 1-based
  lines, so passing a hit's `line` as `offset` started the read one line after the match.
- `search` takes `context` (0–10). Each hit then also carries `before` and `after`, the
  bounded text of up to that many neighbouring lines, so a match can be seen in one call.
  Context is read the same way for ripgrep and the Python fallback, so both give identical
  results; a neighbour that is itself a match still appears as context.

### `edit_file`, glob filtering, search output modes, numbered reads
- New `edit_file(path, old, new, replace_all=False)` tool in the `files` bundle: replaces exact
  text, so changing part of a file no longer means resending all of it through `write_file`.
  `old` must be unique unless `replace_all` is set; a miss or an ambiguous match is an error
  that names the lines involved (or a near match differing only in case or whitespace) and
  leaves the file untouched. The write is atomic and keeps the file's line endings and
  permissions. It refuses the directories `write_file` refuses, binary and non-UTF-8 files,
  and files over 10 MiB; its reply shows the edited lines, numbered and bounded.
- `list_files` takes a glob `pattern` matched against paths relative to `path` (`*` within one
  folder, `**` across folders, e.g. `**/*.csv`).
- `search` takes `output`: `"hits"` (default, unchanged), `"files"` (each matching file once)
  or `"count"` (matching lines per file). For the file outputs `max_matches` caps files, not
  lines. Both backends give the same results.
- `read_file` takes `line_numbers`, prefixing each line with its number and a tab.

## 0.2.1 — 2026-10-21

### `load` / `save` work inside `run_python` without an import
- **Fix:** the code bundle tells the model that `load(id)` and `save(id, obj)` need no import,
  but the script ran in a bare namespace, so `load('h1')` raised `NameError`. The runner now
  provides `load`, `save` and `emit`, plus `publish` when the host accepts files, on both
  sandbox tiers.

### MCP progressive disclosure keeps the spill guarantee
- **Fix:** with MAF's `use_progressive_disclosure=True`, a tool the model loaded mid-run with
  `load_tool` never got the spill parser or a progress token, so its full result went straight
  into the conversation. Every allowed tool is now wired when the server connects. If a future
  agent-framework version removes the seam this relies on, connecting fails instead of letting
  deferred tools skip the spill.

### `agent_kwargs` on the facade paths
- `Sheath(..., agent_kwargs={...})` sets framework agent options (for example
  `skills_provider`, `max_output_tokens`) for every conversation; `aopen`, `asolve` and `solve`
  take a per-call `agent_kwargs` that wins key by key, with `default_options` merged one level
  down. `agui_stream` uses the `Sheath` default.
- **Behavior change:** `Session.create_agent` (and so `agent_kwargs`) now refuses
  `shell_executor`, `file_access_store` and `background_agents` with `TypeError`. Each would give
  the model a shell, files or other agents outside the sandbox, `safe_path` and egress checks.

## 0.2.0 — 2026-10-16

### Conversation history stays local (`store=False`)
- **Behavior change (privacy):** the built-in OpenAI client stores conversations at OpenAI by
  default. Agents from `Session.create_agent()` now send `store=False`, so the web content, documents
  and workspace data they handle are not retained server-side and history is kept in-process.
  Opt back in per agent with `default_options={"store": True}`; other `default_options` you pass are
  preserved. Multi-turn memory is unaffected (covered by a live test), and the framework's
  "stores history server-side" warning no longer appears.

### Default model is now `gpt-6.1-sol`
- **Behavior change:** the built-in OpenAI client, the CLI `--model` flag and `SheathConfig.model`
  default to `gpt-6.1-sol` (previously `gpt-5-mini`). It costs more per token; pass
  `--model gpt-5-mini` or `SheathConfig(model="gpt-5-mini")` to keep the old model, which your
  account may still serve. Chosen from a 10-task eval against `gpt-5-mini`, `gpt-5.4-mini` and
  `gpt-6-luna`: all answered the checkable tasks correctly, but `gpt-6-luna` stated data-quality
  checks in 0 of 10 answers where `gpt-6.1-sol` did in 7 of 10.
- `evals/run_evals.py` was ported to the current conversation API (it had been calling removed
  `solve(on_tool_call=...)` and `Sheath.session`), and takes `SHEATH_EVAL_MODEL` / `SHEATH_EVAL_OUT`.

### Dependency upgrades (minimum versions raised)
- **Breaking for installs:** requires `agent-framework-core>=1.22.0` and
  `agent-framework-openai>=1.17.0` (previously `>=1.8.1`); the `agui` extra requires
  `agent-framework-ag-ui>=1.6.0` (previously `>=1.0.0rc4`). The `ag-ui` package cannot be
  upgraded without the core upgrade, so the three move together.
- The framework renamed `create_harness_agent(disable_memory=...)` to `disable_file_memory`, and its
  default is now *on* (a file-backed memory rooted at `{cwd}/agent-file-memory`); we pass
  `disable_file_memory=True` so the agent gets no host-filesystem memory tool.
- The framework now wires a tool-approval middleware by default that raises unless every
  `run()` is given an `AgentSession`; we disable it (overridable through `maf_kwargs`), so
  `Session.create_agent()` agents can still be run without a session.
- `docling` locked at 2.140.0 (was 2.100.0), with `docling-parse` 7 and `docling-ibm-models` 4.

### Renamed to `sheath` (breaking)
- **Breaking:** the project is now `sheath`. The PyPI distribution is `sheath` (previously
  `tether-harness`) and the import package is `sheath` (previously `tether`). Install with
  `pip install sheath` and `from sheath import Sheath, SheathConfig, solve`.
- **Breaking:** `Tether` / `TetherConfig` are now `Sheath` / `SheathConfig`; `Session.tether_instructions`
  is now `Session.sheath_instructions`.
- **Breaking:** environment variables use the `SHEATH_` prefix (`SHEATH_ROOT`,
  `SHEATH_SANDBOX_BACKEND`, `SHEATH_LIVE`, ...); `TETHER_*` is no longer read.
- **Breaking:** console scripts are `sheath`, `sheath-prefetch-docling` and
  `sheath-build-sandbox`.
- **Breaking:** the on-disk state directory is `.sheath/` and the in-container exchange mount is
  `/sheath-run`. Existing `.tether/` directories are not migrated. Sandbox images are tagged
  `sheath-sandbox:*`, so the first run builds (or re-tags) the image once.

### Workspace trust zones and bounded I/O
- **Security fix:** sandboxed code could plant a symlink in the session root that the
  harness then read or wrote through, reaching host files outside the root from the
  container tier. `handles/`, `inputs/`, `.scripts/` and the new `.sheath/` are now mounted
  read-only into the container; sandbox-to-harness data travels only through a per-run
  exchange directory read with no-follow, size-capped opens; saved payloads are moved into
  `handles/` by the harness. A replaced protected directory raises `WorkspaceTamperedError`.
- **Behavior change:** scripts can no longer write into `handles/`, `inputs/` or `.scripts/`
  directly (container tier); use `save(id, obj)`. `save()` ids must match
  `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`. `write_file` refuses those directories.
- **Behavior change:** the manifest moved to `.sheath/manifest.json` (an existing
  `handles/_manifest.json` is migrated on open). `read_document` scratch files moved to
  `.sheath/tmp/`.
- **Behavior change:** one-shot roots are `./.sheath/runs/run-XXXXXXXX` (atomic allocation),
  no longer `./.sheath/sessions/<N>`.
- `HandleStore` is thread-safe and writes atomically; parallel tool calls in one turn no
  longer fail on the manifest.
- File tools hold the session lock, read only regular files, and are bounded; `read_file`
  rejects binary files with a clear error.
- `run_python` output is capped (`SandboxConfig.max_output_bytes`, default 8192 per stream)
  and a large emitted result is stored as a handle (the tool returns
  `{"spilled": true, "note": ..., "handle": {...}}`). When a run ends, normally or by
  timeout, the local tier kills the child's whole process group.
- `inspect_handle` is capped, clamps `rows` to 100, reads text/JSON previews raw and
  bounded (JSON is no longer pretty-printed), and `stats=True` now returns footer
  min/max/null_count instead of `describe()`; min/max are null when any non-empty row group
  lacks them. A first row group over 16 MiB yields no head rows (`head_omitted`), and the
  same guard omits the handle-summary preview. `publish_handle` converts dataframes inside
  the sandbox.
- **API change:** `egress.guarded_get` is replaced by `egress.guarded_fetch`, which streams
  with a byte cap, enforces `FetchConfig.total_timeout_s` (120 s), checks each hop's scheme,
  and returns a `FetchedBody`. The deadline is enforced by a watchdog that shuts down the
  connections opened during the call and raises `FetchDeadlineExceeded` (an
  `httpx.HTTPError`); it does not bound DNS resolution in `validate_url`, and the TCP/TLS
  connect is bounded only by the client's per-phase timeout (`FetchConfig.timeout_s`). New
  `FetchConfig.max_bytes_ceiling` (100 MB) clamps a model-supplied `max_bytes`.
- `read_document` refuses (rather than truncates) a URL download larger than
  `FetchConfig.max_bytes`, and caps a workspace path at `SheathConfig.max_input_bytes`
  while copying it privately.
- AG-UI turns take the conversation lock and count as activity, so `idle_ttl_s` no longer
  reaps an active thread (a stream a server never closes keeps the conversation exempt);
  conversation ids are validated as a single safe path segment (`aopen("")` is rejected).
  Sync `Conversation.add_input` raises while an AG-UI stream or `aask` turn is open; use
  `aadd_input`.
- **Behavior change:** `Sheath(...)` no longer calls `load_dotenv()` or mutates the config
  passed in. `TAVILY_API_KEY` is read from the environment, then from `./.env` in the
  current working directory; other `.env` values (such as `OPENAI_API_KEY`) are no longer
  exported into `os.environ` -- the built-in OpenAI client reads `.env` itself.
  `python-dotenv` is a declared dependency.
- The sandbox image is built for the host's Python `major.minor`.
- **Security fix:** `publish_handle` followed a link sandboxed code planted at `outputs/`
  (for example `outputs -> handles`), so the harness could overwrite handle files, the
  manifest or an upload. A link or file at `outputs/` is now replaced by a real directory
  before anything is written.
- **Security fix:** `.sheath/tmp/` and `.sheath/runs/` are created with the workspace and
  must be real directories (`WorkspaceTamperedError` otherwise); scratch and run directories
  are never created through a link.
- **Security fix:** a timed-out container that the runtime cannot confirm removed
  quarantines the session: later runs and file tools retry removing that exact container
  and raise `SandboxQuarantinedError` (new, exported) until it is gone. A container that
  had already exited is no longer misreported as orphaned.
- **Security fix:** an unreachable container runtime (e.g. a missing socket, whose error
  reads "no such file or directory") no longer counts as "container gone": the timed-out
  run is reported orphaned and an existing quarantine stays until the runtime itself says
  `no such container`.
- **Security fix:** the Python `search` fallback runs in a child process killed after 30 s,
  so a catastrophic regex no longer freezes the host process.
- `Conversation.aclose` (and `SessionManager.close`/`aclose`) waits up to 30 s for a running
  turn before tearing the workspace down; turns that start after the close see the
  conversation closed (`aask` returns an error, `astream_agui`/`aadd_input` raise).
- `SessionManager.aopen` reaps an expired conversation outside the manager lock, so a slow
  teardown no longer stalls opens of other ids; opens of the same id (and opens racing a
  `sweep`/`close` of it) wait until the old workspace is removed, so the replacement's root
  is never deleted from under it.
- CI runs lint and tests on push and pull request; publishing requires them. The
  container-tier tests run in CI when a runtime is usable (ubuntu-latest has one) and
  build the sandbox image there.

### Isolation is on by default
- **Behavior change:** `SandboxConfig.backend` now defaults to `"container"`, not `"local"`.
  `run_python` executes model-authored code, so the shipped default is a real boundary.
  `SHEATH_SANDBOX_BACKEND` overrides the default and selects the *tier* (`container` or
  `local`), not the container runtime; an explicit `SandboxConfig(backend=...)` still wins.
  Any other value raises `ValueError` rather than falling back.
- Selecting `local` emits `NoSandboxIsolationWarning`.
- Selecting `container` probes the runtime for *liveness* (`<runtime> info`), not just
  presence on `PATH`, and raises `SandboxRuntimeUnavailable` when it is absent or
  unresponsive. Successful probes are cached per process.

### Zero-trust handle metadata
- Sandboxed code reports only `{id, kind, path, source}` for a file it writes; the parent
  derives every described field (`preview`, `bytes`, `schema`, `n_rows`, `n_cols`) from the
  bytes on disk, including on manifest rehydration.
- Handle records are immutable: reusing an id is refused (`HandleIdReuseError`) and reported
  back to the model.
- A content digest is recorded when metadata is derived and checked on every read; a
  mismatch raises `HandleTamperedError`. The digest covers the file's length, its first 64 KiB and its last 64 KiB.
- New `SheathConfig.max_emit_bytes` (1 MiB), `max_control_bytes` (8 MiB) and
  `max_new_handles` (256) bound the parent↔sandbox control channel.

### Egress policy
- New `sheath/egress.py`. `fetch_url` and `read_document` deny loopback, private,
  link-local, reserved, multicast, unspecified and CGNAT (`100.64.0.0/10`) addresses by
  default, and re-validate every redirect hop (`follow_redirects=False` is forced).
- Cloud metadata endpoints are denied unconditionally and cannot be allowlisted.
- New `FetchConfig.allow_private_hosts` (hostnames or CIDRs) and `FetchConfig.max_redirects`.

### Per-conversation tools
- New `tool_factory(build)` marker: each conversation builds its own instance of a stateful
  tool (such as an MCP connection) instead of sharing one.

### Isolation can be made mandatory
- New `SandboxConfig.require_isolation: bool = False`. With `container` as the default this
  is the stricter assertion on top of it: when true, a non-container backend is refused
  *however it was selected* -- an explicit `backend="local"` or `SHEATH_SANDBOX_BACKEND=local`
  -- raising `SandboxRuntimeUnavailable` at `Session.create`; a missing container runtime or
  image raises and never falls back to the local tier.
- A missing container runtime now raises `SandboxRuntimeUnavailable` (a `RuntimeError`
  subclass) at `Session.create`.
- Documented that the local tier is **not a security boundary**.

### Sandbox image readiness
- New `SandboxConfig.build_on_demand: bool | None = None` (`None` → build unless
  `require_isolation`). With builds disabled, a missing image or pip layer raises
  `SandboxImageMissing` immediately with the command that builds it.
- New `SandboxConfig.build_timeout_s: float = 900.0` bounds image builds and pip-layer
  provisioning (`SandboxImageError` on expiry). `image inspect` is bounded to 10 s.
- New `sheath.sandbox_preflight(config) -> PreflightReport(ok, backend, runtime, image_tag,
  problems)`: a non-mutating readiness check that never builds.
- `sheath-build-sandbox` accepts `--preinstalled`, `--pip`, `--runtime`, `--timeout`, and
  `--check`.

### Agent instructions
- `agent_instructions` on `Sheath(...)` (default), `Sheath.aopen` / `SessionManager.aopen`
  (per-conversation override), `asolve` / `solve`, and `Conversation.acreate`.

### Publishing files to the host
- New opt-in `deliver` bundle: `publish_file(path, name=None, description=None)` and
  `publish_handle(handle_id, format=None, name=None, description=None)`; exposed only when a
  host callback is configured.
- New `publish(path, name=None, description=None)` helper inside `run_python`; requests are
  processed after a clean exit and reported in `ExecResult.published`.
- New `Sheath(on_publish=...)` / `aopen(on_publish=...)` receiving a `PublishedFile`.
- New `SheathConfig.max_publish_bytes: int = 100 MB`.
- The callback receives a private snapshot of the validated bytes (outside the workspace),
  deleted when it returns.

### Sandbox run safety
- Sandbox runs are serialized per session, and publishing / input ingestion take the same
  lock, so no sandboxed code runs while the parent touches paths in the workspace.
- A container that exceeds `timeout_s` is now force-removed by name; previously only the
  runtime CLI was killed and the container kept running.
- Control files use random per-run names.

### Known-gap fixes
- Publishing never follows links, so its answers no longer reveal whether a host path exists.
  **Behavior change:** publishing through a symlinked directory inside the workspace is
  refused; use the real path.
- `add_input` re-copies an input whose recorded file is missing, replaced, or forged (same
  handle id), repairs entries planted under `inputs/`, and bounds host-path copies. Sandboxed
  code can no longer create input records.
- **Behavior change:** a repeat `add_input` with the same `input_id` but different bytes now
  stores the host's new bytes (same handle id); with the same bytes it is still a no-copy
  no-op.
- `aadd_input` copies in a worker thread.
- Sandbox `publish()` requires the `deliver` bundle (`Session.create(..., bundles=None)` keeps
  the previous behavior for direct callers).
- `build_timeout_s` is one budget for the image build and pip layer; a timed-out pip-layer
  container is removed.

### Ingesting user files
- New `Conversation.add_input` / `aadd_input` / `inputs` (and `Session.add_input` /
  `Session.inputs`): uploads become read-only `binary` handles under `inputs/<input_id>/`,
  idempotent by `input_id` across restarts, never parsed in the host process.
- New `Handle` fields `input_id`, `content_type`, `description` (omitted when unset).
  On rehydration only `input_id` is carried from the (sandbox-writable) manifest;
  `content_type` is re-derived from the filename and `description` is dropped.
- New `SheathConfig.max_input_bytes: int = 100 MB`.
- The container tier mounts `inputs/` read-only.
