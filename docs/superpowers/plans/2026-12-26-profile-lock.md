# Profile Lock Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `sheath.lock` records what a profile folder turns into — versions, effective configuration, the full text the model is sent, every tool schema, code digests, model snapshots — and every run, `sheath validate` and CI compare against it, warning clearly on drift and saying how to accept it.

**Architecture:** `sheath/tomlwrite.py` emits the lock's TOML (the stdlib only reads TOML). `sheath/lock.py` holds the lock document (`Lock`), reading and writing it, and the comparison (`DriftReport`). `sheath/lock_capture.py` produces a `Lock` from a profile at two levels: *static* (files only: configuration, rendered fragments, built-in tool schemas, tool references, code digests) and *full* (builds the agents exactly as a run would against a clean temporary workspace with a recording client, capturing the first request of every agent, MCP servers connected just long enough to list tools). `sheath/lock_runtime.py` performs the run-time check inside agents built by `Sheath.from_profile`. The CLI gains `sheath lock`.

**Tech Stack:** Python 3.12 stdlib (`tomllib`, `hashlib`, `difflib`, `importlib.metadata`, `warnings`); agent-framework-core 1.29 (`ChatResponse.model`, `AgentResponse.model`, `FunctionTool.parameters()` / `to_json_schema_spec()`, MCP `session.initialize_result`); sheath's `RecordingChatClient`.

**Spec:** `docs/superpowers/specs/2026-12-26-agent-profiles-design.md`, "Piece 3: the lock" (binding), plus Goals / Anti-goals / Constraints. Builds on pieces 1 and 2 (`docs/superpowers/plans/2026-12-26-prompt-fragments-and-behaviors.md`, `docs/superpowers/plans/2026-12-26-profile-folder-loader-cli.md`): `FRAGMENTS`, `PromptOverrides`, `load_profile`, `Profile`, `Sheath.from_profile`, `profile_build.build_sheath_kwargs`, the CLI dispatch in `sheath/cli.py`.

## Global Constraints

- The lock is TOML, human-readable, with full text (never hashes) for every instruction and description, and stable ordering, so `git diff` of two locks is a usable review.
- The lock covers the profile folder only. Anything an embedding host adds in Python (extra tools, `agent_kwargs`, `subagent_middleware`, a ready client or client factory) is never locked and never reported as drift; it is listed in one "not locked: ..." line, naming any locked key it overrides.
- Secrets never enter the lock: environment-variable references are recorded by name, never by value; `search.api_key` and any resolved key are excluded.
- No model call is made by `sheath lock` or `sheath lock --check`; only `--probe` calls the model (one minimal call per configured model).
- Drift never stops a run: the run continues and the report is given once per conversation through a `SheathDriftWarning` (subclass of `UserWarning`), a status event with `tool="sheath"`, and stderr in the CLI.
- Security-relevant changes are listed first and marked `!`: `sandbox.backend`, `sandbox.network`, `sandbox.require_isolation`, `fetch.allow_private_hosts`, `fetch.allowed_schemes`, the tool set (any tool added), a code digest, `spawn` (enabled or widened), sub-agent `write_to`, any override of a protective fragment, and `default_options.store`.
- Every drift report ends with the command that accepts it: `To accept these changes: sheath lock <dir>`.
- `sheath lock --check` exit codes: 0 no drift, 1 drift, 3 an MCP server could not be reached (its tools "not checked"). `sheath lock` (writing) fails with exit 1 naming an unreachable server.
- Per-run text that depends on workspace state (input-tree notices, sub-agent task notices, delivered messages) is not locked; its fragment templates are.
- The existing Python API, the bare CLI, and profiles without a lock keep working; a profile without a lock runs with a one-line notice to run `sheath lock`.
- No new runtime dependency. Tracked files never name a vendor's coding agent. TDD for every unit; the comparison is held to the same bar as the spill logic. `uv run --frozen` always; never commit `uv.lock` changes; `command rm -f` / `command cp -f` in scripts.

## Review Focus

1. **A lock that is not reproducible:** capturing the same unchanged profile twice (different temporary workspaces, different process, dictionary order) → byte-identical `sheath.lock`. Absolute temporary paths, timestamps or ids must never appear in it. (Task 3, Task 5.)
2. **A secret reaching the lock or a report:** an MCP `env = { T = { env = "TOKEN" } }`, `[model] api_key`, `TAVILY_API_KEY` set in the environment → the lock and every drift line contain the variable name at most, never a value. (Task 2, Task 3.)
3. **A tool body changed with the same signature** (edit inside `tools/stats.py`) → drift marked `!` security, even though every prompt and schema is unchanged. (Task 2, Task 4.)
4. **A host addition** (`Sheath.from_profile(p, tools=[extra])`, `agent_kwargs={"default_options": {"store": True}}`) → no drift; a "not locked: tools, default_options.store (overrides the locked value)" line. (Task 6.)
5. **A sheath version bump that changes nothing the model sees** → not drift (exit 0), shown only as context; a bump that changes a fragment → drift whose line names the version change as the source. (Task 4.)

---

## The lock layout (pinned)

```toml
# sheath.lock: written by `sheath lock`. Do not edit by hand; run `sheath lock <dir>` to accept changes.
lock_format = 1
capture = "full"                      # "full" or "static" (what was captured when written)

[versions]                            # sorted by name
agent-framework-core = "1.29.0"
python = "3.12.13"
sheath = "0.5.0"                      # plus the distribution of every connector and tool package in use

[config]                              # the effective configuration, defaults included, flat dotted keys, sorted
"agent.bundles" = ["code", "files", "web"]
"behaviors.plan" = true
"sandbox.network" = false
# ...every SheathConfig / SandboxConfig / FetchConfig / SearchConfig / DocumentConfig field
# except root_dir, cleanup and search.api_key; spawn.* when [spawn] is set; model.* (names and env-var names only)

[models]
"" = "gpt-6.1-sol"                    # agent path -> configured model name ("" is the top agent)
checker = "gpt-5-mini"

[snapshots]                           # model name -> provider snapshot; only when known (from --probe); otherwise absent
"gpt-6.1-sol" = "gpt-6.1-sol-2026-12-01"

[[agent]]
path = ""                             # "" top agent, then each declared role by name, sorted
fragments = { core = """...""", "bundle.files" = """...""" }   # sheath's rendered fragments, after overrides
instructions = """..."""              # full capture only: the system text of the agent's first request, as sent
write_to = []                         # roles only

[[agent.tool]]                        # sorted by name
name = "read_file"
source = "builtin"                    # "builtin" | "host:<module:attr>" | "mcp:<server>"
description = """..."""
parameters = """{...}"""              # JSON Schema, json.dumps(sort_keys=True, indent=1); full capture for host and MCP tools

[[mcp]]                               # full capture only; sorted by name
name = "sales"
server = "sales-mcp"                  # the server's reported name and version, when it reports them
version = "1.3.0"

[[code]]                              # sorted by path
path = "tools/stats.py"
sha256 = "..."
```

Long text uses TOML multi-line basic strings with escaping such that `tomllib` returns the exact original string. The comparison never depends on formatting: two locks are compared as parsed data.

## File Structure

- Create `sheath/tomlwrite.py`: `dumps(doc: Mapping) -> str` for the subset the lock uses (tables, arrays of tables, inline tables, strings, bools, ints, floats, arrays of scalars).
- Create `sheath/lock.py`: `Lock`, `AgentLock`, `ToolLock`, `McpLock`, `CodeLock`, `read_lock`, `write_lock`, `Drift`, `DriftReport`, `compare`, `SECURITY_KEYS`, `SheathDriftWarning`.
- Create `sheath/lock_capture.py`: `capture_static(profile) -> Lock`, `capture_full(profile) -> Lock` (async), `probe_models(profile) -> dict[str, str]` (async).
- Create `sheath/lock_runtime.py`: the run-time check wired into profile-built agents.
- Modify `sheath/cli.py` (`sheath lock`, `validate` static check), `sheath/api.py` (`Sheath.from_profile` wiring, `lock_profile`, `check_profile`), `sheath/__init__.py` (exports), the template `AGENTS.md`, `docs/customizing.md`, `README.md`, `CHANGELOG.md`, `docs/ROADMAP.md`, `examples/profiles/csv-analyst/sheath.lock`.
- Tests: `tests/test_tomlwrite.py`, `tests/test_lock.py`, `tests/test_lock_capture.py`, `tests/test_lock_compare.py`, `tests/test_cli_lock.py`, `tests/test_lock_runtime.py`, `tests/test_lock_examples.py`, `tests/test_lock_live.py`.

---

### Task 1: TOML writer and the lock document

**Files:** Create `sheath/tomlwrite.py`, `sheath/lock.py` (document part only); Test `tests/test_tomlwrite.py`, `tests/test_lock.py`.

**Interfaces — Produces:**
- `tomlwrite.dumps(doc: Mapping[str, Any]) -> str`. Keys are emitted in the order given; bare keys where TOML allows, quoted otherwise. Strings containing a newline use `"""` multi-line basic strings; others use basic strings. `float` NaN/inf are refused (`ValueError`).
- `@dataclass(frozen=True) class ToolLock: name: str; source: str; description: str; parameters: str | None`
- `@dataclass(frozen=True) class AgentLock: path: str; fragments: Mapping[str, str]; instructions: str | None; tools: tuple[ToolLock, ...]; write_to: tuple[str, ...]`
- `@dataclass(frozen=True) class McpLock: name: str; server: str | None; version: str | None`
- `@dataclass(frozen=True) class CodeLock: path: str; sha256: str`
- `@dataclass(frozen=True) class Lock: capture: Literal["static", "full"]; versions: Mapping[str, str]; config: Mapping[str, Any]; models: Mapping[str, str]; snapshots: Mapping[str, str]; agents: tuple[AgentLock, ...]; mcp: tuple[McpLock, ...]; code: tuple[CodeLock, ...]`
- `lock_to_toml(lock: Lock) -> str` (the pinned layout, sorted as stated, starting with the two comment-and-format lines), `lock_from_toml(text: str) -> Lock` (raises `LockError(ValueError)` naming the problem for an unsupported `lock_format` or a malformed document), `read_lock(folder) -> Lock | None` (None when `sheath.lock` is absent), `write_lock(folder, lock) -> Path`.

- [ ] **Step 1: Write the failing tests:**
  - `test_round_trip_strings` (parametrized over: plain, empty, with `"`, with `\`, with `"""`, with `'''`, with a trailing newline, with only newlines, with tabs and control characters `\x00`–`\x1f` and `\x7f`, non-BMP characters, CRLF) → `tomllib.loads(dumps({"k": s}))["k"] == s`.
  - `test_round_trip_document`: a document with nested tables, arrays of tables, inline tables, ints, floats, bools, string arrays → parses back equal.
  - `test_keys_quoted_when_needed`: keys `""`, `"bundle.files"`, `"a b"`, `"é"` round-trip as keys.
  - `test_non_finite_refused`: `dumps({"x": float("inf")})` → `ValueError`.
  - `test_lock_round_trip`: a `Lock` with two agents (top and `checker`), tools from all three sources, MCP, code, snapshots → `lock_from_toml(lock_to_toml(lock)) == lock`.
  - `test_lock_text_is_sorted_and_stable`: building the same `Lock` from differently ordered inputs yields identical text; the text starts with the comment line and `lock_format = 1`.
  - `test_unsupported_lock_format`: `lock_format = 2` → `LockError` naming the supported format and `sheath lock <dir>`.
  - `test_read_lock_absent`: `read_lock(empty_folder) is None`.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_tomlwrite.py tests/test_lock.py -q` → fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → pass; ruff clean.
- [ ] **Step 5: Commit** `feat(lock): a TOML writer and the lock document`.

---

### Task 2: Static capture

**Files:** Create `sheath/lock_capture.py` (static part); Test `tests/test_lock_capture.py`.

**Interfaces:**
- Consumes: `Profile`, `FRAGMENTS`, `render`, `sheath.bundles`, the built-in tool registry, `Lock` and friends (Task 1).
- Produces: `capture_static(profile: Profile) -> Lock` with `capture="static"`, no `instructions`, no MCP entries, `parameters` filled for built-in tools and `None` for host and MCP tools (host tools are listed by reference with `description=""`; MCP servers are not listed).

Rules:
- `versions`: `python` (`platform.python_version()`), `sheath`, `agent-framework-core`, and the installed distribution of every connector in use (`agent-framework-openai` for the built-in client; `mcp` when the profile declares a server) and of every package a non-local tool reference imports from (`importlib.metadata.packages_distributions()` maps the top-level module to its distribution). A reference whose package cannot be mapped is recorded as `"<module>" = "unknown"`.
- `config`: every field of `SheathConfig` (except `model`, `root_dir`, `cleanup`), `SandboxConfig`, `FetchConfig`, `SearchConfig` (except `api_key`) and `DocumentConfig`, flattened to dotted keys under `limits.`, `sandbox.`, `fetch.`, `search.`, `documents.`; `agent.bundles`; `behaviors.*`; `spawn.*` when set; `model.provider`, `model.base_url`, `model.azure_endpoint`, `model.api_version`, `model.client_factory`, `model.store`, and `model.api_key` as the variable *name* (`"env:NAME"`); per role, `role.<name>.*` for its bundles, model, max_round_trips, can_spawn, message_to, write_to and behaviors. Tuples become lists; `None` values are recorded as the string `"none"` (TOML has no null).
- `models`: `""` → the profile's model name; each role → its model or the profile's.
- `agents`: the top agent and each declared role. `fragments` holds the rendered text of every fragment that agent uses, after its overrides, with placeholders filled the way sheath fills them for that agent (sub-agent preamble with its path and grants; per-run notes are excluded because they depend on workspace state). Built-in `tools` with their description after overrides and their JSON Schema parameters.
- `code`: a sha256 of every file under the profile's `tools/` folder (excluding `__pycache__` and `*.pyc`), with paths relative to the profile folder using `/`.
- `capture_static` imports no profile code, starts no process and opens no network connection.

- [ ] **Step 1: Write the failing tests** (profiles built with `tests/profile_helpers.write_profile`):
  - `test_static_versions`: contains `python`, `sheath`, `agent-framework-core`; a profile with `[mcp.x]` adds `mcp`; a reference `json:dumps` maps `json` (stdlib) to nothing and is not recorded.
  - `test_static_config_defaults_included`: a minimal profile's `config` contains `"sandbox.network": False`, `"limits.max_output_tokens": 4096`, and every field the rules list; it contains no key ending in `api_key` except `"model.api_key"` when set, recorded as `"env:NAME"`.
  - `test_no_secret_values`: with `TAVILY_API_KEY=tv-secret`, `EXAMPLE_KEY=sk-secret` exported and a profile using `api_key = { env = "EXAMPLE_KEY" }` and an MCP `env = { T = { env = "EXAMPLE_KEY" } }` → neither secret appears in `lock_to_toml(capture_static(p))`.
  - `test_fragments_after_overrides`: `instructions/core.append.md` = "Extra." → the top agent's `fragments["core"]` ends with "Extra."; a role with `[instructions.override] subagent = { append = "Table." }` → its `fragments["subagent"]` ends with "Table." and contains its path.
  - `test_builtin_tool_schemas`: the top agent's tools include `read_file` with `source == "builtin"`, an overridden description from `[tool_descriptions]`, and `parameters` that parse as JSON with a `properties` key.
  - `test_host_tools_listed_by_reference`: `[tools] python = ["tools.stats:mean"]` → a `ToolLock(name="tools.stats:mean", source="host:tools.stats:mean", description="", parameters=None)` (static level names the reference; the full capture replaces it with the real tool).
  - `test_code_digests`: `tools/__init__.py` and `tools/stats.py` → two `CodeLock`s sorted by path; editing one byte of `stats.py` changes only its digest; `tools/__pycache__/x.pyc` is ignored.
  - `test_static_runs_no_code`: `tools/stats.py` containing `raise RuntimeError` and an MCP server with `command = "/nonexistent"` → `capture_static` succeeds.
  - `test_static_is_deterministic`: two captures of the same folder → identical `lock_to_toml` text.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_lock_capture.py -q` → fail.
- [ ] **Step 3: Implement.** Reuse sheath's own rendering (`render`, the bundle and sub-agent instruction builders) rather than re-deriving text, so a fragment change in sheath shows up here.
- [ ] **Step 4: Run** → pass; ruff clean.
- [ ] **Step 5: Commit** `feat(lock): static capture`.

---

### Task 3: Full capture

**Files:** Modify `sheath/lock_capture.py`; Test `tests/test_lock_capture.py` (full part).

**Interfaces:**
- Consumes: `Sheath.from_profile`, `RecordingChatClient`, `capture_static`.
- Produces: `async capture_full(profile: Profile) -> Lock` with `capture="full"`: everything `capture_static` gives, plus per agent `instructions` (the system text of the agent's first request, exactly as the recording client receives it: the instructions option plus system messages) and the tool list *of that request* (name, description, JSON Schema parameters, `source` resolved to `builtin` / `host:<ref>` / `mcp:<server>`), plus `mcp` entries with the server's reported name and version. Raises `LockError` naming the server when an MCP server cannot be connected.

Rules:
- Builds the agents with `Sheath.from_profile(profile, client=<recording>, client_factory=<recording factory>, root_dir=<fresh temporary folder>)` and sends one task (`"sheath lock capture"`) to the top agent; the recording client answers with `text("ok")` and no tool call. Each declared role is captured by running its built agent once directly with the same task (no delegation), so its first request is recorded too. The temporary folder is removed afterwards.
- Every occurrence of the temporary workspace path in captured text is replaced with `<workspace>` before it enters the lock, and the lock text is checked to contain no temporary path.
- MCP servers are connected only for this capture and closed afterwards; their tools come from the request (so the lock shows exactly what the model sees, including any name prefix).
- No real model client is constructed and no network request is made other than to MCP servers.

- [ ] **Step 1: Write the failing tests:**
  - `test_full_records_the_request`: a profile with `instructions.md` = "Domain rules." and `[behaviors] todos = true` → the top agent's `instructions` contains "Domain rules." and the framework's todo tools appear in its tools with `source == "builtin"`.
  - `test_full_host_tool_schema`: `tools.stats:mean(values: list[float]) -> str` → a `ToolLock(name="mean", source="host:tools.stats:mean", parameters=<schema with "values">)`.
  - `test_full_mcp_tools_and_server`: a stdio server running `tests/fixtures/mcp_progress_server.py` → its tools have `source == "mcp:<name>"`; the lock's `mcp` entry has the server's reported name (and version when reported).
  - `test_full_unreachable_mcp`: `command = "/nonexistent"` → `LockError` whose message names the server.
  - `test_full_roles_captured`: a role `checker` → an `AgentLock(path="checker")` whose `instructions` contain the sub-agent preamble with `agents/checker`.
  - `test_full_is_reproducible`: two full captures of the same folder, in different temporary folders → identical lock text; the text contains no `tmp`/temporary path and no `<workspace>`-unsubstituted absolute path (assert `str(tmp_path)` and the capture folders are absent).
  - `test_full_makes_no_model_call`: patch `agent_framework.openai.OpenAIChatClient.__init__` to fail → capture still succeeds for a default-provider profile.
- [ ] **Step 2: Run** → fail. **Step 3: Implement.** **Step 4: Run** → pass; ruff clean.
- [ ] **Step 5: Commit** `feat(lock): full capture at the request boundary`.

---

### Task 4: Comparison and the drift report

**Files:** Modify `sheath/lock.py`; Test `tests/test_lock_compare.py`.

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Drift: kind: Literal["config", "prompt", "tool", "mcp", "code", "model", "version"]; mark: Literal["!", "~", "+", "-"]; where: str; detail: str; source: str | None; security: bool`
  - `@dataclass(frozen=True) class DriftReport: drifts: tuple[Drift, ...]; context: tuple[str, ...]; not_checked: tuple[str, ...]; not_locked: tuple[str, ...]` with `has_drift: bool` (any drift, versions excluded), `format(folder: str) -> str`, `diff(locked: Lock, current: Lock) -> str` (a unified diff of the two locks' TOML text, `fromfile="sheath.lock"`, `tofile="current"`).
  - `compare(locked: Lock, current: Lock, *, static: bool = False) -> DriftReport`. With `static=True`, `instructions`, MCP tools and MCP entries are not compared, and host tools are compared by their `source` only (a static capture names them by reference; a full lock names them by the tool's own name).
  - `SECURITY_KEYS: frozenset[str]` holding the config keys from the Global Constraints.

Rules:
- A change to any config key in `SECURITY_KEYS`, an added tool, a changed or added `code` digest, `spawn.*` enabled or widened (more models, larger `max_*`), a role's `write_to` widened, a newly overridden protective fragment, or `model.store` → `security=True`, mark `!`.
- A changed fragment or `instructions` → kind `prompt`, mark `~`, `detail` naming the fragment (or "instructions as sent") and the number of changed lines, plus `see: sheath lock --diff <dir>`.
- Added / removed tools → `+` / `-`; a changed description or schema → `~`.
- A version difference is never drift by itself; it goes to `context` ("sheath 0.4.1 -> 0.5.0"), and becomes the `source` of each prompt or tool drift in that agent ("sheath 0.4.1 -> 0.5.0" for built-in fragments and tools, "agent-framework-core ..." for instructions-as-sent and framework tools, "MCP server \"sales\" 1.2.0 -> 1.3.0" for that server's tools). A config change's source is `sheath.toml` (or `agents/<name>.toml`) when the profile's own value changed, and the version change when only a default moved.
- A snapshot difference (`snapshots`) → kind `model`, `~`, only when both sides know the snapshot.
- `format` reproduces the spec's layout exactly: first line `sheath: this run differs from <folder>/sheath.lock`, security lines first (`  ! security: ...`), then the others, then `To accept these changes: sheath lock <folder>`. With no drift it returns `""`.

- [ ] **Step 1: Write the failing tests** (build `Lock` values directly):
  - `test_identical_is_clean`: `compare(l, l).has_drift is False` and `format(...) == ""`.
  - `test_security_config_change`: `sandbox.network` False → True with the profile value changed → one drift, `security`, formatted line `  ! security: sandbox.network false -> true (sheath.toml)`, first in the report.
  - `test_every_security_key` (parametrized over `SECURITY_KEYS` and the structural cases: added tool, changed code digest, spawn enabled, spawn widened, write_to widened, protective override, store) → `security is True`.
  - `test_prompt_change_with_version_source`: `core` text changed and `sheath` 0.4.1 → 0.5.0 → `  ~ prompt: core changed (sheath 0.4.1 -> 0.5.0), <n> lines; see: sheath lock --diff my-agent/`.
  - `test_version_only_is_not_drift`: only `versions` differ → `has_drift is False`, `context` holds the change, `format` returns `""`.
  - `test_mcp_tool_added`: a new tool from server `sales` 1.3.0 → `  + tool: sales.refund_order (new on MCP server "sales" 1.3.0)`, security.
  - `test_snapshot_change`: → `  ~ model: gpt-6.1-sol answered as gpt-6.1-sol-2026-12-01 (locked: gpt-6.1-sol-2026-09-14)`.
  - `test_static_ignores_full_only_parts`: different `instructions` and MCP lists, `static=True` → no drift.
  - `test_static_against_full_lock`: `compare(full_lock, capture_static(same profile), static=True).has_drift is False` for a profile with a host tool, a role and overrides.
  - `test_spec_sample`: the four changes of the spec's sample report → `format("my-agent/")` equals the spec's sample text, line for line.
  - `test_diff_is_unified`: `diff(a, b)` starts with `--- sheath.lock` / `+++ current` and contains the changed line.
- [ ] **Step 2: Run** → fail. **Step 3: Implement.** **Step 4: Run** → pass; ruff clean.
- [ ] **Step 5: Commit** `feat(lock): compare a profile against its lock`.

---

### Task 5: `sheath lock`, `lock_profile`, `check_profile`, `--probe`, and `validate`

**Files:** Modify `sheath/cli.py`, `sheath/api.py`, `sheath/__init__.py`, `sheath/lock_capture.py` (probe); Test `tests/test_cli_lock.py`.

**Interfaces — Produces:**
- `lock_profile(path, *, probe: bool = False) -> Lock` (writes `sheath.lock`; full capture; with `probe`, adds `snapshots`), `check_profile(path, *, static: bool = False) -> DriftReport` (writes nothing; raises `LockError` when there is no lock). Both exported from `sheath`.
- `async probe_models(profile) -> dict[str, str]`: one minimal call (`"Reply with OK."`, `max_tokens` the smallest the provider accepts) per distinct configured model, through the profile's own client construction, returning `{model name: response.model}`; a model whose response carries no model id is left out.
- CLI: `sheath lock <dir> [--check] [--static] [--diff] [--probe]`.
  - no flag: full capture, write the lock, print `wrote <dir>/sheath.lock` and the report against the previous lock if there was one. Unreachable MCP server → `error: ...` naming it, exit 1, nothing written.
  - `--check`: compare (full, or static with `--static`), print the report, exit 0 / 1 / 3 per the Global Constraints. An unreachable server's tools are listed as "not checked" and the exit code is 3 when there is no other drift (1 wins over 3).
  - `--diff`: print `DriftReport.diff` of the lock against a fresh capture; exit 0.
  - `--probe`: with no other flag, lock including snapshots (the only path that calls a model; prints a line saying so).
- `sheath validate <dir>`: when `sheath.lock` exists, adds the static comparison's drift lines as notices (validate still exits 0 on drift); when absent, adds the notice `no sheath.lock; run sheath lock <dir> to pin this profile`.

- [ ] **Step 1: Write the failing tests** (no network: default-provider profiles with the full capture's recording client; probe tests inject a fake client factory through `profile_helpers:fake_client_factory` with `provider = "factory"` returning responses with `model="m-2026-01-01"`):
  - `test_lock_writes_and_check_is_clean`: `sheath lock d` → exit 0, file exists; `sheath lock d --check` → exit 0, stdout has no drift lines.
  - `test_lock_is_byte_stable`: locking twice → identical file bytes.
  - `test_check_detects_drift`: edit `instructions.md` → `--check` exit 1, the report's prompt line and `To accept these changes: sheath lock d`.
  - `test_check_static`: change only an MCP server's reachability → `--check --static` exit 0.
  - `test_check_unreachable_mcp`: lock with a working fixture server, then point it at `/nonexistent` → `--check` exit 3 and "not checked" naming the server; combined with a prompt change → exit 1.
  - `test_lock_unreachable_fails`: `/nonexistent` server → exit 1, `error:` naming the server, no file written.
  - `test_diff`: after an edit, `--diff` prints a unified diff containing the changed line, exit 0, the lock unchanged.
  - `test_probe_records_snapshots`: `--probe` → the lock's `snapshots` maps the model to `m-2026-01-01`; the fake factory was called exactly once per distinct model.
  - `test_check_without_lock`: `--check` with no lock → exit 1 and `run sheath lock` in the message.
  - `test_validate_reports_static_drift`: lock, change `sandbox.network` → `validate` exit 0 with a `notice:` line carrying the `!` security drift; no lock → the no-lock notice.
  - `test_python_api`: `lock_profile(d)` then `check_profile(d).has_drift is False`.
- [ ] **Step 2: Run** → fail. **Step 3: Implement.** **Step 4: Run** → pass; ruff clean.
- [ ] **Step 5: Commit** `feat(cli): sheath lock, --check, --diff, --probe`.

---

### Task 6: The run-time check

**Files:** Create `sheath/lock_runtime.py`; Modify `sheath/api.py` (`from_profile`), `sheath/lock.py` (`SheathDriftWarning`), `sheath/cli.py` (stderr); Test `tests/test_lock_runtime.py`.

**Interfaces:**
- Produces: `class SheathDriftWarning(UserWarning)` exported from `sheath`. A `Sheath` built by `from_profile` checks each conversation against the profile's lock.

Rules:
- The check captures, per conversation, the first request each agent sends (top agent, and each declared role when it first runs), builds the same `AgentLock` the full capture builds (same path substitution), and compares it with the lock's entry for that agent; the static parts (configuration, code digests, versions) are compared once, when the `Sheath` is built. The mechanism (chat middleware on the profile-built clients, or a wrapper) is the implementer's call; it must not change what is sent to the model, and must work when the host supplies its own `client`.
- The first response of the top agent: its `model` is published as a status event (`tool="sheath"`, `model: <id>`) and compared with the lock's snapshot for the configured model when both are known.
- Drift is reported once per conversation (all drift found so far in one report, then further drift found later in that conversation in at most one more report per agent), through: `warnings.warn(report_text, SheathDriftWarning)`, a status event with `tool="sheath"` and the report as its message, and, in the CLI, stderr (the CLI's warning display may be that stderr line; it must not print twice).
- No lock: one notice per `Sheath` (status event and, in the CLI, stderr): `no sheath.lock in <dir>; run sheath lock <dir> to pin this profile`. Not a `SheathDriftWarning`.
- Host additions: one line per `Sheath`, `not locked: <names>`, naming each `from_profile` keyword the host supplied (tools, agent_kwargs keys, subagent_middleware, client, client_factory, on_publish is not listed) and, for `agent_kwargs={"default_options": {"store": ...}}`, `default_options.store (overrides the locked value)`. Host-added tools are excluded from the tool comparison.
- The check never raises into the run; an internal failure of the check is reported as a one-line status event and the run continues.

- [ ] **Step 1: Write the failing tests** (StubChatClient / RecordingChatClient passed as `client=`, `SHEATH_SANDBOX_BACKEND=local`):
  - `test_clean_run_no_warning`: lock, then run → no `SheathDriftWarning` (`warnings.catch_warnings(record=True)` with `simplefilter("always")`), no drift status event.
  - `test_drift_warns_once_per_conversation`: lock, edit `instructions.md`, then two `aask` calls on one conversation → exactly one `SheathDriftWarning`, its text has the prompt line; a second conversation → one more.
  - `test_drift_status_event`: a subscriber sees a `StatusEvent(tool="sheath")` carrying the report.
  - `test_warning_can_be_escalated`: `warnings.simplefilter("error", SheathDriftWarning)` → the drift surfaces as an exception the host can catch (document that this aborts the run).
  - `test_model_snapshot_drift`: lock with `snapshots = {"m": "m-1"}`, the stub answers with `model="m-2"` → a model drift line.
  - `test_host_additions_not_drift`: `from_profile(d, tools=[extra], agent_kwargs={"default_options": {"store": True}})` → no `SheathDriftWarning`; a status event `not locked: tools, default_options.store (overrides the locked value)`.
  - `test_no_lock_notice`: no lock → one status event with the no-lock notice; no warning.
  - `test_role_first_request_checked`: a role whose `[instructions.override]` changed after locking → drift reported when the role first runs (scripted delegation).
  - `test_check_failure_never_breaks_the_run`: force the comparison to raise → the run completes and a one-line status event reports the check failure.
  - `test_request_unchanged`: the recording client's requests are identical with and without a lock present.
  - `test_cli_prints_drift_to_stderr_once`: `run_cli(["run", d, "go"], client=...)` after an edit → the report appears once on stderr, not on stdout.
- [ ] **Step 2: Run** → fail. **Step 3: Implement.** **Step 4: Run** → pass, plus `tests/test_profile_build.py` and `tests/test_cli_profiles.py`; ruff clean.
- [ ] **Step 5: Commit** `feat(lock): check each run against the lock`.

---

### Task 7: Docs, the example's lock, and a live test

**Files:** Create `examples/profiles/csv-analyst/sheath.lock`, `tests/test_lock_examples.py`, `tests/test_lock_live.py`; Modify `docs/customizing.md` (section 11 becomes "Pinning a profile: sheath.lock", keeping a pointer to profile tests as coming), the template `AGENTS.md` (the loop ends with `sheath lock --diff <dir>` for the human to review, then `sheath lock <dir>`; never accept security `!` drift without saying so), `README.md`, `CHANGELOG.md`, `docs/ROADMAP.md`.

The guide's lock section covers: what the lock records and why full text; `sheath lock`, `--diff`, `--check` (and `--static` for CI without MCP servers or secrets), `--probe`; reading a drift report (the `!` list, sources, versions as context); the run-time warning and how a host escalates it (`warnings.filterwarnings("error", category=SheathDriftWarning)`); what is not locked (host additions) and the "not locked" line; a CI recipe (`sheath lock --check --static <dir>` on every change; a full `--check` where the MCP servers are reachable).

- [ ] **Step 1: Write the failing tests:**
  - `test_example_lock_checks_clean`: `check_profile(example, static=True).has_drift is False` (versions are context only, so a version bump does not fail it).
  - `test_example_lock_full_checks_clean`: `check_profile(example)` (full, offline: the example has no MCP server) → no drift other than versions.
  - `test_guide_mentions_every_lock_command`: `docs/customizing.md` mentions `sheath lock`, `--check`, `--static`, `--diff`, `--probe`, `SheathDriftWarning`.
  - `test_docs_name_no_vendor`: as in piece 2.
  - `tests/test_lock_live.py` (`SHEATH_LIVE=1` only, sandbox local): `lock_profile(copy_of_example, probe=True)` records a snapshot for the example's model; then a real `sheath run` of the copy produces no `SheathDriftWarning`.
- [ ] **Step 2: Run** → fail. **Step 3: Write** the lock with `sheath lock examples/profiles/csv-analyst`, the docs.
- [ ] **Step 4: Run** the full suite, ruff, the no-vendor grep, the debris check; run the live test once (`SHEATH_LIVE=1 uv run --frozen pytest tests/test_lock_live.py -q`, a little model spend).
- [ ] **Step 5: Commit** `docs: pinning a profile with sheath.lock`.
