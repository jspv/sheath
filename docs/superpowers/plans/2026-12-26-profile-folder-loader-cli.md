# Profile Folder, Loader and CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A declarative profile folder (`sheath.toml` + Markdown + an optional `tools/` package) that fully describes one agent, loadable with `load_profile` / `Sheath.from_profile` and runnable with `sheath init / validate / run / schema`, plus the customization guide.

**Architecture:** `sheath/profiles.py` parses and validates a folder offline into a frozen `Profile` (no imports, no network), driven by one table of sections and keys that also generates the JSON Schema (`sheath/profile_schema.py`). `sheath/profile_build.py` turns a `Profile` into `Sheath(...)` arguments: it imports the referenced tools, wraps MCP servers in `tool_factory`, builds the client factory, and maps roles to `SubagentSpec`. `sheath/cli.py` dispatches subcommands and keeps the bare `sheath "<task>"` form. The template ships inside the package (`sheath/templates/profile/`).

**Tech Stack:** Python 3.12 stdlib `tomllib`, `importlib`, `difflib`; agent-framework-core 1.29 (`MCPStdioTool`, `MCPStreamableHTTPTool`, `OpenAIChatClient`); `jsonschema` in tests only (already installed through the `mcp` dependency).

**Spec:** `docs/superpowers/specs/2026-12-26-agent-profiles-design.md` ("Piece 2", the guide paragraphs under "Piece 4", and Goals / Anti-goals / Constraints). Builds on piece 1 (`docs/superpowers/plans/2026-12-26-prompt-fragments-and-behaviors.md`): `Behaviors`, `PromptOverrides`, `Override`, `FRAGMENTS`.

## Global Constraints

- `format = 1` is required at the top of `sheath.toml`; any other value is an error naming the supported format.
- Unknown keys are errors, never ignored, in every table of `sheath.toml` and `agents/*.toml`.
- Every error names the file (relative to the profile folder), the dotted key, and the fix.
- Relative paths resolve from the profile folder. A path (or symlink) that resolves outside the folder is an error and is never read.
- `load_profile` runs no code and opens no network connection. `Sheath.from_profile` imports only the tool and client-factory references the profile names. Nothing else in a profile is evaluated.
- MCP servers declared in a profile are always wrapped in `tool_factory`.
- Secrets are referenced only as `{ env = "NAME" }`. No error, notice or printed output ever contains a literal value from an `env` or `headers` table.
- The existing Python API and the bare CLI form `sheath "<task>"` keep working and keep their defaults.
- Threat model: the model and fetched content are untrusted; profile files are security-relevant input. Nothing in a profile widens what code enforces (`safe_path`, sandbox, egress, sub-agent write scopes).
- No new runtime dependency.
- Tracked files never name a specific vendor's coding agent; say "a coding agent". Check with `git grep -n -i -E 'cl[a]ude|\bC[C]\b' -- . ':!uv.lock' ':!.gitignore'` (prints nothing).
- TDD for every unit; the loader is held to the same bar as the spill logic.
- Run everything with `uv run --frozen`; never commit `uv.lock` changes. `rm`/`cp` are interactive aliases: use `command rm -f` / `command cp -f`.

## Review Focus

1. **A path that escapes the folder:** `instructions = "../secret.md"`, an absolute path, or a symlink inside `instructions/` pointing outside → an error naming the key, and the target is never opened. (Task 1, Task 2.)
2. **A typo in a nested table** (`[mcp.sales] comand = ...`, `[sandbox] netwrok = true`, a key in `agents/x.toml`) → an error with a "did you mean" suggestion, never a silent default. (Task 1, Task 3, Task 4.)
3. **A credential written literally** in `[mcp.*].env` or `headers` → a notice from `validate`, and neither the notice nor any error message contains the value. (Task 3.)
4. **Two profiles with their own `tools/` packages loaded in one process** → each resolves `tools.*` to its own folder; no cross-talk and no `sys.path` change. (Task 5.)
5. **The bare CLI form with a task that begins with a subcommand word** (`sheath "run the numbers"`) → still runs as a task; only an exact first argument `init`/`validate`/`run`/`schema` dispatches. (Task 7.)

---

## File Structure

- Create `sheath/profiles.py`: `Problem`, `ProfileError`, `EnvRef`, `ModelSpec`, `McpSpec`, `RoleSpec`, `Profile`, `load_profile`, the key tables.
- Create `sheath/profile_tables.py` (split out at the start of Task 2): the key-table forms and the table checker.
- Create `sheath/profile_schema.py`: `profile_schema()`, `role_schema()` generated from the key tables.
- Create `sheath/profile_build.py`: `build_sheath_kwargs(profile) -> dict`, tool import, MCP factories, client factory, role mapping.
- Modify `sheath/api.py`: `Sheath.from_profile`.
- Modify `sheath/cli.py`: subcommands.
- Create `sheath/templates/profile/`: `sheath.toml`, `instructions.md`, `AGENTS.md`, `gitignore` (written as `.gitignore`).
- Modify `sheath/__init__.py`: export `load_profile`, `Profile`, `ProfileError`.
- Create `docs/customizing.md`; `examples/profiles/csv-analyst/`.
- Modify `README.md`, `CHANGELOG.md`, `ROADMAP.md`.
- Tests: `tests/test_profiles.py`, `tests/test_profile_overrides.py`, `tests/test_profile_tools.py`, `tests/test_profile_roles.py`, `tests/test_profile_build.py`, `tests/test_profile_schema.py`, `tests/test_cli_profiles.py`, `tests/test_profile_examples.py`, `tests/test_profiles_live.py`.

Tests build profile folders under `tmp_path` with a small helper `write_profile(tmp_path, toml: str, files: dict[str, str] | None = None) -> Path` defined in `tests/profile_helpers.py` (Task 1 creates it).

---

### Task 1: The loader core: format, sections, types, paths, errors

**Files:**
- Create: `sheath/profiles.py`, `tests/profile_helpers.py`
- Test: `tests/test_profiles.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Problem: file: str; key: str; message: str; fix: str` with `__str__` → `f"{file}: {key}: {message} Fix: {fix}"` (`key` is dotted, e.g. `sandbox.netwrok`; `""` for the file as a whole).
  - `class ProfileError(ValueError)` with `.problems: tuple[Problem, ...]`; `str()` is one line per problem, all problems found, not just the first.
  - `@dataclass(frozen=True) class ModelSpec: name: str; provider: Literal["openai","azure_openai","factory"] = "openai"; base_url: str | None = None; azure_endpoint: str | None = None; api_version: str | None = None; client_factory: str | None = None; store: bool = False`.
  - `@dataclass(frozen=True) class Profile: root: Path; name: str; description: str; model: ModelSpec; bundles: tuple[str, ...]; behaviors: Behaviors; config: SheathConfig; agent_instructions: str | None; prompt_overrides: PromptOverrides | None; tools: tuple[str, ...]; mcp: Mapping[str, McpSpec]; subagents: Mapping[str, RoleSpec]; spawn: SpawnPolicy | None; notices: tuple[Problem, ...]` (Tasks 2–4 fill `prompt_overrides`, `tools`, `mcp`, `subagents`; this task sets them to `None` / `()` / `{}` and may annotate `McpSpec` / `RoleSpec` as forward references, which Tasks 3 and 4 define).
  - `load_profile(path: str | os.PathLike) -> Profile`, raising `ProfileError`.
  - A module-level key table that Task 6 reads to generate the schema. Its shape is the implementer's call; it must be the single source for both the loader's checks and the schema.

Sections and keys this task covers (all optional unless marked):

| Table | Keys |
|---|---|
| top level | `format` (required, int, must be 1) and the tables below |
| `[agent]` | `name` (required, str), `description` (str, default `""`), `instructions` (path, default `"instructions.md"`), `bundles` (list of bundle names, default `["code", "files", "web"]`) |
| `[model]` (required) | `name` (required), `provider`, `base_url`, `azure_endpoint`, `api_version`, `client_factory` (`module:attr`), `store` (bool) |
| `[behaviors]` | `plan`, `todos`, `verify` (bool) |
| `[limits]` | every `SheathConfig` field except `model`, `root_dir`, `cleanup`, `sandbox`, `fetch`, `search`, `documents` |
| `[sandbox]` | every `SandboxConfig` field |
| `[fetch]` | every `FetchConfig` field |
| `[search]` | every `SearchConfig` field except `api_key` (the key stays in `TAVILY_API_KEY`) |
| `[documents]` | every `DocumentConfig` field |
| `[spawn]` | every `SpawnPolicy` field |

`bundles` sits under `[agent]`, not at the top level as the spec's sample shows: in TOML a bare key after `[model]` belongs to `[model]`. (Ruling recorded in the ledger at pre-flight.)

Rules this task pins:
- The config-section keys are derived from the dataclass fields with `typing.get_type_hints`, so a field added to `SheathConfig` later is accepted without editing the loader. TOML arrays become tuples for `tuple[...]` fields. `int` is accepted where `float` is declared; `bool` is never accepted for `int`/`float`.
- `[model] provider = "factory"` requires `client_factory`; `client_factory` without `provider = "factory"` is an error; `azure_endpoint` / `api_version` only with `azure_openai`; `base_url` only with `openai`.
- The default `instructions.md` may be absent (then `agent_instructions` is `None`); an explicitly named file that is missing is an error. Markdown is read as UTF-8 and has trailing newlines stripped (`text.rstrip("\n")`).
- `Profile.config` is a `SheathConfig` with `model = model.name`, `root_dir = None`, and the `[limits]`/`[sandbox]`/`[fetch]`/`[search]`/`[documents]` values applied. An exception raised by a config, `Behaviors` or `SpawnPolicy` constructor becomes a `Problem` on that table.
- An unknown key's fix names the closest known key (`difflib.get_close_matches`, cutoff 0.6) when one exists, and lists the table's known keys.
- Notices (not errors) this task emits: `sandbox.backend = "local"` ("code runs on the host without isolation"), `sandbox.network = true`, a non-empty `fetch.allow_private_hosts`, and a `skills/` folder ("reserved; not loaded by this version").
- A TOML syntax error is one `Problem` with `key=""` and the parser's line and column.

- [ ] **Step 1: Write the failing tests** in `tests/test_profiles.py`:
  - `test_minimal_profile_loads`: `format = 1`, `[agent] name = "a"`, `[model] name = "gpt-6.1-sol"` → `p.name == "a"`, `p.config.model == "gpt-6.1-sol"`, `p.bundles == ("code", "files", "web")`, `p.behaviors == Behaviors()`, `p.agent_instructions is None`, `p.notices == ()`.
  - `test_instructions_md_is_read`: with `instructions.md` containing `"Be terse.\n\n"` → `p.agent_instructions == "Be terse."`.
  - `test_format_missing_or_wrong` (parametrized: no `format`, `format = 2`, `format = "1"`) → `ProfileError` whose problems include `key == "format"`.
  - `test_unknown_key_suggests` (parametrized over `[sandbox] netwrok`, `[agent] nmae`, top-level `bundle`) → the problem's key is the dotted typo and `fix` contains the suggestion (`network`, `name`, `bundles`).
  - `test_all_problems_reported`: three independent mistakes → `len(err.problems) == 3`.
  - `test_wrong_type` (parametrized: `limits.max_output_tokens = "4096"`, `limits.max_output_tokens = true`, `sandbox.network = "yes"`, `agent.bundles = "code"`) → a problem on that key.
  - `test_float_field_accepts_int`: `sandbox.timeout_s = 60` → `p.config.sandbox.timeout_s == 60`.
  - `test_config_sections_apply`: values in each of `[limits]`, `[sandbox]` (`pip_packages = ["rich"]` → `("rich",)`), `[fetch]`, `[search]`, `[documents]` land on `p.config`.
  - `test_search_api_key_rejected`: `[search] api_key = "x"` → a problem on `search.api_key` whose message does not contain `"x"` and whose fix names `TAVILY_API_KEY`.
  - `test_spawn_policy`: `[spawn] models = ["gpt-5-mini"]` → `p.spawn == SpawnPolicy(models=("gpt-5-mini",))`; `[spawn] models = []` → a problem on `spawn` (the constructor's error).
  - `test_provider_rules` (parametrized over the four invalid combinations listed above) → a problem on the offending `model.*` key.
  - `test_path_escape` (parametrized: `instructions = "../out.md"`, `instructions = "/etc/hosts"`, `instructions.md` a symlink to a file outside the folder) → a problem on `agent.instructions`; for the symlink case, monkeypatch `Path.read_text` to fail if called on the outside target.
  - `test_named_instructions_missing`: `instructions = "prompt.md"` absent → a problem on `agent.instructions`.
  - `test_unknown_bundle`: `bundles = ["code", "shell"]` → a problem on `agent.bundles` naming the known bundles.
  - `test_notices`: `sandbox.backend = "local"`, `sandbox.network = true`, `fetch.allow_private_hosts = ["10.0.0.5"]` and a `skills/` folder → four notices, profile still loads.
  - `test_toml_syntax_error`: `format = 1\n[agent\n` → one problem with `key == ""` and a line number in the message.
  - `test_problem_str`: `str(Problem("sheath.toml", "sandbox.netwrok", "unknown key.", "did you mean \"network\"?"))` equals `'sheath.toml: sandbox.netwrok: unknown key. Fix: did you mean "network"?'`.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_profiles.py -q` → fails (module missing).
- [ ] **Step 3: Implement** `sheath/profiles.py` and `tests/profile_helpers.py` (`write_profile` writes `sheath.toml` plus each `files` entry, creating parent folders, and returns the folder).
- [ ] **Step 4: Run** `uv run --frozen pytest tests/test_profiles.py -q` → all pass; `uv run --frozen ruff check .` clean.
- [ ] **Step 5: Commit** `feat(profiles): load and validate a profile folder`.

---

### Task 2: Instruction overrides from the folder

**Files:**
- Modify: `sheath/profiles.py`
- Test: `tests/test_profile_overrides.py`

**Interfaces:**
- Consumes: `PromptOverrides`, `Override`, `FRAGMENTS` (piece 1); `load_profile` (Task 1).
- Produces: `Profile.prompt_overrides` (a `PromptOverrides`, or `None` when the profile overrides nothing); the shared helper `parse_overrides(table, tool_table, file: str, key_prefix: str, folder_files: Mapping[str, str] | None) -> tuple[PromptOverrides | None, list[Problem]]` that Task 4 reuses for roles.

Sources, all merged into one `PromptOverrides`:
- `instructions/<fragment>.md` → `Override(replace=text)`; `instructions/<fragment>.append.md` → `Override(append=text)` (fragment names contain dots, e.g. `instructions/bundle.web.append.md`). Text has trailing newlines stripped.
- `[instructions.override]` table: `"<fragment>" = { replace = "..." }` or `{ append = "..." }`.
- `[tool_descriptions]` table: `"<tool>" = "..."`.

Rules:
- An unknown fragment (file or table) is an error listing the known fragment names; a file in `instructions/` that is not `*.md`, or a sub-folder, is an error.
- The same fragment from two sources (a file and the table, or both `.md` and `.append.md`) is an error naming both.
- Errors raised by `PromptOverrides` / `Override` (placeholder dropped, unknown tool, wrong type) become `Problem`s on the right key or file.
- Every overridden protective fragment (`PromptOverrides.protective_overrides()`) adds a notice: "overrides a fragment that carries a safety statement; the code still enforces confinement, but the model is no longer told about it".
- A symlinked file under `instructions/` that resolves outside the folder is an error (Task 1's path rule).

- [ ] **Step 1: Write the failing tests** in `tests/test_profile_overrides.py`:
  - `test_replace_and_append_files`: `instructions/bundle.web.md` = `"Web rules.\n"`, `instructions/core.append.md` = `"Extra.\n"` → `p.prompt_overrides.fragments == {"bundle.web": Override(replace="Web rules."), "core": Override(append="Extra.")}`.
  - `test_table_overrides`: `[instructions.override] "bundle.files" = { append = "Prefer edit_file." }` and `[tool_descriptions] fetch_url = "Fetch only named hosts."` → both present.
  - `test_no_overrides_is_none`: a minimal profile → `p.prompt_overrides is None`.
  - `test_unknown_fragment` (file `instructions/bundle.shell.md`; table key `"nope"`) → a problem naming the file or `instructions.override.nope`, with `core` in the fix.
  - `test_duplicate_sources` (parametrized: file + table; `.md` + `.append.md`) → one problem naming both sources.
  - `test_non_md_file`: `instructions/notes.txt` → a problem on that file.
  - `test_placeholder_dropped`: `instructions/subagent.md` without `<path>` → a problem on `instructions/subagent.md` mentioning `<path>`.
  - `test_override_table_shape` (parametrized: `{ replace = "a", append = "b" }`, `{ replace = 3 }`, `{ text = "a" }`, a bare string) → a problem on `instructions.override.<name>`.
  - `test_unknown_tool_description`: `[tool_descriptions] shell = "x"` → a problem on `tool_descriptions.shell`.
  - `test_protective_notice`: `instructions/core.md` → the profile loads and `notices` contains one notice on `instructions/core.md`.
  - `test_exported_defaults_render_identically`: write every fragment as `instructions/<name>.md` containing `FRAGMENTS[name].default + "\n"` → each `Override.replace == FRAGMENTS[name].default`, and `render(name, p.prompt_overrides, **values) == render(name, None, **values)` for every fragment, with placeholder values filled from `FRAGMENTS[name].placeholders`.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_profile_overrides.py -q` → fails.
- [ ] **Step 3: Implement** in `sheath/profiles.py`.
- [ ] **Step 4: Run** the new tests plus `tests/test_profiles.py` → pass; ruff clean.
- [ ] **Step 5: Commit** `feat(profiles): instruction and tool-description overrides from the folder`.

---

### Task 3: Tool references and MCP servers (declaration and offline checks)

**Files:**
- Modify: `sheath/profiles.py`
- Test: `tests/test_profile_tools.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `@dataclass(frozen=True) class EnvRef: name: str`.
  - `@dataclass(frozen=True) class McpSpec: name: str; transport: Literal["stdio", "http"]; command: str | None = None; args: tuple[str, ...] = (); env: Mapping[str, str | EnvRef] = {}; url: str | None = None; headers: Mapping[str, str | EnvRef] = {}; allowed_tools: tuple[str, ...] | None = None; tool_name_prefix: str | None = None; request_timeout: int | None = None; description: str | None = None` (use `field(default_factory=...)` and `MappingProxyType` copies).
  - `Profile.tools: tuple[str, ...]` (the `module:attr` references, in order) and `Profile.mcp: Mapping[str, McpSpec]`.
  - The helper `parse_tools_and_mcp(...)` that Task 4 reuses for roles (signature is the implementer's call).

Keys:
- `[tools] python = ["mypkg.tools:query_sales", "tools.sales:summarize"]`.
- `[mcp.<name>]`: `command` + `args` + `env` (stdio), or `url` + `headers` (streamable HTTP); plus `allowed_tools`, `tool_name_prefix`, `request_timeout`, `description`. `<name>` matches `^[A-Za-z][A-Za-z0-9_-]{0,63}$`.

Rules:
- A reference must look like `dotted.module:attr`. A reference whose module starts with `tools` (`tools:attr` or `tools.x.y:attr`) is the profile's own package: the folder must contain `tools/__init__.py` and the module's file (`tools/x/y.py` or `tools/x/y/__init__.py`). Any other reference must have a findable top-level module (`importlib.util.find_spec(top_level_name)`, which runs no code) or it is an error ("not importable in this environment. Fix: install it, or check the spelling"). Attributes are not checked offline.
- Exactly one of `command` and `url`; `url` must be `http`/`https`. A `ws://` or `wss://` URL is an error ("WebSocket MCP servers are not supported yet"). `args` with `url`, or `headers` with `command`, is an error.
- `env` and `headers` values are a string or an inline table with exactly the key `env` (→ `EnvRef`). Anything else is an error.
- Notices: each MCP server ("makes its own network calls, which the egress guard does not filter"); each `EnvRef` whose variable is not set in `os.environ` or `./.env` ("not set in this environment; the server will fail to start"); each literal `env`/`headers` value that looks like a credential: its key matches `(?i)(token|secret|passw(or)?d|api[_-]?key|auth|credential)`, or its value starts with `sk-`, `ghp_`, `gho_`, `xoxb-`, `xoxp-` or `AKIA`, or is 32+ characters of `[A-Za-z0-9+/=_-]`. Fix: `reference it as { env = "NAME" } instead`.
- No `Problem` built from an `env` or `headers` entry contains the entry's literal value.

- [ ] **Step 1: Write the failing tests** in `tests/test_profile_tools.py`:
  - `test_tool_refs_recorded`: `[tools] python = ["json:dumps", "tools.stats:mean"]` with `tools/__init__.py` and `tools/stats.py` → `p.tools == ("json:dumps", "tools.stats:mean")`.
  - `test_bad_refs` (parametrized: `"json.dumps"` (no colon), `"no_such_pkg_xyz:f"`, `"tools.missing:f"`, `"tools:f"` without `tools/__init__.py`) → a problem on `tools.python[<i>]`.
  - `test_offline_check_runs_no_code`: `tools/stats.py` contains `raise RuntimeError("imported")` → `load_profile` succeeds.
  - `test_stdio_server`: `[mcp.sales] command = "uv"`, `args = ["run", "sales-mcp"]`, `env = { SALES_TOKEN = { env = "SALES_TOKEN" }, REGION = "eu" }` → `McpSpec(transport="stdio", env={"SALES_TOKEN": EnvRef("SALES_TOKEN"), "REGION": "eu"})`.
  - `test_http_server`: `url = "https://mcp.example/x"`, `headers = { Authorization = { env = "TOK" } }` → `transport == "http"`.
  - `test_mcp_shape_errors` (parametrized: both `command` and `url`; neither; `url = "wss://x"`; `url = "file:///x"`; `args` with `url`; `env = { A = 3 }`; `env = { A = { name = "X" } }`; `[mcp."bad name"]`; `comand = "uv"`) → a problem on the right `mcp.<name>.*` key; the websocket case says "not supported yet"; the typo case suggests `command`.
  - `test_credential_notice_redacts`: `env = { API_KEY = "sk-live-abcdef0123456789" }` → a notice on `mcp.sales.env.API_KEY`; `"sk-live-abcdef0123456789"` appears in no notice or problem string.
  - `test_unset_env_notice`: an `EnvRef` to a variable deleted with `monkeypatch.delenv` and absent from `./.env` (`monkeypatch.chdir(tmp_path)`) → a notice naming the variable.
  - `test_mcp_egress_notice`: any server → a notice on `mcp.<name>`.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_profile_tools.py -q` → fails.
- [ ] **Step 3: Implement** in `sheath/profiles.py`.
- [ ] **Step 4: Run** Tasks 1–3 tests → pass; ruff clean.
- [ ] **Step 5: Commit** `feat(profiles): tool references and MCP server declarations`.

---

### Task 4: Sub-agent roles in `agents/`

**Files:**
- Modify: `sheath/profiles.py`
- Test: `tests/test_profile_roles.py`

**Interfaces:**
- Consumes: Tasks 1–3 helpers (`parse_overrides`, `parse_tools_and_mcp`).
- Produces: `@dataclass(frozen=True) class RoleSpec: description: str; instructions: str | None = None; bundles: tuple[str, ...] | None = None; tools: tuple[str, ...] = (); mcp: Mapping[str, McpSpec] = {}; model: str | None = None; max_round_trips: int | None = None; can_spawn: bool = False; message_to: tuple[str, ...] = (); write_to: tuple[str, ...] = (); behaviors: Behaviors | None = None; prompt_overrides: PromptOverrides | None = None`, and `Profile.subagents: Mapping[str, RoleSpec]` keyed by file stem, sorted by name.

`agents/<name>.toml` keys: `description` (required), `prompt` (path to the role's prompt file, default `agents/<name>.md` when it exists; not `instructions`, which in a role file would collide with the `[instructions.override]` table), `bundles`, `model`, `max_round_trips`, `can_spawn`, `message_to`, `write_to`, and the tables `[behaviors]`, `[tools]`, `[mcp.<server>]`, `[instructions.override]`, `[tool_descriptions]` with the same rules as the top level. Paths in a role file resolve from the profile folder, not from `agents/`.

Rules:
- `<name>` must match `^[A-Za-z][A-Za-z0-9_-]{0,63}$`; a non-matching stem is an error on that file. Files in `agents/` other than `<name>.toml` and `<name>.md` (whose stem has a `.toml`) are errors.
- `message_to` names must be other roles of this profile; `can_spawn = true` without a `[spawn]` table is an error; `bundles` must be known bundle names.
- Problems are reported with `file = "agents/<name>.toml"` and keys relative to that file.
- A role does not inherit the top agent's behaviors or overrides (piece 1 rule); an absent `[behaviors]` table is `None`.

- [ ] **Step 1: Write the failing tests** in `tests/test_profile_roles.py`:
  - `test_role_loads`: `agents/checker.toml` (`description = "Checks numbers"`, `bundles = ["code"]`, `model = "gpt-5-mini"`, `max_round_trips = 12`, `[behaviors] verify = true` and `todos = true`) plus `agents/checker.md` → `p.subagents["checker"]` equals the expected `RoleSpec` with `instructions` = the md text.
  - `test_role_prompt_path_from_folder`: `prompt = "prompts/check.md"` resolves to `<folder>/prompts/check.md`.
  - `test_role_errors` (parametrized: missing `description`; `agents/9bad.toml`; `agents/notes.txt`; `message_to = ["ghost"]`; `can_spawn = true` without `[spawn]`; `bundles = ["shell"]`; typo `descripton`) → a problem with `file == "agents/<stem>.toml"` (or the offending file) and the right key.
  - `test_role_tools_and_mcp`: a role with `[tools] python = ["json:dumps"]` and `[mcp.db] command = "x"` → recorded on the `RoleSpec`, with the MCP egress notice keyed under the role file.
  - `test_role_overrides`: `[instructions.override] subagent = { append = "Report in a table." }` → `RoleSpec.prompt_overrides.fragments["subagent"] == Override(append="Report in a table.")`.
  - `test_role_does_not_inherit`: top-level `[behaviors] todos = true` and a role with none → `RoleSpec.behaviors is None`.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_profile_roles.py -q` → fails.
- [ ] **Step 3: Implement** in `sheath/profiles.py`.
- [ ] **Step 4: Run** Tasks 1–4 tests → pass; ruff clean.
- [ ] **Step 5: Commit** `feat(profiles): sub-agent roles in agents/`.

---

### Task 5: `Sheath.from_profile`

**Files:**
- Create: `sheath/profile_build.py`
- Modify: `sheath/api.py`, `sheath/__init__.py`
- Test: `tests/test_profile_build.py`

**Interfaces:**
- Consumes: `Profile`, `RoleSpec`, `McpSpec`, `EnvRef`, `ProfileError`, `Problem`, `load_profile`; `tool_factory`, `SubagentSpec`.
- Produces:
  - `build_sheath_kwargs(profile: Profile) -> dict[str, Any]`: the keyword arguments for `Sheath(...)`: `config`, `bundles`, `agent_instructions`, `behaviors`, `prompt_overrides`, `tools`, `subagents` (omitted when the profile has none), `spawn`, `agent_kwargs` (`{"default_options": {"store": True}}` only when `model.store`), and `client` / `client_factory` per the provider rules below.
  - `Sheath.from_profile(profile: Profile | str | os.PathLike, *, root_dir: str | os.PathLike | None = None, **kwargs) -> Sheath` (classmethod). A path is loaded with `load_profile`. `root_dir` sets `config.root_dir`. Any `Sheath.__init__` keyword in `kwargs` replaces the profile's value, except `agent_kwargs`, which merges over the profile's key by key (`default_options` one level down, as `Sheath._merged_agent_kwargs` does). An unknown keyword raises `TypeError`.
  - `sheath.load_profile`, `sheath.Profile`, `sheath.ProfileError` exported.

Rules:
- **Tools.** A `tools.*` reference loads the profile's `tools/` package with `importlib.util.spec_from_file_location` under the private name `_sheath_profile_<first 12 hex chars of sha256(str(profile.root))>` (registered in `sys.modules`, with `submodule_search_locations=[root/"tools"]`); `tools.x.y:attr` imports `<private>.x.y`. Relative imports inside `tools/` work; `sys.path` is never changed. Other references use `importlib.import_module`. The attribute must exist and be a callable, a `ToolFactory`, or a MAF tool object; anything else is a `ProfileError` on `tools.python[<i>]`. An exception raised while importing becomes a `ProfileError` on that reference, with the exception's type and message.
- **MCP.** Each `McpSpec` becomes `tool_factory(build)` where `build()` resolves `EnvRef`s from `os.environ`, then `./.env` (via `dotenv_values`, never exporting it), and constructs `MCPStdioTool(name=..., command=..., args=[...], env={...}, ...)` or `MCPStreamableHTTPTool(name=..., url=..., ...)` with the headers passed the way agent-framework-core 1.29 accepts static headers (read its signature). A missing variable raises `ProfileError` naming `mcp.<name>.env.<KEY>` (or `headers`) and the variable, without any value. Optional keys left unset are not passed. A role's servers become factories on its `SubagentSpec.tools`.
- **Client.** `provider = "openai"` without `base_url`: no `client` and no `client_factory` (the existing default path, unchanged). Otherwise build `factory(model: str)`: `openai` + `base_url` → `OpenAIChatClient(model=model, base_url=base_url, env_file_path=".env")`; `azure_openai` → `OpenAIChatClient(model=model, azure_endpoint=..., api_version=..., env_file_path=".env")` (passing `api_version` only when set); `factory` → the imported `client_factory` reference (must be callable). Then `client = factory(model.name)` and `client_factory = factory`. API keys are never literal in a profile. The default endpoint reads `OPENAI_API_KEY` from the environment as today; a non-default endpoint (`base_url`, or `azure_openai`) requires `[model] api_key = { env = "NAME" }`, passed explicitly, with load-time notices naming the variable and the endpoint host (ruling during execution).
- **Roles.** Each `RoleSpec` becomes `SubagentSpec(description=..., instructions=..., bundles=..., tools=(*imported tools, *mcp factories), model=..., max_round_trips=..., can_spawn=..., message_to=..., write_to=..., behaviors=..., prompt_overrides=...)`; `Sheath`'s existing validation then applies.

- [ ] **Step 1: Write the failing tests** in `tests/test_profile_build.py` (use `StubChatClient` / `RecordingChatClient` passed as `client=`, and `SHEATH_SANDBOX_BACKEND=local` via `monkeypatch.setenv` where a run happens):
  - `test_profile_settings_reach_the_run`: a profile with `instructions.md` = `"Domain rules."`, `[behaviors] plan = true`, `[agent] bundles = ["files"]`, `[tool_descriptions] read_file = "Read one file."` → `Sheath.from_profile(folder, client=RecordingChatClient([text("ok")])).solve("go")`; the recorded request's instructions contain `"Domain rules."` and `FRAGMENTS["behavior.plan"].default`; its tools are exactly the files bundle plus core; `read_file`'s description is `"Read one file."`.
  - `test_local_tool_package_is_called`: `tools/__init__.py` and `tools/stats.py` with `def mean(values: list[float]) -> str` (using a relative import of a helper module `tools/_fmt.py`) referenced as `tools.stats:mean`; a scripted `tool_call("mean", {"values": [1, 2, 3]})` → the tool result sent back to the model contains `2`.
  - `test_two_profiles_have_separate_tools`: two folders, each with `tools/stats.py` defining `which()` returning `"A"` and `"B"` → building both yields tools returning `"A"` and `"B"`; `sys.path` is unchanged.
  - `test_import_error_reported`: `tools/stats.py` raises `RuntimeError("boom")` on import → `ProfileError` on `tools.python[0]` containing `RuntimeError` and `boom`.
  - `test_non_tool_attribute`: `json:__name__` → `ProfileError` on `tools.python[0]`.
  - `test_mcp_is_a_factory_per_conversation`: a stdio server pointing at `sys.executable` with `args = [<tests/fixtures/mcp_progress_server.py>]` → `kwargs["tools"]` holds a `ToolFactory`; two `build()` calls return distinct objects of `MCPStdioTool`.
  - `test_mcp_env_resolved_at_build`: `env = { T = { env = "SHEATH_TEST_TOKEN" } }`; `monkeypatch.setenv("SHEATH_TEST_TOKEN", "v1")` after loading → the built tool's env has `T == "v1"`; with the variable unset and no `./.env`, `build()` raises `ProfileError` naming `SHEATH_TEST_TOKEN`.
  - `test_default_provider_builds_no_client`: `build_sheath_kwargs(p)` has neither `client` nor `client_factory`.
  - `test_factory_provider`: `client_factory = "tests.profile_helpers:fake_client_factory"` (Task 1's helper file gains `fake_client_factory(model)` returning a `StubChatClient` tagged with the model) → `kwargs["client"]` was built for `model.name`, and `kwargs["client_factory"]` is that function.
  - `test_store_true`: `[model] store = true` → `kwargs["agent_kwargs"] == {"default_options": {"store": True}}`; default → no `agent_kwargs` key.
  - `test_explicit_arguments_win`: `from_profile(folder, client=c, agent_instructions="X", agent_kwargs={"default_options": {"temperature": 0}})` on a profile with `store = true` → `h._agent_instructions == "X"`, merged `default_options == {"store": True, "temperature": 0}`.
  - `test_unknown_keyword`: `from_profile(folder, nonsense=1)` → `TypeError`.
  - `test_root_dir`: `from_profile(folder, root_dir=tmp_path / "r", client=c).config.root_dir == tmp_path / "r"`.
  - `test_role_becomes_subagent_spec`: a role with `model`, `max_round_trips`, `[behaviors] verify = true` → `h._subagents["checker"]` is a `SubagentSpec` with those values.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_profile_build.py -q` → fails.
- [ ] **Step 3: Implement** `sheath/profile_build.py`, `Sheath.from_profile`, the exports.
- [ ] **Step 4: Run** Tasks 1–5 tests and `tests/test_api_behaviors.py` → pass; ruff clean.
- [ ] **Step 5: Commit** `feat(profiles): Sheath.from_profile builds a Sheath from a profile`.

---

### Task 6: JSON Schema

**Files:**
- Create: `sheath/profile_schema.py`
- Test: `tests/test_profile_schema.py`

**Interfaces:**
- Consumes: the key table from Tasks 1–4.
- Produces: `profile_schema() -> dict` and `role_schema() -> dict`, JSON Schema draft 2020-12 (`"$schema": "https://json-schema.org/draft/2020-12/schema"`), generated from the same key table the loader checks, with `additionalProperties: false` on every table, `required` where the loader requires a key, enums for `provider` and bundle names, `patternProperties` for `[mcp.*]` names, and the `{ env = "NAME" }` shape for `env`/`headers` values. Each property carries a `description`.

- [ ] **Step 1: Write the failing tests** in `tests/test_profile_schema.py`:
  - `test_schema_is_valid_draft_2020_12`: `jsonschema.Draft202012Validator.check_schema(profile_schema())` and the same for `role_schema()`.
  - `test_valid_profiles_agree`: for a list of valid `sheath.toml` texts covering every table (including `[mcp.*]` stdio and http, `[tools]`, `[spawn]`, `[instructions.override]`, `[tool_descriptions]`) → `load_profile` succeeds and the parsed TOML validates against `profile_schema()`.
  - `test_invalid_profiles_agree`: for a list of invalid texts (an unknown key in each table, a wrong type in each table, missing `format`, missing `[model] name`, a bad `provider`, an `env` value `{ name = "X" }`) → `load_profile` raises and the schema rejects.
  - `test_every_loader_key_in_schema`: walking the key table, every key appears in the schema's properties at the same path, and the schema has no property the table lacks.
  - `test_role_schema_agrees`: the same two-way check for a few `agents/*.toml` texts.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_profile_schema.py -q` → fails.
- [ ] **Step 3: Implement** `sheath/profile_schema.py`. Semantic rules that a schema cannot express (path confinement, provider combinations, import checks) stay loader-only; the agreement tests use inputs that are valid or invalid at the schema level.
- [ ] **Step 4: Run** → pass; ruff clean.
- [ ] **Step 5: Commit** `feat(profiles): JSON Schema for sheath.toml and role files`.

---

### Task 7: CLI subcommands and the template

**Files:**
- Modify: `sheath/cli.py`
- Create: `sheath/templates/profile/sheath.toml`, `sheath/templates/profile/instructions.md`, `sheath/templates/profile/AGENTS.md`, `sheath/templates/profile/gitignore`
- Test: `tests/test_cli_profiles.py`, `tests/test_cli.py` (one added test)

**Interfaces:**
- Consumes: `load_profile`, `ProfileError`, `Sheath.from_profile`, `profile_schema`, `role_schema`, `FRAGMENTS`.
- Produces: `run_cli(argv, client=None) -> int` dispatching on an exact first argument in `("init", "validate", "run", "schema")`; anything else is the existing bare form, unchanged except for the ruling below.

Commands:
- `sheath init <dir> [--name NAME] [--export-instructions]`: refuses (exit 1, nothing written) when `<dir>` exists and is not empty. Writes `sheath.toml` (from the template, `[agent] name` = `--name` or the folder's name), `instructions.md`, `AGENTS.md`, `.gitignore` (containing `.sheath/`), and `sheath.schema.json` (`profile_schema()`, indented). The template's first line is `#:schema ./sheath.schema.json`. `--export-instructions` also writes `instructions/<name>.md` with `FRAGMENTS[name].default + "\n"` for every fragment. Prints the files written and the next commands (`sheath validate <dir>`, `sheath run <dir> "<task>"`). Exit 0.
- `sheath validate <dir>`: prints each problem as `error: <problem>` and each notice as `notice: <problem>`, then `ok: <dir>` or `<n> error(s)`. Exit 0 with no errors (notices allowed), 1 otherwise. It performs only `load_profile`'s offline checks.
- `sheath run <dir> "<task>" [-v] [--root R]`: `load_profile`, `Sheath.from_profile(..., root_dir=R, client=client)`, then the same output as the bare form: the answer, `[run did not complete: ...]` on error, `[session: <path>]`. Profile errors are printed as in `validate` and exit 1. Notices are printed to stderr before the run.
- `sheath schema [--role]`: prints `profile_schema()` (or `role_schema()`) as indented JSON. Exit 0.
- The bare parser's help gains an epilog listing the subcommands.

Ruling (record in the ledger): the bare form today calls `solve()` with `keep=False`, deleting the workspace and then printing its path. Both the bare form and `sheath run` pass `keep=True`, so the printed `[session: ...]` path exists, as the spec describes.

Template content (exact text is the implementer's, within these lines):
- `sheath.toml`: `#:schema ./sheath.schema.json`, `format = 1`, `[agent]` (`name`, `description`, `instructions = "instructions.md"`, `bundles = ["code", "files", "web"]`), `[model] name = "gpt-6.1-sol"`, `[behaviors]` with all three `false`, and commented-out examples of `[limits]`, `[sandbox]`, `[fetch]`, `[tools]`, `[mcp.example]` (with `{ env = "EXAMPLE_TOKEN" }`), `[spawn]`, `[instructions.override]`, `[tool_descriptions]`. It loads with no errors and no notices.
- `instructions.md`: a short placeholder domain prompt saying what to put there.
- `AGENTS.md`: for a coding agent editing this folder. It covers: what each file is for; the loop (edit → `sheath validate <dir>` → `sheath run <dir> "<task>"` → read the answer and the kept workspace → iterate); the rules (unknown keys are errors; secrets only as `{ env = "NAME" }`; paths stay inside the folder; fragment files are `instructions/<fragment>.md` or `.append.md`; overriding a protective fragment removes a safety statement from the prompt but not from the code; `tools/` code runs in the host process, so validate arguments and use `safe_path` for paths); and a pointer to `docs/customizing.md` in the sheath repository. It does not name any vendor's coding agent.

- [ ] **Step 1: Write the failing tests** in `tests/test_cli_profiles.py`:
  - `test_init_writes_a_valid_profile`: `run_cli(["init", str(d)]) == 0`; the five files exist; `load_profile(d)` has no notices; `.gitignore` contains `.sheath/`; `sheath.toml` starts with `#:schema ./sheath.schema.json`; `json.loads(sheath.schema.json) == profile_schema()`.
  - `test_init_name_flag`: `--name sales` → `load_profile(d).name == "sales"`.
  - `test_init_refuses_non_empty`: `d/keep.txt` exists → exit 1, `keep.txt` unchanged, no other file created.
  - `test_init_export_instructions`: every fragment file exists; `load_profile(d).prompt_overrides` renders identically to no overrides (as in Task 2's test); the protective notices are present.
  - `test_validate_ok_and_errors`: a valid folder → exit 0 and `ok:` in stdout; a folder with a typo → exit 1, stdout has `error: sheath.toml: ...` with the suggestion.
  - `test_validate_prints_notices_and_passes`: `sandbox.backend = "local"` → exit 0, `notice:` in stdout.
  - `test_run_uses_the_profile`: an `init`-ed folder with `instructions.md` = `"Domain rules."`; `run_cli(["run", str(d), "go", "--root", str(tmp_path / "r")], client=RecordingChatClient([text("done")]))` → exit 0, `done` and `[session:` in stdout, the recorded instructions contain `"Domain rules."`, and the printed session path exists.
  - `test_run_profile_error_exits_1`: a broken folder → exit 1, `error:` in stdout, the client was never called.
  - `test_schema_prints_json`: `run_cli(["schema"])` → exit 0 and stdout parses to `profile_schema()`; `--role` → `role_schema()`.
  - `test_bare_form_with_subcommand_word`: `run_cli(["run the numbers", "--root", ...], client=StubChatClient([text("ok")]))` → exit 0 and `ok` printed (the bare form ran).
  - In `tests/test_cli.py`, `test_bare_form_keeps_the_session_dir`: after a bare run, the path printed after `[session: ` exists.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_cli_profiles.py tests/test_cli.py -q` → fails.
- [ ] **Step 3: Implement** the dispatch, the four commands, and the template files. Load templates with `importlib.resources.files("sheath") / "templates" / "profile"`; confirm `uv build` (or `hatch` config) ships `sheath/templates/` in the wheel: `packages = ["sheath"]` takes the whole directory, so check that non-`.py` files are included with `uv build --wheel` into a temporary folder and `unzip -l`.
- [ ] **Step 4: Run** the tests → pass; ruff clean.
- [ ] **Step 5: Commit** `feat(cli): sheath init, validate, run and schema`.

---

### Task 8: The guide, the example profile, docs and a live test

**Files:**
- Create: `docs/customizing.md`, `examples/profiles/csv-analyst/` (`sheath.toml`, `instructions.md`, `AGENTS.md`, `.gitignore`, `sheath.schema.json`, `tools/__init__.py`, `tools/stats.py`), `tests/test_profile_examples.py`, `tests/test_profiles_live.py`
- Modify: `README.md`, `CHANGELOG.md`, `ROADMAP.md`

**Interfaces:**
- Consumes: everything above.

`docs/customizing.md` is the single "adapt sheath to your domain" path. Sections, in order:
1. Start a profile: `sheath init`, what each file is, `sheath validate`, `sheath run`.
2. The domain prompt (`instructions.md`) and choosing bundles.
3. Changing sheath's own instructions: the fragment list (name, what it covers, protective or not), `instructions/<fragment>.md` / `.append.md`, `[instructions.override]`, `[tool_descriptions]`, `sheath init --export-instructions` to start from the defaults.
4. Tools: your own `tools/` package (relative imports inside it; trusted host-process code: any callable it names becomes a model-callable tool outside the sandbox; modules are cached for the life of the process), installed packages by import path, MCP servers (stdio / HTTP, `{ env = ... }`, one instance per conversation).
5. Planning, todos and verification (`[behaviors]`), with the limits from piece 1.
6. Sub-agents (`agents/<name>.toml`) and `[spawn]`.
7. Limits, sandbox, fetch policy and model provider (`openai`, `azure_openai`, `factory`; `api_key = { env = "NAME" }` for a non-default endpoint; an optional limit cannot be set back to unbounded from TOML).
8. Using a profile from Python: `load_profile`, `Sheath.from_profile`, and the Python-only arguments (`on_publish`, `on_status`, ready clients, `subagent_middleware`, extra `agent_kwargs`).
9. **Hazards a customizer meets**: the list in the spec's piece 4 guide paragraph, verbatim in substance, one item each with what to do.
10. Moving a workload from a coding-agent session: extract the task, map each tool or command it relied on to a bundle, a host tool or an MCP server, carry over the instructions that mattered, keep the outcome as the first test case for when `sheath test` exists; what has no sheath equivalent yet (an unsandboxed shell, interactive approval); a session transcript is untrusted data and may contain secrets.
11. What is coming: the lock (`sheath lock`) and profile tests (`sheath test`).

The example `examples/profiles/csv-analyst/` is a working profile: an analyst for CSV files the user supplies, `[behaviors]` with all three on, one local tool `tools.stats:percent_change(old: float, new: float) -> str`, one `[tool_descriptions]` entry, no MCP server (so it runs without network beyond the model).

- [ ] **Step 1: Write the failing tests** in `tests/test_profile_examples.py`:
  - `test_example_profiles_validate`: every folder under `examples/profiles/` loads with no errors and no notices, and its `sheath.schema.json` equals `profile_schema()`.
  - `test_csv_analyst_tool_runs`: `Sheath.from_profile(example, client=StubChatClient([tool_call("percent_change", {"old": 80, "new": 100}), text("done")]), root_dir=tmp_path / "r").solve("go")` → the tool result contains `25`.
  - `test_guide_lists_every_fragment`: every name in `FRAGMENTS` appears in `docs/customizing.md`.
  - `test_guide_and_agents_md_name_no_vendor`: `docs/customizing.md`, the template `AGENTS.md` and the example's `AGENTS.md` do not match `(?i)cl[a]ude`.
  - `tests/test_profiles_live.py` (skipped unless `SHEATH_LIVE=1`): `run_cli(["run", str(example), "<a task over an inline CSV that needs percent_change>", "--root", ...])` → exit 0 and the expected percentage in stdout.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_profile_examples.py -q` → fails.
- [ ] **Step 3: Write** the example, `docs/customizing.md`; add a README Guides section "Profiles: configure sheath without code" (a short `sheath init` / `validate` / `run` example, the `Sheath.from_profile` snippet, a link to `docs/customizing.md`), a table-of-contents entry, a Quickstart CLI line for the subcommands, and the `[session: ...]` keep change; CHANGELOG Unreleased entries (profiles, CLI subcommands, the kept CLI workspace); ROADMAP (piece 2 done, pieces 3–4 next).
- [ ] **Step 4: Run** the full suite `uv run --frozen pytest -q -p no:warnings` (long timeout) → passes; `uv run --frozen ruff check .` clean; the no-vendor grep prints nothing; `find sheath tests -name '*.bak' -o -name '*.orig'` prints nothing. Run the live test once: `SHEATH_LIVE=1 uv run --frozen pytest tests/test_profiles_live.py -q` → 1 passed (it costs a little model spend).
- [ ] **Step 5: Commit** `docs: the customization guide, an example profile and profile docs`.
