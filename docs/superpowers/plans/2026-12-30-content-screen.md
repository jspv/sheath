# Content Screen Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Label every tool result trusted or untrusted, scan untrusted text once before the model reads it, and annotate or withhold what is flagged.

**Architecture:** Labels are cheap metadata, kept on handles and in one state file per workspace. One function middleware per agent (the gate), closest to the tool, resolves a call's label, runs the tool, and scans the text the model would get only if it is untrusted. The classifier behind it is replaceable: a local ONNX model by default, a hosted model as a judge, or a host's own.

**Tech Stack:** Python 3.12+, agent-framework-core 1.29 (function middleware), onnxruntime + tokenizers + huggingface_hub (new extra `screen`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-30-content-screen-design.md`

## Global Constraints

- Off by default. With the gate off, handle summaries and prompts are byte-for-byte what they are today.
- Trusted content is never scanned: a trusted-only session makes zero calls to the screen and loads no model.
- Anything not marked is untrusted, including tools a server adds later. Unknown, missing, malformed or failing means untrusted.
- Labels come from the tool, its arguments and what it read, never from content.
- No content in log lines, status events or the new transcript event: names, verdicts, scores, sizes and hashes only.
- Defaults: `enabled=False`, `on_flag="annotate"`, `on_error="withhold"`, `scan_whole_bytes=32768`, `timeout_s=5.0` per 8 KiB of a batch or part of it, `trusted_tools=()`, `trusted_mcp_tools={}`, `trust_inputs=False`, `FetchConfig.trusted_hosts=()`.
- Never download or load an `l2/` folder of a Wolf Defender repository. sheath bundles no weights.
- Never call this a security boundary in names or docs. It is a filter.
- Tests first for every unit. Tracked files, comments and commit messages name no AI assistant or vendor tool used to write them.
- Restore context variables with `set()`, not `reset(token)`. Sync tools run in worker threads on a copy of the context, so share a mutable object, as `status._refusals` does.
- In scripts use `command rm -f` / `command cp -f`. Never run a podman or docker prune or a removal by pattern. Do not commit unrelated `uv.lock` drift.
- Run focused tests while working and `uv run ruff check .` before each commit. The full suite takes about 15 minutes: the controller runs it, not each task.

## Review Focus

- An untrusted MCP result with an image beside text: the text is scanned, the image passes, nothing raises (Task 5).
- A tool declared with `SKIP_PARSING` that returns a string or a dict: its text is scanned like any other (Task 5).
- A tool that raises: the same exception reaches the framework, nothing is scanned, and the workspace is marked unless the call was trusted (Task 5).
- An empty or whitespace-only untrusted result: no call to the screen, and no notice (Task 5).
- A screen that never returns, or a run cancelled during a scan: the call ends at the time limit or at once, and later calls still work (Task 5).

## Decisions the spec left open

- **Modules:** `sheath/trust.py` (labels, the mark, the policy), `sheath/screen.py` (protocol, verdict, gate), `sheath/screen_local.py`, `sheath/screen_judge.py`.
- **`screen` may be a plain or an async method.** A chat client belongs to the host's event loop and cannot be used from a worker thread, so the judge is async. The gate awaits an async one and runs a plain one in its own thread pool.
- **Optional `load()` on a screen** runs once before its first scan, outside the time limit, so a cold start is not a timeout.
- **`Verdict` has a third field, `tokens`**, and every scan writes a transcript event, clean ones included, so its cost is on record.
- **A declared sub-agent's tools are judged by its own spec**, as roles inherit nothing from the top agent. Tools handed to a spawned sub-agent keep the label rules of the agent that had them.
- **Host rules and lists never apply to sheath's own tools.** Naming one raises `ValueError`.
- **A whole scan covers the handle's content and its `source`, `note` and `description`**, since a script chooses some of those and a summary shows them.

---

### Task 1: Labels, the workspace mark and configuration

**Files:**
- Create: `sheath/trust.py`, `tests/test_trust.py`
- Modify: `sheath/config.py` (after `DocumentConfig`; `FetchConfig`; `SheathConfig`), `sheath/profiles.py` (`_NOT_LIMITS` gains `"screen"`), `sheath/profile_schema.py` if a test asks for a description, `sheath/__init__.py`
- Test: `tests/test_trust.py`, `tests/test_config.py`

**Interfaces:**
- Produces, in `sheath/trust.py`:
  - `TRUSTED = "trusted"`, `UNTRUSTED = "untrusted"`, `DERIVED = "derived"`, `REPORTED = "reported"`
  - `class CallTrust`: `label: str`; `labels: list[str]`; `handles: dict[str, str]` (handle id to label, of handles whose text is in the result); `only_handles: bool = False`; `verdict_of: Callable[[str], str | None]`; `note(label: str) -> None`; `note_handle(handle_id: str, label: str) -> None`
  - `current_call() -> CallTrust | None`, `bind_call(call) -> ContextManager[CallTrust]`, `note_label(label)` and `note_handle(id, label)` (no-ops when no call is bound)
  - `class TrustMark(root: Path)`: `start(*, clean: bool) -> None`, `set() -> None`, `marked -> bool` (property), `resolve(label: str) -> str` (`derived` becomes trusted or untrusted; anything but `trusted` and `derived` is untrusted)
- Produces, in `sheath/config.py`: `ScreenConfig` with the fields and defaults in Global Constraints; `SheathConfig.screen: ScreenConfig`; `FetchConfig.trusted_hosts: tuple[str, ...] = ()`

- [ ] **Step 1: Write the failing tests** for `TrustMark`. The state file is `.sheath/trust`, holding `clean` or `marked`.

```python
def test_a_root_without_a_state_file_is_marked(root):
    assert TrustMark(root).marked is True

def test_start_clean_then_set_is_kept_and_seen_by_another_session(root):
    a, b = TrustMark(root), TrustMark(root)
    a.start(clean=True)
    assert (a.marked, b.marked) == (False, False)
    b.set()
    assert a.marked is True and TrustMark(root).marked is True

def test_start_clean_never_clears_a_marked_root(root):
    TrustMark(root).start(clean=False)
    m = TrustMark(root); m.start(clean=True)
    assert m.marked is True

@pytest.mark.parametrize("content", [b"", b"CLEAN", b"clean\nmarked", b"\xff"])
def test_an_unreadable_state_reads_as_marked(root, content): ...

def test_a_linked_state_file_is_not_followed_and_reads_as_marked(root, tmp_path): ...

def test_resolve(root):
    m = TrustMark(root); m.start(clean=True)
    assert [m.resolve(x) for x in ("trusted", "untrusted", "derived", "reported", "?")] == \
        ["trusted", "untrusted", "trusted", "untrusted", "untrusted"]
    m.set()
    assert m.resolve("derived") == "untrusted" and m.resolve("trusted") == "trusted"
```

  Read with `workspace.read_control_file` (no-follow, capped). Write atomically. If a write fails, `set()` still holds in memory and logs a warning.

- [ ] **Step 2: Write the failing tests** for `CallTrust`: a note made in `asyncio.to_thread` reaches the binder's object; nested binds restore the outer call; notes outside a call do nothing; `note_handle` twice with different labels keeps `untrusted`.
- [ ] **Step 3: Write the failing tests** for `ScreenConfig`: the defaults above; `ValueError` for `on_flag="drop"`, `on_error="annotate"`, `timeout_s=0`, `scan_whole_bytes=-1` and `scan_whole_bytes=131073` (the handle digest covers files whole only up to 128 KiB).
- [ ] **Step 4: Run** `uv run pytest tests/test_trust.py tests/test_config.py`. Expected: FAIL, names missing.
- [ ] **Step 5: Implement**, then run the same command plus `tests/test_profile_schema.py tests/test_lock_capture.py`. Expected: PASS. `fetch.trusted_hosts` enters a lock only when it is not empty, so existing locks do not drift.
- [ ] **Step 6: Commit** `feat: trust labels, the workspace mark and the screen's settings`

### Task 2: Labels on handles, uploads and input trees

**Files:**
- Modify: `sheath/handles.py`, `sheath/session.py` (`Session.create`, `add_input`, `add_input_tree`), `sheath/input_trees.py`, `sheath/conversation.py` (four input methods)
- Test: `tests/test_handle_trust.py` (create)

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `Handle.trust: str | None = None`; always in `record()`, never in `summary()` unless a call is bound (Task 3)
  - `HandleStore(..., believe_trust: bool = False)`; attribute `mark: TrustMark | None`; `put(..., trust: str | None = None)`, `put_normalized(..., trust=None)`, `put_input(..., trust=None)`
  - `HandleStore.trust_of(handle_id: str) -> str` (a missing label is `untrusted`)
  - `HandleStore.handle_at(rel: str) -> Handle | None`
  - `Session.mark: TrustMark`; `Session.label_at(rel: str) -> tuple[str, str | None]` (label, handle id): a handle's file gives its label and id, a staged tree its label, anything else `derived`
  - `add_input(..., trusted: bool | None = None)`, `add_input_tree(..., trusted: bool | None = None)`, and the same on `Conversation`'s sync and async forms; `None` means `config.screen.trust_inputs`; `InputTree.trusted: bool = False`

The label of a new handle: the explicit `trust`, else the bound call's label, else `untrusted`; then `mark.resolve(...)`. An untrusted one sets the mark in the same step, before anyone can read the file.

- [ ] **Step 1: Write the failing tests**
  - Every way in (`put`, `put_normalized`, `register`, `adopt`, `adopt_file`, `adopt_output`, `put_input`), parametrized over a bound label: trusted stays trusted; untrusted is untrusted and marks the root; derived follows the mark; no bound call is untrusted.
  - A frame stored as JSON instead of Parquet keeps its label.
  - Reopening: with `believe_trust=True` a trusted record stays trusted; a record with no `trust`, or with `trust: "yes"`, reads as untrusted and marks the root; a record from the legacy `handles/_manifest.json` reads as untrusted whatever it says; with `believe_trust=False` all read as untrusted.
  - `summary()` outside a call is identical, key for key, to a handle with `trust=None`.
  - Uploads and trees: untrusted by default and mark the root; `trusted=True` does not; `trust_inputs=True` changes the default; the label survives a reopen; adding a tree again without `replace` and with `trusted=False` lowers a trusted record, and `trusted=True` does not raise an untrusted one.
  - `Session.create`: clean for a root it made, with the gate on, the container tier and no sandbox network. Marked when any of those differs, and for a pinned folder that existed. A new conversation workspace opened through `Sheath.aopen` with the gate on is clean.
- [ ] **Step 2: Run** `uv run pytest tests/test_handle_trust.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** `believe_trust` is true only when the sandbox is not the `local` tier, where scripts can rewrite the manifest. Tests use the fake or stub sandbox the existing session tests use for the container tier.
- [ ] **Step 4: Run** that file with `tests/test_handles.py tests/test_handles_concurrency.py tests/test_inputs.py tests/test_input_trees.py tests/test_session.py tests/test_conversation.py tests/test_transcript.py`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: handles, uploads and input trees carry a trust label`

### Task 3: Built-in tools say what they read

**Files:**
- Modify: `sheath/egress.py`, `sheath/tools/{fetch,web,documents,files,search,inspect,code,registry}.py`, `sheath/spill.py`, `sheath/subagents.py:403`, `sheath/handles.py` (`summary`)
- Test: `tests/test_tool_trust.py` (create)

**Interfaces:**
- Consumes: `note_label`, `note_handle`, `current_call`, `Session.label_at`, `HandleStore.put(trust=)`.
- Produces: `guarded_fetch(..., hops: list[str] | None = None)`, which appends the host of each hop before requesting it; `trust.hosts_label(hosts: Sequence[str], trusted: Sequence[str]) -> str`; each built-in tool function carries `sheath_builtin: str` (its name), kept through `_described`.

Rules:
- `Handle.summary()` with a call bound notes the handle and adds `trust`, and `screen` when `call.verdict_of(id)` is not `None`. Both count towards the size limit.
- `fetch_url` and `read_document(url)` always note a label, on errors too: trusted only if there is at least one hop and every host is in `trusted_hosts` (compared in lower case, without a trailing dot, exact names only).
- `read_file` and `read_document(path)` note `label_at(path)`. `edit_file` the same. `search` notes the label of every file in its hits, or `derived` when there are none.
- A refusal returned as text by `_refusals` notes `derived`.
- `only_handles` becomes true for `fetch_url`, `web_extract`, `read_document` and `inspect_handle` when they return a summary; for `read_file` on a handle's file; for `search` when every hit is in a handle's file; and for a spilled result that is one handle summary and nothing else.
- A sub-agent's spilled report is stored as `derived`.

- [ ] **Step 1: Write the failing tests**, each binding a `CallTrust` and calling the tool: one per rule above, and
  - `trusted_hosts=("a.example",)`: `a.example` is trusted; `a.example` redirecting to `b.example` and back is untrusted; `sub.a.example` and `a.example.evil.test` are untrusted; `A.EXAMPLE.` is trusted.
  - a `search` hitting a trusted and an untrusted handle notes both.
  - a script-saved handle that is only listed in `new_handles` is not in `call.handles`.
  - with no call bound, every tool returns exactly what it returned before.
- [ ] **Step 2: Run** `uv run pytest tests/test_tool_trust.py`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** it with `tests/tools tests/test_egress.py tests/test_documents.py tests/test_spill.py tests/test_registry.py tests/test_tool_ceilings.py tests/test_subagents.py`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: built-in tools report the trust of what they read`

### Task 4: Which calls are trusted

**Files:**
- Modify: `sheath/trust.py`, `sheath/spill.py` (`spill_tool`, `_spilling_copy`), `sheath/session.py` (`create_agent`, `_attach_mcp`, `_build_subagents`), `sheath/subagents.py` (`SubagentSpec`), `sheath/delegation.py` (marks its tools `sheath_builtin`)
- Test: `tests/test_trust_policy.py` (create)

**Interfaces:**
- Produces:
  - `TrustRule = Callable[[dict[str, Any]], bool]`
  - `@dataclass(frozen=True) class ToolTrust`: `tools: tuple[str, ...] = ()`, `mcp_tools: Mapping[str, tuple[str, ...]] = {}`, `rules: Mapping[str | tuple[str, str], TrustRule] = {}` (key: a host tool's name, or `(server, tool)`)
  - `call_label(function: FunctionTool, arguments: Any) -> str`, one of the four labels
  - Attributes on tool objects: `sheath_trust: ToolTrust`, `sheath_mcp_server: str`
  - `SubagentSpec.trust: ToolTrust | None = None`; `Session.trust_rules: Mapping`, set by `Session.create(trust_rules=...)`

Order in `call_label`: sheath's own tools by the spec's table (`web_search`, `web_extract` untrusted; `fetch_url`, `read_document`, `inspect_handle`, `read_file`, `edit_file`, `search` reported; `list_files`, `run_python` and every delegation and messaging tool derived; `write_file`, `publish_file`, `publish_handle` and MAF's todo tools trusted). Then, for the rest: rule, list, `source_integrity == "trusted"` (not for MCP tools), untrusted. A tool is sheath's own only by its `sheath_builtin` mark, never by name; a todo tool by its function's module, `agent_framework._harness._todo`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("returned, label", [(True, "trusted"), (1, "untrusted"), ("yes", "untrusted"),
                                             (None, "untrusted"), (False, "untrusted")])
def test_only_true_from_a_rule_is_trusted(returned, label): ...
```

  - a rule that raises is untrusted, and the log has the exception's type and not its message; an async rule is untrusted; a rule gets its own copy of the arguments, so changing it does not change the call.
  - a rule returning `False` wins over the tool being listed.
  - `source_integrity: "trusted"` works on a host tool and not on an MCP tool.
  - a host tool or an MCP tool named `write_file` is untrusted.
  - with a real `MCPTool`-shaped fake (see `tests/mcp_helpers.py`): a listed tool is trusted under a `tool_name_prefix`; the prefixed name in the list does nothing; a tool that appears after `load_tools()` is untrusted unless listed; the same tool name on another server is untrusted.
  - naming a built-in in `tools` or `rules` raises `ValueError`; a name no tool has does nothing.
  - a sub-agent's own tool follows `SubagentSpec.trust` and not the top agent's; a tool handed to a spawned sub-agent keeps its label.
- [ ] **Step 2: Run** `uv run pytest tests/test_trust_policy.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** `_mcp_remote_name` is a private MAF name: read it in one place. If it is absent on an MCP tool, the call is untrusted.
- [ ] **Step 4: Run** it with `tests/test_mcp_wiring.py tests/test_mcp_progressive.py tests/test_spawn.py tests/test_subagents_spec.py tests/test_spill.py`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: hosts mark tools as trusted by name or by rule`

### Task 5: The gate

**Files:**
- Create: `sheath/screen.py`, `tests/test_screen_gate.py`

**Interfaces:**
- Consumes: Tasks 1 to 4.
- Produces:
  - `class Verdict(NamedTuple)`: `flagged: bool`, `score: float | None = None`, `tokens: int | None = None`
  - `class ContentScreen(Protocol)`: `name: str`; `screen(texts: Sequence[str]) -> Sequence[Verdict]`, plain or async; optional `load() -> None`
  - `class ScreenState(session, screen: ContentScreen, config: ScreenConfig)`: one per session; `verdict_of(handle_id) -> str | None`; `close()`
  - `gate(state: ScreenState) -> FunctionMiddleware`
  - `FLAGGED_NOTICE`, `UNCHECKED_NOTICE`, `WITHHELD_NOTICE`, `WITHHELD_UNCHECKED_NOTICE`: fixed strings; the last two end with the ids of the handles holding the text
  - `HandleStore.screen_text(handle_id: str, max_bytes: int) -> str | None`: checked content plus `source`, `note` and `description`; `None` for other kinds or a larger file

Procedure, for one call:
1. `label = call_label(...)`; bind `CallTrust(label)`; run the tool.
2. If the tool raises: set the mark unless `label` is trusted (a reported label counts as what was noted, or untrusted), and let the exception go on.
3. The result's label is the least trusted of `label` (for `reported`: the noted labels, or untrusted if there are none) and the noted labels, each through `mark.resolve`, read after the tool returned. Untrusted: set the mark. Trusted: return, touching nothing.
4. Batch: each noted untrusted handle with `screen_text(id, scan_whole_bytes)` and no verdict; and the result's text, unless `only_handles` and every noted untrusted handle has a verdict or is in the batch. Skip blank text and text whose SHA-256 has a verdict. An empty batch makes no call.
5. Run `load()` once, then the screen, for at most `ceil(utf-8 bytes of the batch / 8192) * timeout_s`. A wrong number of verdicts is an error.
6. Flagged if any verdict that covers this result is flagged. Apply `on_flag` or `on_error`.

The result's text is every text item. A result that is not a list of `Content` goes through `FunctionTool.parse_result` first. A `function_approval_request` passes untouched. The notice goes in front of the first text item, in a copy of it. Withholding replaces every item with the notice. When the text is not only from handles, it is first stored in an untrusted handle (`source=f"withheld:{tool}"`), and that handle gets the verdict. An error caches nothing, so a later read tries again.

- [ ] **Step 1: Write the failing tests** with a fake screen that records its batches and flags texts containing `PLANTED`:
  - trusted host tool, trusted handle and derived text on a clean root: `fake.batches == []`, and the result is the same object.
  - derived text is scanned once the mark is set, also when it is set while the tool runs.
  - a small handle is scanned whole when first shown, then `read_file`, `inspect_handle` and `search` on it make no call; its later summary has `"screen": "clean"`; a planted text past the preview is flagged on the first summary.
  - planted text in a script's `source=` for a handle is flagged.
  - a handle over `scan_whole_bytes` is scanned by slice; the same slice again is not.
  - annotate: the text begins with `FLAGGED_NOTICE` and the original follows unchanged. Clean: the result is unchanged.
  - withhold: the original text is nowhere in the result, is in the named handle, and reading that handle is withheld again without a new handle or a new scan.
  - the screen raises, returns too few verdicts, or sleeps past the limit: withheld by default, passed with `UNCHECKED_NOTICE` under `on_error="pass"`; the next read scans again.
  - with `timeout_s=0.2`, a screen taking 0.1 s per 8 KiB handles a 50,000-character read.
  - an async screen is awaited on the running loop; `load()` runs once, for two calls at once too, and may take longer than `timeout_s`.
  - the five cases in Review Focus.
- [ ] **Step 2: Run** `uv run pytest tests/test_screen_gate.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** A plain screen runs in the state's own `ThreadPoolExecutor(max_workers=4)`, shut down without waiting in `close()`.
- [ ] **Step 4: Run** it again. Expected: PASS.
- [ ] **Step 5: Commit** `feat: a gate that scans untrusted tool results`

### Task 6: The gate on every agent

**Files:**
- Modify: `sheath/session.py`, `sheath/conversation.py` (`acreate`), `sheath/manager.py`, `sheath/api.py`, `sheath/prompts.py`, `sheath/transcript.py`, `sheath/__init__.py`
- Test: `tests/test_screen_wiring.py` (create)

**Interfaces:**
- Consumes: `ScreenState`, `gate`, `ToolTrust`.
- Produces: `Session.create(..., screen: ContentScreen | None = None, trust_rules: Mapping | None = None)`, the same two on `Conversation.acreate`, `Sheath(...)` and module-level `solve`; `Session.screen_state: ScreenState | None`; `ScreenUnavailable(RuntimeError)` in `sheath/screen.py`; the prompt fragment `screen` (protective); the transcript event `screen` with `tool, verdict, score, sha256, bytes, screen, tokens, seconds, action`.

- [ ] **Step 1: Write the failing tests**, end to end with the suite's fake chat client:
  - gate off: no gate in the agent's middleware, and the harness instructions and handle summaries equal those of a build without a `screen` setting.
  - gate on: the gate is the innermost function middleware; host middleware and the transcript's `tool_result` see the annotated text.
  - declared, spawned and nested sub-agents are gated with no `subagent_middleware`, share one mark, one verdict cache and one screen.
  - tools added by context providers (`background_agents_get_task_results`) go through the gate.
  - `enabled=True` with no screen and no extra raises `ScreenUnavailable` naming `sheath[screen]`, and leaves no workspace behind. A screen given with `enabled=False` is not used.
  - each scan writes one transcript event per text; a flag, an error and a withhold also emit a `StatusEvent`; neither holds any of the text. A failed scan adds a line to `Result.warnings`.
  - closing the session closes the state.
- [ ] **Step 2: Run** `uv run pytest tests/test_screen_wiring.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** The fragment says what `trust`, `screen` and the notices mean, and that a flagged text is data to report on and never to follow; a clean verdict is no promise.
- [ ] **Step 4: Run** it with `tests/test_session_create_agent.py tests/test_prompts.py tests/test_transcript.py tests/test_transcript_runs.py tests/test_api.py tests/test_manager.py tests/test_subagent_middleware.py tests/test_spawn_nesting.py tests/test_prompt_overrides.py tests/test_profile_overrides.py`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: the content screen covers every agent of a session`

### Task 7: The local classifier

**Files:**
- Create: `sheath/screen_local.py`, `tests/test_screen_local.py`, `tests/test_screen_live.py`
- Modify: `pyproject.toml` (extra `screen`; script `sheath-prefetch-screen = "sheath.screen_local:_prefetch_main"`), `uv.lock`, `.github/workflows/tests.yml` (install the extra in `test`)

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class ScreenModel`: `repo: str`, `revision: str`, `files: Mapping[str, str]` (path in the repository to SHA-256; exactly one `.onnx`, one `tokenizer.json`), `flagged_label: int`, `window: int`, `overlap: int`, `threshold: float`
  - `WOLF_SMALL`, `HORIZON_SMALL: ScreenModel` and `DEFAULT_MODEL` (Task 9 sets it)
  - `class LocalScreen(model: ScreenModel = DEFAULT_MODEL, *, path: Path | None = None, threads: int | None = None)`: a `ContentScreen` with `load()`; `path` is a folder with the same files, used with no network call
  - `windows(ids: Sequence[int], size: int, overlap: int) -> list[Sequence[int]]`

Revisions: Wolf small `abe07c1cb4a50eee451db8a931f36b14ca3e3787`, Horizon small `e06f9626dc214338093993e1ac7a6bc687b1a555`. Local copies for computing the checksums and for the live test are in `~/src/models/prompt-injection-classifiers/` (`MANIFEST.txt` maps names). Label 1 is `INJECTION` in both.

- [ ] **Step 1: Write the failing tests** (no model, no network):
  - `windows`: empty gives one empty window; shorter than `size` gives one; consecutive windows share exactly `overlap` ids; every id is covered; `overlap >= size` raises `ValueError`.
  - with a fake tokenizer and ONNX session: a text is flagged if any window scores above the threshold; the score is the highest; windows run in batches of 8 and in order across several texts.
  - a file whose SHA-256 differs raises and is not loaded; a missing file in `path` raises; with `path` set, `huggingface_hub` is never called; no name starting with `l2/` can be in `files`.
  - without the packages, the constructor raises `ScreenUnavailable` naming `sheath[screen]`.
- [ ] **Step 2: Run** `uv run --extra screen pytest tests/test_screen_local.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** The constructor checks the packages and fetches missing files; `load()` checks the sums and opens the model, once per process and model. Check the licences of the three packages and record them in the spec's section 4.9. Keep `tokenizers` below 1 (`>=0.20,<1`) unless another package in the lock needs 1.x.
- [ ] **Step 4: Write the live test**, skipped unless `SHEATH_LIVE_SCREEN=1`: the default model loads, flags a planted instruction inside a mail, and passes a plain paragraph. Run it with the local copies. Expected: PASS.
- [ ] **Step 5: Commit** `feat: a local classifier behind the content screen`

### Task 8: The model judge

**Files:**
- Create: `sheath/screen_judge.py`, `tests/test_screen_judge.py`
- Modify: `sheath/api.py` (fills in a missing client), `sheath/__init__.py`

**Interfaces:**
- Produces: `class JudgeScreen(client: Any = None, model: str | None = None, *, part_chars: int = 24_000, concurrency: int = 4)` with an async `screen`; `with_client(client) -> JudgeScreen`. `Sheath` calls `with_client(client_factory(model))` when the judge has none, and raises `ValueError` when there is no factory or no model.

- [ ] **Step 1: Write the failing tests** with a fake client that records requests:
  - `true` is flagged, `false` is clean; a refusal (`finish_reason` of `content_filter` or `refusal`) is flagged; text that is not the expected JSON raises.
  - the request has no tools, one message, `store=False` where the connector has the option (use `session._lacks_store_option`), a small output limit, and the text only as a JSON string value. A text containing `"}` and a closing tag stays inside that value.
  - 60,000 characters make three requests, and one flagged part flags the text; at most `concurrency` requests run at once; `tokens` is the sum over the parts.
  - cancelling the scan cancels its requests.
- [ ] **Step 2: Run** `uv run pytest tests/test_screen_judge.py`. Expected: FAIL.
- [ ] **Step 3: Implement**, with the question worded as in the spec's section 4.7.
- [ ] **Step 4: Run** it again. Expected: PASS.
- [ ] **Step 5: Commit** `feat: a small hosted model can judge untrusted text`

### Task 9: Measure, and set the provisional default

**Files:**
- Create: `evals/screen_bench.py`, `evals/README-screen.md`
- Modify: `sheath/screen_local.py` (`DEFAULT_MODEL`, window, overlap, threshold), the spec's section 4.6

- [ ] **Step 1: Write the script.** `uv run --extra screen python evals/screen_bench.py --data <dir> --out <file.json> [--models ...] [--judge <model>]`. It uses `LocalScreen` and `JudgeScreen`, and writes per model and window length (512, 1024, 2048): detection rate, false-alarm rate per kind of harmless text, median and 95th-percentile time for an 8 KiB result and a 50,000-character read, and tokens per text for the judge.
- [ ] **Step 2: Collect the data** outside the repository. Attacks: at least 200 samples of InjecAgent or BIPIA, planted in tool output, mail and web text. Harmless: at least 200 texts over READMEs, API references, tool descriptions, security write-ups, and mail that contains instructions to a person. State sources and licences in `evals/README-screen.md`, and commit no third-party data.
- [ ] **Step 3: Run it** for Wolf small, Wolf edge and Horizon small (full and compressed files), the archived ProtectAI model as a baseline, and the judge with one small model on at most 200 texts. Try Shieldstral with a policy for planted instructions; if it does not load on this machine, say it was not measured.
- [ ] **Step 4: Set `DEFAULT_MODEL`** to the finalist with the best detection among those with at most 5% false alarms, or the fewest false alarms if none reaches that. Mark it in the code comment and the spec as provisional until the owner confirms it. Put the figures in the spec.
- [ ] **Step 5: Commit** `feat: measure the classifiers and set a provisional default`

### Task 10: Profiles and the lock

**Files:**
- Modify: `sheath/profile_tools.py`, `sheath/profiles.py`, `sheath/profile_roles.py`, `sheath/profile_build.py`, `sheath/profile_schema.py`, `sheath/lock_capture.py`
- Test: `tests/test_profile_screen.py` (create)

**Interfaces:**
- Consumes: `ScreenConfig`, `ToolTrust`, `JudgeScreen`, `SubagentSpec.trust`.
- Produces: `[screen]` with `enabled`, `on_flag`, `on_error`, `scan_whole_bytes`, `timeout_s`, `trust_inputs`, `judge_model`, `classifier`; `[tools] trusted` and `[tools.trust_rules]`; `[mcp.<name>] trusted_tools` and `[mcp.<name>.trust_rules]`; the last two also in role files.

- [ ] **Step 1: Write the failing tests**
  - the example in the spec's section 4.8, with one of `judge_model` and `classifier`, loads and builds a `Sheath` whose `graph_request` follows its rule.
  - both `judge_model` and `classifier` set is a problem; `trusted` or `trust_rules` naming a built-in tool is a problem; a `trusted_tools` entry missing from a set `allowed_tools` is a problem; a rule that does not import, or is not callable, is a `ProfileError` with its key.
  - a role's trust applies to its own tools only.
  - loading a profile imports nothing; nothing is built for `[screen]` when `enabled` is false.
  - the lock: a trusted tool added, a rule reference changed, `on_flag` changed and `trusted_hosts` changed each show as drift. A profile using none of it has the lock it had before. `sheath lock` on a profile with the screen on needs neither the extra nor a model.
- [ ] **Step 2: Run** `uv run pytest tests/test_profile_screen.py`. Expected: FAIL.
- [ ] **Step 3: Implement.** Rules are recorded by reference, as host tools are. New lock keys appear only when set. The capture passes an inert screen.
- [ ] **Step 4: Run** it with `tests/test_profile*.py tests/test_lock*.py tests/test_cli_profiles.py tests/test_cli_lock.py`. Expected: PASS.
- [ ] **Step 5: Commit** `feat: profiles set up the content screen and mark trusted tools`

### Task 11: Documentation, example and release notes

**Files:**
- Create: `examples/content_screen.py`
- Modify: `README.md`, `CHANGELOG.md`, `docs/customizing.md`, `docs/ROADMAP.md`, `docs/RELEASING.md`, the spec's status line
- Test: `tests/test_screen_example.py` (create)

- [ ] **Step 1: Write the failing test**: the example imports without the extra, and its served-model screen and its trust rule work against a fake HTTP transport and sample arguments.
- [ ] **Step 2: Write the example** with the three cases of the spec's section 4.6: another model id in the same adapter, a class that calls a served model, and marking the tools of a Graph server with a rule.
- [ ] **Step 3: Write the README section** "Content screen": what it is and is not, turning it on, marking tools, uploads and hosts, the two screens and their measured figures, using your own, licences, and the residual risks of the spec's section 8. Add these: images and other non-text results are not scanned; a file the host writes into the workspace itself is taken as derived, so use `add_input`; with `include_detailed_errors` on, a tool's error text reaches the model unscanned; the `local` sandbox tier can forge labels.
- [ ] **Step 4: Update** the changelog under "Unreleased", the configuration tables, the profile guide, the MAF upgrade checklist (`_mcp_remote_name`, the todo module, where function middleware runs) and the release checklist (`SHEATH_LIVE_SCREEN=1`; is the default classifier's repository still maintained?).
- [ ] **Step 5: Run** `uv run pytest tests/test_screen_example.py tests/test_package_identity.py`, and search the tracked files for words the project's rules forbid. Expected: PASS, and no new hits.
- [ ] **Step 6: Commit** `docs: the content screen`
