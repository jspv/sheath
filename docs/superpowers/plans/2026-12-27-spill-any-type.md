# Spill Every Tool Result Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Successful results from user and MCP tools never put more than `spill_threshold_bytes` of text into context, whatever their Python type. Known types keep their structure, and unknown types degrade to text.

**Architecture:** A converter with no sheath imports (`sheath/runtime/_normalize.py`) turns any value into a frame, JSON, text or bytes. The host's spill parser and the sandbox's `save()`/`emit()` both use it. `spill.py` then stores large values and checks the final serialized size as a backstop. Related work follows: full script output in handles, digest checks on file reads, incomplete runs reported as errors, and a session transcript that is on by default.

**Tech Stack:** Python 3.12+, Microsoft Agent Framework 1.29, pandas/pyarrow, pytest. No new dependencies.

**Spec:** The "Decisions" section below. Task 1 commits this file as `docs/superpowers/plans/2026-12-27-spill-any-type.md`.

## Decisions

**Flow.** Convert, then fall back one step at a time (Parquet → JSON → text → readable error), then check the final size. Small results that are already plain JSON keep today's wire format.

**Types**
- **Frame:** DataFrame; Series (index kept, unnamed column becomes `value`); 1-D arrays (column `value`); 2-D arrays (columns `"0"`, `"1"`, …); structured arrays; pandas `Index` and extension arrays, as 1-D arrays. A DataFrame always becomes a handle. The others do only above the threshold.
- **Frame that Parquet rejects** (mixed-type column, duplicate names, complex numbers): JSON `{"columns", "index", "data"}`. Row records would lose duplicate columns. A named or multi-level index is moved into columns first, keeping duplicate names, so no label or name is lost. The note says to rebuild it with `pd.DataFrame(**load(id))`, except for multi-level columns, where it gives a rebuild that restores them. A rebuild note never yields wrong labels.
- **JSON:** dict, list, tuple, set/frozenset, dataclass, namedtuple, Pydantic model, arrays of 3+ dimensions, generators and other iterators (`map`, `zip`, …), `range`, `deque`, dict views, and any nesting of these. Dataclasses, namedtuples and models become dicts. A Pydantic model is always written by Pydantic itself (`model_dump(mode="json")`), never field by field, so its redaction, exclusions and custom serializers always apply. Fields that only a subclass declares are left out, as Pydantic does, and the note says so. A model Pydantic can't write, or one holding an unread iterator, becomes a readable placeholder with a note.
- **Set order:** all-number or all-string sets sort normally. Any other set sorts by each item's converted JSON (`json.dumps(..., sort_keys=True)`). Objects whose text includes a memory address can't be made stable.
- **Scalars inside JSON:** NumPy numbers become JSON numbers. datetime uses `isoformat()`, Enum uses its value, and Decimal, UUID, Path and complex use `str()`. Bytes become base64 text.
- **Dict keys:** non-string keys become `str(key)`. If two keys collide, that dict becomes `{"__pairs__": [[key, value], …]}` and the note says so.
- **Anything else:** `to_dict()`, then a string `.text`, then `str()`. The note reads `stored as text from <TypeName>; may be incomplete`.
- **Too deep (over 100 levels) or self-referencing:** the value stays JSON. A marker, `<circular reference>` or `<nested too deeply>`, replaces only the part that can't be written, and the note says `may be incomplete`. Each distinct object is converted once, so shared references can't run away; with no `max_bytes`, repeated references may add at most 1 GiB.

**Limits**
- **Over `max_spill_bytes` (breaking):** the model sees `Error: <tool> returned more than the <limit>-byte limit (max_spill_bytes). Ask for a smaller page or add a filter, then call it again.` The host gets a `Result.warnings` entry, a log warning and a status event. `Result.error` stays unset because the model may recover. `SpillLimitExceeded` is removed; `solve()` never surfaced it.
- **Generators** stop at the cap, checked between items. A single huge item, or a generator that blocks, can't be stopped.
- **Text and JSON previews:** up to 2,000 characters whole; otherwise the first 1,000, a marker, and the last 1,000. DataFrame and upload previews stay at 800.
- **Summaries:** at most 4,000 characters as serialized JSON. When over, first shorten `source` and `note` to 500 characters each, measured as serialized JSON. Then drop schema columns (adding `schema_omitted: <count>`), but keep those that fit in half the limit. Then shorten the preview, and only then drop more columns. `inspect_handle` allows 20,000.
- **Script output:** `max_output_bytes` rises from 8,192 to 10,000 per stream.
- **`spill_threshold_bytes` stays at 8,192.**

**Session transcript** (added 2026-12-27)
- An append-only audit log that explains how an answer was produced. It is not a resume file.
- **On by default:** `SheathConfig.transcript: Literal["full", "metadata", "off"] = "full"`; in a profile, `[agent] transcript = "…"`.
- **Location and life:** `.sheath/transcript.jsonl`, mode 0600, kept or deleted with the workspace. `read_file` refuses everything under `.sheath/`, as `search` already does. The container sees it read-only.
- **Format:** one JSON object per line, flushed as it happens. Each has `v` (1), `ts` (UTC ISO 8601), `event` and `agent` (`null` for the top agent).
- **Events:** `session` (sheath version, model), `turn_start` (task), `model` (text, token use, and digests of the instructions and tool list the request really carried: on an agent's first request, and again when either changes), `tool_call` (id, name, arguments), `tool_result` (id, name, result as the model saw it, seconds, ok), `handle`, `turn_end` (answer, or the exception), and `result` (`Result.error` and `Result.warnings`).
- **Every handle is described.** A `handle` event is written when any handle is created, including by `run_python`, a sub-agent or an upload. It holds the full summary (kind, source, bytes, rows, schema, preview, note) and `created_by` (`"<call id> <tool>"`, or `"host"`). A `tool_call` or `tool_result` that mentions a known handle also carries `handles`, a list of labels such as `h3 (dataframe, 48,210 rows, from run_python)`.
- **Long text fields** keep the first and last 5,000 characters with a marker.
- **Redaction is best effort.** It covers declared MCP secrets, `search.api_key`, environment values of 8 or more characters whose names end in `_API_KEY`, `_TOKEN`, `_SECRET` or `_PASSWORD`, and a host's `Sheath(transcript_redact=...)`. It runs on each string before serialization. If a redactor raises, the field becomes `[redaction failed]`.
- **`metadata` mode** leaves out the task, model text, arguments, results, answers, error text, previews, notes and column names. It keeps names, ids, sizes, rows, timings and sources with any URL cut to its host.
- **A write failure never fails a run.** It adds one `Result.warnings` entry and stops the log.

**Findings that changed the outline**
- **The host never opens a sandbox-written Parquet file in its own process.** Malformed files can crash the Parquet library, and with it the host; review found four separate ways. A helper process (`sheath/parquet_worker.py`) opens them with a time and memory limit, and the host treats its answer as untrusted.
- MCP error text is not trimmed. The framework already replaces it with `Error: Function failed.` unless the host sets `include_detailed_errors`; that opt-in stays outside this plan's guarantee.
- The tool-loop limit can be inferred without private APIs. After 40 round-trips or 3 errors in a row, the framework makes one last model request with `tool_choice="none"`. Confirmed for both limits on `agent-framework-core` 1.29.0.
- **That signal is inferred, not a documented contract, so detection is best effort and prefers a miss to a false alarm.** With provider-stored conversations, the framework also sends `tool_choice="none"` to deliver leftover tool results after a run has already ended. So detection is off when `AgentSession.service_session_id` is set. Sheath sends `store=False` by default, so this affects only hosts that opt in to storage.
- `agent-framework-core` is capped below 1.30, so the signal can't change without a deliberate upgrade. Tests drive the framework's real tool loop, not a mock of it.

## Global Constraints

- Work on branch `feat/spill-any-type`, created from `main`. Do not push.
- Tracked files, including this plan's committed copy and commit messages, never name a vendor's coding agent.
- TDD for every unit: see each test fail for the expected reason before implementing.
- Use `uv run --frozen`. Never commit `uv.lock` changes. Use `command rm -f` and `command cp -f` in scripts.
- `_normalize.py` imports only the standard library at module level. It finds pandas, NumPy and Pydantic through `sys.modules`, so it runs in the sandbox image, which lacks Pydantic.
- Never use pickle or `eval` on tool data.
- Everything sandboxed code reports, including a handle `note`, is untrusted: strings only, capped at 200 characters.
- Remove only containers this work created, by exact name.
- Run the full suite as four parallel shards: list `tests/test_*.py` and `tests/*/test_*.py`, give every fourth file to each shard, and wait for all four. Each shard must exit 0.

## Review Focus

1. **A small NumPy array or generator.** Today a large array reaches the model as an elided `[0. 0. ... 0.]`, and a generator as `<generator object …>`. The user expects the values (Tasks 1 and 3).
2. **Non-English text.** The wire format escapes each CJK character to six, so a 2,000-character preview can pass the 4,000 cap. The summary must still fit and stay valid text (Task 2).
3. **A last expression that is a large DataFrame.** `df` at the end of a script currently emits a truncated printout. The user expects the full frame in a handle (Task 4).
4. **Script output that isn't valid UTF-8, or is cut mid-character.** The saved output must still open with `load()` (Task 5).
5. **A second turn after a rejected result.** The first turn's warning must not appear in the second turn's `Result` (Task 3).

---

### Task 1: The converter

**Files:**
- Create: `sheath/runtime/_normalize.py`, `tests/test_normalize.py`, `docs/superpowers/plans/2026-12-27-spill-any-type.md` (this file)

**Interfaces:**
- Produces:
  - `Normalized(kind: str, value: Any, note: str | None = None)`, a frozen dataclass; `kind` is `"dataframe"`, `"json"`, `"text"` or `"binary"`
  - `class TooLarge(ValueError)` with `limit: int`; `class Unconvertible(ValueError)`
  - `normalize(obj: Any, *, max_bytes: int | None = None) -> Normalized`
  - `frame_as_json(df, *, max_bytes: int | None = None) -> Normalized`
  - `MAX_DEPTH = 100`, `ITER_MAX_BYTES = 100 * 1024 * 1024` (the generator cap when `max_bytes` is `None`)

- [ ] **Step 1: Create the branch and commit this plan** as `docs: plan for spilling every tool result`.
- [ ] **Step 2: Write failing type tests** in `tests/test_normalize.py`:

```python
@pytest.mark.parametrize("obj, value", [
    ((1, 2), [1, 2]),
    ({3, 1, 2}, [1, 2, 3]),
    (Point(1, 2), {"x": 1, "y": 2}),             # one case each: dataclass, namedtuple, Pydantic
    ([Row(id=1)], [{"id": 1}]),                  # a list of models becomes records, not reprs
    ({"n": np.int64(5)}, {"n": 5}),
    ({"d": Decimal("1.10")}, {"d": "1.10"}),
    ({1: "a"}, {"1": "a"}),
    ({1: "a", "1": "b"}, {"__pairs__": [[1, "a"], ["1", "b"]]}),
    ((i for i in range(3)), [0, 1, 2]),
])
def test_json_values(obj, value):
    n = normalize(obj)
    assert (n.kind, n.value) == ("json", value)
```

  Also:
  - `test_series_keeps_index`: `pd.Series([1, 2], index=["a", "b"])` gives a frame with column `value` and index `["a", "b"]`.
  - `test_arrays`: shapes `(3,)` and `(2, 2)` give frames; `(2, 2, 2)` gives JSON equal to `.tolist()`.
  - `test_frame_as_json_is_lossless`: a frame with duplicate columns and one with a mixed column both rebuild through `pd.DataFrame(**n.value)` with the same `.values.tolist()`.
  - `test_container_note_names_the_type`: the note contains `tuple`, `set` or `Series` for those inputs, and is `None` for dict, list and str.
  - `test_unknown_object_becomes_text`: kind `text`, with the exact note from Decisions.
- [ ] **Step 3: Write failing hostile-input tests.** Each must finish within 5 seconds:
  - `test_cycle_gets_a_marker`: a list and a dict that contain themselves stay JSON, with the marker in place and the other values intact.
  - `test_extreme_nesting`: a list nested 1,000,000 deep, built in a loop, gives text or raises `Unconvertible`; `RecursionError` never escapes.
  - `test_generator_stops_at_the_cap`: an endless generator of 1 MB strings with `max_bytes=5_000_000` raises `TooLarge` after at most 6 items.
  - `test_broken_objects`: if `to_dict()` raises, it falls through to `str()`; if everything raises, it gives `Unconvertible`.
  - `test_set_order_is_stable`: a subprocess prints the JSON for `{frozenset({"a", "b"}), ("c", 1), "d", 2}` under `PYTHONHASHSEED=1` and `2`; the outputs match.
- [ ] **Step 4: Run them.** `uv run --frozen pytest tests/test_normalize.py -q`. Expected: import error for `_normalize`.
- [ ] **Step 5: Implement the module.** Recurse with a depth counter, a set of active container ids for cycles, and a running byte count of leaves and keys that raises `TooLarge`. Measure frames with `memory_usage(deep=True)`. Catch `Exception` around every call into the object's own methods.
- [ ] **Step 6: Run the tests again.** Expected: all pass. Then `uv run --frozen ruff check sheath tests`.
- [ ] **Step 7: Commit** `feat(spill): convert any value to a frame, JSON, text or bytes`.

### Task 2: Handle notes, previews and summary cap

**Files:**
- Modify: `sheath/handles.py`, `sheath/tools/inspect.py`
- Test: `tests/test_handles.py`, `tests/tools/test_inspect.py`

**Interfaces:**
- Consumes: `Normalized`, `frame_as_json`
- Produces:
  - `Handle.note: str | None` and `Handle.summary(max_chars: int = 4000) -> dict`
  - `HandleStore.put(..., note: str | None = None)` and `adopt_file(..., note: str | None = None)`
  - `HandleStore.put_normalized(n: Normalized, source: str, *, ext: str | None = None, max_bytes: int | None = None) -> Handle`, which falls back to `frame_as_json` when the Parquet write fails

- [ ] **Step 1: Write failing tests:**
  - `test_text_preview_whole_at_2000`: 2,000 characters appear unchanged.
  - `test_text_preview_head_and_tail`: for `"A"*1000 + "B"*5000 + "C"*1000`, the preview starts with 1,000 `A`s, ends with 1,000 `C`s, and has `… 5000 bytes omitted; full content in h1 …` between them.
  - `test_preview_tail_multibyte`: 10,000 `é` characters give no `�`.
  - `test_wide_frame_summary_is_capped`: 200 columns with 128-character names give `len(json.dumps(summary)) <= 4000`, `n_cols == 200` and `schema_omitted == 200 - len(schema)`.
  - `test_cjk_summary_is_capped`: 5,000 `漢` characters give a serialized summary of at most 4,000 characters.
  - `test_inspect_shows_more_columns`: `inspect_handle` on the wide frame lists more columns than its summary.
  - `test_unwritable_frame_falls_back`: `put_normalized` on a mixed column gives a `json` handle whose note contains `pd.DataFrame(**load(`.
  - `test_note_is_dropped_on_rehydration`: reopen the store on the same root; `note` is `None`.
- [ ] **Step 2: Run them.** Expected: failures on missing attributes and the old 800-character preview.
- [ ] **Step 3: Implement.** Read at most 2,001 characters from the start and 4,000 bytes from the end; decode the tail with `errors="ignore"`. The marker's id is the file's stem. Keep `_PREVIEW_CHARS = 800` for frames and uploads. Leave the `note` out of `_register_record`, as `description` is.
- [ ] **Step 4: Run** `uv run --frozen pytest tests/test_handles.py tests/test_inputs.py tests/tools/test_inspect.py -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat(handles): head-and-tail previews, notes and a summary cap`.

### Task 3: Rework spilling on the host

**Files:**
- Modify: `sheath/spill.py`, `sheath/session.py`, `sheath/subagents.py`, `sheath/conversation.py`, `sheath/api.py` (`Result`), `sheath/cli.py`
- Test: `tests/test_spill.py`, `tests/test_conversation.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: Tasks 1 and 2
- Produces:
  - `make_spill_parser(session, tool_name)`: unchanged signature
  - `spill_text(session: Session, name: str, text: str, *, source: str) -> str`, used by `subagents.py`; replaces `_maybe_spill`
  - `Session.warn_result(tool: str, message: str) -> None` and `Session.result_warnings: list[str]`
  - `Result.warnings: list[str] = field(default_factory=list)`, the last field

- [ ] **Step 1: Write failing leak tests:**

```python
@pytest.mark.parametrize("make", BIG_VALUES)   # tuple, set, Series, ndarray, dataclass, Pydantic,
def test_no_large_result_reaches_context(tmp_path, make):   # generator, unknown object
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    out = make_spill_parser(sess, "t")(make())
    assert sum(len(c.text or "") for c in out) <= 8192
    assert len(sess.handles) == 1
```

  Also:
  - `test_lookalike_summary_is_spilled`: `{"id": "f1", "kind": "x", "path": "/a", "content": "x" * 300_000}` becomes a handle.
  - `test_real_summary_passes_through`: a tool returning a wide frame's `sess.store.summary(id)` creates no second handle.
  - `test_text_and_image`: 300,000 characters plus a PNG give a text handle summary and the original image `Content`, in that order; the handle holds only the text.
  - `test_large_non_image_binary`: a 100 KB `application/pdf` part becomes a `binary` handle ending in `.pdf`.
  - `test_deep_mcp_json_is_kept_as_text`: `"[" * 10**6 + "]" * 10**6` gives a `text` handle with identical content.
  - `test_small_array_and_generator_show_values`: `np.arange(3)` and a 3-item generator show 0, 1 and 2 with no handle.
  - `test_small_nested_array_is_not_elided`: `{"a": np.arange(1500)}` shows `777`; a small Series with index `["a", "a"]` shows both values.
  - `test_own_parser_output_is_checked`: a tool whose own parser returns a large text `Content` is spilled.
  - `test_random_nested_values_never_leak`: 300 values from `random.Random(0)`, nesting every supported type, all stay within the threshold.
- [ ] **Step 2: Write failing limit tests.** Replace `test_spill_raises_loudly_when_over_max` and `test_dataframe_over_max_spill_raises`:
  - The parser returns the exact message from Decisions, creates no handle, and adds one entry to `sess.result_warnings`.
  - In `tests/test_conversation.py`, `Result.warnings` has one entry and `Result.error` is `None`; a second turn's `Result.warnings` is `[]`.
  - In `tests/test_cli.py`, the warning goes to stderr as `[warning: …]` and the exit code stays 0.
- [ ] **Step 3: Run them.** Expected: leak tests fail on size, limit tests on `SpillLimitExceeded`.
- [ ] **Step 4: Implement the parser** in this order:
  1. Split `list[Content]` into text and other parts. Join the text and parse it as JSON; on `ValueError` or `RecursionError`, keep the string.
  2. Pass a dict through if it equals `session.store.summary(its id)`.
  3. Normalize. `TooLarge` gives the limit message. `Unconvertible` gives `Error: <tool> returned a <TypeName> that could not be read.`
  4. Store DataFrames, and anything whose converted size exceeds the threshold.
  5. Otherwise, use the framework's `parse_result` for `None`, bytes, and anything plain `json.dumps(obj)` accepts. Send every other small value as its converted JSON or text. The framework would elide an array nested in a small dict, and drop repeated index labels from a small Series.
  6. If the text is still over the threshold, store it as a text handle.

  Clear `result_warnings` at the start of each turn. Remove `SpillLimitExceeded`. `SKIP_PARSING` tools stay exempt.
- [ ] **Step 5: Run** `uv run --frozen pytest tests/test_spill.py tests/test_conversation.py tests/test_cli.py tests/test_subagents.py tests/test_mcp_progressive.py -q`. Expected: all pass.
- [ ] **Step 6: Commit** `feat(spill)!: spill every result type and report oversized ones readably`.

### Task 4: `save()` and `emit()` in the sandbox

**Files:**
- Create: `sheath/parquet_worker.py`
- Modify: `sheath/runtime/sheath_sandbox.py`, `sheath/sandbox.py` (pass `note` to `adopt_file`), `sheath/handles.py`, `sheath/tools/inspect.py`
- Test: `tests/test_sandbox.py`, `tests/test_container_live.py`

**Interfaces:**
- Consumes: `normalize`, `frame_as_json`, `adopt_file(note=)`
- Produces: `new_handles.jsonl` records gain an optional `note`; `save()` and `emit()` keep their signatures

- [ ] **Step 1: Write failing tests** against the local sandbox:
  - `test_save_round_trips`: a 100-row Series loads as a 100-row frame; a tuple and a set load as equal lists; a mixed-column frame loads as JSON and rebuilds. The Series currently loses rows.
  - `test_large_frame_as_last_expression`: a script ending in a 5,000-row `df` returns `{"handle": id, "n_rows": 5000, "n_cols": 2}`, and `id` is in `new_handles`.
  - `test_small_frame_as_last_expression`: `df.head(2)` returns two row records; `df.groupby("region").sum()` keeps each region in its record.
  - `test_emit_over_the_cap_is_saved`: a 2 MB list returns `{"handle": id}` instead of an error.
  - `test_forged_note_is_bounded`: a control record with a 10,000-character note is stored with 200; a non-string note is dropped.
  - `test_hostile_save`: cyclic, 1,000,000-deep and endless-generator values each end in a handle or a non-null `error`, and the next run works.
- [ ] **Step 2: Add container versions** of the round-trip and hostile tests to `tests/test_container_live.py`, using that file's skip rule.
- [ ] **Step 3: Run them.** Expected: failures from truncated printouts and missing handles.
- [ ] **Step 4: Implement.** Import `_normalize` as a top-level module, since `/runtime` is on the sandbox's path. `emit()` returns a frame as records if they fit in 8,192 bytes and its column names are unique. An index other than the default 0…n-1 is moved into columns first with `reset_index()`; if that fails, save the frame. Other frames, and other payloads over 512 KiB, are saved under `result-<8 hex digits>`.
- [ ] **Step 5: Run** `uv run --frozen pytest tests/test_sandbox.py tests/tools/test_code.py tests/test_container_live.py -q`. Expected: pass, with no container skips while Podman is running.
- [ ] **Step 6: Commit** `fix(sandbox): save and emit keep every row of every supported type`.

### Task 5: Full script output in a handle

**Files:**
- Modify: `sheath/procio.py`, `sheath/sandbox.py`, `sheath/sandbox_container.py`, `sheath/session.py`, `sheath/config.py`, `sheath/handles.py`, `examples/profiles/csv-analyst/sheath.lock`
- Test: `tests/test_procio.py`, `tests/test_sandbox.py`, `tests/test_quarantine.py`, `tests/test_container_live.py`

**Interfaces:**
- Produces:
  - `run_bounded(..., spool_dir: Path | None = None, spool_cap: int = 0)`; `BoundedRun` and `_LaunchResult` gain `stdout_spool` and `stderr_spool: Path | None = None`
  - `HandleStore.adopt_output(src: Path, source: str) -> Handle`, a text handle with an automatic id
  - `ControlPlaneLimits.max_spool_bytes: int = 100 * 1024 * 1024`, set from `max_spill_bytes`

- [ ] **Step 1: Write failing tests:**
  - `test_spool_holds_the_whole_stream`: 50,000 bytes with `cap=1000` give a spool equal to the full output; output under the cap creates no file.
  - `test_spool_is_valid_utf8`: raw `\xff` bytes, and a multibyte character split across reads, still decode strictly.
  - `test_spool_stops_at_its_cap`: the file is at most `spool_cap` bytes and the child still finishes.
  - `test_long_stdout_becomes_a_handle`: stdout ends with `[sheath: full stdout saved as h1]`, `load("h1")` returns every line, and `h1` is in `new_handles`. Repeat for stderr, a failed script and a timed-out script.
  - `test_orphaned_run_saves_nothing` (in `test_quarantine.py`): no handle is created and the spool file is removed.
  - Change `test_config_default` to expect `10_000`.
- [ ] **Step 2: Run them.** Expected: unknown argument `spool_dir`.
- [ ] **Step 3: Implement.** Spool into `.sheath/tmp/`, which is read-only to the container, never the run directory. Open the file on first overflow, write the buffered head and tail, then each new chunk, through an incremental UTF-8 decoder with `errors="replace"`. Append the saved-as line before computing the stdout fallback result. When the spool cap was hit, the line reads `first <N> bytes of stdout saved as h1`.
- [ ] **Step 4: Refresh the example lock** with `uv run --frozen sheath lock examples/profiles/csv-analyst`. The diff must show only `sandbox.max_output_bytes`; stop and investigate anything else.
- [ ] **Step 5: Run** `uv run --frozen pytest tests/test_procio.py tests/test_sandbox.py tests/test_quarantine.py tests/test_container_live.py tests/test_lock_examples.py -q`. Expected: all pass.
- [ ] **Step 6: Commit** `feat(sandbox): keep full script output as a handle`.

### Task 6: Digest checks in `read_file` and `search`

**Files:**
- Modify: `sheath/handles.py`, `sheath/tools/files.py`, `sheath/tools/search.py`
- Test: `tests/tools/test_files.py`, `tests/tools/test_search.py`

**Interfaces:**
- Produces: `HandleStore.verify_file(rel: str) -> None`. It raises `HandleTamperedError` if `rel` belongs to a handle whose digest no longer matches, and does nothing for other files.

- [ ] **Step 1: Write failing tests**, overwriting a handle's file directly on disk:
  - `test_read_file_refuses_a_tampered_handle`: raises `ValueError` whose message contains `changed on disk`, so the model sees the reason.
  - `test_search_withholds_a_tampered_handle`: in all three output modes, that file's entry is `{"file": rel, "error": "changed on disk after it was created"}`, and hits in other files remain. Run with ripgrep and with the Python fallback.
  - `test_ordinary_files_are_unaffected`: an edited workspace file reads and searches normally.
- [ ] **Step 2: Run them.** Expected: tampered text is returned.
- [ ] **Step 3: Implement.** `read_file` checks before reading. `search` checks each distinct file in its results once, before adding context lines.
- [ ] **Step 4: Run** `uv run --frozen pytest tests/tools/test_files.py tests/tools/test_search.py -q`. Expected: all pass. Without ripgrep on `PATH`, its cases skip; report that.
- [ ] **Step 5: Commit** `fix(tools): refuse tampered handle files in read_file and search`.

### Task 7: Report incomplete runs

**Files:**
- Modify: `sheath/conversation.py`
- Test: `tests/test_conversation.py`, `tests/test_tool_loop_limits.py`, `tests/test_cli.py`

**Interfaces:**
- Produces: `Result.error` values `incomplete: the tool-loop limit was reached before the agent finished` and `incomplete: the agent returned an empty answer`

- [ ] **Step 1: Write failing tests** with `StubChatClient`:
  - `test_iteration_limit_is_an_error`: `tool_loop_max_iterations=2`, two tool calls, then `text("partial")`. Expect the limit error and `final_text == "partial"`.
  - `test_error_limit_is_an_error`: three failing tool calls, then text. Expect the limit error.
  - `test_empty_answer_is_an_error`: `text("")` gives the empty-answer error.
  - `test_normal_and_next_turn_are_clean`: a normal turn after a limited one has `error is None`.
  - `test_host_tool_choice_none_is_not_a_limit`: `default_options={"tool_choice": "none"}` with a text answer has `error is None`.
  - `test_answer_on_the_last_allowed_round_is_complete`: `tool_loop_max_iterations=2`, one tool call, then an answer has `error is None`.
  - `test_provider_stored_conversation_is_not_inferred`: with `service_session_id` set, a final `"none"` request leaves `error` as `None`.
  - `test_framework_limit_signal`: pins the framework behavior itself. The `tool_choice` sequence is `["auto", "auto", "none"]` for `tool_loop_max_iterations=2` and `["auto", "auto", "auto", "none"]` for three tool errors, streaming and not. Its failure message says: `agent-framework-core <installed version> no longer signals the tool-loop limit as 1.29.0 did; re-verify sheath's incomplete-run detection`.
  - `test_cli_exits_1_when_incomplete`: the partial answer is still printed.
- [ ] **Step 2: Run them.** Expected: `error` is `None` in the limit and empty-answer tests. The framework-signal test and the guards against false alarms already pass; that is their purpose.
- [ ] **Step 3: Implement** a chat middleware on the top agent, appended the way `lock_runtime._add_middleware` does. It records each request's `tool_choice` for the turn. The limit was hit if the last is `"none"`, an earlier one was not, and `service_session_id` is unset. If the check itself fails, report no limit. A comment names `agent-framework-core` 1.29.0, `test_framework_limit_signal` and the roadmap note. An exception's own error text takes priority.
- [ ] **Step 4: Run** `uv run --frozen pytest tests/test_conversation.py tests/test_tool_loop_limits.py tests/test_cli.py tests/test_verify_gate.py tests/test_profile_tests_run.py -q`. Expected: all pass.
- [ ] **Step 5: Commit** `fix: report loop-limit and empty answers as incomplete runs`.

### Task 8: Transcript writer and handle descriptions

**Files:**
- Create: `sheath/transcript.py`, `tests/test_transcript.py`
- Modify: `sheath/handles.py`, `sheath/tools/files.py`, `sheath/config.py`

**Interfaces:**
- Consumes: `Handle.summary()` (Task 2)
- Produces:
  - `SheathConfig.transcript: Literal["full", "metadata", "off"] = "full"`
  - `Transcript(root: Path, mode: str, *, on_failure: Callable[[str], None])` with `write(event: str, *, agent: str | None = None, **fields) -> None`, `add_redactor(fn: Callable[[str], str]) -> None` and `handle_created(handle: Handle) -> None`
  - `handle_label(handle: Handle) -> str` and `labels_for(value: Any, store: HandleStore) -> list[str]`
  - `CURRENT_CALL: ContextVar[tuple[str, str] | None]`, the running call's `(call id, tool name)`
  - `HandleStore.on_create: Callable[[Handle], None] | None`, called after every `put`, `adopt`, `adopt_file`, `adopt_output` and new `put_input`, and never on rehydration

- [ ] **Step 1: Write failing tests:**
  - `test_events_are_json_lines`: two writes give two parseable lines with `v`, `ts`, `event` and `agent`, readable before the writer closes; the file mode is 0600.
  - `test_every_creation_path_is_described`: each store method above produces one `handle` event with kind, source, bytes and preview; reopening the store produces none.
  - `test_created_by`: with `CURRENT_CALL` set to `("call_7", "run_python")`, `created_by` is `call_7 run_python`; unset, it is `host`.
  - `test_labels`: `{"code": 'load("h3")'}` gives exactly `h3 (dataframe, 48,210 rows, from run_python)`; `{"code": "h30"}` gives none.
  - `test_long_fields_are_cut`: 100,000 characters become head, marker and tail.
  - `test_redaction`: a secret containing a quote and a newline is absent from the raw file, in nested arguments too; a raising redactor gives `[redaction failed]`.
  - `test_metadata_mode_has_no_content`: write every event with the marker `SENSITIVE` in each content field, in a column name and in a URL's query; it appears nowhere in the file.
  - `test_write_failure_warns_once`: a symlink planted at the path is not followed, `on_failure` is called once, and later writes do nothing.
  - `test_concurrent_writes_stay_whole`: 8 threads of 200 writes give 1,600 parseable lines.
  - `test_read_file_refuses_state_dir` (in `tests/tools/test_files.py`): `.sheath/transcript.jsonl` raises `ValueError`.
- [ ] **Step 2: Run them.** Expected: import error for `sheath.transcript`.
- [ ] **Step 3: Implement.** Open with `O_APPEND | O_CREAT | O_NOFOLLOW`, and write each line with one locked call. `labels_for` matches ids only inside quotes, walking the value's strings before they are serialized. A failing `on_create` never fails the store.
- [ ] **Step 4: Run** `uv run --frozen pytest tests/test_transcript.py tests/test_handles.py tests/tools/test_files.py -q`. Expected: all pass.
- [ ] **Step 5: Commit** `feat(transcript): event log that describes every handle`.

### Task 9: Record every agent's run

**Files:**
- Modify: `sheath/transcript.py`, `sheath/session.py`, `sheath/conversation.py`, `sheath/api.py`, `sheath/profile_tables.py`, `sheath/profile_build.py`, `sheath/lock_capture.py`, `examples/profiles/csv-analyst/sheath.lock`
- Test: `tests/test_transcript_runs.py`, `tests/test_agui.py`, `tests/test_profile_build.py`, `tests/test_profile_schema.py`

**Interfaces:**
- Consumes: Task 8, `Session.warn_result` (Task 3), `status.current_agent()`
- Produces: `Session.transcript: Transcript | None`; `transcript_middleware(session: Session) -> list`; `Sheath(..., transcript_redact: Callable[[str], str] | None = None)`

- [ ] **Step 1: Write failing tests** with stub clients:
  - `test_run_is_explained`: a tool returning 50,000 rows, then `run_python` saving a frame, then an answer. The events run in order from `session` to `result`, both handles have `handle` events before the `tool_result` that names them, and that result carries both labels where it mentions them.
  - `test_failed_tool_and_failed_run`: a raising tool gives `ok: false`; a raising client gives a `turn_end` with the exception and a `result` with the error.
  - `test_incomplete_and_warnings_are_recorded`: the loop-limit error and an oversized-result warning appear in `result`.
  - `test_subagents_are_tagged`: declared and spawned sub-agents' events carry their path in `agent`.
  - `test_agui_turn_is_recorded`: a streamed AG-UI turn records the last user message, the model text and the answer, and not the replayed history.
  - `test_streaming_is_recorded`: `agent.run(..., stream=True)` records model text and token use once.
  - `test_second_turn_appends`: a kept workspace that is reopened appends and keeps earlier lines.
  - `test_off_writes_nothing`, and `test_what_the_model_sees_is_unchanged`: requests are identical with the transcript on and off.
  - `test_declared_mcp_secret_is_redacted` and `test_host_redactor_applies`.
  - `test_kept_and_deleted_with_the_workspace`: present after `solve(keep=True)`, gone after `solve()`.
  - Profile: `[agent] transcript = "metadata"` reaches the config and the lock; `"loud"` is a load error naming the key.
- [ ] **Step 2: Run them.** Expected: no transcript file.
- [ ] **Step 3: Implement.** Add the middleware once, inside `Session.create_agent`, which also builds declared and spawned sub-agents. Use agent middleware for turns, chat middleware for model text, and function middleware for tool calls; the last sets `CURRENT_CALL`. For streams, use the framework's stream result hooks and never consume the stream. `Conversation.aask` writes `result`.
- [ ] **Step 4: Refresh the example lock.** The diff must show only the new `transcript` setting.
- [ ] **Step 5: Run** the new tests with `tests/test_conversation.py tests/test_subagents.py tests/test_spawn.py tests/test_agui.py tests/test_lock_examples.py tests/test_lock_runtime.py`. Expected: all pass.
- [ ] **Step 6: Commit** `feat(transcript): record every agent's run by default`.

### Task 10: Documentation and final verification

**Files:**
- Modify: `README.md`, `docs/customizing.md`, `docs/ROADMAP.md`, `CHANGELOG.md`

- [ ] **Step 1: Update the README and `docs/customizing.md`** for supported types, fallbacks, previews, saved script output, `Result.warnings` and incomplete runs. Update the README's `max_spill_bytes` and `max_output_bytes` rows, and correct four claims:
  - "~200 tokens" is typical, with a 4,000-character cap.
  - "Non-root" means the invoking user.
  - `session_dir` holds scripts, handles and the transcript. Add a Session transcript section: modes, events, retention, and what redaction can't catch (a password in a fetched page, personal data in a result).
  - MCP `env` and `headers` accept literal secrets, with a notice.
- [ ] **Step 2: Update the CHANGELOG** under Unreleased. Mark as **Breaking**: `SpillLimitExceeded` removed. Mark as **Behavior change**: longer previews, incomplete runs as errors, type round-trips, `max_output_bytes`, the transcript written by default, and `read_file` refusing `.sheath/`.
- [ ] **Step 3: Update the roadmap.** Next to the existing instruction to re-diff `create_harness_agent` on each framework upgrade, add: re-run `test_framework_limit_signal` and search the framework for other uses of `tool_choice="none"`, because incomplete-run detection infers the limit from it. Say in the README that detection is best effort. Add as future work: graded evals, stricter MCP secrets and per-tool thresholds.
- [ ] **Step 4: Verify.** Run the four-shard suite, `uv run --frozen ruff check .`, and `uv run --frozen sheath lock examples/profiles/csv-analyst --check`. Expected: every command exits 0.
- [ ] **Step 5: Check the tree.** `git diff main --name-only` lists only files this plan names, `uv.lock` is unchanged, no `.bak` or `.orig` files exist, and added lines contain no vendor coding-agent names.
- [ ] **Step 6: Commit** `docs: spilling, previews and incomplete runs`.

## Not in this plan

- **Graded evals** on real integration tasks: the most valuable next piece, because they show whether answers are right.
- **Resuming a conversation from the transcript**, and a viewer for it.
- **Literal MCP secrets as errors:** would break existing profiles; a policy choice.
- **Per-tool spill thresholds:** wait until a real tool needs one.
