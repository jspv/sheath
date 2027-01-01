# Roadmap

Status of work beyond the shipped v0.6.1 surface. The README and the other pages
in `docs/` document what exists; this file tracks what doesn't yet. Per-item design specs and phased plans live in
`docs/superpowers/specs/` and `docs/superpowers/plans/`.

Last reviewed: 2026-12-31 (against agent-framework-core 1.29.0).

## Delivered

### Content screen (unreleased)
Design: [`2026-12-30-content-screen-design.md`](superpowers/specs/2026-12-30-content-screen-design.md).
Plan: [`2026-12-30-content-screen.md`](superpowers/plans/2026-12-30-content-screen.md).
Trust labels for tool results, and an opt-in scan of untrusted text before the model reads it, by a
local classifier or a hosted model. It is a filter, not a boundary. [`content-screen.md`](content-screen.md)
describes it and lists its limits; [`evals/README-screen.md`](../evals/README-screen.md) has the
measurement. Still open:
- The default classifier is provisional until the project's owner confirms it. It misses the target
  of 300 ms at the 95th percentile for 8 KiB (364 ms).
- A run on real x86 hardware, for example in CI, for scores and speed. So far there is one short run
  under emulation.
- Llama Prompt Guard 2 was not measured: it needs an account and a licence acceptance.
- Attacks written against the classifier, hidden text, and languages other than English were not
  measured.
- `JudgeScreen` was tried with an OpenAI model only.
- Not scanned: images and other binary data, messages between agents, and results of AG-UI frontend
  tools.
- Not scanned either: the names, descriptions and parameters of MCP tools, which go to the model with
  every request. Scanning them when a server lists its tools would close the largest gap.

### Core integrations, tested before every release (0.6.1)
Design: [`2026-12-28-core-integrations-design.md`](superpowers/specs/2026-12-28-core-integrations-design.md).
Plan: [`2026-12-28-core-integrations.md`](superpowers/plans/2026-12-28-core-integrations.md).
AG-UI tool approvals resume. The CopilotKit example (in a browser too), the official MCP test server, the newest
allowed packages and the Docker sandbox are tested in CI, and publishing waits for them;
[`RELEASING.md`](RELEASING.md) lists what is run by hand. In the container sandbox, `run_python`
keeps to a sub-agent's folder and grants. The Parquet reader refuses a workspace through which a
script could change Python or the packages it uses. Known gaps: pending approvals are lost on a
restart; only an AG-UI client can approve a tool call, so elsewhere the run ends with an error, and
a sub-agent's task fails; the `local` sandbox does not confine sub-agents.

### Agent profiles (0.6.0)
Design: [`2026-12-26-agent-profiles-design.md`](superpowers/specs/2026-12-26-agent-profiles-design.md).
Plan for piece 1: [`2026-12-26-prompt-fragments-and-behaviors.md`](superpowers/plans/2026-12-26-prompt-fragments-and-behaviors.md).
Plan for piece 2: [`2026-12-26-profile-folder-loader-cli.md`](superpowers/plans/2026-12-26-profile-folder-loader-cli.md).
Plan for piece 3: [`2026-12-26-profile-lock.md`](superpowers/plans/2026-12-26-profile-lock.md).
Plan for piece 4: [`2026-12-27-profile-tests.md`](superpowers/plans/2026-12-27-profile-tests.md).
- **Piece 1, prompt fragments and behaviors: delivered on `feat/prompt-fragments-behaviors`**
  (named instruction fragments with overrides; opt-in plan, todos and verify).
- **Piece 2, the profile folder: delivered on `feat/profiles`** (`load_profile`,
  `Sheath.from_profile`, `sheath init` / `validate` / `run` / `schema`, the JSON Schema, the
  customization guide `docs/customizing.md` and the `examples/profiles/csv-analyst/` example).
  Known gaps: an optional limit cannot be set back to unbounded from TOML; some values sheath
  refuses only when it builds the agent (for example `subagent_max_concurrent = 0` with roles)
  pass `validate` and fail at `sheath run` and `sheath lock`, which print them as `error:` lines.
- **Piece 3, the lock: delivered on `feat/profile-lock`** (`sheath lock` with `--check`,
  `--static`, `--diff` and `--probe`; `lock_profile` / `check_profile` / `diff_profile`; a drift
  check on every conversation of a profile-built `Sheath`, reported as `SheathDriftWarning` and
  a status event; the guide's section 11 and the example's `sheath.lock`). Known gaps: sub-agents
  spawned at run time are not checked at run time (their template and the spawn policy are
  locked); the snapshot check covers the top agent's first response only; MCP `args`, `env`
  and `headers` are redacted on a best-effort basis, and a token in a URL path cannot be
  detected; an MCP server script inside the profile folder (outside `tools/`) gets no digest,
  so the lock pins its declaration and listed tools but not its code.
- **Piece 4, profile tests: delivered on `feat/profile-tests`** (`tests/<name>.toml` cases
  with deterministic checks; `sheath test` with `--model`, `-j` and `--json`; `test_profile` /
  `atest_profile`; the guide's section 12, the `AGENTS.md` test loop and the example's two
  cases). Known gaps: `timeout_s` bounds the model run only, so a hung MCP server start or a
  slow build is not cut off, and a sync tool call already running (`run_python`) runs past it
  until its own timeout; `--model` covers the top agent only; checks are deterministic, so an
  answer is judged by the text it contains, not by its meaning.

### Every result type, incomplete runs and the session transcript (0.6.0)
Plan: [`2026-12-27-spill-any-type.md`](superpowers/plans/2026-12-27-spill-any-type.md). Large
results of any Python type become handles, long script output is kept whole, file tools check
handle files, sandbox-written Parquet is opened in a separate process, runs that stopped early
are errors, and every workspace has a transcript. The pages in `docs/` describe each. Known gaps: the
limit check is best effort and covers `solve`, `asolve` and `aask`, not AG-UI turns or
sub-agents; nothing caps the total disk space of a workspace; the digest does not cover the
middle of a file over 128 KiB; the transcript has no size limit.

### Microsoft Agent Framework 1.29 and MCP SDK 2.x (0.5.0)
Raised `agent-framework-core` from `<1.25` to `>=1.29,<1.30`, which brings MCP SDK 2.x. sheath's
MCP status capture was ported (bare notifications, `progress_token`, per-request log level),
and `tenacity` became a direct dependency. Inherited from MAF and documented in the changelog:
a 30 s default MCP request timeout, bounded MCP tool discovery, and an authorization scope on
MAF's own AG-UI endpoint helper; and an MCP server still connected when the event loop closes
now keeps `asyncio.run` from returning, so hosts must close conversations (the documented
contract, now followed by the AG-UI example and live tests). MAF 1.27 also refreshes retained MCP tool schemas after a
reload; sheath's own re-wire after a reload still runs, and its tests pass alongside it.

On each later framework upgrade:
- Re-diff `inspect.signature(create_harness_agent)` (1.26 added `loop_return_final_only`).
- Re-run `test_framework_limit_signal` (`tests/test_tool_loop_limits.py`), and search the
  framework for other uses of `tool_choice="none"`. Incomplete-run detection infers the tool-loop
  limit from a last request sent that way, which the framework does not document. A new use of it
  could raise false alarms that the test does not show.
- Check the private names the transcript reads. A response stream's `_stream_error` tells a failed
  stream from a finished one (`test_a_failing_stream_is_recorded`,
  `test_an_unfinished_stream_neither_hangs_nor_leaks`), and `_result_hooks` is the fallback for a
  stream that takes no more hooks (`test_a_stream_that_takes_no_hook_is_passed_on`).
  `_APPROVAL_REJECTION_RESULT_KEY` marks a call the user rejected
  (`test_an_approval_decision_is_recorded`). All are in `tests/test_transcript_runs.py`.
- Check the private names `sheath/agui.py` uses: `_approval_state_store` with its
  `_tool_approval_states` and `lifecycle` (its records' `already_approved_requests` too), the
  `already_approved_approval_request_groups` key, `approval_state_thread_id`,
  `_extract_resume_payload`, `_strict_resume_entries`, the `confirmation_tool_call_id` of an
  interrupt and the `__ag_ui_` input keys. Look for new ways to approve a call without `resume`:
  `_reads_as_approval` must match what the framework's `_message_adapters.py` and
  `_legacy_tool_message_approval_resume` take for an answer. The tests are in
  `tests/test_agui_approvals.py`. See whether `test_two_approvals_at_once` passes without
  `_ungroup_approvals`, which works around a framework bug.
- Check what the content screen and its trust labels rely on (`sheath/trust.py`, `sheath/screen.py`
  and `sheath/session.py`). A change here can let text through unscanned without an error:
  - `_mcp_remote_name` and `_mcp_is_tool` in a tool's `additional_properties`, which tell an MCP
    tool and the server's own name for it
    (`test_an_mcp_tool_is_listed_by_server_and_by_the_servers_name_for_it`,
    `test_a_prompt_is_not_the_listed_tool_of_the_same_name`).
  - `_MCP_FRAMEWORK_DENYLIST`, the arguments the framework drops before it calls a server
    (`test_without_the_frameworks_list_of_kept_names_a_rule_trusts_nothing`). Look for other places
    that drop or change arguments (`test_a_rule_judges_only_what_a_real_server_gets`).
  - What an MCP tool does when the connection is lost during a call: the framework connects again and
    retries, and the server may give the tool another schema by then. A rule was asked with the old
    one, and the retry can drop an argument that it saw. No test covers this.
  - The module `agent_framework._harness._todo`, by which sheath knows the todo tools
    (`test_todo_tools_are_trusted`).
  - Where function middleware and the middleware of context providers run around
    `FunctionTool.invoke`: the gate must be the innermost, and get the result after parsing
    (`test_all_other_middleware_sees_the_result_after_the_gate`,
    `test_a_tool_that_a_provider_adds_is_gated`, `test_a_tool_the_user_approved_is_gated`). Look for
    new ways to run a tool that skip function middleware, and for text that is put into a result
    after it, as `include_detailed_errors` does
    (`test_a_client_that_shows_the_text_of_errors_is_refused`).
  - How the MCP SDK writes numbers in JSON. It sends infinity and NaN as `null`, so a rule is not
    asked about them (`test_a_rule_is_not_asked_about_text_that_cannot_be_sent`).

  These tests are in `tests/test_trust_policy.py` and `tests/test_screen_wiring.py`.

### Sub-agents, runtime spawn and messaging (0.4.0, 0.4.1)
Designs in `docs/superpowers/specs/2026-11-04-subagents-design.md` and
`2026-11-05-spawn-subagent-design.md`. Host-declared sub-agents under the same confinement as
the main agent, runtime `spawn_subagent` nested up to `SpawnPolicy.max_depth`,
`send_message` / `wait_for_message` between agents, sub-agent writes confined to their folder
and granted paths, and `subagent_middleware`. Declared sub-agents are no longer experimental
(see the changelog); runtime sub-agents and messaging still are.

### Issue fixes #2 to #8 (0.4.0)
Design in `docs/superpowers/specs/2026-11-04-issue-fixes-design.md`. Read-only input trees
staged into a session, `search` seeing exactly what `list_files` lists, `store=False` sent only
to connectors that have it, compaction that never drops the original request or counts hidden
raw MCP results, workspaces kept when a conversation closes, and exposed tool-loop limits.

### File-tool parity for find → read → edit
`search` and `read_file` now share 1-based line numbers (`read_file` takes `start_line`), and
`search` gained `context` and `output="files"|"count"`. New `edit_file` replaces exact text
atomically instead of rewriting whole files; `list_files` takes a glob `pattern`; `read_file`
can number its lines. A general shell tool was considered and rejected: it would bypass
`safe_path` and the sandbox, and `run_python` already covers data processing inside the
sandbox. Deferred until the agent shows a need: line-range edits (`start_line`/`end_line`
verified against `old`), a file-type filter for `search` (use `glob`), and paging past
`max_matches` (ripgrep's cross-file order is not fixed, so stable paging would need
single-threaded `--sort path`).

### Workspace trust zones and bounded I/O
Design in `docs/superpowers/specs/2026-10-02-workspace-trust-zones-design.md`. Closed a
container-tier escape (the harness followed links sandboxed code planted in the shared
root) by making handle storage, inputs, scripts and harness state read-only to the sandbox
and moving the exchange into a per-run directory; made the handle store thread-safe;
bounded every built-in tool result and every harness-side read (process output, files,
parquet previews, HTTP bodies); put AG-UI turns under the conversation lock and idle clock;
added CI.

### Security hardening — make the trust boundary real
Delivered 2026-10-01; design in `docs/superpowers/specs/2026-09-17-security-hardening-design.md`.
Zero-trust handle metadata (the parent derives every field from the bytes, at creation and
again on manifest rehydration; handle records are immutable and handle bytes are
digest-verified on read; the control channel is bounded), container backend by default, an egress guard
(`sheath/egress.py`) covering `fetch_url` and `read_document`, and per-conversation tools via
`tool_factory`. Residuals are listed under Planned and Smaller carry-overs.

## Planned

### IP pinning (full DNS-rebinding closure)
The egress guard resolves a host to validate it and the HTTP client resolves it again, so a
DNS entry that changes in between is not caught. Closing it needs connect-to-validated-IP with
a Host override (custom transport, with TLS SNI care). Out of scope for the hardening phase;
the residual TOCTOU window is accepted.

### Micro-VM sandbox tier
gVisor / Firecracker behind the existing `SandboxExecutor` interface, as a third `backend`
value alongside `local` and `container`. MAF now ships two in-process candidates worth
evaluating first: `agent-framework-hyperlight` (Hyperlight micro-VM / Wasm guest, with mounts
under `/input`, a 30 s default execution budget and cancellation since 1.26) and
`agent-framework-monty` (Pydantic Monty interpreter in worker processes, with bounded output
files since 1.24 and a 30 s default limit since 1.27). Monty runs a Python subset, not the
pandas/pyarrow stack `run_python` relies on; whether the Hyperlight Python guest can is
unverified. Sequenced after the hardening work, which has now made the
container tier the default.

### MAF skills (v1.1)
Wire MAF's `Skill`/`SkillsProvider` into the harness so the agent can accumulate reusable
procedures. Checked 2026-11-04 against agent-framework-core 1.22.0 and 1.24.0: the core skills
API (`Skill`, `SkillsProvider`, `FileSkillsSource`, `InlineSkill`, `ClassSkill`) is no longer
experimental; only MCP-served skills (`MCPSkill`, `MCPSkillsSource`) are. Since v0.2.1 a host can
already pass its own `skills_provider` through `agent_kwargs`; what remains is first-class
wiring, with skill scripts running in the sandbox and skills only from host-trusted sources.
Issues jspv/sheath#2 to #8, which this waited on, shipped in 0.4.0, so it is unblocked. Core
1.24 added the experimental `UnloadSkillsCompactionStrategy` (drop loaded skill text from
context) and `AgentTriggeredCompactionStrategy`; 1.26 rejects file skills whose resource or
script names differ only by case.

### MAF memory providers
Cross-session memory. Core 1.26 deprecated `MemoryContextProvider`, `MemoryStore`,
`MemoryFileStore` and related classes for removal after 2026-12-31; the replacement is
`FileMemoryProvider` over an `AgentFileStore` (e.g. `FileSystemAgentFileStore`). It is
session-scoped by default, does not extract memories automatically and keeps no transcript
history. Target that API, not the deprecated one. Memory text the model wrote is untrusted
under the threat model, and a store must live under `safe_path`.

### Graded evals
The evals grade nothing, and `sheath test` checks an answer's text. Grade answers on real
integration tasks, where the expected result is known.

### Stricter MCP secrets
A literal credential in an MCP server's `env` or `headers` is a notice today. Making it an error
would break existing profiles, so it is a policy choice still to be made.

### Per-tool spill thresholds
One `spill_threshold_bytes` serves every tool. Wait until a real tool needs its own.

### Transcript viewer and resume
A viewer for `.sheath/transcript.jsonl`, and resuming a conversation from it. The file is an audit
log today and lacks what a resume needs.

### Workflow durability / HITL outer shell
Wrap the agent loop in a MAF Workflow to get checkpointing, resume, and human-gated steps —
the durable outer orchestration that the original research reserved Workflows for, with the
single agent loop as a node inside it.

## Smaller carry-overs

Real but low-severity; each is a contained fix.

- **Bare-CR line numbering differs between ripgrep and the rest** — `read_file`, `edit_file`
  and the Python search fallback treat a lone `\r` as a line break; ripgrep does not. On an
  old-Mac-style file a ripgrep hit's `line` therefore does not match `read_file`'s numbering.
- **`max_file_size_mb` is silently ignored on the container tier** — now the default backend,
  so the config field does nothing by default. Documented as local-tier-only in the [reference](reference.md#configuration);
  a container-side equivalent (or a warning when it is set) is still open.
- **`_OrchestratedSandbox` is sequential and not re-entrant per root** — fine at current
  scale; revisit if concurrent runs per conversation are ever needed.
- **The Parquet reader process is not a sandbox** — it contains crashes and memory use, but runs
  as the host user, and `HandleStore.get()` loads the file in the host after a trial load there.
  Running the reader inside the container would close the first part.
- **Fetch deadline gaps** — the total deadline does not bound DNS resolution in
  `validate_url`, and a TCP/TLS connect is bounded only by `FetchConfig.timeout_s`.

## Explicitly out of scope

Decided, not deferred — revisit only with a concrete need.

- Headless-browser / JS rendering for fetches.
- A full search-provider abstraction (Tavily is the one provider).
- Alternative document backends (Docling is the one backend).

## Threat model

Decided 2026-06-15. **The model itself, and any content it pulls from the web or documents,
is treated as potentially adversarial.** Prompt-injection-in-fetched-content escalating to
code execution or SSRF is in scope. Consequences: the sandbox must be a real isolation
boundary, not a nominal one; egress is a model-controlled capability and must be filtered;
and per-conversation resources must not be shared. When touching sandbox, fetch, handles, or
conversation resource wiring, assume the model is an adversary whose capability set is the
tool surface.

Registry scope (in-process / single-event-loop vs. distributed) is **undecided**. Preserve
optionality: invest in the per-conversation lease, the clean async `ConversationStore` seam,
and bounded capacity — all valuable under either answer — and defer persistence and
distribution.
