# Core Integrations Implementation Plan (sheath 0.6.1)

> **How the work ended differently.** The tasks below are as planned, apart from local paths.
> - **Node 24, not 22:** the MCP test server requires it, so every CI job that uses Node has it.
> - **A lock per root (Task 7):** sessions that share a root could swap a sub-agent's folder for a
>   link between the check and the mount. A check inside the container was tried and could be
>   defeated, so `sheath/root_lock.py` keeps other sessions' scripts out while the mounts are made.
> - **Parquet (Task 6):** a workspace that held a hard link to one of the reader's packages stays
>   refused until the program ends, since a script may have used the link by then.
> - **Approvals (Tasks 1 to 3):** a reply to the `confirm_changes` call is not taken as an answer,
>   because the framework ignores it and CopilotKit can't send it. The example has its own prompt built on
>   `useAgent`, since `useInterrupt` does not show the requests in CopilotKit 1.60.
> - **Sub-agents (Task 8):** the real-model runs showed that an agent was never told where its
>   sub-agents may write. Now it is.
> - **CI (Task 9):** two more jobs: the container sandbox with Docker, since the suite's jobs use
>   Podman, and the example's page in a headless browser with a scripted model.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** AG-UI (tool approvals included), CopilotKit and real MCP servers work and are tested before every release, and the known Parquet, network-check and sub-agent confinement gaps are closed.

**Architecture:** Each `Conversation` keeps its AG-UI wrapper, so pending approvals survive between requests. Tests that need Node or npm packages live under `tests/integration/`, are switched on by one environment variable, and run as their own CI jobs in the workflow that publishing requires. The container sandbox mounts the workspace read-only for a sub-agent, with only its folder and grants writable.

**Tech Stack:** Python 3.12+, pytest, agent-framework-core 1.29, agent-framework-ag-ui 1.9, mcp 2.x, podman/docker, Node 22+ in CI, CopilotKit, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-28-core-integrations-design.md`

## Global Constraints

- Work on branch `fix/core-integrations` in the main checkout. Commit there. Never push, merge, tag or publish.
- No assistant or tool names in a tracked file or commit message, and no attribution lines.
- TDD: watch each new test fail for the expected reason before writing the code. A test of behavior that already works is allowed where a task says so; prove it can fail by breaking the code briefly, then restore it.
- Run Python with `uv run --frozen`. Never a plain `uv sync` (it removes extras), and never commit a `uv.lock` change unless the task says so.
- The normal suite needs no network, no API key and no Node. Only loopback connections are allowed in it.
- Never run paid tests (`SHEATH_LIVE*`) unless the task says so. Never print `.env` contents or keys.
- The podman machine is shared: remove only containers you created, by exact name. No `prune`, `rm -f $(...)`, `rmi -a`, `kill --all`, `stop --all`. Stop only processes you started, by id.
- `rm` and `cp` prompt in this shell: use `command rm -f`, `command cp -f`. Leave no `.bak` or `.orig` files.
- The model and everything it fetches or writes is hostile. Sandboxed scripts are hostile.
- Comments and docs: short, plain, in the style of the file. New text goes in the README section that already covers the subject.
- Lint: `uv run --frozen ruff check sheath tests examples` is clean at every commit.
- Full suite in parallel: run `SHEATH_TEST_PART=1/4` to `4/4` as four processes, each with its own log file.

## Review Focus

- An approval sent as an ordinary message rather than a `resume` entry (how an older CopilotKit client answers): the tool runs once. Task 1.
- The browser disconnects between the approval request and the answer: the approval still works on the next request. Task 1.
- A write grant whose path holds `:` or `,` (mount syntax), or was replaced by a symlink: the run is refused and nothing outside the workspace is mounted. Task 7.
- A write grant for a file or folder that does not exist yet: a script can create it, and an unused placeholder is not left behind. Task 7.
- An MCP server over HTTP that goes away mid-call: the model gets a tool error and the conversation still answers. Task 4.

---

### Task 1: AG-UI tool approvals survive between requests

**Files:**
- Modify: `sheath/agui.py` (`agui_event_stream`, new class `AguiWrapper`), `sheath/conversation.py` (`__init__`, `astream_agui`)
- Create: `tests/test_agui_approvals.py`
- Modify: the AG-UI section of `README.md`

**Interfaces:**
- Produces: `class AguiWrapper` in `sheath/agui.py` with `__init__(self, agent: Any) -> None` and `get(self, **agui_kwargs: Any) -> AgentFrameworkAgent`; `agui_event_stream(agent, bus, input_data, *, wrapper: AguiWrapper | None = None, **agui_kwargs)`.

Cause: `agui_event_stream` builds a new `AgentFrameworkAgent` per request; pending approvals live in its `_approval_state_store`.

- [ ] **Step 1: Write the failing tests.** Skip the file without the `agui` extra. Use `StubChatClient`, `tool_call` and `text` from `sheath.testing`, and a tool `delete_it(name: str)` with `@tool(approval_mode="always_require")` that appends to a list `ran`. Helpers: `ask(h, messages, thread="t1", resume=None, **kw) -> list[dict]` (events dumped by alias, without nulls), `interrupts(events)` (from the last `RUN_FINISHED`), `reply(interrupt, approved: bool)`. Tests and their assertions:

```python
def test_an_approved_tool_runs_once():             # ran == ["a"]; no RUN_ERROR; the final text arrives
def test_a_rejected_tool_does_not_run():           # ran == []; no RUN_ERROR; the final text arrives
def test_edited_arguments_reach_the_tool():        # approve with name changed to "b": ran == ["b"]
def test_the_same_reply_twice_runs_the_tool_once():  # ran == ["a"] after both
def test_a_reply_on_another_thread_is_refused():   # RUN_ERROR on "t2", ran == []; then on "t1": ran == ["a"]
def test_two_approvals_at_once():                  # two calls in one response, one approved, one rejected: ran == ["a"]
def test_an_approval_survives_changed_options():   # request 2 passes other agui kwargs (state_schema={...}): ran == ["a"]
def test_an_approval_sent_as_a_confirm_changes_result():  # reply as the client's tool result message for the emitted confirm_changes call, no resume: ran == ["a"]
def test_an_approval_survives_a_disconnect():      # request 1's stream is closed right after the approval request was delivered: ran == ["a"] after the reply
def test_a_closed_conversation_forgets_its_approvals():   # aclose_sessions(), then the reply: RUN_ERROR, ran == []
```

Take the wire format of each reply from the installed `agent_framework_ag_ui` source, not from memory; say in the report which functions define it. If the library does not support one of these replies at all (for example, edited arguments), show that from its source, test what it does instead (the tool must not run with arguments the user did not approve), and report it.

- [ ] **Step 2: Run them.** `uv run --frozen pytest tests/test_agui_approvals.py -v`. Expected: the approve tests fail with `RUN_ERROR` code `APPROVAL_RESUME_NOT_FOUND`.
- [ ] **Step 3: Implement `AguiWrapper`.** `get` returns the kept wrapper while the options are equal to the last ones. Otherwise it builds a new one and carries over the old one's `_approval_state_store`, if it has that attribute. The `RuntimeError` for a missing extra stays as it is, and importing `sheath.agui` must still not need the extra. `Conversation` creates one `AguiWrapper(self.agent)` and passes it on every turn. Without `wrapper=`, `agui_event_stream` behaves as today.
- [ ] **Step 4: If the `confirm_changes` test still fails,** check what `repair_tool_message_order` does to the unanswered tool call, and change it only as far as that needs. The existing repair tests must pass unchanged.
- [ ] **Step 5: Run** `uv run --frozen pytest tests/test_agui.py tests/test_agui_approvals.py tests/test_transcript_runs.py -v`. Expected: all pass. Then the full suite in four parts.
- [ ] **Step 6: Document.** Replace the sentence in `agui_event_stream`'s docstring that says approvals do not resume. In the README's AG-UI section: approvals work; they are kept in memory per conversation, so a restart, or closing the conversation (idle timeout included), loses them.
- [ ] **Step 7: Commit.** `fix: AG-UI tool approvals survive between requests`

### Task 2: The CopilotKit example, tested through the real CopilotKit runtime

**Files:**
- Modify: `examples/copilotkit/backend/mcp_server.py`, `examples/copilotkit/backend/server.py`, and any other file `git grep -n fastmcp` finds outside changelogs and old plans
- Create: `tests/test_copilotkit_example.py` (normal suite), `tests/integration/copilotkit/scripted_backend.py`, `tests/integration/copilotkit/run.mjs`, `tests/integration/copilotkit/run.sh`

**Interfaces:**
- Produces: `server.create_app(sheath: Sheath, tools: Callable[[], list]) -> FastAPI` in the example backend, with module-level `app` unchanged for `uvicorn`, but building the default OpenAI client only when first needed, so the module imports without a key. `run.sh locked|latest` exits 0 when every check passes and stops every process it started.

- [ ] **Step 1: Write the failing test** `test_the_example_mcp_server_starts_and_answers`: connect `MCPStdioTool` to `examples/copilotkit/backend/mcp_server.py`, run a stub agent that calls `sales_rows(region="EU")`, and assert one handle with 365 rows whose source is `tool:sales_rows`. Also `test_the_example_backend_streams_a_turn`: `create_app` with a `StubChatClient`, posted to in process (`httpx.ASGITransport`), returns SSE lines that hold the scripted text.
- [ ] **Step 2: Run.** Expected: the first fails because `mcp.server.fastmcp` does not exist in MCP 2.x (`MCPServer` from `mcp.server.mcpserver`, as in `tests/fixtures/mcp_progress_server.py`); the second because `create_app` does not exist.
- [ ] **Step 3: Fix the server, add `create_app`,** run the tests, expect PASS. Commit: `fix: the CopilotKit example runs on MCP 2.x`
- [ ] **Step 4: Write the scripted backend.** It uses the example's `create_app` with a scripted client that chooses its reply from the last user message, not from call order, so scenarios are independent. Port from `PORT`, 127.0.0.1 only, local sandbox. It has a tool `delete_report(name)` that needs approval and `GET /ran`, which returns the names it was called with; a tool that reports status; and a slow reply for the disconnect.
- [ ] **Step 5: Write `run.sh` and `run.mjs`.** `run.sh` copies `examples/copilotkit/frontend` to a temporary folder. `locked`: `npm ci`. `latest`: install the newest `@copilotkit/react-core`, `react-ui`, `runtime` and `@ag-ui/client`. Then `next build` and `next start` with `SHEATH_AGENT_URL` set to the backend, on free ports, so the example's real `route.ts` is what is tested. `run.mjs` talks to `/api/copilotkit` with the CopilotKit or AG-UI client library from that install, not with hand-written requests, and checks:
  1. streaming: at least two text deltas, joined to the scripted text, then `RUN_FINISHED`;
  2. a second turn on the same thread sees the first;
  3. a frontend tool declared by the client is called, its result sent, and the final text arrives;
  4. an approval: approve runs the tool once and reject does not, both read from `/ran`;
  5. a `sheath.status` custom event arrives;
  6. a client that disconnects mid-stream: the same thread answers another request within 10 s.
  Each check prints one line, `ok` or `FAIL` with what it got.
- [ ] **Step 6: Run both.** `bash tests/integration/copilotkit/run.sh locked` and `... latest`. Expected: 6 `ok` lines each, exit 0. If `latest` needs a different route or option, change the example so that both work; if that can't be done, move the example's locked version up to the newest and say so. A sheath fault found here gets a failing Python test first.
- [ ] **Step 7: Show it can fail.** Undo Task 1's wrapper reuse for one run: check 4 must report `FAIL`. Restore it.
- [ ] **Step 8: Commit.** `test: drive the CopilotKit example end to end`

### Task 3: Approvals in the example chat, and a browser check for releases

**Files:**
- Modify: `examples/copilotkit/backend/server.py`, `examples/copilotkit/frontend/app/` (`providers.tsx` or `page.tsx`, and a new component if needed), `examples/copilotkit/README.md`
- Create: `tests/integration/copilotkit/browser.mjs`, `tests/integration/copilotkit/browser.sh`

**Interfaces:**
- Consumes: `create_app`, `run.sh`'s way of starting the backend and frontend (share it, don't copy it).
- Produces: `browser.sh scripted|live`. `live` uses the real model and costs money.

- [ ] **Step 1:** Add to the example backend a harmless tool that needs approval, `save_note(text)`, which appends to a file in the example's session folder.
- [ ] **Step 2: Write `browser.mjs`** with Playwright (pinned in `tests/integration/copilotkit/package.json`; browser installed by the script, not by the example). It opens the page, sends a message that leads to `save_note`, waits for a visible Approve button, clicks it, and asserts the tool ran once and an answer appears. A second message is rejected and the tool does not run. In `live` it also asks "What was total EU revenue in 2025, excluding invalid rows?" and compares the number in the answer with the one computed from `mcp_server.sales_rows`, within 0.5%.
- [ ] **Step 3: Run `browser.sh scripted`.** Expected: it fails, waiting for the Approve button, unless CopilotKit supplies one. If it does, skip Step 4 and say so.
- [ ] **Step 4: Add a small approval prompt** to the example with CopilotKit's own human-in-the-loop hook: tool name, arguments, Approve and Reject. It must work with the locked version and the latest.
- [ ] **Step 5: Run `browser.sh scripted`** and `run.sh locked`. Expected: pass. Don't run `live`; the controller does, at the end.
- [ ] **Step 6: Commit.** `feat: the CopilotKit example asks before running a tool`

### Task 4: MCP over HTTP, and servers that misbehave

**Files:**
- Create: `tests/fixtures/mcp_http_server.py`, `tests/test_mcp_http.py`

**Interfaces:**
- Produces: `running_http_server(**env)`, a context manager in `tests/test_mcp_http.py` that starts the fixture as a child process on a free 127.0.0.1 port, waits until it answers and always stops it, yielding an object with `.url`, `.kill()` and `.requests()` (the headers seen).

The fixture is an `MCPServer` over streamable HTTP. Tools: `whoami()` (a per-session id), `big(n)`, `slow(seconds)`, `boom()` (raises), `die()` (exits the process mid-call), `count(n)` (progress). With `REQUIRE_TOKEN` set, a request without `Authorization: Bearer <token>` gets 401.

- [ ] **Step 1: Write the tests.** All go through `Sheath` with a stub model, and use MAF's `MCPStreamableHTTPTool`:

```python
def test_a_large_result_over_http_becomes_a_handle():
def test_progress_over_http_reaches_on_status():        # last event current == total == 3
def test_a_tool_error_reaches_the_model_and_the_run_goes_on():   # the final text arrives, error is None
def test_auth_headers_are_sent():                       # with the token: works
def test_a_refused_token_names_the_server_not_the_token():   # wrong token: the error names the server and does not contain the token
def test_a_server_that_dies_mid_call_is_a_tool_error():  # the final text arrives, within 20 s
def test_a_slow_server_times_out():                     # request_timeout=1, slow(30): a tool error, within 10 s
def test_two_conversations_at_once_do_not_share_a_session():   # gather two aopen()s with a tool factory: different ids; closing one leaves the other working
def test_a_profile_loads_an_http_server():              # [mcp.x] url and headers with an env secret, through Sheath.from_profile: tool works, the secret is in no transcript
```

- [ ] **Step 2: Run them.** `uv run --frozen pytest tests/test_mcp_http.py -v`. Most should pass at once, since they test what exists; prove each can fail. A failure that shows a sheath fault is fixed in sheath here, one commit per fault. A failure that is the framework's is pinned in the test as it is and listed in the report with its effect on users.
- [ ] **Step 3: Check time and leftovers.** The file takes under 60 s and leaves no child process.
- [ ] **Step 4: Commit.** `test: MCP servers over HTTP, and ones that fail`

### Task 5: The official MCP test server

**Files:**
- Create: `tests/integration/mcp/package.json` and `package-lock.json` (`@modelcontextprotocol/server-everything` at the exact newest version), `tests/integration/__init__.py`, `tests/integration/require.py`, `tests/test_mcp_everything.py`

**Interfaces:**
- Produces: `require.integration(name: str, ready: bool, how: str) -> None`: does nothing if `ready`; otherwise fails the test when `SHEATH_REQUIRE_INTEGRATION=1`, and skips it with `how` when not. A CI job sets that variable, so a missing server can never pass as a skip.

- [ ] **Step 1: Test `require.integration`** for its three outcomes; watch it fail; write it.
- [ ] **Step 2: Write the server tests,** each run over stdio and over streamable HTTP (parametrized; the HTTP server is a child process on a free loopback port): `echo` text; the structured-content tool gives the model the structured value; the image tool does not break the run and its bytes don't reach the model as text; a result over a small `spill_threshold_bytes` becomes a handle; a call with invalid arguments is a tool error and the run goes on; the long-running tool reports progress to `on_status`. Read tool names and arguments from the installed server's own list, not from memory. Installed means `tests/integration/mcp/node_modules` exists (`npm ci --ignore-scripts` there).
- [ ] **Step 3: Run** with the server installed and `SHEATH_REQUIRE_INTEGRATION=1`: all pass. Without `node_modules`: skipped without the variable, failed with it. Faults are handled as in Task 4 Step 2.
- [ ] **Step 4:** Make sure `node_modules` under `tests/integration` is git-ignored and that the sdist and wheel contain nothing from it.
- [ ] **Step 5: Commit.** `test: run against the official MCP test server`

### Task 6: Parquet reader and network-check gaps

**Files:**
- Modify: `sheath/parquet_worker.py` (`_package_files`), `tests/test_parquet_worker.py`, `tests/conftest.py` (`_no_real_http`)
- Create: `tests/test_network_guard.py`, `scripts/test-newest.sh`

- [ ] **Step 1: Write failing Parquet tests.**

```python
def test_a_workspace_with_the_python_program_is_refused():      # a fake sys.executable (monkeypatched) in the workspace
def test_a_workspace_with_a_link_on_the_way_to_python_is_refused():  # exe -> workspace/python -> real: any hop in the workspace
def test_a_workspace_with_pythons_real_location_is_refused():
def test_a_hard_link_to_a_package_file_is_refused():    # os.link of a file of a stand-in package folder into the workspace
def test_hard_linked_packages_elsewhere_are_accepted():
def test_a_workspace_beside_python_is_accepted():
```

Each refusal is `ParquetWorkerUnavailableError` with the existing wording ("scripts in the workspace can change the installed Python", or the package's name).

- [ ] **Step 2: Implement.** For the program: follow `sys.executable` link by link and refuse if any hop's folder is in the workspace, using `_within`. For hard links: compare `(st_dev, st_ino)` of workspace files that have more than one link with those of all files of the reader's packages and `parquet_worker.py`. The package set may be kept for the process, whatever each file's link count, since a link can be added later. Skip the walk of the workspace when it is on another device. The walk never follows a symlink.
- [ ] **Step 3: Measure** a reader start with a 20,000-file workspace before and after, and put both numbers in the report. If it adds more than 0.3 s, say so prominently.
- [ ] **Step 4: Run** `tests/test_parquet_worker.py`: pass. Commit: `fix: the Parquet reader refuses a workspace that holds Python or its packages' files`
- [ ] **Step 5: Write the failing network tests.** For each of `httpx` and `httpx2` that is installed, sync and async: a request to `http://192.0.2.1/` raises `AssertionError` matching "real HTTP request", and one to a loopback server passes. To see `httpx2` fail first, run them in a temporary environment that has it (`uv run --isolated --with httpx2 ...`, or the script of Step 7).
- [ ] **Step 6: Extend `_no_real_http`** to every one of the two that is installed. Expected: pass in both environments.
- [ ] **Step 7: Write `scripts/test-newest.sh`.** It runs the suite with the newest versions that `pyproject.toml` allows, in an environment of its own, leaving `.venv` and `uv.lock` untouched, prints the versions of openai, httpx, httpx2, pandas, pyarrow, mcp, agent-framework-core and agent-framework-ag-ui, and passes its arguments and `SHEATH_TEST_PART` to pytest. Run it in four parts. Fix what fails.
- [ ] **Step 8: Commit.** `test: block real requests through httpx2 too, and test the newest packages`

### Task 7: `run_python` keeps to a sub-agent's folder

**Files:**
- Modify: `sheath/delegation.py`, `sheath/sandbox.py` (`_RunContext`, `_run_script`), `sheath/sandbox_container.py` (`_build_run_argv`), `sheath/workspace.py`, `README.md` (the "Known issue: `run_python` is not confined" paragraph)
- Test: `tests/test_sandbox_container.py` (arguments), `tests/test_container_live.py` (real containers), `tests/test_sandbox.py`

**Interfaces:**
- Produces: `delegation.write_scope() -> tuple[str, ...] | None`: `None` when the current agent may write anywhere (the top agent, no agent, or a `"."` grant), else its folder and grants, workspace-relative, sorted, without paths inside another one. `_RunContext.writable: tuple[str, ...] | None = None`. `workspace.prepare_writable(root: Path, scope: tuple[str, ...])`, a context manager yielding the paths to mount.

- [ ] **Step 1: Write failing tests of the arguments.** With `writable=None` the arguments are exactly today's. With `("agents/a", "outputs/r.csv")`: `/workspace` is `:ro`, the four protected folders `:ro`, those two paths `:rw` and after the workspace mount, `HOME=/tmp`, working directory still `/workspace`.
- [ ] **Step 2: Write failing tests of `prepare_writable`.**
  - A missing folder is made. A missing grant whose last part has a suffix becomes an empty file, any other an empty folder. After the run, one that it made and that is still empty is removed, along with parent folders it made that are empty. The agent's own folder stays.
  - It raises `ValueError`, before anything is mounted, for a path with `:`, `,`, a quote or a control character; for one where any part under the root is a symlink; and for one that is neither a regular file nor a folder.
  - A path in a protected folder is left out: the file tools refuse it too.
- [ ] **Step 3: Write failing live-container tests,** running `run_python` as a sub-agent (set `CURRENT_RUN` as the existing delegation tests do): writing in its folder and in a file grant and a folder grant works; writing to the workspace root, `outputs/`, another agent's folder, or over an existing file elsewhere fails with a read-only error; reading all of them works; `save()`, `emit()` and `publish()` work; `os.rename`, a symlink and a hard link from its own folder cannot change a file outside it; the top agent still writes anywhere; two sub-agents one after the other each get only their own.
- [ ] **Step 4: Implement.** `_run_script` reads `delegation.write_scope()` (import inside the function) with the sandbox lock held. A `ValueError` from `prepare_writable` is the tool's error, as for a script path outside the root. The local sandbox ignores `writable`.
- [ ] **Step 5: Run** the three files, `tests/test_subagents*.py`, `tests/test_spawn*.py` and `tests/test_delegation*.py`, then the full suite in four parts. Expected: pass; no container left.
- [ ] **Step 6: Document.** The README paragraph becomes: enforced with the container sandbox; not with `local`, which can't, so withhold the `code` bundle there; a granted single file can be written in place but not replaced by a rename; hard links made earlier are not followed up. Say the same in the `SubagentSpec.write_to` comment only if it fits on its line.
- [ ] **Step 7: Commit.** `feat: run_python writes only where the sub-agent may`

### Task 8: Real-model checks of declared sub-agents

**Files:**
- Modify: `tests/test_subagents_live.py`

- [ ] **Step 1: Write five tests** gated by `SHEATH_LIVE=1` like the one there, with `SheathConfig()`'s default model and small tasks, each asserting on facts, not wording:
  1. two roles working in parallel: both reports' numbers are in the answer, and the two tasks overlapped in time (from status events);
  2. a role whose tool always raises: the run ends without `Result.error` and the answer doesn't state a made-up value;
  3. a role that exceeds its time limit (`subagent_timeout_s` or the config's actual name): the parent is told and answers within a bound;
  4. `continue_task`: a second question on the same task uses a fact given only in the first;
  5. a role with its own MCP server (`tests/fixtures/mcp_deferred_server.py`, tool `big`): the result reaches the parent as a handle.
- [ ] **Step 2: Prove the setup without cost:** each scenario first runs with a scripted client in the same helper (kept as normal tests where they add coverage). Skipped without `SHEATH_LIVE`.
- [ ] **Step 3: Run the five once with `SHEATH_LIVE=1`** (this file only; allowed, needs the key in `.env`). Report each result, and rerun a failed one at most twice. A failure is reported with what the model did, not hidden by loosening the test.
- [ ] **Step 4: Review `SubagentSpec`** and the `subagent_*` settings of `SheathConfig` for names or defaults that would be regretted once stable. Put the list in the report; change nothing.
- [ ] **Step 5: Commit.** `test: declared sub-agents with a real model`

### Task 9: The release rule, and documentation

**Files:**
- Modify: `.github/workflows/tests.yml`, `README.md`, `docs/ROADMAP.md`, `CHANGELOG.md`
- Create: `docs/RELEASING.md`, `docs/superpowers/plans/2026-12-28-core-integrations.md` (a copy of this plan)

- [ ] **Step 1: Add three jobs to `tests.yml`,** beside `test`, so `publish.yml` (which calls it) waits for them: `copilotkit` (matrix `locked`, `latest`: `run.sh`), `mcp` (`npm ci --ignore-scripts`, then `tests/test_mcp_everything.py` with `SHEATH_REQUIRE_INTEGRATION=1`) and `newest` (`scripts/test-newest.sh`, four parts, Python 3.13). `fail-fast: false`, `permissions` unchanged, a `timeout-minutes` on each. No secrets.
- [ ] **Step 2: Check them locally:** the YAML parses, every path and script named exists, and each job's commands run here as written.
- [ ] **Step 3: Write `docs/RELEASING.md`,** one page: what CI covers; what must be run by hand (`SHEATH_LIVE=1`, `SHEATH_LIVE_AGUI=1`, `SHEATH_LIVE_DOCLING=1`, `browser.sh live`), with commands and that they cost money; that the results go in the release notes; and that anything not tested is raised before publishing.
- [ ] **Step 4: Update the rest.** Changelog: an "Unreleased" entry covering Tasks 1 to 7 as users see them; the sub-agent confinement is a **Behavior change**. Roadmap: remove what is now done, and record that declared sub-agents are still experimental, with the reasons that remain. README: remove statements that are no longer true, such as approvals not resuming (`git grep -n -i 'approval' README.md docs/ROADMAP.md`). Don't change the version.
- [ ] **Step 5: Commit.** `ci: test the core integrations before every release`

## After the tasks (controller)

- Full suite in four parts, `run.sh locked` and `latest`, the paid live tests, `browser.sh live`, then one whole-branch review.
- Recommend whether declared sub-agents lose the "experimental" label, from Tasks 7 and 8. The user decides.
- Stop before any push, merge or publish.
