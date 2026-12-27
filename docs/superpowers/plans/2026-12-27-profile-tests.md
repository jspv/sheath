# Profile Tests Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A profile carries its own test cases (`tests/<name>.toml`), and `sheath test <dir>` (or `sheath.test_profile(...)`) runs them against the real model and tools, checking deterministic outcomes, so a customizer, a coding agent or CI can tell whether a profile still does its job.

**Architecture:** A new `sheath/profile_tests.py` holds three things. Case files are read with the same key-table forms as `sheath.toml` (`profile_tables.Table`/`Key`, `Problem`, `ProfileError`), so errors name the file, the key and the fix. The checks are pure functions over a `RunRecord`. The runner opens one conversation per case, stages the inputs, asks, records the tool calls, and keeps the workspace. `cli.py` gains `sheath test`, and the guide, `AGENTS.md` and the example gain the test loop.

**Tech Stack:** Python 3.12+, Microsoft Agent Framework 1.29 (`FunctionMiddleware`), `tomllib`, the existing profile loader and lock.

**Spec:** `docs/superpowers/specs/2026-12-26-agent-profiles-design.md`, "Piece 4: profile tests and the coding-agent guide".

## Global Constraints

- Case file: `tests/<name>.toml` in the profile, one case per file. The case name is the file stem.
- Keys: `task` (required, non-empty string), `inputs` (array of paths inside the profile folder, default `[]`), `timeout_s` (positive number, default 600), and `[[check]]` (an array of tables, at least one).
- Each check has exactly one of these keys: `answer_contains`, `answer_not_contains`, `answer_matches` (a Python regex, `re.search`), `tool_called`, `tool_not_called`, `file_exists` (a path under the run's workspace), `handle_kind` (one of `json`, `text`, `dataframe`, `binary`; at least one handle of that kind was produced).
- Unknown keys and unknown check types are errors.
- A case has no `[behaviors]` or model of its own. A case tests the profile as pinned; `--model` is the way to compare models.
- Checks are deterministic only: no model grading.
- `sheath test <dir> [case ...]`:
  - Flags: `--model NAME` overrides the top agent's model for the run; `-j N` runs cases in parallel; `--json` prints a machine-readable report to stdout instead of the text report.
  - Exit codes: 0 when all cases pass, 1 on a failed check, 2 on a run error. **2 wins over 1.**
  - Python: `sheath.test_profile(...)`.
- The text report gives, per case: pass/fail per check, the final answer, the tools used, the drift report (if any), and the kept workspace path.
- Running tests runs the profile for real: tools are imported, MCP servers are started, and side effects happen. The guide says so, and says to point side-effecting tools at test systems through `{ env = ... }` references.
- Inputs and `file_exists` paths are refused at load if they leave their folder. Inputs must stay inside the profile folder and `file_exists` inside the workspace, checked lexically and after resolving symlinks, the way the profile loader refuses paths.
- A case never changes what is sent to the model beyond the task and its staged inputs. The runner's own tool-call recording is not a host addition: it is not named on the lock check's `not locked` line.
- No new runtime dependency. Tracked files never name a vendor's coding agent.
- TDD for every unit. Use `uv run --frozen` always, and never commit `uv.lock` changes. In scripts, use `command rm -f` and `command cp -f`.
- Tests make no network calls (`tests/conftest.py` blocks non-loopback HTTP). Live tests run only under `SHEATH_LIVE=1`.

## Review Focus

1. **pytest collects the public function.** A host test module that does `from sheath import test_profile` must not have pytest collect it as a test. Set `__test__ = False` on `test_profile` and on every exported class whose name starts with `Test`, or name the classes so they don't. Pin it with a test that runs pytest on a module importing it (Task 2).
2. **One case's failure doesn't end the run.** A case that times out or raises gives a run error for that case only. The other cases still run (with or without `-j`), its workspace is still reported, and the exit code is 2 (Task 2).
3. **Hostile or mistaken paths.** `inputs = ["../x"]`, an input that is a symlink out of the folder, and `file_exists = "../../etc/passwd"` are load-time errors naming the file and key, not run-time surprises (Task 1).
4. **Bad regexes are caught at load.** `answer_matches = "("` is a load-time error naming the key, not a crash mid-run (Task 1).
5. **A drift warning is reported, not failed.** Drift against `sheath.lock`, including the expected model drift under `--model`, appears in the case report and never fails a check or changes the exit code. `--model` says in the report that the model was overridden (Task 2).

---

### Task 1: Case files and checks

**Files:**
- Create: `sheath/profile_tests.py`, `tests/test_profile_tests.py`
- Modify: `sheath/profile_schema.py` (expose the case schema), `sheath/cli.py` (`sheath schema --test`), `tests/test_profile_schema.py`

**Interfaces:**
- Produces:
  - `load_cases(profile_root: Path, names: Sequence[str] | None = None) -> tuple[Case, ...]`. It reads `tests/*.toml` sorted by name and raises `ProfileError` with every problem. An unknown name in `names` is a problem whose fix lists the known names. No `tests/` folder gives `()`.
  - `Case(name: str, file: str, task: str, inputs: tuple[Path, ...], timeout_s: float, checks: tuple[Check, ...])`
  - `Check(kind: str, value: str)`
  - `RunRecord(final_text: str, tools_used: tuple[tuple[str | None, str], ...], handle_kinds: tuple[str, ...], workspace: Path | None, error: str | None)`. A `tools_used` entry is `(agent, tool)`, where agent `None` is the top agent.
  - `evaluate(check: Check, run: RunRecord) -> CheckResult`, with `CheckResult(check: Check, passed: bool, detail: str)`.
  - `case_schema() -> dict`, the JSON Schema for a case file, generated from the same `Table`.

- [ ] **Step 1: Write the failing tests** in `tests/test_profile_tests.py`:
  - `test_loads_a_case`: the spec sample (with a fixture file in the profile) loads to `Case(name="eu-revenue", task=..., timeout_s=600, checks=(...4 checks...))`, and inputs resolve inside the folder.
  - `test_defaults`: a case with only `task` and one check gets `inputs == ()` and `timeout_s == 600`.
  - `test_every_problem_is_reported` collects several problems in one error, each a `Problem` with `file == "tests/x.toml"` and a key:
    - a missing `task`;
    - no `[[check]]`;
    - an unknown top-level key;
    - an unknown check type;
    - a check with two kinds;
    - a non-positive `timeout_s`.
  - `test_unknown_check_type_names_the_valid_ones`: the fix lists the seven kinds.
  - `test_bad_regex_is_a_load_error`: `answer_matches = "("` is reported on key `check[0].answer_matches`.
  - `test_input_outside_the_folder_is_refused`: `"../x"`, an absolute path, and a symlink pointing outside are each a problem, and the file is not read.
  - `test_missing_input_is_an_error`.
  - `test_file_exists_outside_the_workspace_is_refused`: `"../x"` and an absolute path.
  - `test_handle_kind_must_be_known`.
  - `test_select_cases_by_name` and `test_unknown_case_name_lists_the_known_ones`.
  - `test_no_tests_folder_is_no_cases`.
  - One `evaluate` test per kind, both pass and fail. Each `detail` names what was looked for and, on failure, what was found:
    - `answer_contains`: a plain substring, case-sensitive.
    - `tool_called` matches the top agent or any role, and the detail names the agent.
    - `file_exists` is checked under `run.workspace`.
    - `handle_kind` passes when at least one handle of that kind exists.
  - `test_evaluate_with_no_workspace_fails_file_exists`.
  - In `tests/test_profile_schema.py`: `test_case_schema_agrees_with_the_loader`, the same agreement test the profile schema has.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_profile_tests.py tests/test_profile_schema.py -q` and expect the new tests to fail.
- [ ] **Step 3: Implement** `sheath/profile_tests.py`.
  - Load with `tomllib`.
  - Build the `CASE_DOCUMENT` `Table` with `profile_tables` forms and check it with `check_document`.
  - Resolve paths with the profile loader's own refusal helper. Reuse it; don't copy it.
  - Add `case_schema()` to `profile_schema.py`, and `--test` to `sheath schema`.
- [ ] **Step 4: Run** the tests and expect them to pass. Then run `uv run --frozen ruff check .`.
- [ ] **Step 5: Commit** with the message `feat(tests): profile test cases and deterministic checks`.

### Task 2: The runner and `test_profile`

**Files:**
- Modify: `sheath/profile_tests.py`, `sheath/__init__.py` (export), `sheath/api.py` (only if a private hook is needed for the recorder)
- Test: `tests/test_profile_tests_run.py`

**Interfaces:**
- Consumes: Task 1's `load_cases`, `evaluate`, `RunRecord`, `CheckResult`; `Sheath.from_profile`, `Sheath.aopen`, `Conversation.aadd_input`/`add_input`, `Conversation.aask`, and `keep`.
- Produces:
  - `test_profile(path: str | os.PathLike | Profile, cases: Sequence[str] | None = None, *, model: str | None = None, jobs: int = 1, root_dir: str | os.PathLike | None = None, on_status: Callable[[StatusEvent], None] | None = None, **sheath_kwargs) -> ProfileTestReport`. It is sync; `atest_profile` is the async twin. `__test__ = False` is set on both.
  - `ProfileTestReport(profile: str, model_override: str | None, cases: tuple[CaseResult, ...])`. It has a property `exit_code` (0, 1 or 2, with 2 winning), a `format() -> str` text report, and a `to_json() -> dict`.
  - `CaseResult(name: str, passed: bool, checks: tuple[CheckResult, ...], final_text: str, tools_used: tuple[tuple[str | None, str], ...], drift: str | None, workspace: Path | None, error: str | None, seconds: float)`. `passed` is false when `error` is set.

- [ ] **Step 1: Write the failing tests.** Use `StubChatClient`/`RecordingChatClient` from `sheath.testing`, passed as `client=` through `**sheath_kwargs`, and the local sandbox as other profile tests do.
  - `test_a_passing_case`: a scripted run calls a tool, then answers. Each check passes, `exit_code == 0`, `tools_used` includes `(None, "<tool>")`, and the workspace exists after the run.
  - `test_inputs_are_staged`: the model's first request mentions the staged input, and `read_file` on it works. An input's `input_id` and `name` come from its file name.
  - `test_a_failed_check_gives_exit_1`, and `test_a_run_error_gives_exit_2_and_other_cases_still_run`: one case's client raises; the next case passes; the exit code is 2.
  - `test_timeout_is_a_run_error`: a 0.1 s timeout on a slow stub gives an error naming the timeout, its workspace is reported, and the exit code is 2.
  - `test_role_tool_calls_are_recorded`: a role's tool call shows as `("<role>", "<tool>")`.
  - `test_drift_is_reported_not_failed`: a profile edited after `sheath lock` gives `drift` text starting with the lock check's drift header; all checks still pass; exit 0.
  - `test_the_recorder_is_not_a_host_addition`: the `drift`/notices text has no `not locked: agent_kwargs` (or similar) caused by the runner.
  - `test_model_override`: `model="m2"`.
    - The top agent's requests go to model `m2`.
    - The report's `model_override == "m2"` and `format()` says so.
    - Model drift appears in `drift` and does not fail anything.
  - `test_jobs_run_in_parallel`: with `jobs=2` and two cases whose stubs wait on each other, both finish, and the results come back in case-name order.
  - `test_pytest_does_not_collect_test_profile`: write a temp test module with `from sheath import test_profile, atest_profile` and one trivial test. Run `pytest` on it in a subprocess, and assert exactly 1 test was collected.
  - `test_format_and_json`. The text report has a line per check with pass/fail, the answer, the tools, the drift and the workspace. `to_json()` round-trips through `json.dumps` and carries the same fields.
- [ ] **Step 2: Run** `uv run --frozen pytest tests/test_profile_tests_run.py -q` and expect failures.
- [ ] **Step 3: Implement the runner.**
  - Each case runs in its own conversation, opened with `keep=True`.
  - A semaphore of `jobs` bounds the parallel cases.
  - `asyncio.wait_for(timeout_s)` around the ask.
  - A `FunctionMiddleware` records `(agent, tool)` on the top agent and, through `subagent_middleware`, on each role. Wrap any host-given `subagent_middleware` instead of replacing it.
  - Wire the recorder so the lock check does not name it on the `not locked` line. If that needs a private keyword on `from_profile`/`aopen`, add one with a leading underscore, as `_lock_check` and `_lock_folder` are.
  - Collect drift from the conversation's `tool="sheath"` lock status events.
  - Apply `--model` with `dataclasses.replace(profile, model=dataclasses.replace(profile.model, name=model))`. It covers the top agent only; roles keep their own model. The docstring says so.
- [ ] **Step 4: Run** the tests, then the full suite (`rtk bypass uv run --frozen pytest -p no:warnings -o addopts="" -q 2>&1 | tail -3`) and ruff.
- [ ] **Step 5: Commit** with the message `feat(tests): test_profile runs a profile's cases`.

### Task 3: `sheath test`

**Files:**
- Modify: `sheath/cli.py`
- Test: `tests/test_cli_test.py`

**Interfaces:**
- Consumes: Task 2's `test_profile`, `ProfileTestReport`.
- Produces: `sheath test <dir> [case ...] [--model NAME] [-j N] [--json] [-v] [--root DIR]`.

- [ ] **Step 1: Write the failing tests.** The CLI tests inject a stub client the way `tests/test_cli_profiles.py` does.
  - `test_cli_test_passes`: exit 0, and stdout holds `PASS <case>` lines plus a summary `N passed, 0 failed, 0 errors`.
  - `test_cli_test_failed_check_exit_1`, and `test_cli_test_run_error_exit_2`.
  - `test_cli_test_selects_cases`; an unknown case gives `error:` lines naming the known cases, with exit 1.
  - `test_cli_test_bad_case_file`: a case-file `ProfileError` prints as `error:` lines with the fix, exit 1, and no traceback.
  - `test_cli_test_json`: stdout is a single JSON document equal to `to_json()`, with no other stdout lines. Notices and drift go to stderr or into the JSON, never mixed into stdout.
  - `test_cli_test_no_cases`: with no `tests/` folder, exit 1 and a message saying how to add one (`tests/<name>.toml`, with a pointer to the guide section).
  - `test_cli_test_prints_drift_once`: drift appears once per case in the report, not again from the warnings machinery.
- [ ] **Step 2: Run** the tests and expect failures.
- [ ] **Step 3: Implement `_cmd_test`** to the same patterns as `_cmd_run`:
  - profile notices go to stderr;
  - `SheathDriftWarning` is silenced, because the report carries the drift;
  - build-time `ValueError`/`TypeError` print as `error:` lines;
  - `-v` gives a live status printer on stderr.
- [ ] **Step 4: Run** the tests, the full suite, and ruff.
- [ ] **Step 5: Commit** with the message `feat(cli): sheath test`.

### Task 4: The guide, the example's tests, and a live test

**Files:**
- Create:
  - `examples/profiles/csv-analyst/tests/<case>.toml`: one or two cases whose answers are fixed by the fixture data;
  - `examples/profiles/csv-analyst/fixtures/<data>.csv`, small;
  - `tests/test_profile_tests_examples.py`;
  - `tests/test_profile_tests_live.py`.
- Modify:
  - `docs/customizing.md`: section 11's "Still coming: profile tests" becomes a new section 12, "Testing a profile: sheath test". Section 10 also changes.
  - `sheath/templates/profile/AGENTS.md` and the example's `AGENTS.md` (kept identical);
  - the template: add `tests/example.toml` with one commented case if `sheath init` copies a tests folder; else document creating one;
  - `README.md`, `CHANGELOG.md` (Unreleased), `docs/ROADMAP.md`.

What the guide must cover:
- **The case format**, with each check kind and an example of each.
- **Running the cases:** `sheath test`, its flags, its exit codes, and `--json` for coding agents and CI.
- **The loop:** edit, `sheath validate`, `sheath test`, read the report, iterate, then `sheath lock --diff` for the human, then `sheath lock`.
- **A plain warning** that tests run the profile for real, with the advice to point side-effecting tools at test systems through `{ env }` references.
- **`--model`** for comparing models, covering the top agent only.
- **Drift:** a drift warning in a test report means the profile no longer matches its lock.
- **CI:** `sheath lock --check --static` on every change, and `sheath test` where the model key and MCP servers are available, since it spends money.

Section 10 (moving a coding-agent session) gains the step "make the session's outcome the first test case". Check that sections 9 and 10 still cover every hazard and step the spec lists for piece 4, and add any that are missing.

The template `AGENTS.md` loop gains `sheath test` between validate and lock.

- [ ] **Step 1: Write the failing tests:**
  - `test_example_cases_load`: `load_cases(example)` gives the expected names.
  - `test_example_lock_unaffected_by_tests_folder`: `check_profile(example, static=True).has_drift is False` after adding `tests/` and `fixtures/`. A test case or a fixture is not part of the agent. If they do drift, exclude `tests/` and `fixtures/` from the lock's capture and say so in the guide.
  - `test_guide_mentions_sheath_test`: the guide mentions `sheath test`, `--json`, `--model`, `-j`, `test_profile`, and every check kind.
  - `test_template_and_example_agents_md_identical`, if not already covered.
  - `test_docs_name_no_vendor`.
  - `tests/test_profile_tests_live.py`, which runs only with `SHEATH_LIVE=1` and the local sandbox: `test_profile(copy_of_example).exit_code == 0`.
- [ ] **Step 2: Run** the tests and expect failures.
- [ ] **Step 3: Write** the cases, the fixture, and the docs. Make the example's expected answers exact values computed from the fixture, and state in the case how they were computed.
- [ ] **Step 4: Run** the full suite, ruff, the vendor grep (`git grep -n -i -E 'cl[a]ude|\bC[C]\b' -- . ':!uv.lock' ':!.gitignore'`) and the debris check (`find sheath tests -name '*.bak' -o -name '*.orig'`). Run the live test once with `SHEATH_LIVE=1 uv run --frozen pytest tests/test_profile_tests_live.py -q`; it spends a little on the model.
- [ ] **Step 5: Commit** with the message `docs: testing a profile with sheath test`.
