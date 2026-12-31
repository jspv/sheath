# Working on this sheath profile

This folder defines one sheath agent. It is meant to be edited by a person or a coding agent.

## Files

- `sheath.toml`: the profile (model, bundles, limits, tools, MCP servers). Unknown keys are errors.
- `instructions.md`: the domain prompt added to the built-in instructions.
- `sheath.schema.json`: JSON Schema for editor completion (`sheath schema` regenerates it).
- `instructions/<fragment>.md`: replaces a built-in prompt fragment; an empty file blanks it.
  `instructions/<fragment>.append.md` adds a paragraph after it. Export the defaults with
  `sheath init <dir> --export-instructions` (into a fresh folder) to see the fragment names.
  To read the defaults from an existing profile, export into a scratch folder
  (`sheath init /tmp/scratch --export-instructions`) and copy only the files you mean to
  change; `--export-instructions` refuses a non-empty folder.
- `agents/*.toml`: role files for sub-agents (`prompt = "..."` names the role's prompt file).
- `tools/`: Python tools named in `[tools] python`.
- `tests/<name>.toml`: test cases that `sheath test` runs, one per file: a `task`, optional
  `inputs` (files in this folder, such as `fixtures/data.csv`), an optional `timeout_s`, and one
  or more `[[check]]` tables, each with one check (`answer_contains`, `answer_not_contains`,
  `answer_matches`, `tool_called`, `tool_not_called`, `file_exists`, `handle_kind`). For
  example:

  ```toml
  task = "What is the total of the revenue column?"
  inputs = ["fixtures/data.csv"]

  [[check]]
  answer_matches = '\b1,?250\b'   # computed from fixtures/data.csv; say how in a comment
  ```

  `sheath init` writes no `tests/` folder; write the first case from a task whose answer you
  have checked. Tests and fixtures are not part of the agent, so they are not drift.
- `sheath.lock`: what this folder turns into (versions, configuration, full instructions, tool
  schemas, code digests). Written by `sheath lock`; never edit it by hand. Commit it with the
  change that it accepts.
- `.sheath/`: runtime state (run workspaces, handle manifests). Unless you pass
  `--root`, `sheath run` keeps its workspace in `.sheath/runs/run-XXXXXXXX` under the current
  directory (not this folder) and prints the path as `[session: ...]`; `sheath test` keeps
  each case's in `.sheath/sessions/test-<case>-XXXXXXXX` and prints it as `workspace:`. This
  folder's `.gitignore` covers it only when you run from inside the folder (`sheath run .`,
  `sheath test .`); otherwise add `.sheath/` to the `.gitignore` of the directory you run from.

## The loop

1. Edit a file.
2. `sheath validate <dir>` until it prints `ok`. It is offline only: it never imports `tools/`
   code, starts MCP servers or contacts the model, so `ok` does not mean tools load or the
   endpoint works. Only `sheath test` or `sheath run` shows that.
3. `sheath test <dir>` runs every case in `tests/` (`sheath test <dir> <case>` runs one;
   `--json` prints one JSON document for you to read). It exits 0 when every case passes, 1 on a
   failed check, 2 on a run error. With no cases yet, use `sheath run <dir> "<task>"` and write
   the first case. Both call the real model (it costs money) and run the profile for real: its
   tools run and their side effects happen, so point side-effecting tools at test systems
   through `{ env = "NAME" }` references. They need the model's key, `OPENAI_API_KEY` (or the
   variable `[model] api_key` names), in the environment or in `./.env`, and a
   container runtime unless the profile opts into the local sandbox (which adds a notice).
   Once the folder has a `sheath.lock`, a run whose profile differs from it reports drift
   (`lock:` in the test report); while you are editing, that is expected, and it never fails a
   case.
4. Read the report: each failed check, the answer, the tools used and the kept workspace.
5. Iterate until every case passes. Never loosen a check to make it pass; if the check was
   wrong, fix it and say why.
6. `sheath lock --diff <dir>` shows what the edits change in `sheath.lock`. Show it to the person
   who owns the profile, and list every `!` (security) line from `sheath lock --check <dir>`.
   (A new profile has no lock yet; go to step 7.)
7. `sheath lock <dir>` accepts the changes once they agree. It prints what changed from the
   previous lock; commit the new lock with the edit and its test cases.

## Rules

- Never accept security drift silently. A line marked `!` in a drift report widens what the
  agent can do or weakens a protection; say so, and which line, before running `sheath lock`.
- Notices are not errors. Read each `notice:` line and keep it deliberately or fix it; this is
  where unsafe settings surface (local sandbox, sandbox network, protective-fragment overrides,
  MCP servers, Python tools from outside `tools/`, custom endpoints).
- Prefer `instructions/<fragment>.append.md` to replacing a fragment. The protective fragments
  (they carry a safety statement) are `core`, `subagent`, `delegation.top_messaging`,
  `input_trees` and `screen`.
- `sheath schema > sheath.schema.json` regenerates the schema file. Do not hand-edit it or
  the `#:schema` line of `sheath.toml`.

- Unknown keys are errors; the error names the file, the key and the fix.
- Secrets appear only as `{ env = "NAME" }`, never as literal values.
- Paths stay inside this folder; anything resolving outside it is refused.
- Fragment files are `instructions/<fragment>.md` or `instructions/<fragment>.append.md`.
- Overriding a protective fragment removes a safety statement from the prompt, but not from
  the code: the sandbox, path checks and egress rules still apply.
- Code in `tools/` runs in the host process, not the sandbox. Validate every argument, and
  use `safe_path` for any path the model supplies.

More detail: `docs/customizing.md` in the sheath repository.
