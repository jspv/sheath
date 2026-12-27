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
- `sheath.lock`: what this folder turns into (versions, configuration, full instructions, tool
  schemas, code digests). Written by `sheath lock`; never edit it by hand. Commit it with the
  change that it accepts.
- `.sheath/`: runtime state (run workspaces, handle manifests). Unless you pass
  `--root`, `sheath run` keeps its workspace in `.sheath/runs/run-XXXXXXXX` under the current
  directory (not this folder) and prints the path as `[session: ...]`. This folder's
  `.gitignore` covers it only when you run `sheath run .` from inside the folder; otherwise add
  `.sheath/` to the `.gitignore` of the directory you run from.

## The loop

1. Edit a file.
2. `sheath validate <dir>` until it prints `ok`. It is offline only: it never imports `tools/`
   code, starts MCP servers or contacts the model, so `ok` does not mean tools load or the
   endpoint works. Only `sheath run` shows that.
3. `sheath run <dir> "<task>"`. It calls the real model (it costs money). It needs the model's
   key, `OPENAI_API_KEY` (or the variable `[model] api_key` names), in the environment or in
   `./.env`, and a container runtime unless the profile opts into the local sandbox (which adds
   a notice).
   Once the folder has a `sheath.lock`, a run whose profile differs from it prints a drift
   report on stderr; while you are editing, that is expected.
4. Read the answer and the kept workspace printed as `[session: ...]`.
5. Iterate until the answer is right.
6. `sheath lock --diff <dir>` shows what the edits change in `sheath.lock`. Show it to the person
   who owns the profile, and list every `!` (security) line from `sheath lock --check <dir>`.
   (A new profile has no lock yet; go to step 7.)
7. `sheath lock <dir>` accepts the changes once they agree. It prints what changed from the
   previous lock; commit the new lock with the edit.

## Rules

- Never accept security drift silently. A line marked `!` in a drift report widens what the
  agent can do or weakens a protection; say so, and which line, before running `sheath lock`.
- Notices are not errors. Read each `notice:` line and keep it deliberately or fix it; this is
  where unsafe settings surface (local sandbox, sandbox network, protective-fragment overrides,
  MCP servers, Python tools from outside `tools/`, custom endpoints).
- Prefer `instructions/<fragment>.append.md` to replacing a fragment. The protective fragments
  (they carry a safety statement) are `core`, `subagent`, `delegation.top_messaging` and
  `input_trees`.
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
