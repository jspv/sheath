# Working on this sheath profile

This folder defines one sheath agent. It is meant to be edited by a person or a coding agent.

## Files

- `sheath.toml`: the profile (model, bundles, limits, tools, MCP servers). Unknown keys are errors.
- `instructions.md`: the domain prompt added to the built-in instructions.
- `sheath.schema.json`: JSON Schema for editor completion (`sheath schema` regenerates it).
- `instructions/<fragment>.md`: replaces a built-in prompt fragment; an empty file blanks it.
  `instructions/<fragment>.append.md` adds a paragraph after it. Export the defaults with
  `sheath init <dir> --export-instructions` (into a fresh folder) to see the fragment names.
- `agents/*.toml`: role files for sub-agents (`prompt = "..."` names the role's prompt file).
- `tools/`: Python tools named in `[tools] python`.
- `.sheath/`: runtime state; git-ignored.

## The loop

1. Edit a file.
2. `sheath validate <dir>` until it prints `ok`.
3. `sheath run <dir> "<task>"`.
4. Read the answer and the kept workspace printed as `[session: ...]`.
5. Iterate.

## Rules

- Unknown keys are errors; the error names the file, the key and the fix.
- Secrets appear only as `{ env = "NAME" }`, never as literal values.
- Paths stay inside this folder; anything resolving outside it is refused.
- Fragment files are `instructions/<fragment>.md` or `instructions/<fragment>.append.md`.
- Overriding a protective fragment removes a safety statement from the prompt, but not from
  the code: the sandbox, path checks and egress rules still apply.
- Code in `tools/` runs in the host process, not the sandbox. Validate every argument, and
  use `safe_path` for any path the model supplies.

More detail: `docs/customizing.md` in the sheath repository.
