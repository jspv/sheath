# Shaping how the agent works

Your own instructions go in `agent_instructions` (see
[Conversations](conversations.md#agent-instructions)). This page covers the two things beyond that:
switching on planning, a todo list and checking, and changing what sheath itself tells the agent.

## Planning, todos and verification

Three opt-in behaviors, all off by default (a profile made with `sheath init` turns them on in `[behaviors]`), turned on with `Behaviors`:

```python
from sheath import Behaviors, Sheath

h = Sheath(behaviors=Behaviors(plan=True, todos=True, verify=True))
```

- `plan` adds instructions to plan before acting.
- `todos` gives the agent a todo list: the framework's `todos_add`, `todos_complete`, `todos_remove`, `todos_get_remaining` and `todos_get_all` tools, with sheath's own wording, over a store on the sheath workspace session (never a file store).
- `verify` adds instructions to check the work before finishing. With `todos` also on, it becomes a gate: while any todo is open, the agent is run again with a nudge that lists the open items. The gate shares one loop with the wait-for-sub-agents loop. `verify` without `todos` only adds the instruction text.

`behaviors=` is accepted by `Session.create_agent`, `Sheath(...)`, `aopen`, `asolve`, `solve` and the module-level `solve`. `agui_stream` uses the `Sheath` default. A per-call value that is not `None` replaces the default whole.

### Where the list lives

The top agent has one list per conversation: it survives turns and AG-UI requests. It is held in memory, so it is lost when the process restarts. A sub-agent has one list per task: a new task starts empty, `continue_task` keeps it, and concurrent tasks do not share one, and clearing a task with `background_agents_clear_completed_task` drops its list. A [declared role](sub-agents.md) takes its own `SubagentSpec(behaviors=...)` and inherits nothing; a sub-agent the model spawns inherits its creator's behaviors exactly (the model cannot set them).

### Limits of the gate

- It is bounded. The top agent stops after `loop_max_iterations` (pass it in `agent_kwargs`; the framework default is 10). A sub-agent gets the framework's default of 10 passes (the host value does not reach sub-agents); each pass has a fresh `max_round_trips` budget, and `subagent_task_timeout_s` caps the wall time. Open todos left when the bound is hit nudge the next turn, and the todos wording tells the agent to remove stale items.
- A host-supplied `loop_should_continue` in `agent_kwargs` replaces sheath's loop, so the gate is off. Sheath emits a `UserWarning` when that happens.
- On a `run()` without an `AgentSession`, nothing keeps the history between passes, so sheath sends each re-run the original request and the earlier passes ahead of the nudge; a streamed reply does not repeat them.
- The gate is a nudge to the model, not a guarantee that the work is correct. Nothing it does widens what the agent may touch.

`todo_provider`, `disable_todo`, `disable_mode`, `disable_file_memory` and `disable_web_search` in `agent_kwargs` raise `TypeError`; use `behaviors=Behaviors(todos=True)` instead.

## Customizing sheath's instructions

The agent's instructions are built from named fragments. `FRAGMENTS` lists them (each is a `Fragment`):

| Fragment | What it says |
|---|---|
| `core` | Working method and rules (protective) |
| `bundle.code`, `bundle.files`, `bundle.web`, `bundle.deliver` | How to use each tool family |
| `subagent` | A sub-agent's brief; placeholders `<path>` and `<grants>` (protective) |
| `delegation.provider` | How to delegate to sub-agents |
| `delegation.top_messaging` | Messaging rules for the top agent (protective) |
| `input_trees` | How to read staged input trees; placeholder `<trees>` (protective) |
| `screen` | What the notices of the content screen mean; sent only while it is on (protective) |
| `behavior.plan`, `behavior.todos`, `behavior.verify` | The text each behavior adds |

Change them with `PromptOverrides`. Each `Override` takes exactly one of `append=` (joined to the fragment after a blank line) or `replace=`. `tool_descriptions` replaces the description the model sees for a built-in tool:

```python
from sheath import Override, PromptOverrides, Sheath

h = Sheath(prompt_overrides=PromptOverrides(
    fragments={
        "core": Override(append="Quote every figure with its source."),
        "bundle.web": Override(replace="Search only when the workspace has no answer."),
    },
    tool_descriptions={"fetch_url": "Download one page as markdown. Prefer web_search first."},
))
```

Validation fails early: an unknown fragment or tool name, a `replace` that drops a placeholder the fragment needs, an empty tool description, or an `Override` with both or neither of `replace` and `append` raises an error. `overrides.protective_overrides()` returns the names of the overridden fragments that are protective, so a host can log or refuse them.

A [profile](customizing.md) sets the same overrides from files: `instructions/<fragment>.md` replaces a fragment, `instructions/<fragment>.append.md` appends to it, `[instructions.override]` in `sheath.toml` does either, and `[tool_descriptions]` replaces a built-in tool's description; see [`docs/customizing.md`](customizing.md).

`prompt_overrides=` is accepted in the same places as `behaviors=`, with the same rules: a per-call value that is not `None` replaces the default whole, a declared sub-agent role takes only its own `SubagentSpec(prompt_overrides=...)`, and a spawned sub-agent inherits its creator's.

### Limits

- Tool-description overrides cover the built-in tools only: `inspect_handle`, `run_python`, `read_file`, `write_file`, `edit_file`, `list_files`, `search`, `fetch_url`, `web_search`, `web_extract`, `read_document`, `publish_file` and `publish_handle`. They do not cover the delegation and messaging tools or the framework's todo tools, and per-parameter descriptions cannot be changed.
- **Prompt text never changes what code enforces.** `safe_path`, the sandbox, the egress filter and sub-agent write scopes do not read the instructions. Overriding a protective fragment can make the agent easier to manipulate by fetched content, but it cannot let the agent escape those checks.
