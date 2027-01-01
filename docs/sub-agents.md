# Sub-agents

A parent can delegate to named sub-agents that run as background tasks, each with its own client, instructions, bundles and tools. sheath runs delegation with its own provider, which keeps the tool names and return strings of Microsoft Agent Framework (MAF)'s background-agents provider. Sub-agents you declare are a supported feature; [runtime sub-agents and messaging](#runtime-sub-agents-and-messaging-experimental), which `can_spawn` and `message_to` turn on, are still experimental.

```python
from sheath import Sheath, SubagentSpec

sheath = Sheath(subagents={
    "researcher": SubagentSpec(
        description="reads sources and writes findings to the workspace",
        instructions="You are a careful researcher. Cite what you read.",
        bundles=("files", "web"),
        model="gpt-6.1-sol",
    ),
    "skimmer": SubagentSpec(
        description="cheap first pass: counts, lists, quick lookups",
        bundles=("files", "code"),
        model="gpt-5-mini",
        max_round_trips=8,
    ),
})
result = sheath.solve("Find and compare the three most recent filings; have a sub-agent do the reading.")
```

The parent starts and collects tasks through MAF's `background_agents_*` tools (`start_task`, `wait_for_first_completion`, `continue_task`, and so on). `SubagentSpec` fields:

| Field | Notes |
|---|---|
| `description` | Required, not blank. Shown to the parent model; it is how the parent chooses between sub-agents |
| `instructions` | The sub-agent's domain prompt (like `agent_instructions`) |
| `bundles` | Capability bundles; `None` uses the parent's selection. A bundle outside the parent's selection raises `ValueError` |
| `tools` | Extra callables, `ToolFactory`s or MCP tools for this sub-agent |
| `model` | Model for a client sheath builds; `None` uses `config.model` |
| `client` | A ready client of its own, used instead of `model`; setting both raises `ValueError` |
| `max_round_trips` | Per-task tool-loop budget, an integer of at least 1 |
| `timeout_s` | Seconds of working time per task, on the same clock as `subagent_task_timeout_s` (see Limits). `None` (the default) uses that setting; a value, longer or shorter, replaces it for this sub-agent and caps the ones it spawns |
| `can_spawn` | Experimental. Give it `spawn_subagent` (see below). Needs `spawn=SpawnPolicy(...)` on the same call, or `ValueError`; with `max_depth=1` there is no level beneath it and it gets no tool |
| `message_to` | Experimental. Agents it may message besides its creator (needs a `SpawnPolicy`) |
| `write_to` | Workspace files or folders it may write besides its own folder `agents/<name>/` |

A role file (`agents/<name>.toml`) in a [profile](customizing.md) takes the same names. A value that cannot work is refused when the agent is created (`ValueError`, naming the sub-agent and the field), or by the profile loader.

## Clients

Every sub-agent gets its own client: `SubagentSpec.client`, else `client_factory(spec.model or config.model)`. Pass `Sheath(client_factory=...)` to build them (Azure, Foundry, a different provider). Without a factory: if you injected no `client`, the built-in OpenAI client is built for the given model; if you did inject one and a spec has no client of its own, a `ValueError` asks for `client_factory` or `SubagentSpec(client=...)`. Sub-agents may use different models or providers from the parent. MAF's `start_task` takes only an agent name, so the parent picks a model by picking a named sub-agent: declare one per role and model and describe each well.

## What a sub-agent inherits

`agent_kwargs` (`middleware`, `context_providers`, `default_options`, `skills` and the rest) apply to the parent only. A sub-agent gets sheath's own guards (workspace confinement, spill, status) and the tools its spec names. For a host's policy or audit middleware, pass `subagent_middleware=` (on `Sheath(...)`, the module-level `solve` or `Session.create_agent`): a callable taking a sub-agent's path (`researcher`, `lead/child`) and returning its own list of middleware. It is called once for every sub-agent, declared and spawned at any depth, so each gets fresh instances; sheath's own middleware runs first. Without it, a model could do in a sub-agent what the parent's middleware forbids, so `create_agent` warns when the parent has middleware, there are sub-agents or a spawn policy, and no `subagent_middleware`. A factory that raises or returns something other than a list or tuple raises at `create_agent` for declared roles and refuses a spawn. One per session.

## MCP tools

Every agent, the parent and each sub-agent, needs its own MCP tool instance: the same MCP object placed in both the parent's `tools` and a spec's `tools` is attached twice. Wrap the server in `tool_factory` (see [MCP servers](mcp.md)) so each agent builds its own.

## Precedence

`subagents=` is accepted by `Sheath(...)`, `aopen`, `asolve`, `solve` and the module-level `solve`. A per-call value that is not `None` replaces the `Sheath` default whole (as with `agent_instructions`); `{}` means no sub-agents.

## Limits

`SheathConfig.subagent_max_concurrent` (default `2`) bounds sub-agents actively working at once per session; `subagent_task_timeout_s` (default `600`, `None` for no bound) bounds one task's own working time, measured from when it gets a slot; a sub-agent's `timeout_s` replaces it for that one. A task that runs past its limit fails with an error that names the setting and the number. Code that several sub-agents of one session run with `run_python` runs one script at a time, while their model calls overlap. With runtime sub-agents, an agent waiting on its own sub-agents gives up its slot and its clock pauses (see below).

## Waiting and cancelling

A parent that tries to finish while tasks it started are still running is re-run by sheath (MAF's loop middleware, at most 10 runs; override with `loop_max_iterations` in `agent_kwargs`; a `loop_should_continue` you supply replaces sheath's loop). Any task still running when a turn ends is cancelled, and tasks are cancelled before a workspace is closed or reaped. Hosts with long sub-agent tasks should set generous parent limits: `SheathConfig.tool_loop_max_iterations` and `loop_max_iterations`, because each wait call is one model round-trip and blocks up to 300 s by default (MAF's `background_agents_wait_timeout_seconds`, also passable in `agent_kwargs`).

## Status

A sub-agent's events carry `agent=<name>`: `started`; per tool call `running`, then `done` or `failed: <ExceptionType>`; and at the end `finished` or `failed: <ExceptionType>`. Failure events carry only the exception type, never its message, because the message can echo untrusted content; the full error reaches the parent model through the task's result.

## AG-UI

Delegation streams as ordinary tool calls (`background_agents_start_task` and friends), and sub-agent activity streams as `sheath.status` `CUSTOM` events whose value includes `agent`. Status is delivered live, including while the parent is waiting, and the loop's re-run nudges are kept out of the chat stream. Task state lives in the conversation's workspace session, not in the per-request `AgentSession`, so `continue_task` can continue a task from an earlier request on the same thread, and task ids keep counting up across requests.

## Runtime sub-agents and messaging (experimental)

Instead of (or as well as) declaring roles up front, a host can let the agent create sub-agents itself. Pass a `SpawnPolicy` and a way to build clients; the agent then gets a `spawn_subagent` tool, plus `send_message`, `wait_for_message` and `set_message_permissions`. With no policy there are no spawn or messaging tools. The feature is experimental and the surface may change.

```python
from sheath import Sheath, SpawnPolicy

sheath = Sheath(spawn=SpawnPolicy(models=("gpt-5-mini", "gpt-6.1-sol"), default_model="gpt-5-mini"))
result = sheath.solve("Split this research into two leads, run them in parallel, and merge the answers.")
```

`SpawnPolicy(models, default_model=None, max_subagents=8, max_depth=3, max_messages=200, max_message_chars=4000)`. `spawn=` is accepted by `Session.create_agent`, `Sheath(...)`, `aopen`, `asolve`, `Sheath.solve` and the module-level `solve` (a per-call value replaces the default whole); the module-level `solve` also takes `client_factory=`. Every sub-agent gets its own client from `client_factory(model)`; the built-in OpenAI client is the default factory. `ValueError` is raised for an invalid policy, a policy without a client factory, a second different policy or factory on one session, a declared role's `message_to` without a policy or `can_spawn` without `spawn=`, and a declared name used twice on one session.

### The tool

`spawn_subagent(name, instructions, task, model=None, tools=None, bundles=None, message_to=None, write_to=None, description="", timeout_s=None, max_round_trips=None, max_subagents=None, max_depth=None)`. `model` must be one of the policy's `models`. `tools` names the creator's own host and MCP tools, and `spawn_subagent` itself: handing it down lets the sub-agent spawn too (nesting), refused beyond `max_depth`. `bundles` default to the creator's; a bundle the creator lacks is refused, and so is `bundles=[]`. A refused call returns an `Error: ...` string naming the rule, and nothing is created.

### Limits only tighten

Omitted values inherit. An omitted `max_subagents` is the creator's remaining allowance after counting the new sub-agent; `max_depth` is at most the creator's remaining depth minus one. `max_subagents` is a cap on the sub-agent's whole subtree, not a reservation; a spawn counts against every ancestor and the conversation total.

### Reach

Each agent's delegation tools see only the sub-agents it spawned and the tasks it started; the top agent also sees declared roles. Status paths for nested sub-agents read `lead/child`.

### Working while sub-agents run

Starting or spawning returns at once, so the creator can keep working. When a task finishes, a short notice (not the result) is injected into the creator's next step. A creator cannot finish its turn while tasks it started are running or finished but unread. An agent waiting on its own sub-agents gives up its concurrency slot and its task clock pauses, so `subagent_max_concurrent` counts agents actively working. When a sub-agent's run ends in any way, every task that run started and that is still running is cancelled, recursively.

### Messaging

`send_message(to, text)` delivers `[message from <sender>] <text>` at the recipient's next step (if running) or next task (if idle), and wakes a recipient that is waiting; sending to an idle agent says so in the reply. `wait_for_message(timeout_s)` blocks until a message arrives (at once if one is already queued), for an agent whose work depends on one: at most `background_agents_wait_timeout_seconds` (300 by default) per call, with the sub-agent's slot freed and its clock paused meanwhile. Permissions: the top agent may message anyone; a creator may always message the sub-agents it created; a sub-agent may message its creator (unless denied) and the names in its `message_to`. Grants come from `spawn_subagent(message_to=...)` or `set_message_permissions(agent, allow, deny)`, only for names the granter may message itself, and are re-checked along the whole chain at send time, so a deny holds down the tree. `max_message_chars` caps one message and `max_messages` the count per conversation. Each delivered message emits `StatusEvent(tool="sheath", message="message to <recipient>", agent=<sender path>)`, with `agent=None` when the top agent sent it; the text never appears in status.

### Shared workspace

Every sub-agent, spawned or declared, has a folder `agents/<path>/`, and writes only there (its own sub-agents' folders, which sit inside it, included) and in the paths its creator granted with `write_to`; it reads the whole workspace. A spawned sub-agent's grants must lie within what its creator may write (the top agent may grant any path, `"."` for the whole workspace); a declared role's come from the host. `write_file`, `edit_file` and `publish_handle` (which writes `outputs/<name>`) refuse a path outside that scope, checked on the resolved path, so `..` and symlinks cannot leave it; the refusal names where the agent may write. The top agent is unaffected. Within what an agent may write, `write_file` and `edit_file` still refuse to overwrite a file another agent wrote unless the caller has read its current content, and `write_file` is atomic; that guards against accidental lost updates on shared paths, not against an adversary (files written by `run_python` are not tracked, and case or Unicode aliases and hard links are not normalized).

An agent sees, beside each sub-agent it can start that has the `files` or `code` bundle or a grant, where that sub-agent may write, and is told to give full paths from the workspace root. If a role's own instructions name a file, write its path that way too: `agents/researcher/notes.md`, not `notes.md`.

**`run_python` keeps to the same scope** with the `container` sandbox: a sub-agent's code sees the workspace read-only, apart from its folder and grants, and `HOME` is `/tmp`. The `local` sandbox can't enforce this, so there withhold the `code` bundle from sub-agents whose writes must be confined. Things to know:

- A granted path that doesn't exist is made for each run, as a file if its name has a suffix and as a folder if not, and removed afterwards if still empty.
- A granted single file can be written in place but not replaced by a rename, and no file can be renamed or hard-linked between two granted paths (`shutil.move` copies instead).
- `run_python` returns an error, and runs nothing, if the folder or a grant is or goes through a symbolic link, is neither a file nor a folder, or has a colon, comma, quote, backslash or control character in its name.
- Sessions can share a root. A sub-agent's run waits until no script of another session is running there, up to `sandbox.timeout_s` plus 30 seconds, then returns an error; other sessions' runs that start after it wait in turn, until its container is set up (with Docker, until it ends). Otherwise, runs of top agents don't wait for each other. A session with the `local` sandbox takes no part in this, so don't let one share a root with sub-agents that must be confined. The lock is a file in `.sheath/locks/`, which sandboxed code can't open, so a filesystem without file locks refuses a sub-agent's run. If a host process forks during a run and is then killed, the lock stays taken until the forked child ends.
- The host's own tools (`read_file`, `list_files`, `write_file`, `edit_file`, `search`, `read_document`, `publish_file`, `publish_handle`) open each folder of a path in turn without following links. So a script of another session on the root can't lead them out of the workspace by swapping a folder for a link; at worst the tool returns an error. It can still change every file in the workspace outside the protected folders.
- When two sessions write the same newly granted file, one's output can be lost: a session removes the file it made for a grant if it finds it empty after the run, and the other may be writing it just then.
- `search` uses ripgrep, which opens folders by name, only while it can keep the scripts of all sessions on the root from running; a script that is to start then waits for it (at most 30 seconds). Otherwise it uses the slower Python scan at once: while another session's script runs, after a session's process was killed during a run (until a sub-agent's next `run_python` clears its record in `.sheath/locks/`), or on a filesystem without file locks. The two differ in some regular expressions and in a `glob` with a `/`.
- Don't put a session's root inside another session's root. A script of the outer one can swap the inner root itself, or a folder above it, for a link. That would lead the inner session's own file tools, `search` and publishing out of the workspace, and also the mounts of its containers. The conversations' own roots, `<root_dir>/.sheath/sessions/<id>`, are safe from this below a `root_dir` that is itself in use, as scripts in the `container` sandbox can't change `.sheath/`.
- Hard links made earlier are not followed up: if the top agent's code linked a file into a sub-agent's folder, the sub-agent can change that file.
- With Podman on a Mac, a run can start about 5 seconds late if a granted path was replaced or made again just before, because Podman's virtual machine takes that long to notice. For the same reason, if you find a symbolic link in a workspace and move it away by hand, wait 5 seconds before running a sub-agent there.
- A sandbox of your own (`SandboxExecutor`) must apply `delegation.write_scope()` itself. Like the `local` sandbox it takes no part in the lock, so if sessions with one share a root, ripgrep must not be on the `PATH` of the programs that open them.

### Limits to know

A tool call running in parallel with a wait in the same run (for example `run_python` or a fetch) can run without a concurrency slot until the wait ends. MCP progress from a handed-down MCP server keeps the server's own tag rather than the sub-agent's path. `continue_task` works across AG-UI requests on one thread.
