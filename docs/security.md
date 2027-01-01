# Security and sandboxing

sheath assumes that the model, and everything it reads, may be working against you: a web page or a
mail can hold instructions that the model follows. So the limits are in code and not in the prompt.
This page says what each limit does, and where it stops.

Every session has one **root directory**; everything — handles, agent-written scripts, reads/writes, the sandbox `cwd` — lives under it.

## File paths

All model-supplied paths route through one chokepoint, `safe_path(root, p)`, which resolves symlinks *before* checking and rejects any path outside the root (blocks `..`, absolute paths, symlink escapes). It's the most heavily tested code in the project. The checked path is then opened folder by folder without following links, so a script of another session on the same root can't change where it leads. Two limits: a root must not lie inside another session's root, and scripts in the `local` tier are not confined at all (see [Runtime sub-agents](sub-agents.md#runtime-sub-agents-and-messaging-experimental)).

## Code the agent runs

`run_python` runs in the **container** tier by default: a hardened Podman/Docker container (network off, read-only root filesystem, dropped capabilities, your own uid rather than the container's root, memory/cpu/pid limits) — see [Sandbox tiers](#sandbox-tiers). If no usable container runtime is present, building the sandbox is a hard error (`SandboxRuntimeUnavailable`) that names the `local` opt-out; it never falls back silently. **The `local` tier is not a security boundary**: the code runs as the host user, with that user's file and network access, in a scrubbed-env subprocess with `resource` rlimits and a wall-clock timeout. Use it only when you have chosen that deliberately. A host that must not be able to opt out sets `SandboxConfig.require_isolation=True`, which refuses the local tier however it was selected — see [Sandbox tiers](#sandbox-tiers).

## Workspace trust zones

The session root is bind-mounted into the sandbox, so the harness never trusts what it finds directly under it. Four directories are owned by the harness and mounted **read-only** into the container: `handles/` (handle files), `inputs/` (uploads), `.scripts/` (inline scripts) and `.sheath/` (the manifest, the [session transcript](transcript.md), scratch files and per-run exchange directories). Sandboxed code can neither write inside them nor replace them, and `write_file` and `edit_file` refuse paths that resolve into them. Sandboxed code can read all four, the transcript included, apart from `.sheath/locks/`, the locks sessions on one root share; `read_file` and `search` leave `.sheath/` out, also through a hard link. Each run gets one writable exchange directory (`/sheath-run`): `save()`, `emit()` and `publish()` write there, and the harness reads it back by fixed file name with no-follow, regular-file-only, size-capped opens, then **moves** saved payloads into `handles/` itself. Nothing sandboxed code wrote is ever followed: a `publish()` request's path is joined to the root lexically and then opened component by component, refusing any link, and the harness's own `outputs/`, `.sheath/tmp/` and `.sheath/runs/` are required to be real directories (a link planted at `outputs/` is replaced by a real directory, never written through). Before and after every run the harness checks that the four directories, `.sheath/tmp/` and `.sheath/runs/` are still real directories and raises `WorkspaceTamperedError` otherwise.

## Orphan quarantine

If a container-tier run times out and the runtime cannot confirm the container was removed, it may still be writing in the root. The session is then quarantined: every later `run_python` call and every file tool (`read_file`, `write_file`, `edit_file`, `list_files`, `search`, `publish_file`, `publish_handle`, `read_document` on a workspace path, `add_input`) first retries `<runtime> rm -f <that exact container>` and, until the runtime confirms it is gone, refuses with `SandboxQuarantinedError` (the publish and document tools return it as an `error`) without touching the root. Only the recorded container names are ever removed. Closing or reaping a quarantined workspace removes what it can but may leave directories the sandboxed code made unreadable (`chmod 000`); the warning names the workspace and the container, and once the container is removed the leftover workspace directory can be deleted.

## Bounded search fallback

Without ripgrep, `search` scans in a separate Python process that is killed after 30 s (like the ripgrep path), so a catastrophic model-supplied regex cannot freeze the host process.

## Web requests

The model chooses the URLs the harness fetches, so egress is filtered. `fetch_url` and `read_document(url)` deny loopback, private, link-local, reserved, multicast and unspecified addresses by default, plus `100.64.0.0/10` (RFC 6598 carrier-grade NAT), which no standard `ipaddress` flag reports as private and so is denied explicitly. The harness follows redirects itself (`follow_redirects=False` is forced on every request), so **every hop is re-validated**, including its scheme against `FetchConfig.allowed_schemes`. Bodies are streamed: reading stops at the byte limit, a model-supplied `max_bytes` is clamped to `FetchConfig.max_bytes_ceiling`, and the whole fetch is bounded by `FetchConfig.total_timeout_s`. `read_document` downloads through the same guard and hands Docling a local path, never a URL, so Docling cannot follow its own redirects outside policy. To reach an internal data source, name it in `FetchConfig.allow_private_hosts` (hostnames or CIDRs).

- **Cloud metadata endpoints are denied unconditionally and cannot be allowlisted.** `allow_private_hosts` cannot open them, by design: `169.254.169.254`, `169.254.170.2`, `168.63.129.16`, `100.100.100.200`, `192.0.0.192` and `fd00:ec2::254`. Note `168.63.129.16` (Azure's wireserver) is a *public* address that nothing else would block; Azure users should expect it to be refused.
- Known residual: the total deadline is enforced by a watchdog that shuts down the connections opened during the call; on expiry `guarded_fetch` raises `FetchDeadlineExceeded` (an `httpx.HTTPError`). It does **not** bound DNS resolution inside `validate_url`, and the TCP/TLS connect is bounded only by the client's per-phase timeout (`FetchConfig.timeout_s`).
- Known residual: the host is resolved for validation and then resolved again by the HTTP client, so a DNS-rebinding race is not closed (IP pinning is on the [roadmap](ROADMAP.md)). `web_search` / `web_extract` call a fixed Tavily endpoint and are not filtered; an MCP server you install makes its own network calls, which the harness cannot filter.

## Handle integrity

Metadata the model sees for a handle (schema, row count, preview) is derived by the harness from the bytes on disk **when the handle is created**, never reported by the sandboxed code that wrote them — and it is re-derived, not believed, when a manifest is rehydrated onto a root that outlived its process. The handle **record** is immutable: reusing an existing id is refused and reported. In the container tier the handle **bytes** are immutable too, because `handles/` is a read-only mount. As defence in depth (and as the only tamper signal in the `local` tier), a content digest is recorded when the metadata is derived and checked whenever the harness reads the handle; a mismatch raises `HandleTamperedError`. The tools that take a path check too: `read_file`, `read_document` and `edit_file` refuse a handle file that changed, and `search` reports it with an `error` in place of its matches. Code in `run_python` reads files without this check. The digest (sha256, version-tagged) covers the file's length, its first 64 KiB and its last 64 KiB: a file up to 128 KiB is covered whole, and a change in the middle of a larger one that keeps its length is not noticed. Handle ids chosen by sandboxed code must match `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`. The parent↔sandbox exchange is bounded (1 MiB emit payload, 8 MiB control file, 256 handle records per run, refused ones included, and about 30 s to check them; see [Configuration](reference.md#configuration)).

## Bounded results and reads

Every built-in tool result has a ceiling: `run_python` keeps the head and tail of `stdout`/`stderr` (`SandboxConfig.max_output_bytes` each) and stores the whole of a longer stream, and a large emitted result, as a handle; `inspect_handle`, `read_file`, `edit_file`, `list_files` and `search` cap what they return. The harness reads sandbox-written and fetched data with bounded memory: files are streamed, only regular files are opened (a FIFO cannot block it), sheath's tools never load a whole dataframe handle in the host process (previews read one record batch, `inspect_handle(stats=True)` reads footer statistics, and `publish_handle` converts inside the sandbox; only your own `store.get()` loads one), and HTTP bodies are streamed up to the byte limit under a total deadline. Document inputs are bounded too: a `read_document` URL download is capped at `FetchConfig.max_bytes` and refused, not truncated, when larger, and a workspace path is copied privately and capped at `SheathConfig.max_input_bytes`. A dataframe whose first row group exceeds 16 MiB gets no head rows or preview (`head_omitted` / "preview omitted"), because Arrow would decode the whole group.

## Parquet files from the sandbox

A malformed Parquet file can crash the library that reads it, so the host opens a file sandboxed code wrote only after a separate reader process has. That process has 10 s and 1 GiB per file for a preview or `inspect_handle`, more for [`get()`](handles.md). A file that crashes it or exceeds a limit is refused, and the host carries on. The process starts on first use and stops after 30 idle seconds or when the session closes. Each open store (one per session or conversation) has its own, which holds about 100 to 120 MiB of memory after small files, more after wide or large ones, and is stopped at once if it still holds over 384 MiB. It can import only the standard library and the copies of pandas, pyarrow and their requirements that the host has loaded. If a script could change those, sheath or Python itself, the process does not start: dataframes from scripts are not kept, `get()` of a dataframe raises, and one log warning says to move `root_dir`. That is so when the workspace holds the environment they are installed in (possible only with `allow_importable_root`), a link on the way to one of them, or a hard link to the host's code (see [below](#hard-links-to-the-hosts-code)).

- **When it looks.** A session looks for all this when it opens and again whenever the process starts. It looks into every folder, however deep. Opening a session waits for the search, and `aopen` blocks the event loop meanwhile: about 0.04 s for 20,000 files, and at most about 10 s for a huge or hostile workspace, each time it is opened.
- **If the search takes over 10 s or fails,** the process does not start either, though the session opens. It fails for example when a script closed a folder or, in a tree over 64 levels deep, moved or removed one that was still being searched.
- **How long a refusal holds.** If the session opened, it holds for that workspace until the program ends, even if the link is gone, as a script may have used it by then. If the search failed for a reason that has nothing to do with the workspace, such as too many open files, it holds only for the session, and only if the workspace had not passed before.

## Hard links to the host's code

A hard link is the same file under a second name, so a script that writes to it changes what the host runs next. A session therefore does not open on a workspace with a hard link to the Python program itself or to a file of sheath or of the packages that open dataframes (pandas, pyarrow and their requirements): a one-shot run, a `Session` or a conversation raises `UnsafeRootError`, which names the package and the file in the workspace. Such a link can come from a virtual environment inside the workspace, if the installer linked it and the host's environment to one cache. Some installers do that, such as `uv` on many Linux disks (those without copy-on-write), but `uv` does not by default on a Mac.

- **The fix.** Use another `root_dir`, or make the installer copy. For `uv`, set `link-mode = "copy"` under `[tool.uv]` in `pyproject.toml`, or as a line in `~/.config/uv/uv.toml` for all projects (`UV_LINK_MODE=copy` does it for one command). An environment that exists then has to be reinstalled once, as a plain `uv sync` or `uv pip install` keeps the links: run `uv sync --reinstall`, or, if it was made with `uv venv` and `uv pip`, `uv pip install --reinstall` with all its packages (for example `-r` and a file made by `uv pip freeze`). The program need not be restarted then, unless a session was open on that workspace before: dataframes from scripts are not kept until it is.
- **The override.** To accept the risk set `allow_importable_root=True`: the session opens, and dataframes from scripts are not kept.
- **Not detected.** **Hard links to Python's standard library and to the host's other libraries are not looked for**, so keep virtual environments out of the workspace, or install them with copies. A search that fails does not keep a session from opening. **A hard link inside a folder that sheath can't open is therefore not reported:** the session opens, without dataframes from scripts, and the log warning says that the folder may hide one. Also not noticed: a change that a script made in an earlier run of the program, through another workspace, or in such a session; a hard link that a script of another session on the root moves about during the search; and, if the host itself runs in a container, one made there to a file that comes from the container's image: the file system may show the two as different files.

## Residual risks

The Parquet reader process contains crashes and memory use but is not a sandbox: it runs as the host user, so a file that exploits a bug in the library to run code would have that user's access; and `store.get()` loads the file in the host itself after the trial load. Container-tier disk use is unbounded (`max_file_size_mb` applies to the `local` tier only). DNS rebinding between validation and connect is not closed, and the fetch deadline does not cover DNS resolution (see [Web requests](#web-requests)). The `local` tier provides none of the protections on this page.

## The content screen

It is [off by default](content-screen.md), and scans untrusted tool results for planted instructions. It is a filter that guesses, not a security boundary, and none of the protections on this page rests on it.

## The transcript

It records content by default and redacts secrets on a best-effort basis only; see [Session transcript](transcript.md).

## Model-provider storage

The built-in OpenAI client stores conversations at OpenAI by default. Because this agent sends fetched web pages, documents and workspace data to the model, `create_agent` sends `store=False`, so conversation history is kept in-process and OpenAI is asked not to retain it for later retrieval. That is a request to the provider, not a guarantee of zero retention: the provider's own logging and your account's data controls still apply, and the content is still sent to the model. Opt back in per agent with `default_options={"store": True}`. Connectors without the option are not sent it: clients from `agent_framework_anthropic` and `agent_framework_ollama` (including your subclasses of them) are exempt automatically, because those connectors forward every option to their SDK, which rejects `store`. For any other connector that lacks it, pass `default_options={"store": None}`, which removes the key; it survives the merge across `Sheath(...)`, `aopen(...)` and `solve`/`asolve`.

## Sub-agents

A sub-agent can do nothing the parent could not: it gets a workspace-confined session of the parent's (same root, `safe_path`, sandbox tier, egress guard and spill), a bundle selection limited to the parent's, and the tools its spec names, and it cannot start tasks of its own unless the host's `SpawnPolicy` is on and the creator handed it `spawn_subagent` (see [Runtime sub-agents](sub-agents.md#runtime-sub-agents-and-messaging-experimental)); then it may spawn only within the policy's models, depth and count limits, with bundles and tools no wider than its creator's. Agents share the workspace, so treat messages and files from other agents as data. Residual risk: a sub-agent's report is model text that the parent reads, so it is treated as data, like fetched content; it can be wrong or carry injected instructions.

## Tool isolation

Wrap stateful tools such as MCP servers in `tool_factory` so each conversation gets its own instance (see [MCP servers](mcp.md)).

> The **container tier** is the default and provides real isolation. Select `local` explicitly with `SheathConfig.sandbox.backend = "local"` (or `SHEATH_SANDBOX_BACKEND=local`) to opt out; both sit behind the same `SandboxExecutor` interface.

## Sandbox tiers

`run_python` executes model-authored code; two backends are chosen by `SheathConfig.sandbox.backend`. **`container` is the default**; `local` is an explicit opt-out.

- **`container`** (default) — runs the code in a hardened OCI container (Podman preferred, Docker supported; auto-detected). Network **off by default**, read-only root filesystem, `--cap-drop ALL`, and memory/cpu/pid limits. The code runs with the uid and gid of the user who started sheath, so it is non-root only if that user is. The session root is bind-mounted to `/workspace` (read-only for a [sub-agent](sub-agents.md#runtime-sub-agents-and-messaging-experimental), apart from where it may write) with `handles/`, `inputs/`, `.scripts/` and `.sheath/` overlaid read-only, plus one writable per-run exchange directory at `/sheath-run`; a script that writes into `handles/` directly gets a read-only error — use `save(id, obj)`. If no usable runtime is found (a binary on `PATH` is not enough — the check probes liveness with `<runtime> info`), building the sandbox raises `SandboxRuntimeUnavailable`, with a message naming the `local` opt-out.
- **`local`** (explicit opt-out) — a scrubbed-env subprocess with `resource` rlimits, a wall-clock timeout, and the path-jail. When a run ends (normally or by timeout) the harness kills the child's whole process group, so background processes a script starts do not outlive the run. Fast, no dependencies, but **no isolation**: the code runs as the host user and can read or write anything that user can, and use the network. Selecting it emits `NoSandboxIsolationWarning`; filter it with `warnings.filterwarnings("ignore", category=sheath.NoSandboxIsolationWarning)` once you have decided deliberately (CI, tests).

```python
from sheath import Sheath, SheathConfig
from sheath.config import SandboxConfig

cfg = SheathConfig(sandbox=SandboxConfig(
    backend="container",           # the default; "local" opts out of isolation
    network=False,                 # opt-in with True if sandbox code must reach the network
    pip_packages=("rich",),        # provisioned into a mounted layer (network only during provisioning)
))
Sheath(cfg).solve("…")
```

### Requiring isolation

The container tier is already the default, so `require_isolation=True` is the stricter assertion on top of it: it refuses the local tier *however it was selected* — an explicit `backend="local"`, or `SHEATH_SANDBOX_BACKEND=local` in the environment — with `SandboxRuntimeUnavailable` at `Session.create`, not on first use. A missing runtime or image raises; sheath never falls back to the local tier. Set it on any host where no deployment mistake may quietly turn isolation off.

### Image readiness

Runtime liveness and image readiness are different questions. Selecting the container tier probes the runtime with `<runtime> info` and raises `SandboxRuntimeUnavailable` if it is absent or not responding; whether the *image* is built is checked separately. By default the image (Python + `preinstalled` libraries) and any `pip_packages` layer are **built on first use** and cached — which, with `container` as the default backend, is what an out-of-the-box run does. `build_on_demand` controls this; its default (`None`) means "build unless `require_isolation`", so a host that demands isolation is also required to pre-build rather than discover a build on the first request. With builds disabled, a missing image makes `run_python` fail immediately with `SandboxImageMissing`, naming the exact command to run. Builds that do run are bounded by `build_timeout_s` (`SandboxImageError` on expiry); it is one
budget for the image build and the pip layer together. A timed-out pip-layer container is
removed, but a timed-out image build may finish in the runtime's background. Pre-build exactly what a host will ask for, and gate startup on a non-mutating preflight:

```bash
sheath-build-sandbox --preinstalled pandas pyarrow numpy httpx --pip rich   # build image + layer
sheath-build-sandbox --pip rich --check                                    # report only; exit 1 on problems
```

```python
from sheath import sandbox_preflight
from sheath.config import SandboxConfig

cfg = SandboxConfig(backend="container", require_isolation=True)   # build_on_demand -> False
report = sandbox_preflight(cfg)        # never builds; `image inspect` is time-bounded
if not report.ok:
    raise RuntimeError("; ".join(report.problems))
```

Notes: on macOS the runtime runs in a Linux VM, so the session root must sit under a VM-shared path (the default root is under the current directory, so run from somewhere inside your home directory, or set `root_dir`); the container tier does not enforce `max_file_size_mb` (memory/pid/cpu/network are enforced instead). The explicit `network=True` option exposes the container to the network; the egress guard applies to the harness's own fetches, not to code running in the sandbox.
