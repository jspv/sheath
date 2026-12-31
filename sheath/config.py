"""Typed configuration for the sheath."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


TRANSCRIPT_MODES = ("full", "metadata", "off")


def check_transcript_mode(mode: object) -> None:
    if not isinstance(mode, str) or mode not in TRANSCRIPT_MODES:
        raise ValueError(f"SheathConfig.transcript must be one of "
                         f"{', '.join(map(repr, TRANSCRIPT_MODES))}, got {mode!r}")


def _check_names(setting: str, names: object) -> None:
    """Refuse anything but a plain collection of strings. What these lists name is trusted, and a
    test for a name in a bare string would match any part of it."""
    if not (isinstance(names, (tuple, list, set, frozenset))
            and all(isinstance(name, str) for name in names)):
        raise ValueError(f"{setting} must be a tuple of strings, got {names!r}")


def _default_sandbox_backend() -> str:
    """Shipped default: the container tier, i.e. real isolation.

    ``SHEATH_SANDBOX_BACKEND`` overrides it. Setting it to ``local`` opts out of isolation
    entirely, so it is only for environments that have made that choice deliberately --
    CI and the test suite, which must run without a container runtime. An explicit
    ``SandboxConfig(backend=...)`` argument still wins over the variable.
    """
    return os.environ.get("SHEATH_SANDBOX_BACKEND", "container")


@dataclass
class SandboxConfig:
    """How ``run_python`` code is executed.

    ``backend="local"`` runs code in a scrubbed-env subprocess with rlimits. It is **not a
    security boundary**: the code runs as the host user with the host user's file and network
    access. Use it only for development or fully trusted input. ``backend="container"`` runs
    code in a hardened OCI container (no network by default, read-only root filesystem, all
    capabilities dropped, ``no-new-privileges``, pids/memory/cpu limits, only the session root
    and the sheath runtime mounted, no host environment).

    ``backend`` defaults to ``"container"``; ``SHEATH_SANDBOX_BACKEND`` overrides that default
    (it selects the *tier*, not the container runtime). ``require_isolation=True`` is the
    stricter assertion on top: it refuses a local backend however it was selected -- an
    explicit ``backend="local"`` or an env-var-selected one -- at ``Session.create``, and a
    missing runtime or image raises, never falling back.
    ``build_on_demand`` controls whether a missing image or pip layer is built on first use;
    ``None`` means "build unless isolation is required" (a host requiring isolation should
    pre-build with ``sheath-build-sandbox`` and gate startup on ``sandbox_preflight``).
    """

    timeout_s: float = 30.0
    max_memory_mb: int = 1024
    max_file_size_mb: int = 512        # enforced by the local tier only (no container equivalent)
    backend: Literal["local", "container"] = field(default_factory=_default_sandbox_backend)
    container_runtime: str | None = None   # None -> auto-detect podman, then docker
    network: bool = False                  # sandbox network off by default; opt-in to enable
    pip_packages: tuple[str, ...] = ()     # provisioned into a mounted layer (network only there)
    max_cpus: float = 2.0
    preinstalled: tuple[str, ...] = ("pandas", "pyarrow", "numpy", "httpx")
    require_isolation: bool = False        # refuse to run without a real boundary
    build_on_demand: bool | None = None    # None -> auto: build unless require_isolation
    build_timeout_s: float = 900.0         # bound on image build + pip layer provisioning
    # Per stream (stdout, stderr): head + tail shown. A longer stream is kept whole in a handle,
    # up to SheathConfig.max_spill_bytes.
    max_output_bytes: int = 10_000

    @property
    def effective_build_on_demand(self) -> bool:
        if self.build_on_demand is not None:
            return self.build_on_demand
        return not self.require_isolation


@dataclass
class FetchConfig:
    max_bytes: int = 10_000_000
    timeout_s: float = 30.0
    allowed_schemes: tuple[str, ...] = ("http", "https")
    # Hostnames or CIDRs exempted from the internal-address denylist. Empty by default:
    # internal data sources are a legitimate use case, but they must be named explicitly.
    allow_private_hosts: tuple[str, ...] = ()
    max_redirects: int = 5
    total_timeout_s: float = 120.0        # wall-clock bound on one fetch, all hops included
    max_bytes_ceiling: int = 100_000_000  # hard cap on a per-call max_bytes the model supplies
    # Exact hostnames whose content is labelled trusted, on every port and path, but only over
    # https, redirects included. Not ``allow_private_hosts``: that says a host may be reached, not
    # that what it serves is to be trusted.
    trusted_hosts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_names("FetchConfig.trusted_hosts", self.trusted_hosts)


@dataclass
class SearchConfig:
    provider: str = "tavily"
    api_key: str | None = None
    max_results: int = 5
    timeout_s: float = 20.0


@dataclass
class DocumentConfig:
    # OCR is off by default: born-digital PDFs/Office files get tables and structure from
    # the layout/TableFormer models, so OCR only adds latency + model downloads. Turn it on
    # for scanned/image documents.
    ocr: bool = False


# A handle's digest covers a file in full only up to this size, so no more is scanned whole.
_MAX_SCAN_WHOLE_BYTES = 128 * 1024


@dataclass
class ScreenConfig:
    """The content screen: tool results are labelled by trust and untrusted text is scanned.
    It lowers the risk of planted instructions; it guesses, and does not stop them all."""

    enabled: bool = False
    on_flag: Literal["annotate", "withhold"] = "annotate"
    on_error: Literal["withhold", "pass"] = "withhold"
    scan_whole_bytes: int = 32768     # largest text scanned whole when it arrives
    # For each 8 KiB of text in one batch, or part of it, or for each text if that gives more.
    timeout_s: float = 5.0
    trusted_tools: tuple[str, ...] = ()                    # host tools, by exact name
    trusted_mcp_tools: dict[str, tuple[str, ...]] = field(default_factory=dict)  # by server
    trust_inputs: bool = False        # the default label of uploads and input trees

    def __post_init__(self) -> None:
        for name, allowed in (("on_flag", ("annotate", "withhold")),
                              ("on_error", ("withhold", "pass"))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"ScreenConfig.{name} must be one of "
                                 f"{', '.join(map(repr, allowed))}, got {getattr(self, name)!r}")
        if not self.timeout_s > 0:    # also refuses NaN
            raise ValueError(f"ScreenConfig.timeout_s must be positive, got {self.timeout_s!r}")
        if not 0 <= self.scan_whole_bytes <= _MAX_SCAN_WHOLE_BYTES:
            raise ValueError(f"ScreenConfig.scan_whole_bytes must be from 0 to "
                             f"{_MAX_SCAN_WHOLE_BYTES}, got {self.scan_whole_bytes!r}")
        for name in ("enabled", "trust_inputs"):    # "false" would count as true
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"ScreenConfig.{name} must be True or False, "
                                 f"got {getattr(self, name)!r}")
        _check_names("ScreenConfig.trusted_tools", self.trusted_tools)
        servers = self.trusted_mcp_tools
        if not isinstance(servers, dict) or not all(isinstance(name, str) for name in servers):
            raise ValueError(f"ScreenConfig.trusted_mcp_tools must be a dict of server name to "
                             f"tool names, got {servers!r}")
        for server, names in servers.items():
            _check_names(f"ScreenConfig.trusted_mcp_tools[{server!r}]", names)


@dataclass
class SheathConfig:
    model: str = "gpt-6.1-sol"  # only used by the built-in OpenAI client; ignored when you inject a client
    spill_threshold_bytes: int = 8192          # lower edge: tool returns over this become handles
    max_spill_bytes: int = 100 * 1024 * 1024   # upper edge: a return over this is rejected, not stored;
                                               # saved script output is cut to it
    max_context_window_tokens: int = 128_000
    max_output_tokens: int = 4096
    # Compaction (the framework's context-window strategy). The input budget is the window
    # minus max_output_tokens; past 50% of it, tool-call groups older than the newest
    # keep_last_tool_call_groups are collapsed to summaries; past 80%, the oldest groups are
    # dropped, but never the first user message (the task itself).
    keep_last_tool_call_groups: int = 4
    # Tool loop: MAF ends a turn after this many model round-trips, or after this many tool
    # errors in a row. MAF reads both from the chat client, so they are applied to it (every
    # agent sharing the client sees them). None leaves the client's own setting, which on a
    # fresh client is MAF's default: 40 round-trips and 3 consecutive errors.
    tool_loop_max_iterations: int | None = None
    tool_loop_max_consecutive_errors: int | None = None
    # Sub-agents: tasks allowed to run at once per session, and a bound in seconds on each
    # task's working time, counted from when it gets a slot; time spent waiting on its own
    # sub-agents does not count. None = no bound. A sub-agent's own timeout_s replaces it.
    subagent_max_concurrent: int = 2
    subagent_task_timeout_s: float | None = 600.0
    # Control-plane bounds (parent <-> sandbox channel). These live here rather than on
    # SandboxConfig because they bound the orchestration channel, not a backend's behavior.
    max_emit_bytes: int = 1024 * 1024          # emit payload cap, checked before parsing
    max_control_bytes: int = 8 * 1024 * 1024   # new-handles file read cap
    max_new_handles: int = 256                 # records adopted per run
    max_publish_bytes: int = 100 * 1024 * 1024  # largest file publish_file/publish() will deliver
    max_input_bytes: int = 100 * 1024 * 1024    # largest user upload add_input() will accept
    max_input_tree_files: int = 50_000             # most files add_input_tree() will stage
    max_input_tree_bytes: int = 1024 * 1024 * 1024  # most bytes add_input_tree() will stage
    root_dir: Path | None = None  # None -> a fresh one-shot dir ./.sheath/runs/run-XXXXXXXX
    # Accept a workspace through which what the model writes could run outside the sandbox. By
    # default these raise UnsafeRootError: a root_dir that holds code this Python program loads (a
    # folder it imports from, or its environment), and any workspace, a conversation's too, with a
    # hard link to the Python program itself or a file of sheath or of a package that reads
    # dataframes. With such a link, dataframes from scripts are not kept even if this is set.
    allow_importable_root: bool = False
    cleanup: bool = False  # delete the root on async-context exit, if the session made it
    idle_ttl_s: float | None = None  # continuous-session idle TTL (None = never expire)
    # Leave a continuous conversation's workspace (<root_dir>/.sheath/sessions/<id>) on disk when it is closed or
    # expires, e.g. when the workspace is the audit trail. aopen(keep=...) overrides it.
    keep_conversation_workspaces: bool = False
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    fetch: FetchConfig = field(default_factory=FetchConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    documents: DocumentConfig = field(default_factory=DocumentConfig)
    screen: ScreenConfig = field(default_factory=ScreenConfig)
    # The session transcript, <root>/.sheath/transcript.jsonl: an audit log of the run that is
    # kept or deleted with the workspace. "metadata" leaves out all content (task, text,
    # arguments, results, previews, column names); "off" writes no file.
    transcript: Literal["full", "metadata", "off"] = "full"

    def __post_init__(self) -> None:
        check_transcript_mode(self.transcript)
