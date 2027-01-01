"""A Session bundles one run's root directory, handle store, and sandbox."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import inspect
import hashlib
import logging
import mimetypes
import os
import shutil
import stat
import tempfile
import threading
import warnings
from collections.abc import Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Callable

from . import bundles as _bundles
from . import input_trees as _input_trees
from . import root_lock
from .config import SheathConfig, SandboxConfig
from .handles import Handle, HandleStore
from .parquet_worker import load_packages
from .nofollow import make_folder, walk_everything, walk_files
from .paths import safe_filename, safe_path, validate_segment
from .behaviors import (
    Behaviors,
    WorkspaceTodoStore,
    todo_provider,
    todos_open,
    todos_open_message,
)
from .prompts import PromptOverrides, render
from .publish import OnPublish, PublishError, validate_publication
from .sandbox import (
    ControlPlaneLimits, LocalSubprocessSandbox, NoSandboxIsolationWarning,
    SandboxExecutor, SandboxQuarantinedError, SandboxRuntimeUnavailable,
)
from .screen import (ContentScreen, ScreenState, check_screen, default_screen, gate_provider,
                     refuse_detailed_errors)
from .status import StatusBus, StatusEvent, bind_bus
from .transcript import (Transcript, environment_secrets, record_agent, redact_values,
                         transcript_middleware)
from .trust import (DERIVED, TRUSTED, UNTRUSTED, ToolTrust, TrustMark, TrustRule,
                    mark_builtin, mcp_name)
from .workspace import refuse_host_code

if TYPE_CHECKING:
    from .delegation import Delegation
    from .subagents import SpawnPolicy, SubagentSpec

_DELIVER = "deliver"
_INPUTS = "inputs"
_COPY_CHUNK = 1024 * 1024
# create_harness_agent options that add a capability path around the sandbox, safe_path or egress.
_UNSANDBOXED_KWARGS = frozenset({"shell_executor", "file_access_store", "background_agents"})

_log = logging.getLogger(__name__)

_MAX_LABEL_CHARS = 100


def printable_label(name: Any) -> str:
    """A tool or type name fit for a message or a log line. An MCP server chooses its tools'
    names, so they are cut to 100 characters and control characters are replaced."""
    text = str(name)[:_MAX_LABEL_CHARS]
    return "".join(c if c.isprintable() else "?" for c in text)


def _remove_root_locked(root: Path, lock: Any,
                        check_quarantine: Callable[[], None] | None = None) -> None:
    """Remove ``root`` while holding ``lock`` (the session's ``io_lock``).

    Sync on purpose, and run with ``asyncio.to_thread``: a sync file tool still in flight on a
    worker thread (its task already cancelled) holds the lock, and the directory must not go
    until it has finished. Taking the lock on the event loop would stall the loop instead.

    Best effort: sandboxed code can ``chmod 000`` a directory in the root, so every real
    directory under it is first made listable and writable (everything in the root is owned by
    the host user, so the reset can always succeed). That follows no link, whatever else writes
    in the root meanwhile. Under a quarantined sandbox (a timed-out container that may still be
    running), which ``check_quarantine`` (the sandbox's, called with the lock held) detects, it is
    skipped; a check that fails any other way is treated the same (logged, never raised).
    An entry that still cannot be removed does not stop the walk; everything else goes, and
    a root left behind is logged as a warning rather than raised.
    """
    failures: list[str] = []

    def _record(func: Any, path: str, exc: BaseException) -> None:
        failures.append(f"{path!r}: {type(exc).__name__}")  # repr: names are untrusted

    with lock:
        if not root.exists():
            return
        quarantined = False
        if check_quarantine is not None:
            try:
                check_quarantine()
            except SandboxQuarantinedError as e:
                quarantined = True
                _log.warning("removing %s: the sandbox is quarantined (a container may still "
                             "be writing); permissions not reset, so directories sandboxed code "
                             "made unreadable may be left behind. %s Once the container is "
                             "removed, delete %s to finish cleanup", root, e, root)
            except Exception as e:  # noqa: BLE001 - fail safe: a close path must not raise
                quarantined = True
                _log.warning("removing %s: the quarantine check failed (%s); treating the "
                             "sandbox as quarantined, permissions not reset", root,
                             type(e).__name__)
        if not quarantined:
            _make_tree_writable(root)
        shutil.rmtree(root, onexc=_record)
    if root.exists():
        _log.warning("could not fully remove %s (%d entr%s left: %s)", root, len(failures),
                     "y" if len(failures) == 1 else "ies", "; ".join(failures[:5]))


class _RejectedCompactionSummaryFilter(logging.Filter):
    """Drop agent-framework's "Rejected N compaction summary message(s)" warning.

    The harness agent compacts inside the framework's per-call history middleware, whose
    summaries the outer chat pipeline can never root, so every compacted call logs this, with
    or without an AgentSession. Nothing is lost: compaction is deterministic and simply
    recomputed on the next call, and each call still sends a bounded context.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return not (isinstance(record.msg, str)
                    and record.msg.startswith("Rejected %d compaction summary message(s)"))


def _quiet_rejected_compaction_summaries() -> None:
    framework_logger = logging.getLogger("agent_framework")
    if not any(isinstance(f, _RejectedCompactionSummaryFilter) for f in framework_logger.filters):
        framework_logger.addFilter(_RejectedCompactionSummaryFilter())


def _described(fn: Callable[..., Any], description: str) -> Callable[..., Any]:
    """Built-in ``fn`` with a different model-facing description; the signature is read through
    ``__wrapped__``, so it is unchanged."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)

    wrapper.__doc__ = description
    return mark_builtin(wrapper, fn.sheath_builtin)


_SHEATH_FIXED_KWARGS = frozenset({"disable_todo", "todo_provider", "disable_mode",
                                   "disable_file_memory", "disable_web_search"})


@dataclass
class Session:
    root: Path
    store: HandleStore
    sandbox: SandboxExecutor
    config: SheathConfig
    on_publish: OnPublish | None = None
    # What the host trusts of the top agent's own tools. A declared sub-agent has its spec's.
    tool_trust: ToolTrust = field(default_factory=ToolTrust, init=False, repr=False)
    _mcp_connected: list[Any] = field(default_factory=list, init=False, repr=False)
    # By id of a connected MCP server: what the agents that have it trust of its tools.
    _mcp_trust: dict[int, ToolTrust] = field(default_factory=dict, init=False, repr=False)
    # The tools each agent (by path) and connected MCP server (by id) had, and the servers each
    # agent had, when the names that are trusted were last compared with them.
    _names_checked: dict[str | int | tuple[str, str], frozenset[str | None]] = field(
        default_factory=dict, init=False, repr=False)
    # Told instead of the host: the agent, its MCP server or None, and names no tool has (none if
    # it does not have the server). For the lock's capture, which reports them itself.
    on_unknown_trust: Callable[[str | None, str | None, tuple[str, ...]], None] | None = field(
        default=None, init=False, repr=False)
    status_bus: StatusBus = field(default_factory=StatusBus, init=False, repr=False)
    # Warnings from before anyone subscribed, given when a turn starts.
    _held_events: list[StatusEvent] = field(default_factory=list, init=False, repr=False)
    _status_cm: Any = field(default=None, init=False, repr=False)
    # Serializes parent-side file work in the root with sandbox runs (shared with the sandbox).
    io_lock: Any = field(default_factory=threading.RLock, init=False, repr=False)
    # Sub-agents create_agent built over this session, by name.
    subagent_names: tuple[str, ...] = field(default=(), init=False)
    # Sub-agent runs registered by ConfinedSubagent, queued or running.
    _subagent_tasks: set[asyncio.Task] = field(default_factory=set, init=False, repr=False)
    # Shared-workspace tracking (sheath.tools.files), guarded by io_lock: root-relative path ->
    # (last writer, sha256); and (agent, path) -> sha256 that agent last read or wrote.
    _file_writers: dict = field(default_factory=dict, init=False, repr=False)
    _file_seen: dict = field(default_factory=dict, init=False, repr=False)
    # Todo lists (sheath.behaviors), by todo_key: key -> (items, next id).
    todo_lists: dict = field(default_factory=dict, init=False, repr=False)
    # Problems with tool results in the current turn, for the host (Result.warnings). One list
    # for the agent and its sub-agents; Conversation clears it when a turn starts.
    result_warnings: list[str] = field(default_factory=list, init=False, repr=False)
    # Whether ``root`` was there before this session: then the cleanup policy leaves it alone.
    root_pre_existing: bool = field(default=False, init=False, repr=False)
    # The log of this session's runs; None when config.transcript is "off".
    transcript: Transcript | None = field(default=None, init=False, repr=False)
    # Why the transcript stopped, until a turn's Result.warnings has said so.
    _transcript_failure: str | None = field(default=None, init=False, repr=False)
    # What every agent's results are scanned with; None when config.screen.enabled is off.
    screen_state: ScreenState | None = field(default=None, init=False, repr=False)
    # The agent tree and its tasks (sheath.delegation), created on first use.
    _delegation: Any = field(default=None, init=False, repr=False)
    # The subagent_max_concurrent semaphore, created lazily inside the running loop.
    _subagent_slots: Any = field(default=None, init=False, repr=False)

    @classmethod
    def create(cls, config: SheathConfig, *, on_publish: OnPublish | None = None,
               bundles: tuple[str, ...] | None = None, secrets: Iterable[str] = (),
               transcript_redact: Callable[[str], str] | None = None,
               trust_rules: Mapping[str | tuple[str, str], TrustRule] | None = None,
               screen: ContentScreen | None = None) -> "Session":
        """Open the workspace. Sandbox ``publish()`` is enabled only when ``on_publish`` is set
        and the ``deliver`` bundle is selected (``bundles=None`` means all bundles).

        The transcript never holds ``secrets``, ``config.search.api_key`` or the values of
        variables named like secrets in the environment or ``./.env``; each string in it then
        goes through ``transcript_redact``. This is best effort: see ``sheath.transcript``.

        ``trust_rules`` decide per call whether one of the top agent's tools is trusted: a
        function of the call's arguments, by a host tool's name or by ``(server, tool)`` for an
        MCP tool. They go before the lists in ``config.screen``. An argument the model left out
        is absent from the dict: test for the value you want, never for the absence of a bad one.
        One that the host fills in with ``function_invocation_kwargs`` is not in the dict either.
        See ``sheath.trust.ToolTrust``.

        ``screen`` scans untrusted tool results when ``config.screen.enabled`` is set, and is
        not used otherwise. ``None``: the classifier of the ``sheath[screen]`` extra, or
        ``ScreenUnavailable`` if that is not installed. One screen can serve several sessions:
        closing a session does not close it."""
        tool_trust = ToolTrust(tools=config.screen.trusted_tools,
                               mcp_tools=config.screen.trusted_mcp_tools,
                               rules={} if trust_rules is None else trust_rules)
        from .screen_judge import check_client  # local: it imports this module -> circular

        if screen is not None:
            check_screen(screen)
            if config.screen.enabled:
                check_client(screen)
        elif config.screen.enabled:
            screen = default_screen()   # before there is a workspace to leave behind
        load_packages()   # before there is a folder that scripts can write to
        root, pre_existing = _resolve_root(config)
        contained = config.sandbox.backend == "container"   # scripts can't write in .sheath/
        # The root has to exist before the HandleStore, which has to exist before the
        # sandbox -- so it cannot simply be created last. Instead, a root this call brought
        # into being is removed again if anything downstream fails. Without that, every
        # failed start on a machine with no container runtime left an empty
        # .sheath/runs/run-XXXX behind, one per attempt. A root that already existed (a pinned
        # root_dir, a resumed thread) is never touched: it is not ours to delete.
        try:
            store = HandleStore(root, allow_links=config.allow_importable_root,
                                believe_trust=contained)
            if pre_existing:
                root_lock.join(root)
            limits = ControlPlaneLimits(max_emit_bytes=config.max_emit_bytes,
                                        max_control_bytes=config.max_control_bytes,
                                        max_new_handles=config.max_new_handles,
                                        max_spool_bytes=config.max_spill_bytes)
            sandbox = _build_sandbox(root, store, config.sandbox, limits)
        except BaseException:
            # Not if it holds a file: another session has joined it since (root_lock.join).
            if not pre_existing and not _holds_a_file(root):
                shutil.rmtree(root, ignore_errors=True)
            raise
        session = cls(root=root, store=store, sandbox=sandbox, config=config,
                      on_publish=on_publish)
        session.tool_trust = tool_trust
        session.root_pre_existing = pre_existing
        if config.screen.enabled:
            session.screen_state = ScreenState(session, screen, config.screen)
        session._start_mark(tracked=config.screen.enabled and contained
                            and not config.sandbox.network)
        if hasattr(sandbox, "lock"):
            session.io_lock = sandbox.lock        # one lock for sandbox runs + parent file work
        deliver = bundles is None or _DELIVER in _bundles.selected_bundles(bundles)
        if on_publish is not None and deliver and hasattr(sandbox, "publisher"):
            sandbox.publisher = session.publish   # enables publish() inside run_python
        if config.transcript != "off":
            session._open_transcript([*secrets, config.search.api_key, *environment_secrets()],
                                     transcript_redact)
        store.opened()      # last, as a start that fails has run no script
        return session

    def _start_mark(self, *, tracked: bool) -> None:
        """Settle whether the workspace may hold untrusted content. If this session is not
        ``tracked`` (the content screen is off, or scripts can get text from elsewhere), it does
        from here on. An existing root says so itself: without a state file it is marked."""
        if not tracked:
            self.mark.start(clean=False)
        elif not self.root_pre_existing:
            self.mark.start(clean=True)
        elif any(not tree.trusted for tree in self.input_trees.values()):
            self.mark.set()

    @property
    def mark(self) -> TrustMark:
        """Whether this workspace holds untrusted content, for every session on it."""
        return self.store.mark

    @property
    def trust_rules(self) -> Mapping[str | tuple[str, str], TrustRule]:
        """The rules this session was created with."""
        return self.tool_trust.rules

    def label_at(self, rel: str) -> tuple[str, str | None]:
        """The trust label of the workspace file ``rel`` (relative to the root, links resolved),
        and the id of the handle whose file it is. A file that belongs to no handle and no input
        tree is ``derived``: any script may have written it."""
        handle = self.store.handle_at(rel)
        if handle is not None:
            return self.store.trust_of(handle.id), handle.id
        parts = PurePosixPath(rel).parts
        if len(parts) > 1 and parts[0] == _INPUTS and ".." not in parts:
            tree = self.input_trees.get(parts[1])
            if tree is not None:
                return TRUSTED if tree.trusted else UNTRUSTED, None
        return DERIVED, None

    def _open_transcript(self, secrets: Iterable[str | None],
                         redact: Callable[[str], str] | None) -> None:
        self.transcript = Transcript(self.root, self.config.transcript,
                                     on_failure=self._transcript_failed)
        self.transcript.add_redactor(redact_values(secrets))
        if redact is not None:
            self.transcript.add_redactor(redact)
        self.store.on_create = self.transcript.handle_created

    def _transcript_failed(self, message: str) -> None:
        self._transcript_failure = message
        self.warn_result("transcript", message)

    @property
    def handles(self) -> dict[str, Any]:
        """Handle summaries produced during the run, by id."""
        return self.store.manifest()

    @property
    def artifacts(self) -> list[str]:
        """User-meaningful files under root, excluding handle storage, inputs and scratch, and
        what lies too deep to reach (see ``nofollow.walk``)."""
        out: list[str] = []
        for p in walk_files(self.root, self.root, lambda beyond: None):
            rel = p.relative_to(self.root)
            top = rel.parts[0]
            if top in ("handles", "inputs", ".scripts", ".sheath") or top.startswith("_"):
                continue
            out.append(rel.as_posix())
        return out

    @contextmanager
    def file_io(self) -> Iterator[None]:
        """Hold ``io_lock`` for parent-side file work in the root, after the sandbox's
        quarantine check: while a timed-out container may still be running in the root,
        this raises ``SandboxQuarantinedError`` instead of letting the work start."""
        with self.io_lock:
            check = getattr(self.sandbox, "check_quarantine", None)
            if check is not None:
                check()
            yield

    @property
    def subagents_running(self) -> int:
        """Sub-agent runs registered with this session, queued or running."""
        return len(self._subagent_tasks)

    def subscribe(self, callback: Callable[[StatusEvent], None]) -> Callable[[], None]:
        """Register a status subscriber; returns a zero-arg unsubscribe handle."""
        return self.status_bus.subscribe(callback)

    def warn_result(self, tool: str, message: str) -> None:
        """Tell the host about a problem with ``tool``'s result: an entry in
        ``result_warnings``, a log warning and a status event. ``message`` must not quote the
        result. Safe to call from any thread."""
        tool = printable_label(tool)
        self.result_warnings.append(f"{tool}: {message}")
        _log.warning("%s: %s", tool, message)
        self.status_bus.emit(StatusEvent(tool=tool, message=f"warning: {message}"))

    def _check_trusted_names(self, trust: ToolTrust, functions: list, *, agent: str | None,
                             server: str | None = None, key: str | int) -> None:
        """Warn of names in ``trust`` that no tool has: ``functions`` are the host tools of
        ``agent``, or the tools of its MCP ``server``. Once, and again if there are others."""
        have = frozenset(mcp_name(f) if server is not None else f.name for f in functions)
        unknown = trust.unmatched(functions, server) if self._to_check(key, have) else ()
        if unknown and self.on_unknown_trust is not None:
            self.on_unknown_trust(agent, server, unknown)
        elif unknown and server is None:
            self._warn_of_trust("sheath", agent, "names that no host tool of this agent has",
                                unknown)
        elif unknown:
            self._warn_of_trust(f"mcp:{printable_label(server)}", agent, "names that no tool of "
                                "this server has (its own names count, without a prefix)", unknown)

    def _check_trusted_servers(self, trust: ToolTrust, servers: set[str], *, agent: str | None,
                               path: str) -> None:
        """Warn of MCP servers named in ``trust`` that the agent at ``path`` does not have, given
        those it has: a rule for one leaves the tool it was meant for to the lists."""
        absent = (sorted(trust.servers() - servers)
                  if self._to_check(("servers", path), frozenset(servers)) else [])
        if absent and self.on_unknown_trust is not None:
            for server in absent:
                self.on_unknown_trust(agent, server, ())
        elif absent:
            self._warn_of_trust("sheath", agent, "MCP servers that this agent does not have",
                                absent)

    def _to_check(self, key: str | int | tuple[str, str], have: frozenset[str | None]) -> bool:
        """Whether trust is to be compared with the names in ``have``: only while results are
        scanned, and not again with the same ones."""
        if not self.config.screen.enabled or self._names_checked.get(key) == have:
            return False
        self._names_checked[key] = have
        return True

    def _warn_of_trust(self, where: str, agent: str | None, what: str,
                       names: Iterable[str]) -> None:
        message = f"trust is set for {what}: " + ", ".join(map(printable_label, names))
        _log.warning("%s%s: %s", where, f" ({printable_label(agent)})" if agent else "", message)
        event = StatusEvent(tool=where, message=f"warning: {message}", agent=agent)
        if self.status_bus.heard:
            self.status_bus.emit(event)
        else:
            self._held_events.append(event)

    def start_turn(self) -> None:
        """Forget the last turn's warnings, but not that the transcript stopped after it. Give
        the events that were held while nobody listened."""
        held, self._held_events = self._held_events, []
        for event in held:
            self.status_bus.emit(event)
        self.result_warnings.clear()
        if self.screen_state is not None:
            self.screen_state.start_turn()
        if self._transcript_failure is not None:
            self.result_warnings.append(f"transcript: {self._transcript_failure}")

    def finish_turn(self, error: str | None) -> list[str]:
        """Record the turn's outcome for the host, and return its warnings."""
        if self.screen_state is not None and (screened := self.screen_state.turn_warning()):
            self.result_warnings.append(screened)
        if self.transcript is not None:
            self.transcript.write("result", ok=error is None, error=error,
                                  warnings=list(self.result_warnings))
        self._transcript_failure = None
        return list(self.result_warnings)

    def streams_end_here(self) -> AbstractContextManager[None]:
        """See ``Transcript.streams_end_here``."""
        return nullcontext() if self.transcript is None else self.transcript.streams_end_here()

    @property
    def delegation(self) -> "Delegation":
        """This session's agent tree and tasks (``sheath.delegation.Delegation``)."""
        if self._delegation is None:
            from .delegation import Delegation  # local: agent_framework is a heavy import
            self._delegation = Delegation(self)
        return self._delegation

    async def cancel_subagents(self) -> None:
        """Cancel every running sub-agent task and wait for it, bounded by
        ``sheath.delegation.CANCEL_WAIT_S``. A task still pending after that is logged and
        left. See ``Delegation.cancel_all``."""
        await self.delegation.cancel_all()

    async def release_subagents(self, agent_session: Any) -> None:
        """Cancel this conversation's running sub-agent tasks and refuse new ones; for a
        closing conversation. ``agent_session`` is the conversation's ``AgentSession``; task
        state lives in this session, so every task goes. Failures are logged, not raised."""
        try:
            self.delegation.closed = True
            await self.delegation.cancel_all()
        except Exception:  # noqa: BLE001 - best-effort teardown
            _log.warning("releasing sub-agent tasks failed", exc_info=True)

    async def aclose(self) -> None:
        """Cancel sub-agent tasks, close every connected MCP server, stop the store's reader
        process, close the transcript, then honor the cleanup policy. In that order: no sub-agent
        outlives its MCP servers or its root, and the transcript has what ran until then. A task
        that cannot be stopped is no longer recorded.

        Removing the root is best effort, as for ``Conversation.aclose``: an entry that cannot
        be removed is skipped, and a root left behind is logged as a warning, not raised."""
        try:
            self.delegation.closed = True      # no new task starts once it closes
            await self.cancel_subagents()
        finally:
            for tool in self._mcp_connected:
                try:
                    await tool.close()
                except Exception:  # noqa: BLE001 - best-effort teardown
                    pass
            self._mcp_connected.clear()
            self._mcp_trust.clear()
            self._names_checked.clear()
            self._close_screen()
            await asyncio.to_thread(self.store.close)
            self._close_transcript()
            if self.config.cleanup and not self.root_pre_existing:
                await asyncio.to_thread(_remove_root_locked, self.root, self.io_lock,
                                        getattr(self.sandbox, "check_quarantine", None))

    def _close_screen(self) -> None:
        if self.screen_state is not None:
            self.screen_state.close()

    def _close_transcript(self) -> None:
        if self.transcript is not None:
            self.transcript.close()

    def _unavailable_bundles(self) -> tuple[str, ...]:
        """Bundles that are selected-but-inert: ``deliver`` needs a host publish callback."""
        return () if self.on_publish is not None else (_DELIVER,)

    def tools(self, *bundles: str, overrides: PromptOverrides | None = None) -> list:
        """The built-in tool callables for the selected bundles (default: all).

        ``overrides`` may replace a tool's model-facing description; one for a tool that is not
        selected is ignored."""
        from .tools.registry import build_tools  # local import avoids circular dependency
        wanted = _bundles.tool_names_for(bundles, exclude=self._unavailable_bundles())
        out = []
        for t in build_tools(self):
            if t.__name__ not in wanted:
                continue
            desc = overrides.tool_description(t.__name__) if overrides else None
            if desc is None:
                # The docstring as the model reads it, the same on every Python version.
                desc = inspect.cleandoc(t.__doc__ or "")
                if desc != t.__doc__:
                    t = _described(t, desc)
            else:
                t = _described(t, desc)
            out.append(t)
        return out

    def sheath_instructions(self, *bundles: str, overrides: PromptOverrides | None = None) -> str:
        """The operating-manual text (core + selected bundles)."""
        return _bundles.instructions_for(bundles, exclude=self._unavailable_bundles(),
                                         overrides=overrides)

    def harness_fragments(self, *bundles: str, behaviors: Behaviors | None = None,
                          overrides: PromptOverrides | None = None) -> list[tuple[str, str]]:
        """``(fragment name, rendered text)`` of every fragment in an agent's harness
        instructions, in order: core, the selected bundles, the content screen's if it is on,
        then the plan and verify behaviors. ``create_agent`` joins the non-empty ones (a
        sub-agent's preamble follows)."""
        behaviors = behaviors or Behaviors()
        parts = _bundles.instruction_fragments(bundles, exclude=self._unavailable_bundles(),
                                               overrides=overrides)
        for flag, fragment in ((self.config.screen.enabled, "screen"),
                               (behaviors.plan, "behavior.plan"),
                               (behaviors.verify, "behavior.verify")):
            if flag:
                parts.append((fragment, render(fragment, overrides)))
        return parts

    def publish(self, path: str, *, name: str | None = None, description: str | None = None,
                source: str) -> dict:
        """Validate a workspace file and deliver it to the host's ``on_publish`` callback.

        Runs synchronously in the calling thread, so host contextvars set before
        ``agent.run`` are visible in the callback (tools run via ``asyncio.to_thread``, which
        copies the context; the callback must therefore be thread-safe). The callback gets a
        private snapshot outside the workspace (``PublishedFile.path``), copied from the
        validated bytes and deleted when the callback returns. Holds the sandbox lock, so no
        sandboxed code runs meanwhile, and refuses while the sandbox is quarantined. Never raises for a bad request or a failing callback:
        the result carries ``error`` so the agent loop can continue.
        """
        if self.on_publish is None:
            return {"error": "publishing is not enabled for this session", "path": path}
        try:
            with self.file_io():
                out = self._publish(path, name=name, description=description, source=source)
        except SandboxQuarantinedError as e:
            return {"error": str(e), "path": path}
        if "error" not in out:
            self.status_bus.emit(StatusEvent(tool="publish_file",
                                             message=f"published {out['name']} "
                                                     f"({out['size']} bytes)"))
        return out

    def _publish(self, path: str, *, name: str | None, description: str | None,
                 source: str) -> dict:
        with tempfile.TemporaryDirectory(prefix="sheath-publish-") as snap:
            try:
                pf = validate_publication(self.root, path, name=name, description=description,
                                          source=source, max_bytes=self.config.max_publish_bytes,
                                          snapshot_dir=Path(snap))
            except PublishError as e:
                return {"error": str(e), "path": path}
            record = {"name": pf.name, "rel_path": pf.rel_path, "size": pf.size,
                      "sha256": pf.sha256, "content_type": pf.content_type}
            try:
                host = self.on_publish(pf)
            except Exception as e:  # noqa: BLE001 - a host failure is reported, not fatal
                return {**record,
                        "error": f"host rejected the publication: {type(e).__name__}: {e}"}
        return {**record, "host": host}

    @property
    def inputs(self) -> dict[str, Handle]:
        """User-provided inputs, keyed by host-supplied ``input_id``."""
        return self.store.inputs()

    def add_input(self, source: Path | bytes, *, input_id: str, name: str,
                  content_type: str | None = None, description: str | None = None,
                  trusted: bool | None = None) -> Handle:
        """Place a user upload at ``inputs/<input_id>/<name>`` and register it as a handle.

        The upload is untrusted and is **never parsed here**: it becomes a ``binary`` handle
        whose preview is built from raw bytes only. Idempotent by ``input_id`` (also across
        restarts, via the manifest). The file is made read-only (``0444``); the container tier
        additionally mounts ``inputs/`` read-only. Not safe to call while a turn is running —
        use ``Conversation.add_input`` / ``aadd_input``, which enforce that. Holds the sandbox
        lock, so no sandboxed code can swap paths under ``inputs/`` while it writes; raises
        ``SandboxQuarantinedError`` while the sandbox is quarantined.

        ``trusted=True`` says that you vouch for the content, so the content screen does not
        scan it; ``None`` means ``config.screen.trust_inputs``. The label is that of the last
        call, so repeating one without ``trusted=`` makes a trusted input untrusted unless
        ``trust_inputs`` is set. One that raises may leave an earlier upload under the same id
        untrusted.
        """
        label = self._input_label(trusted)
        with self._adding():
            return self._add_input(source, input_id=input_id, name=name,
                                   content_type=content_type, description=description,
                                   label=label)

    @contextmanager
    def _adding(self) -> Iterator[None]:
        """``file_io`` for adding an input. An earlier one is made untrusted before it is replaced,
        and stays so if that fails: then the workspace holds something untrusted."""
        with self.file_io():
            try:
                yield
            except BaseException:
                if (any(handle.trust != TRUSTED for handle in self.inputs.values())
                        or any(not tree.trusted for tree in self.input_trees.values())):
                    self.mark.set()
                raise

    def _input_label(self, trusted: bool | None) -> str:
        if trusted is None:
            trusted = self.config.screen.trust_inputs
        if not isinstance(trusted, bool):   # "false" would count as true
            raise TypeError(f"trusted must be True, False or None, got {trusted!r}")
        return TRUSTED if trusted else UNTRUSTED

    def _add_input(self, source: Path | bytes, *, input_id: str, name: str,
                   content_type: str | None, description: str | None, label: str) -> Handle:
        validate_segment(input_id, what="input id")
        if input_id in _input_trees.load(self.root):
            raise ValueError(f"input id {input_id!r} is already used by an input tree")
        filename = safe_filename(name, fallback="upload.bin")
        size = _input_size(source)
        if size > self.config.max_input_bytes:
            raise ValueError(f"input too large ({size} bytes > {self.config.max_input_bytes})")

        # Scripts can write the manifest in the local tier, and could write the one an older
        # version left (handles/_manifest.json), so a recorded input is reused only if its file
        # is really there AND holds the host's bytes; otherwise the host's bytes win. Either way
        # the record is re-derived from the file below.
        existing = self.store.inputs().get(input_id)
        intact = (existing is not None and self._input_intact(existing, input_id)
                  and _same_content(self.root / existing.path, source))
        if label == UNTRUSTED:
            self.mark.set()       # before anyone can read the file
        if existing is not None and (label == UNTRUSTED or not intact):
            self.store.distrust(existing.id)
        if intact:
            target = self.root / existing.path       # idempotent: no copy
            filename = target.name
        else:
            target_dir = self._input_dir(input_id)
            target = target_dir / filename
            _clear_squatter(target)
            fd, tmp = tempfile.mkstemp(dir=target_dir, prefix=".upload_")
            try:
                with os.fdopen(fd, "wb") as out:
                    _copy_bounded(source, out, self.config.max_input_bytes)
                os.chmod(tmp, 0o444)
                os.replace(tmp, target)   # replaces (never writes through) a planted symlink
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise

        # The store derives bytes/preview/digest from `target` itself, by the same
        # describer manifest rehydration uses -- so a reopened store reproduces this record
        # instead of believing the manifest. Only what the host alone knows is passed in.
        return self.store.put_input(
            path=f"{_INPUTS}/{input_id}/{filename}",
            source=f"upload:{filename}", input_id=input_id,
            content_type=content_type or mimetypes.guess_type(filename)[0],
            description=description, replace=existing is not None, trust=label)

    def _input_intact(self, handle: Handle, input_id: str) -> bool:
        """Whether a recorded input still points at its own regular file under inputs/<id>/.

        Scripts can write the manifest in the local tier, and could write the one an older
        version left, so the record is checked against the filesystem instead of being trusted.
        """
        parts = PurePosixPath(handle.path).parts
        if handle.kind != "binary" or len(parts) != 3 or parts[:2] != (_INPUTS, input_id):
            return False
        for rel in (_INPUTS, f"{_INPUTS}/{input_id}"):
            if (self.root / rel).is_symlink():
                return False
        try:
            return stat.S_ISREG(os.lstat(self.root / handle.path).st_mode)
        except OSError:
            return False

    @property
    def input_trees(self) -> dict[str, "_input_trees.InputTree"]:
        """Directory trees staged with ``add_input_tree``, keyed by ``input_id``."""
        return _input_trees.load(self.root, believe_trust=self.store.believe_trust)

    def add_input_tree(self, source: Path | str, *, input_id: str,
                       description: str | None = None,
                       ignore: Callable[[str], bool] | None = None,
                       replace: bool = False,
                       trusted: bool | None = None) -> "_input_trees.InputTree":
        """Copy the directory ``source`` read-only to ``inputs/<input_id>/``.

        Only regular files are copied; symlinks, FIFOs, sockets and devices are skipped and
        never followed. ``ignore(rel_path)`` sees each directory's and file's POSIX path
        relative to ``source``; ``True`` skips it, and a skipped directory is pruned whole.
        Staged files are ``0444`` and directories ``0555``; ``write_file`` and ``edit_file``
        refuse them, and the container tier mounts ``inputs/`` read-only. The tree is not a
        handle: no ``load(id)``. It is excluded from ``artifacts``, and the agent is told
        where it is and that it is data. Bounded by ``max_input_tree_files`` and
        ``max_input_tree_bytes``; exceeding either raises ``ValueError`` and leaves nothing
        behind. A repeat call with the same id returns the existing record without copying,
        unless ``replace``. Holds the sandbox lock, so it raises ``SandboxQuarantinedError``
        while the sandbox is quarantined. Not safe during a turn: use
        ``Conversation.add_input_tree`` / ``aadd_input_tree``.

        ``trusted`` is as for ``add_input``, a repeat call without it included, with two
        differences. A repeat call that copies nothing can make the tree untrusted but not trusted, as nobody compared the files. In
        the ``local`` sandbox a tree is never trusted, since scripts can change it.
        """
        label = self._input_label(trusted)
        with self._adding():
            return self._add_input_tree(Path(source), input_id=input_id,
                                        description=description, ignore=ignore,
                                        replace=replace, label=label)

    def _add_input_tree(self, source: Path, *, input_id: str, description: str | None,
                        ignore: Callable[[str], bool] | None,
                        replace: bool, label: str) -> "_input_trees.InputTree":
        validate_segment(input_id, what="input id")
        if not source.is_dir():
            raise ValueError(f"input tree source must be a directory: {str(source)!r}")
        source = source.resolve()
        if self.root.resolve().is_relative_to(source):
            raise ValueError(f"input tree source {str(source)!r} contains the session root")
        if input_id in self.store.inputs():
            raise ValueError(f"input id {input_id!r} is already used by a single-file input")
        trees = self.input_trees
        if label == UNTRUSTED:
            self.mark.set()       # before anyone can read the files
        old = trees.get(input_id)
        if old is not None and old.trusted and (label == UNTRUSTED or replace):
            # Before anything is copied: if that fails, the old label must not stay.
            trees[input_id] = dataclasses.replace(old, trusted=False)
            _input_trees.save(self.root, trees)
        if old is not None and not replace:
            return trees[input_id]
        _ensure_real_dir(self.root / _INPUTS)
        files, total, folder = _input_trees.stage(
            self.root, source, input_id=input_id, ignore=ignore,
            max_files=self.config.max_input_tree_files,
            max_bytes=self.config.max_input_tree_bytes)
        tree = _input_trees.InputTree(input_id=input_id, path=f"{_INPUTS}/{input_id}",
                                      files=files, bytes=total, source=str(source),
                                      description=description,
                                      trusted=label == TRUSTED and self.store.believe_trust,
                                      folder=folder)
        # Read again: another session may have made one of them untrusted during the copy.
        trees = self.input_trees
        trees[input_id] = tree
        _input_trees.save(self.root, trees)
        return tree

    def _input_dir(self, input_id: str) -> Path:
        """Create and return ``<root>/inputs/<input_id>`` as real, writable directories.

        Sandboxed code may have left a symlink, file, or read-only directory at either level;
        under the session lock it is removed (never followed) or repaired, so an upload can
        never be blocked or redirected.
        """
        path = self.root
        for part in (_INPUTS, input_id):
            path = path / part
            _ensure_real_dir(path)
        return path

    async def create_agent(
        self,
        client: Any,
        *,
        agent_instructions: str | None = None,
        tools: list | None = None,
        bundles: tuple[str, ...] = ("code", "files", "web"),
        name: str = "data-integrator",
        subagents: Mapping[str, "SubagentSpec"] | None = None,
        client_factory: Callable[[str], Any] | None = None,
        spawn: "SpawnPolicy | None" = None,
        prompt_overrides: PromptOverrides | None = None,
        behaviors: Behaviors | None = None,
        subagent_middleware: Callable[[str], Any] | None = None,
        _mcp_agent: str | None = None,
        _harness_extra: str | None = None,
        _agent_path: str = "",
        _prebuilt_tools: list | None = None,
        _node: Any = None,
        _message_node: Any = None,
        _trust: ToolTrust | None = None,
        **maf_kwargs: Any,
    ):
        """Build a MAF agent over the selected bundles plus developer tools/MCP.

        Plain callables are spill-wrapped; MCP servers are connected and their tools get
        the spill parser (Task 5). Operational instructions ride in ``sheath_instructions``.

        ``subagents`` names sub-agents the model may delegate to. Each is built here, over this
        same session, so it can do nothing this agent could not; each gets a client of its own,
        ``spec.client`` or ``client_factory(spec.model or config.model)``. While a delegated
        task is still running, the agent is re-run rather than allowed to finish.

        ``spawn`` (a ``SpawnPolicy``) gives the agent ``spawn_subagent``, to create sub-agents
        of its own at runtime within the policy's bounds; each gets a client of its own from
        ``client_factory(model)``, so a policy needs a factory. ``None``: no such tool, and a
        spec with ``can_spawn`` raises ``ValueError``.

        ``prompt_overrides`` (a ``PromptOverrides``) replaces or extends the instruction texts
        and built-in tool descriptions this agent is given.

        ``behaviors`` (a ``Behaviors``) turns on opt-in plan, todos and verify instructions; todos
        also gives the agent the todo tools, kept on this session. With verify and todos both on,
        the agent is re-run rather than allowed to finish while it has open todos (bounded by
        ``loop_max_iterations``; a caller's ``loop_should_continue`` turns this off, with a
        warning).

        Neither reaches a declared sub-agent, which takes its own from its ``SubagentSpec``. A
        spawned sub-agent gets its creator's, and each task of a sub-agent has a todo list of
        its own.

        ``subagent_middleware`` is called with each sub-agent's path (declared and spawned, at
        every depth) and returns that sub-agent's own middleware; the caller's ``middleware``
        applies to this agent only. One per session.

        ``_prebuilt_tools`` are tool objects another agent already built (spill-wrapped, or
        connected MCP functions), handed down as they are.

        ``_node`` is the ``AgentNode`` of a sub-agent being built that may spawn its own: it
        gets the delegation tools and the parent-wait loop bound to that node, exactly as a
        delegating top agent does, so it waits for its own sub-agents before reporting.

        ``_message_node`` is the ``AgentNode`` of any sub-agent being built: it gets
        ``send_message`` (and ``set_message_permissions`` when it has or may create sub-agents)
        whenever the session has a spawn policy. A top agent with a tree gets them likewise.

        ``_trust`` is what a sub-agent being built trusts of ``tools``, instead of the session's
        settings, which are for the top agent. A prebuilt tool keeps its own.
        """
        from agent_framework import create_harness_agent  # local: heavy dep, imported at call time

        from .spill import looks_like_mcp, spill_tool  # local: spill imports Session -> circular at module level

        refused = sorted(_UNSANDBOXED_KWARGS & maf_kwargs.keys())
        if refused:
            raise TypeError(
                f"{', '.join(refused)}: refused, would give the model shell, file or agent access "
                "outside the sandbox, safe_path and egress checks")
        check_behavior_types(behaviors, prompt_overrides)
        fixed = sorted(_SHEATH_FIXED_KWARGS & maf_kwargs.keys())
        if fixed:
            raise TypeError(f"{', '.join(fixed)}: set by sheath; turn todos on with "
                            "behaviors=Behaviors(todos=True)")
        if self.config.screen.enabled:
            if self.screen_state is None:
                raise RuntimeError("the content screen is on (ScreenConfig.enabled), but this "
                                   "session has none: open it with Session.create")
            refuse_detailed_errors(client, name)
        behaviors = behaviors or Behaviors()
        _quiet_rejected_compaction_summaries()
        if subagent_middleware is not None and not callable(subagent_middleware):
            raise TypeError("subagent_middleware must be a callable taking a sub-agent's path "
                            "and returning a list of middleware")
        if (subagents or spawn is not None) and maf_kwargs.get("middleware") \
                and subagent_middleware is None and self.delegation.subagent_middleware is None:
            warnings.warn(
                "middleware passed to create_agent applies to this agent only, not to its "
                "sub-agents; pass subagent_middleware=<path -> list> to give each sub-agent its "
                "own", UserWarning, stacklevel=2)
        if subagent_middleware is not None and (subagents or spawn is not None):
            d = self.delegation
            if d.subagent_middleware is not None and d.subagent_middleware is not \
                    subagent_middleware:
                raise ValueError("this session already has a different subagent_middleware; "
                                 "a session takes one, shared by every agent in it")
            d.subagent_middleware = subagent_middleware
        policy_known = spawn is not None or (
            self._delegation is not None and self._delegation.policy is not None)
        granted = [n for n, sp in (subagents or {}).items() if getattr(sp, "message_to", ())]
        if granted and not policy_known:
            raise ValueError(
                f"sub-agent(s) {granted} set message_to, but messaging needs a SpawnPolicy: "
                "pass spawn=SpawnPolicy(...) (and a client_factory) to create_agent, or drop "
                "message_to")
        # Only this call's spawn gives them the tool: a policy an earlier call set does not.
        spawners = [n for n, sp in (subagents or {}).items() if getattr(sp, "can_spawn", False)]
        if spawners and spawn is None:
            raise ValueError(
                f"sub-agent(s) {spawners} set can_spawn, which needs a SpawnPolicy: pass "
                "spawn=SpawnPolicy(...) (and a client_factory) to create_agent, or set "
                "can_spawn=False")
        if subagents or spawn is not None:
            from .subagents import validate_delegation_config
            validate_delegation_config(self.config)
        if spawn is not None:
            from .subagents import validate_spawn_policy
            validate_spawn_policy(spawn, client_factory)
            self._set_spawn_policy(spawn, client_factory, check_only=True)   # before building
        wait_timeout = maf_kwargs.pop("background_agents_wait_timeout_seconds", None)
        providers: list = []
        top = None
        if subagents or spawn is not None:
            top = self.delegation.top(name)
            top.client = client
            top.bundles = _bundles.selected_bundles(bundles)
            top.prompt_overrides = prompt_overrides
            top.behaviors = behaviors
            if subagents:
                await self._build_subagents(client, subagents, top=top, bundles=bundles,
                                            client_factory=client_factory, spawn=spawn)
            if spawn is not None:
                self._set_spawn_policy(spawn, client_factory)
                top.can_spawn = True
            providers.append(self._delegation_provider(top, wait_timeout))
        elif _node is not None:
            providers.append(self._delegation_provider(_node, wait_timeout))
        loop_conditions: list[tuple[Callable[..., bool], Callable[..., str | None]]] = []
        delegating = top if top is not None else _node
        if delegating is not None:
            from .delegation import tasks_running, tasks_running_message
            loop_conditions.append((tasks_running(delegating),
                                    tasks_running_message(delegating)))
        gated = behaviors.verify and behaviors.todos
        if gated:
            loop_conditions.append((todos_open(self.todo_lists, _agent_path),
                                    todos_open_message(self.todo_lists, _agent_path)))
        _add_loop(maf_kwargs, loop_conditions,
                  replaced_warning=_GATE_REPLACED_WARNING if gated else None)
        message_node = top if top is not None else (_node or _message_node)
        if message_node is not None:
            from .delegation import MessagingProvider
            # Offers nothing until the session has a spawn policy (checked at each run).
            msg_kw = {} if wait_timeout is None else {"wait_timeout_s": wait_timeout}
            providers.append(MessagingProvider(self.delegation, message_node, **msg_kw))
        builtin = self.tools(*bundles, overrides=prompt_overrides)
        trust = _trust or (ToolTrust() if _agent_path else self.tool_trust)
        ambiguous = _ambiguous_servers([t for t in tools or [] if looks_like_mcp(t)])
        distrusted = ambiguous & trust.servers()
        if distrusted:
            _log.warning("more than one MCP server is named %s: none of their tools is trusted",
                         " or ".join(sorted(distrusted)))
        external: list = []
        hosts: list = []
        for tool in tools or []:
            if looks_like_mcp(tool):
                external.extend(await self._attach_mcp(
                    tool, agent=_mcp_agent,
                    trust=None if _server_name(tool) in ambiguous else trust))
            else:
                external.append(spill_tool(self, tool, trust))
                hosts.append(external[-1])
        self._check_trusted_names(trust, hosts, agent=_mcp_agent, key=_agent_path)
        self._check_trusted_servers(
            trust, {_server_name(t) for t in tools or [] if looks_like_mcp(t)},
            agent=_mcp_agent, path=_agent_path)
        external.extend(_prebuilt_tools or [])

        _apply_tool_loop_limits(client, self.config)
        if _node is not None:
            # The tools it may hand down, by name: the objects it was itself given.
            _node.tool_objects = {t.name: t for t in external}
        if top is not None:
            # The tools this agent may hand down, by name: the objects it was itself given.
            top.tool_objects = {t.name: t for t in external}
            if spawn is not None:
                from .delegation import Limits
                top.limits = Limits(timeout_s=self.config.subagent_task_timeout_s,
                                    max_round_trips=_round_trips(client),
                                    subtree_allowance=spawn.max_subagents,
                                    remaining_depth=spawn.max_depth,
                                    timeout_name="subagent_task_timeout_s")
        # Announce staged input trees on every run (a tree staged between turns included).
        maf_kwargs["context_providers"] = [*(maf_kwargs.get("context_providers") or []),
                                           _input_trees.context_provider(self, prompt_overrides),
                                           *providers]
        if self.screen_state is not None:
            maf_kwargs["context_providers"].append(gate_provider(self.screen_state))   # the last
        maf_kwargs.setdefault("max_context_window_tokens", self.config.max_context_window_tokens)
        maf_kwargs.setdefault("max_output_tokens", self.config.max_output_tokens)
        _default_compaction(maf_kwargs, self.config.keep_last_tool_call_groups)
        # The framework wires a tool-approval middleware by default that raises unless every
        # run() is given an AgentSession. We have no approval flow, and the returned agent is
        # public API, so keep it off: callers can run() it bare.
        maf_kwargs.setdefault("disable_tool_auto_approval", True)
        # The built-in OpenAI client stores conversations at OpenAI by default. This agent sends
        # fetched web content, documents and workspace data, so keep history local unless the
        # caller opts in with default_options={"store": True}. Merge, don't replace: the caller's
        # other chat options must survive. Connectors without the option are not sent it (some
        # reject unknown options), and {"store": None} drops it for any client: the framework
        # leaves None options out of the request.
        options = dict(maf_kwargs.get("default_options") or {})
        if "store" not in options and not _lacks_store_option(client):
            options["store"] = False
        maf_kwargs["default_options"] = options
        # A fragment a host blanked out (Override(replace="")) leaves no empty paragraph.
        harness_parts = [text for _, text in self.harness_fragments(
            *bundles, behaviors=behaviors, overrides=prompt_overrides)]
        harness_parts.append(_harness_extra or "")
        harness_instructions = "\n\n".join(p for p in harness_parts if p)
        todo_kwargs: dict[str, Any] = {"disable_todo": True}
        if behaviors.todos:
            todo_kwargs = {"disable_todo": False, "todo_provider": todo_provider(
                render("behavior.todos", prompt_overrides),
                WorkspaceTodoStore(self.todo_lists, _agent_path))}
        # The recorder is outside the caller's middleware, so it sees what the agent gets from
        # them. Its turn middleware goes outside the framework's too: one run is one turn,
        # however often a loop repeats it. A model request the framework repeats is several.
        # What a request finally holds is read inside the caller's middleware.
        turn, recorders = None, transcript_middleware(self, _agent_path, prompt_overrides)
        if recorders:
            turn, *outside, inside = recorders
            maf_kwargs["middleware"] = [*outside, *(maf_kwargs.get("middleware") or []), inside]
        agent = create_harness_agent(
            client,
            name=name,
            harness_instructions=harness_instructions,
            agent_instructions=agent_instructions,
            tools=builtin + external,
            **todo_kwargs,
            disable_mode=True,
            disable_file_memory=True,
            disable_web_search=True,
            **maf_kwargs,
        )
        if turn is not None:
            agent.middleware = [turn, *(agent.middleware or [])]
            if not _agent_path:   # a sub-agent is described when it first runs
                record_agent(self, agent)
        return agent

    def _set_spawn_policy(self, spawn: "SpawnPolicy",
                          client_factory: Callable[[str], Any] | None, *,
                          check_only: bool = False) -> None:
        """One policy and factory per session: its spawn budget is one per conversation.
        With ``check_only`` it raises on a conflict and sets nothing."""
        d = self.delegation
        # The policy by value (a frozen dataclass: an equal one is the same policy); the
        # factory by identity.
        if d.policy is not None and (d.policy != spawn
                                     or d.client_factory is not client_factory):
            raise ValueError("this session already has a different SpawnPolicy or "
                             "client_factory; a session takes one, shared by every agent "
                             "built on it")
        if not check_only:
            d.policy, d.client_factory = spawn, client_factory

    def _delegation_provider(self, top: Any, wait_timeout: Any) -> Any:
        from .delegation import DelegationProvider

        provider_kw = {} if wait_timeout is None else {"wait_timeout_s": wait_timeout}
        return DelegationProvider(self.delegation, top, **provider_kw)

    async def _build_subagents(self, client: Any, subagents: Mapping[str, "SubagentSpec"], *,
                               top: Any, bundles: tuple[str, ...],
                               client_factory: Callable[[str], Any] | None,
                               spawn: "SpawnPolicy | None" = None) -> None:
        """Validate the specs and build each sub-agent over this session as a node under
        ``top``. A spec with ``can_spawn`` gets ``spawn_subagent`` when there is a policy whose
        ``max_depth`` leaves a level beneath it."""
        from .api import expand_tools  # local: api imports session
        from .bundles import subagent_instructions
        from .delegation import AgentNode, Limits, middleware_for
        from .subagents import ConfinedSubagent, _ToolActivity, validate_subagents

        clients = validate_subagents(subagents, parent_bundles=bundles, parent_client=client,
                                     client_factory=client_factory, config=self.config)
        delegation = self.delegation
        taken = [n for n in subagents if delegation.node(n) is not None]
        if taken:
            raise ValueError(f"sub-agent names {taken} are already used in this session")
        depth_left = spawn.max_depth - 1 if spawn is not None else 0
        # Host grants: normalized (and refused) before anything is built.
        grants: dict[str, list[str]] = {}
        for sub_name, spec in subagents.items():
            raw = spec.write_to
            got = delegation.write_grants(top, list(raw) if isinstance(raw, (list, tuple))
                                          else raw)
            if isinstance(got, str):
                raise ValueError(f"sub-agent {sub_name!r}: {got.removeprefix('Error: ')}")
            grants[sub_name] = got
        mws = {sub_name: middleware_for(delegation.subagent_middleware, sub_name)
               for sub_name in subagents}
        for sub_name, spec in subagents.items():
            sub_client = clients[sub_name]
            sub_bundles = spec.bundles or bundles
            can_spawn = bool(spec.can_spawn) and spawn is not None and depth_left >= 1
            node = AgentNode(name=sub_name, path=sub_name, depth=1, creator=top,
                             description=spec.description,
                             bundles=_bundles.selected_bundles(tuple(sub_bundles)),
                             can_spawn=can_spawn,
                             limits=Limits(timeout_s=(self.config.subagent_task_timeout_s
                                                      if spec.timeout_s is None
                                                      else spec.timeout_s),
                                           max_round_trips=spec.max_round_trips,
                                           subtree_allowance=None,
                                           remaining_depth=depth_left if can_spawn else 0,
                                           timeout_name=("subagent_task_timeout_s"
                                                         if spec.timeout_s is None
                                                         else "timeout_s")),
                             declared=True, client=sub_client, folder=f"agents/{sub_name}",
                             message_to=set(spec.message_to), write_to=set(grants[sub_name]),
                             # Its own, from its spec: nothing from the top agent.
                             prompt_overrides=spec.prompt_overrides, behaviors=spec.behaviors)
            agent = await self.create_agent(
                sub_client, agent_instructions=spec.instructions,
                tools=expand_tools(spec.tools), bundles=sub_bundles,
                name=sub_name, _mcp_agent=sub_name,
                behaviors=spec.behaviors, prompt_overrides=spec.prompt_overrides,
                _agent_path=sub_name, _trust=spec.trust,
                _harness_extra=subagent_instructions(sub_name, grants[sub_name],
                                                     spec.prompt_overrides),
                _node=node if can_spawn else None, _message_node=node,
                middleware=[_ToolActivity(), *mws[sub_name]])
            # The spec's budget, on the sub-agent's own client only.
            _apply_tool_loop_limits(sub_client, dataclasses.replace(
                self.config, tool_loop_max_iterations=spec.max_round_trips,
                tool_loop_max_consecutive_errors=None))
            if can_spawn:
                # What it runs with: the ceiling for the sub-agents it creates.
                node.limits.max_round_trips = _round_trips(sub_client)
            with self.file_io():
                make_folder(self.root, safe_path(self.root, node.folder))
            node.agent = ConfinedSubagent(agent, node=node, session=self)
            delegation.add_node(node)
        self.subagent_names = tuple(subagents)

    async def _attach_mcp(self, tool: Any, *, agent: str | None = None,
                          trust: ToolTrust | None = None) -> list:
        """Connect an MCP server, attach the spill parser, capture its status, own its lifecycle.

        ``agent`` tags the server's status events with the sub-agent that owns it. ``trust`` is
        what that agent trusts; ``None``: nothing. Its settings go by the server's name, so
        nothing is trusted of one that has none.
        """
        from .mcp_status import inject_progress_tokens, install_status_wrappers
        from .spill import make_spill_parser

        server = getattr(tool, "name", None) or repr(tool)
        _drop_mcp_host_payload(tool)
        # Install before connect so the wrappers reach the underlying MCP ClientSession.
        token_map = install_status_wrappers(self.status_bus, tool, server, agent=agent)
        try:
            await tool.connect()
        except Exception as e:  # noqa: BLE001 - add context naming the server, then re-raise
            raise RuntimeError(f"failed to connect MCP server {server!r}: {e}") from e
        # Register before the parser loop so aclose() still closes this server if the loop raises.
        self._mcp_connected.append(tool)
        name = _server_name(tool)
        trust = (trust or ToolTrust()).for_server(name)
        if self._mcp_trust.setdefault(id(tool), trust) != trust:
            # The agents share its function objects, so one's settings would be the other's too.
            trust = self._mcp_trust[id(tool)] = ToolTrust()
            _log.warning("agents that share MCP server %s trust different tools of it: "
                         "none is trusted", server)
        functions = list(tool.functions)

        def wire() -> None:
            # Every function the model can reach, including ones it loads later with load_tool.
            every = _every_mcp_function(tool, list(tool.functions))
            inject_progress_tokens(tool, server, token_map, every)
            for ft in every:
                ft.result_parser = make_spill_parser(self, ft.name)
                ft.sheath_mcp_server, ft.sheath_trust = name, trust
            if name and getattr(tool, "load_tools_flag", True):
                # With those that allowed_tools leaves out: the server does have them.
                self._check_trusted_names(
                    trust, [*every, *(getattr(tool, "_functions", None) or ())],
                    agent=agent, server=name, key=id(tool))

        wire()   # after connect: tools are now loaded
        _rewire_after_reloads(tool, wire)
        return functions

    async def __aenter__(self) -> "Session":
        self._status_cm = bind_bus(self.status_bus)
        self._status_cm.__enter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        try:
            await self.aclose()
        finally:
            if self._status_cm is not None:
                self._status_cm.__exit__(None, None, None)
                self._status_cm = None

    def cleanup(self) -> None:
        self._close_screen()
        self.store.close()
        self._close_transcript()
        if self.root.exists():
            shutil.rmtree(self.root)


# MAF keeps a raw copy of every MCP result in the result content's additional_properties, up
# to max_host_payload_size_bytes (1 MiB by default). The model never sees it, but compaction's
# token estimate counts it, so a result spilled to a short handle summary still weighed as
# much as the raw page. 1 byte is the smallest limit MAF accepts: every copy is then omitted.
_MCP_DEFAULT_HOST_PAYLOAD_BYTES = 1024 * 1024
_MCP_MIN_HOST_PAYLOAD_BYTES = 1


def _drop_mcp_host_payload(tool: Any) -> None:
    """Keep no raw MCP result copies, unless the caller chose a limit of their own."""
    if getattr(tool, "max_host_payload_size_bytes", None) != _MCP_DEFAULT_HOST_PAYLOAD_BYTES:
        return   # absent (not a MAF MCP tool), unlimited (None) or set by the caller
    tool.max_host_payload_size_bytes = _MCP_MIN_HOST_PAYLOAD_BYTES
    _quiet_mcp_omission_warnings()


class _MinLimitOmissionToDebug(logging.Filter):
    """Downgrade MAF's per-call 'Omitting MCP ...' warning when it reports sheath's own limit.

    At a 1-byte limit every result is omitted, so the warning would fire on every MCP call.
    A limit a caller chose still warns as usual.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if (record.levelno == logging.WARNING
                and str(record.msg).startswith("Omitting MCP")
                and record.args == (_MCP_MIN_HOST_PAYLOAD_BYTES,)):
            record.levelno, record.levelname = logging.DEBUG, "DEBUG"
            return logging.getLogger(record.name).isEnabledFor(logging.DEBUG)
        return True


def _quiet_mcp_omission_warnings() -> None:
    mcp_logger = logging.getLogger("agent_framework._mcp")
    if not any(isinstance(f, _MinLimitOmissionToDebug) for f in mcp_logger.filters):
        mcp_logger.addFilter(_MinLimitOmissionToDebug())


def _server_name(tool: Any) -> str:
    """The name that trust settings know the MCP server ``tool`` by; "" if it has none."""
    name = getattr(tool, "name", None)
    return name if isinstance(name, str) else ""


def _ambiguous_servers(servers: list) -> set[str]:
    """The names that several of these MCP servers have. A trust setting for such a name does not
    say which of them is meant, and one could pass for another."""
    by_name: dict[str, set[int]] = {}
    for server in servers:
        by_name.setdefault(_server_name(server), set()).add(id(server))
    return {name for name, objects in by_name.items() if name and len(objects) > 1}


def _every_mcp_function(tool: Any, visible: list) -> list:
    """``visible`` plus, under MAF progressive disclosure, every allowed function loadable later.

    ``load_tool`` adds the very objects ``_filtered_functions()`` holds, so wrapping those at
    attach time covers them. Fails closed if that seam is gone: a deferred tool would otherwise
    bypass the spill parser silently.
    """
    if not getattr(tool, "use_progressive_disclosure", False):
        return visible
    filtered = getattr(tool, "_filtered_functions", None)
    if filtered is None:
        raise RuntimeError(
            f"MCP server {getattr(tool, 'name', None) or tool!r} uses progressive disclosure, "
            "but this agent-framework version has no _filtered_functions(); "
            "deferred tools could not be given the spill parser")
    seen = {id(ft) for ft in visible}
    return visible + [ft for ft in filtered() if id(ft) not in seen]


def _rewire_after_reloads(tool: Any, wire: Callable[[], None]) -> None:
    """Re-run ``wire`` after every ``tool.load_tools()``.

    A reconnect replaces the framework's per-tool call metadata (dropping progress tokens), and a
    ``tools/list_changed`` reload creates unwrapped functions for tools new to the server. Both go
    through ``load_tools``. The rewire follows it with no ``await`` in between, so no call can
    reach an unwired function. A tool attached again (by a later session) swaps the hook rather
    than stacking another wrapper. A tool with no ``load_tools`` never reloads: nothing to do.
    """
    if not callable(getattr(tool, "load_tools", None)):
        return
    if getattr(tool, "_sheath_rewire", None) is None:
        reload = tool.load_tools

        async def load_tools_then_rewire(*args: Any, **kwargs: Any) -> Any:
            result = await reload(*args, **kwargs)
            tool._sheath_rewire()
            return result

        tool.load_tools = load_tools_then_rewire
    tool._sheath_rewire = wire


def _resolve_root(config: SheathConfig) -> tuple[Path, bool]:
    """Return ``(root, pre_existing)``, creating the root.

    A pinned ``root_dir`` is used verbatim, unless it holds code the host loads
    (``workspace.refuse_host_code``). Otherwise a fresh directory is created under
    ``./.sheath/runs/`` with ``mkdtemp``, which is atomic: two threads or processes can
    never be handed the same root. That base is deliberately not ``./.sheath/sessions/``,
    where conversation roots are named by a caller-supplied id.
    """
    if config.root_dir is not None:
        root = Path(config.root_dir).resolve()
        root.parent.mkdir(parents=True, exist_ok=True)
        try:
            root.mkdir()   # of several sessions that open it at once, one makes it
            pre_existing = False
        except OSError:
            if not root.is_dir():
                raise
            pre_existing = True
        if not config.allow_importable_root:
            try:
                refuse_host_code(root)
            except BaseException:
                if not pre_existing:
                    with suppress(OSError):   # another session uses it by now
                        root.rmdir()
                raise
        return root, pre_existing
    base = Path.cwd() / ".sheath" / "runs"
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=base)).resolve(), False


def _input_size(source: Path | bytes) -> int:
    if isinstance(source, (bytes, bytearray)):
        return len(source)
    st = os.stat(source)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"input source is not a regular file: {source}")
    return st.st_size


def _ensure_real_dir(path: Path) -> None:
    """Make ``path`` a real directory we can write: replace anything else, never follow it."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        path.mkdir()
        return
    if not stat.S_ISDIR(st.st_mode):
        path.unlink()          # symlink, file, FIFO, ...: removed, not followed
        path.mkdir()
        return
    os.chmod(path, 0o755)      # lstat just proved it is a real directory, not a link


def _clear_squatter(target: Path) -> None:
    """Remove a directory squatting on an input's filename (``os.replace`` cannot)."""
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        _make_tree_writable(target)
        shutil.rmtree(target)      # rmtree does not follow symlinks


def _holds_a_file(root: Path) -> bool:
    """Whether anything but folders is in ``root``, or may be, as not all of it can be listed."""
    unlisted: list[Exception] = []
    return (any(not is_folder for *_, is_folder in
                walk_everything(root, lambda below, error: unlisted.append(error)))
            or bool(unlisted))


def _make_tree_writable(top: Path) -> None:
    """Make every real directory under ``top`` listable and writable so rmtree can empty it.

    Follows no link, not even one that a script of another session puts in a directory's place
    meanwhile. What can't be changed is skipped: the rmtree that follows reports what is then
    left.
    """
    try:
        if not stat.S_ISDIR(os.lstat(top).st_mode):
            return
        os.chmod(top, 0o700)   # lstat just proved it is a real directory, in a folder of ours
    except OSError:
        pass
    for _ in walk_everything(top, lambda below, error: None, unlock=True):
        pass


def _sha256_file(path: Path | str) -> bytes:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_COPY_CHUNK):
            digest.update(chunk)
    return digest.digest()


def _same_content(path: Path, source: Path | bytes) -> bool:
    """Whether the file at ``path`` holds exactly the host's ``source`` bytes."""
    want = (hashlib.sha256(source).digest() if isinstance(source, (bytes, bytearray))
            else _sha256_file(source))
    return _sha256_file(path) == want


def _copy_bounded(source: Path | bytes, out, limit: int) -> None:
    """Copy ``source`` into ``out``; raise if more than ``limit`` bytes arrive."""
    if isinstance(source, (bytes, bytearray)):
        out.write(source)      # length already checked against the limit
        return
    copied = 0
    with open(source, "rb") as src:
        while chunk := src.read(_COPY_CHUNK):
            copied += len(chunk)
            if copied > limit:
                raise ValueError(f"input too large (more than {limit} bytes while copying)")
            out.write(chunk)


def _check_isolation(sandbox_config: SandboxConfig) -> None:
    """Refuse a backend that cannot provide the isolation the config requires."""
    if sandbox_config.require_isolation and sandbox_config.backend != "container":
        raise SandboxRuntimeUnavailable(
            f"SandboxConfig.require_isolation=True but backend={sandbox_config.backend!r}: the "
            'local tier is not a security boundary. Set backend="container" (podman or docker), '
            "or drop require_isolation for development/trusted use only."
        )


# Connector packages whose chat clients have no `store` option. These forward every non-None
# option to their SDK, which rejects `store`.
_NO_STORE_CONNECTORS = ("agent_framework_anthropic", "agent_framework_ollama")


def _lacks_store_option(client: Any) -> bool:
    """Whether ``client``'s class, or any base class, comes from a connector without `store`."""
    return any((cls.__module__ or "").split(".")[0] in _NO_STORE_CONNECTORS
               for cls in type(client).__mro__)


def _default_compaction(maf_kwargs: dict[str, Any], keep_last_tool_call_groups: int) -> None:
    """Fill in the compaction strategies the caller did not pass, in place.

    Mirrors the framework's own default (one context-window strategy shared by the per-call
    and post-turn phases) except that truncation never drops the first user message: in a
    one-shot task that message is the task, and a long run would go on without it.
    """
    if maf_kwargs.get("disable_compaction"):
        return
    if (maf_kwargs.get("before_compaction_strategy") is not None
            and maf_kwargs.get("after_compaction_strategy") is not None):
        return
    window, output = maf_kwargs.get("max_context_window_tokens"), maf_kwargs.get("max_output_tokens")
    if window is None or output is None:
        return  # no budget: the framework builds no token strategy either
    from agent_framework import ContextWindowCompactionStrategy

    strategy = ContextWindowCompactionStrategy(
        max_context_window_tokens=window, max_output_tokens=output,
        tokenizer=maf_kwargs.get("tokenizer"),
        keep_last_tool_call_groups=keep_last_tool_call_groups,
        preserve_first_user_group=True,
    )
    for phase in ("before_compaction_strategy", "after_compaction_strategy"):
        if maf_kwargs.get(phase) is None:
            maf_kwargs[phase] = strategy


_GATE_REPLACED_WARNING = (
    "loop_should_continue replaces sheath's loop, so behaviors=Behaviors(verify=True) no longer "
    "stops the agent finishing with open todos")


def check_behavior_types(behaviors: Any, prompt_overrides: Any) -> None:
    """Raise ``TypeError`` unless each is None or of its type (``create_agent``, ``Sheath``)."""
    if prompt_overrides is not None and not isinstance(prompt_overrides, PromptOverrides):
        raise TypeError("prompt_overrides must be a sheath.prompts.PromptOverrides")
    if behaviors is not None and not isinstance(behaviors, Behaviors):
        raise TypeError("behaviors must be a sheath.behaviors.Behaviors")


def _add_loop(maf_kwargs: dict[str, Any],
              conditions: list[tuple[Callable[..., bool], Callable[..., str | None]]], *,
              replaced_warning: str | None = None) -> None:
    """Re-run the agent, in place, while any of ``conditions`` holds.

    Each condition is a ``(should_continue, next_message)`` pair: a delegating agent's running
    tasks (the parent-wait loop), the verify gate's open todos. One loop serves them all: it
    continues while any is true, and its nudge joins the messages of those that are. On a run
    without an ``AgentSession`` nothing keeps the history between passes, so each re-run is sent
    the request and every earlier pass ahead of the nudge.

    Built here rather than through ``loop_should_continue``, which returns every pass joined
    together: ``return_final_only`` keeps only the final answer. A caller who passed
    ``loop_should_continue`` has taken over that decision, so nothing is added, and
    ``replaced_warning``, when given, says what that turns off. The loop goes first in
    ``middleware``, ahead of the caller's own, preceded only by ``_DropLoopNudges``, which keeps
    the loop's nudges out of a streamed reply. No conditions: nothing is added.
    """
    if not conditions:
        return
    if "loop_should_continue" in maf_kwargs:
        if replaced_warning is not None:
            warnings.warn(replaced_warning, UserWarning, stacklevel=3)
        return
    from agent_framework import AgentLoopMiddleware, Message

    from .subagents import _DropLoopNudges, _mark_carried

    def should_continue(**kwargs: Any) -> tuple[bool, str | None]:
        # The nudge is built here, from the conditions true now, and handed to next_message as
        # the loop's feedback: a condition that changes between the two calls cannot leave the
        # re-run without its reminder.
        active = [msg for cond, msg in conditions if cond(**kwargs)]
        parts = [part for part in (msg(**kwargs) for msg in active) if part]
        return bool(active), "\n\n".join(parts) or None

    def next_message(**kwargs: Any) -> Any:
        nudge = kwargs.get("feedback")
        if kwargs.get("session") is not None:
            return nudge          # the session keeps the history; None re-sends the last input
        # No session keeps the history, so the loop sends only what this returns: carry the
        # request and every pass so far forward, then the nudge. _DropLoopNudges keeps the
        # carried messages out of a streamed reply.
        carried = [*kwargs["messages"], *kwargs["last_result"].messages]
        nudges = [Message(role="user", contents=[nudge])] if nudge else []
        return [*_mark_carried(carried), *nudges]

    loop_kw: dict[str, Any] = {}
    max_iterations = maf_kwargs.pop("loop_max_iterations", None)
    if max_iterations is not None:
        loop_kw["max_iterations"] = max_iterations   # else MAF's default cap
    loop = AgentLoopMiddleware(should_continue, next_message=next_message,
                               return_final_only=True, inject_progress=False, **loop_kw)
    # The nudge filter sits outside the loop, so it sees every pass's updates.
    maf_kwargs["middleware"] = [_DropLoopNudges(), loop, *(maf_kwargs.get("middleware") or [])]


# MAF's tool-loop round-trip cap when neither the host nor the client sets one.
_MAF_DEFAULT_ROUND_TRIPS = 40


def _round_trips(client: Any) -> int:
    """The round-trip budget ``client`` runs with (after ``_apply_tool_loop_limits``)."""
    settings = getattr(client, "function_invocation_configuration", None)
    value = settings.get("max_iterations") if isinstance(settings, dict) else None
    return value if isinstance(value, int) else _MAF_DEFAULT_ROUND_TRIPS


def _apply_tool_loop_limits(client: Any, config: SheathConfig) -> None:
    """Set the configured tool-loop limits on ``client``, where MAF reads them.

    MAF has no per-agent or per-request form of these limits, only the client's
    ``function_invocation_configuration``. A limit left at None is not touched, so a host's
    own setting on the client survives.
    """
    limits = {"max_iterations": ("tool_loop_max_iterations", 1),
              "max_consecutive_errors_per_request": ("tool_loop_max_consecutive_errors", 0)}
    chosen = {key: getattr(config, field) for key, (field, _) in limits.items()
              if getattr(config, field) is not None}
    for key, value in chosen.items():
        field, least = limits[key]
        if value < least:
            raise ValueError(f"SheathConfig.{field} must be at least {least}, got {value}")
    if not chosen:
        return
    settings = getattr(client, "function_invocation_configuration", None)
    if not isinstance(settings, dict):
        raise ValueError(f"{type(client).__name__} has no function_invocation_configuration, "
                         "so the SheathConfig tool-loop limits cannot be applied to it")
    settings.update(chosen)


def _build_sandbox(root: Path, store: HandleStore, sandbox_config: SandboxConfig,
                   limits: ControlPlaneLimits | None = None) -> SandboxExecutor:
    """Pick the sandbox backend from config (default: container). The one place the backend
    is decided; nothing else validates or selects it.

    Four guards, in order: (1) the isolation requirement -- ``require_isolation=True``
    refuses anything but the container tier, however it was selected (an explicit
    ``backend="local"`` or ``SHEATH_SANDBOX_BACKEND=local``); (2) the backend name, which
    fails closed on anything but ``local``/``container``; (3) runtime *liveness*, not mere
    presence; (4) construction. A missing container runtime is a hard error, never a
    fallback: silently dropping to the local tier would hand back a no-isolation sandbox
    while the caller believes the code is contained. The opt-out has to be explicit.

    Guard (3) answers "is the runtime usable". Whether the *image* is ready is a separate
    question, answered on first use (``build_on_demand``) or ahead of time by
    ``sandbox_preflight``; neither guard substitutes for the other.
    """
    _check_isolation(sandbox_config)
    if sandbox_config.backend not in ("local", "container"):
        raise ValueError(
            f"unknown sandbox backend {sandbox_config.backend!r}; expected 'container' "
            f"(real isolation, the default) or 'local' (NO isolation). Note "
            f"SHEATH_SANDBOX_BACKEND selects the tier, not the container runtime -- "
            f"use SandboxConfig.container_runtime for that."
        )
    if sandbox_config.backend == "container":
        from . import container_runtime
        from .sandbox_container import ContainerSandbox  # local import: optional backend
        try:
            # Probe LIVENESS, not mere presence. `detect_runtime` only checks shutil.which,
            # so a machine with podman installed but its VM not started passes detection and
            # then fails much later with an opaque "failed to build sandbox image" error.
            # That is the most common failure mode -- especially on macOS, where the runtime
            # lives in a Linux VM -- and it is exactly the case this message exists to serve.
            container_runtime.require_usable_runtime(sandbox_config.container_runtime)
        except RuntimeError as e:
            # One coherent message: the probe states the specific fault (not on PATH, or
            # installed but not responding, with its own `machine start` hint), and this
            # adds only what the probe cannot know -- why container is the default, and the
            # exact opt-out. Neither half repeats the other.
            raise SandboxRuntimeUnavailable(
                f"{e}\n\nrun_python executes model-authored code, which is why the "
                f"container backend is the default. Install and start a runtime, or set "
                f'SheathConfig.sandbox.backend = "local" (or SHEATH_SANDBOX_BACKEND=local) '
                f"to run it with no isolation."
            ) from e
        # Deliberately outside the try: only the probe's RuntimeErrors mean "no usable
        # runtime". A RuntimeError from the constructor is a different bug and must not be
        # relabelled as a missing runtime, sending the user to install something they have.
        return ContainerSandbox(root=root, store=store, config=sandbox_config, limits=limits)
    warnings.warn(
        "sandbox backend 'local' provides NO isolation: run_python executes "
        "model-authored code as the host user. Use the 'container' backend for a real "
        "boundary.",
        NoSandboxIsolationWarning,
        stacklevel=2,
    )
    return LocalSubprocessSandbox(root=root, store=store, config=sandbox_config, limits=limits)
