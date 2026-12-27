"""The run-time lock check: every ``Sheath`` built by ``Sheath.from_profile`` compares each
conversation with the profile's ``sheath.lock``.

The static parts (configuration, models, code digests, versions) are captured and compared
once, when the ``Sheath`` is built. Then, per conversation, a chat middleware on the top agent
and on each declared role sees that agent's first request, turns it into the same
``AgentLock`` ``capture_full`` records (same path substitution, same tool sources), and
compares it with the lock's entry. The middleware only reads the request: what is sent to the
model is unchanged, whatever client sends it.

Drift never stops a run. It is reported once per conversation (the top agent's report, with
the static drift folded into it), then at most once more per agent (a role when it first
runs, the top agent's model snapshot once its first response arrives), each time through
``warnings.warn(report, SheathDriftWarning)`` and a status event (``tool="sheath"``, the
report as its message). The status event comes first, so subscribers see the report even
when a host has escalated ``SheathDriftWarning`` to an error. Escalated, drift aborts the
run: the top agent's raises out of the run before its request reaches the model; a role's
stops that role before its request is sent (its task fails with ``ROLE_STOPPED``, which
holds no report text) and is raised out of the run once the turn ends. Any other failure of
the check is a one-line status event, ``sheath: the lock check failed: <reason>``, and the
run goes on.

Host additions are not locked, and never reported as drift. The ``from_profile`` keywords
the host supplied are named once per ``Sheath``, and a call's own overrides (``asolve``,
``aopen``) in that conversation's report, in a ``not locked: ...`` line. What they replace is
left out of the comparison: tools a host supplied (at build, per call or per run, such as
AG-UI frontend tools), the instructions as sent when instructions, behaviors, overrides,
bundles, config, spawn or sub-agents come from the host, and the built-in tools when one of
those but the instructions does.
"""

from __future__ import annotations

import contextvars
import dataclasses
import threading
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from agent_framework import AgentMiddleware, ChatMiddleware

from .lock import LOCK_FILE, DriftReport, Lock, SheathDriftWarning, compare, read_lock
from .status import StatusEvent

__all__ = ["DRIFT_HEADER", "FAILED", "ROLE_STOPPED", "LockCheck", "host_additions",
           "is_lock_notice"]

DRIFT_HEADER = "sheath: this run differs from "
FAILED = "sheath: the lock check failed: "
_NOT_LOCKED = "not locked: "
_NO_LOCK = "no " + LOCK_FILE + " in "
_OVERRIDES = " (overrides the locked value)"
# agent_kwargs keys that replace a value the lock records.
_LOCKED_AGENT_KWARGS = ("max_output_tokens", "max_context_window_tokens")
_LOCKED_OPTIONS = ("store",)
# The from_profile keywords named in "not locked", in this order (agent_kwargs' entries go
# after subagents). on_status and on_publish are never named: they change nothing sent.
_NAMED_BEFORE = ("tools", "subagents")
_NAMED_AFTER = ("subagent_middleware", "client", "client_factory", "config", "bundles",
                "agent_instructions", "behaviors", "prompt_overrides", "spawn")
# Host values that replace what the top agent's instructions are rendered from; all but
# agent_instructions also change its built-in tools. Only the last three reach the roles.
_REPLACES_INSTRUCTIONS = frozenset({"agent_instructions", "behaviors", "prompt_overrides",
                                    "spawn", "bundles", "config", "subagents"})
_REPLACES_BUILTINS = _REPLACES_INSTRUCTIONS - {"agent_instructions"}
_REPLACES_ROLES = frozenset({"bundles", "config", "spawn"})
# What a role's task fails with when its drift was escalated: no report text, since a task's
# error reaches the model that delegated it.
ROLE_STOPPED = "sub-agent stopped: profile drift (see the lock report)"


def is_lock_notice(event: StatusEvent) -> bool:
    """Whether ``event`` is one the lock check gives a reader (a drift report, the no-lock
    notice, the ``not locked`` line or a check failure), not the ``model: <id>`` note."""
    return event.tool == "sheath" and event.message.startswith(
        (DRIFT_HEADER, _NO_LOCK, _NOT_LOCKED, FAILED))


def host_additions(host: Mapping[str, Any]) -> tuple[str, ...]:
    """The names for the ``not locked`` line of the ``from_profile`` keywords in ``host``
    (those the host supplied): ``agent_kwargs`` by its keys, ``default_options`` by each of
    its own, and each one that replaces a locked value marked so."""
    names = [k for k in _NAMED_BEFORE if k in host]
    for key, value in (host.get("agent_kwargs") or {}).items():
        if key == "default_options" and isinstance(value, Mapping) and value:
            names += [f"default_options.{k}" + (_OVERRIDES if k in _LOCKED_OPTIONS else "")
                      for k in value]
        else:
            names.append(key + (_OVERRIDES if key in _LOCKED_AGENT_KWARGS else ""))
    names += [k for k in _NAMED_AFTER if k in host]
    return tuple(names)


def _failure(error: BaseException) -> str:
    reason = " ".join(f"{type(error).__name__}: {error}".split())
    return FAILED + reason


@dataclass
class _Scope:
    """The profile tool objects one conversation built (its tool factories), by agent path."""
    owners: dict[str, list[tuple[str, Any]]] = field(default_factory=dict)


_SCOPE: contextvars.ContextVar[_Scope | None] = contextvars.ContextVar(
    "sheath_lock_scope", default=None)


def _static_view(lock: Lock) -> Lock:
    """``lock``'s static parts only: no agents, MCP entries or snapshots."""
    return dataclasses.replace(lock, agents=(), mcp=(), snapshots={})


def _per_run(drift: Any) -> bool:
    """A drift the conversation's own capture found: an agent's, or an MCP entry's."""
    return drift.where.startswith("agents[") or drift.kind == "mcp"


class LockCheck:
    """The lock check of one ``Sheath``. Building it never raises: a lock that cannot be
    read, or a capture that fails, becomes the check-failure line, given once."""

    def __init__(self, profile: Any, folder: str, host: Mapping[str, Any]) -> None:
        self.profile = profile
        self.folder = folder
        self.not_locked = host_additions(host)
        self.tools_replaced = "tools" in host
        self.roles_replaced = "subagents" in host
        self.replaced = frozenset(host) & _REPLACES_INSTRUCTIONS
        self.locked: Lock | None = None
        self.static: Lock | None = None
        self.static_drift: tuple[Any, ...] = ()
        self._notice: str | None = None       # given once, on the first conversation
        self._first = True                    # the first report of this Sheath is not given
        self._flags = threading.Lock()
        self._static_owners: dict[str, list[tuple[str, Any]]] = {}
        self._tagging = False
        try:
            from .lock_capture import capture_static

            locked = read_lock(profile.root)
            if locked is None:
                self._notice = (f"{_NO_LOCK}{folder}; run sheath lock {folder} "
                                "to pin this profile")
                return
            static = capture_static(profile)
            self.static_drift = compare(_static_view(locked), _static_view(static)).drifts
            self.locked, self.static = locked, static
        except Exception as e:  # noqa: BLE001 - the check never breaks the build
            self._fail(e)

    def _fail(self, error: BaseException) -> None:
        self.locked = self.static = None
        self._notice = _failure(error)

    # -- building -----------------------------------------------------------------------------
    def tag(self, built: dict[str, Any]) -> dict[str, Any]:
        """``built`` (``_build``'s keywords) with the profile's own tools tagged, so each
        conversation knows which of the tools it sends came from which profile entry."""
        if self.locked is None or not ({"tools", "subagents"} & set(built)):
            return built
        from .lock_capture import tag_profile_tools

        try:
            self._tagging = True
            tools, subagents = tag_profile_tools(self.profile, built, self._owner)
        except Exception as e:  # noqa: BLE001
            self._fail(e)
            return built
        finally:
            self._tagging = False
        out = dict(built)
        if "tools" in built:
            out["tools"] = tools
        if "subagents" in built:
            out["subagents"] = subagents
        return out

    def _owner(self, path: str) -> Callable[[str, Any], None]:
        def own(source: str, obj: Any) -> None:
            scope = _SCOPE.get()
            if scope is not None:
                scope.owners.setdefault(path, []).append((source, obj))
            elif self._tagging:      # a tool object itself, not a factory: every conversation's
                self._static_owners.setdefault(path, []).append((source, obj))
            # a factory built outside a conversation this check watches: not recorded
        return own

    @contextmanager
    def scope(self) -> Iterator[_Scope]:
        """Around building one conversation: the profile tool objects it builds are its own."""
        scope = _Scope()
        prev = _SCOPE.get()
        _SCOPE.set(scope)
        try:
            yield scope
        finally:
            _SCOPE.set(prev)   # set, not reset: robust to a context switch, as bind_bus is

    def attach(self, conv: Any, scope: _Scope,
               call: Mapping[str, Any] | None = None) -> None:
        """Watch ``conv``: its top agent, and (unless the host replaced them) each declared
        role. ``call`` holds the overrides the conversation was opened with (``asolve``'s or
        ``aopen``'s keywords the caller gave, ``None`` ones left out)."""
        try:
            call = dict(call or {})
            roles = "subagents" not in call and not self.roles_replaced
            built = (getattr(conv.agent, "default_options", None) or {}).get("tools") or []
            state = _ConversationCheck(self, conv, scope, roles_checked=roles, call=call,
                                       built_ids={id(t) for t in built})
            _add_middleware(conv.agent, _FirstRequest(state, ""))
            _add_middleware(conv.agent, _RunTools(state))
            if roles and self.locked is not None:
                for name in self.profile.subagents:
                    node = conv.session.delegation.node(name)
                    if node is not None and node.agent is not None:
                        _add_middleware(node.agent._inner, _FirstRequest(state, name))
        except Exception as e:  # noqa: BLE001
            conv.session.status_bus.emit(StatusEvent(tool="sheath", message=_failure(e)))

    # -- once per Sheath ------------------------------------------------------------------------
    def take_notice(self) -> str | None:
        with self._flags:
            notice, self._notice = self._notice, None
            return notice

    def take_first(self) -> bool:
        with self._flags:
            first, self._first = self._first, False
            return first


def _add_middleware(agent: Any, middleware: Any) -> None:
    """Append ``middleware`` to a built agent's own (the framework reads the list per run)."""
    agent.middleware = [*(agent.middleware or []), middleware]


class _RoleStopped(RuntimeError):
    """A role's request not sent: its drift was escalated (raised later, from the run)."""


class _RunTools(AgentMiddleware):
    """Notes the tools the top agent's first run was given (``run(tools=...)``, as AG-UI
    passes its frontend tools): those it was not built with are the host's."""

    def __init__(self, state: _ConversationCheck) -> None:
        self._state = state

    async def process(self, context: Any, call_next: Any) -> None:
        if not self._state.requested:
            try:
                self._state.note_run_tools(context.tools, (context.options or {}).get("tools"))
            except Exception as e:  # noqa: BLE001
                self._state.emit(_failure(e))
        await call_next()


class _FirstRequest(ChatMiddleware):
    """Hands the agent's first request of the conversation (and, for the top agent, its first
    response) to the check; every request goes on unchanged."""

    def __init__(self, state: _ConversationCheck, path: str) -> None:
        self._state, self._path = state, path
        self._seen = False
        self._stopped = False     # a role whose escalated drift stopped it: it stays stopped

    async def process(self, context: Any, call_next: Any) -> None:
        if self._stopped:
            # A later task on it, or a continued one: its drifted request is never sent.
            raise _RoleStopped(ROLE_STOPPED)
        if self._seen:
            await call_next()
            return
        self._seen = True
        if self._path == "":
            self._state.requested = True
            self._state.request(self._path, context)
        else:
            try:
                self._state.request(self._path, context)
            except SheathDriftWarning as e:
                # Escalated: the role's request is not sent, now or later in this
                # conversation, and the turn raises the drift at its end.
                self._stopped = True
                self._state.defer(e)
                raise _RoleStopped(ROLE_STOPPED) from None
        await call_next()
        if self._path == "":
            self._state.watch_response(context)


class _ConversationCheck:
    """The check of one conversation."""

    def __init__(self, check: LockCheck, conv: Any, scope: _Scope, *, roles_checked: bool,
                 call: Mapping[str, Any], built_ids: set[int]) -> None:
        self.check, self.session, self.scope = check, conv.session, scope
        self._deferred: list[BaseException] = conv._deferred_errors
        self.roles_checked = roles_checked
        self.call_names = host_additions(call)
        self.replaced = check.replaced | (frozenset(call) & _REPLACES_INSTRUCTIONS)
        self._built_ids = built_ids
        self._run_ids: set[int] = set()
        self.requested = False         # the top agent's first request has been seen
        self._responded = False

    def defer(self, error: BaseException) -> None:
        """Raise ``error`` from the conversation's run once its turn ends (the first only)."""
        if not self._deferred:
            self._deferred.append(error)

    def note_run_tools(self, *groups: Any) -> None:
        for group in groups:
            if group is None:
                continue
            for tool in group if isinstance(group, (list, tuple)) else [group]:
                if id(tool) not in self._built_ids:
                    self._run_ids.add(id(tool))

    # -- channels -------------------------------------------------------------------------------
    def emit(self, message: str) -> None:
        self.session.status_bus.emit(StatusEvent(tool="sheath", message=message))

    def give(self, report: DriftReport) -> None:
        """Report ``report``: a status event, then (with drift) the warning, which a host may
        have made an error: it is raised out of the run."""
        text = report.format(self.check.folder).rstrip("\n")
        if not text:
            return
        self.emit(text)
        if report.has_drift:
            warnings.warn(text, SheathDriftWarning, stacklevel=2)

    # -- the first request ----------------------------------------------------------------------
    def request(self, path: str, context: Any) -> None:
        try:
            report = self._request_report(path, context)
        except Exception as e:  # noqa: BLE001 - the check never breaks the run
            self.emit(_failure(e))
            return
        if report is not None:
            self.give(report)

    def _request_report(self, path: str, context: Any) -> DriftReport | None:
        check = self.check
        if path == "":
            notice = check.take_notice()
            if notice is not None:
                self.emit(notice)
        locked, static = check.locked, check.static
        if locked is None or static is None:
            return None
        statics = {a.path: a for a in static.agents}
        if path not in statics or not any(a.path == path for a in locked.agents):
            return None    # a role added or removed: the static report says so
        current_agent = self._capture(path, context, statics[path])
        old_agent = next(a for a in locked.agents if a.path == path)
        if path == "" and check.tools_replaced:
            old_agent = dataclasses.replace(
                old_agent, tools=tuple(t for t in old_agent.tools if t.source == "builtin"))
        # What a host value replaced is the host's, not drift: leave it out of both sides.
        replaced = self.replaced if path == "" else self.replaced & _REPLACES_ROLES
        if replaced:
            old_agent = dataclasses.replace(old_agent, instructions=None)
            current_agent = dataclasses.replace(current_agent, instructions=None)
        if replaced & (_REPLACES_BUILTINS if path == "" else _REPLACES_ROLES):
            def own(agent: Any) -> Any:
                return dataclasses.replace(agent, tools=tuple(
                    t for t in agent.tools if t.source != "builtin"))
            old_agent, current_agent = own(old_agent), own(current_agent)
        old_mcp, new_mcp = (self._mcp(locked), self._current_mcp()) if path == "" else ((), ())
        old = dataclasses.replace(locked, agents=(old_agent,), mcp=old_mcp, snapshots={})
        new = dataclasses.replace(static, capture="full", agents=(current_agent,),
                                  mcp=new_mcp, snapshots={})
        found = compare(old, new)
        drifts = tuple(d for d in found.drifts if _per_run(d))
        if replaced:
            # What the host's values left out is still compared where it comes from the
            # profile alone, as ``--static`` does: its own instructions, its instruction
            # fragments and its built-in tools as the profile's overrides describe them.
            locked_agent = next(a for a in locked.agents if a.path == path)
            by_files = compare(
                dataclasses.replace(_static_view(locked), agents=(locked_agent,)),
                dataclasses.replace(_static_view(static), agents=(statics[path],)),
                static=True)
            drifts = tuple(dict.fromkeys(
                (*drifts, *(d for d in by_files.drifts if d.where.startswith("agents[")))))
        not_locked: tuple[str, ...] = ()
        if path == "":
            # The static drift in every conversation's report: each one runs on it.
            drifts = tuple(check.static_drift) + drifts
            sheath_level = check.not_locked if check.take_first() else ()
            not_locked = tuple(dict.fromkeys((*sheath_level, *self.call_names)))
        return DriftReport(drifts=drifts, context=found.context, not_checked=(),
                           not_locked=not_locked)

    def _capture(self, path: str, context: Any, static_agent: Any) -> Any:
        """The agent's ``AgentLock`` from the request in ``context``, as the capture builds it."""
        from .input_trees import instruction
        from .lock_capture import _agent_lock, _roots, _sent
        from .testing import record_request

        owned = [*self.check._static_owners.get(path, []), *self.scope.owners.get(path, [])]
        sent = _sent(record_request(context.messages, context.options), owned,
                     external=self._external())
        # Per-run text is not locked: the staged input trees' notice, which only a workspace
        # with trees has.
        overrides = (self.check.profile.prompt_overrides if path == ""
                     else self.check.profile.subagents[path].prompt_overrides)
        notice = instruction(self.session.input_trees, overrides)
        if notice:
            sent = dataclasses.replace(sent, instructions=_without(sent.instructions, notice))
        return _agent_lock(static_agent, sent, _roots(self.session.root))

    def _external(self) -> Callable[[Any], bool]:
        """Whether a tool sent is one a host supplied: one the run was given that the agent
        was not built with (AG-UI's frontend tools), a function tool sheath wrapped (it names
        its origin) or a function of a connected MCP server. The profile's own are recognized
        before this is asked; the tools the context providers add each run (delegation,
        messaging, todos) are none of these, so they are compared as built-in."""
        from .session import _every_mcp_function

        mcp_ids = {id(f) for tool in getattr(self.session, "_mcp_connected", [])
                   for f in _every_mcp_function(tool, list(tool.functions))}
        run_ids = self._run_ids    # given to this run, not built into the agent

        def external(tool: Any) -> bool:
            return hasattr(tool, "sheath_origin") or id(tool) in mcp_ids or id(tool) in run_ids
        return external

    def _skipped_servers(self) -> set[str]:
        """MCP servers of the profile this conversation did not build: the top agent's when the
        host replaced its tools, the roles' when the host replaced the roles."""
        profile = self.check.profile
        out: set[str] = set()
        if self.check.tools_replaced:
            out |= set(profile.mcp)
        if not self.roles_checked:
            for role in profile.subagents.values():
                out |= set(role.mcp)
        return out

    def _mcp(self, locked: Lock) -> tuple[Any, ...]:
        skipped = self._skipped_servers()
        return tuple(m for m in locked.mcp if m.name not in skipped)

    def _current_mcp(self) -> tuple[Any, ...]:
        from .lock_capture import _server

        skipped = self._skipped_servers()
        owners = [*(o for v in self.check._static_owners.values() for o in v),
                  *(o for v in self.scope.owners.values() for o in v)]
        entries = [_server(source, obj) for source, obj in owners
                   if source.startswith("mcp:")]
        return tuple(sorted((m for m in entries if m.name not in skipped),
                            key=lambda m: (m.name, m.server or "", m.version or "")))

    # -- the first response ---------------------------------------------------------------------
    def watch_response(self, context: Any) -> None:
        """The top agent's first response: its model id, once it is known."""
        from agent_framework import ResponseStream

        result = context.result
        try:
            if isinstance(result, ResponseStream):
                def hook(final: Any) -> None:
                    self.response(getattr(final, "model", None))
                result.with_result_hook(hook)
            else:
                self.response(getattr(result, "model", None))
        except SheathDriftWarning:
            raise
        except Exception as e:  # noqa: BLE001
            self.emit(_failure(e))

    def response(self, model: Any) -> None:
        if self._responded or not isinstance(model, str) or not model:
            return
        self._responded = True
        self.emit(f"model: {model}")
        try:
            report = self._snapshot_report(model)
        except Exception as e:  # noqa: BLE001
            self.emit(_failure(e))
            return
        if report is not None:
            self.give(report)

    def _snapshot_report(self, model: str) -> DriftReport | None:
        locked, static = self.check.locked, self.check.static
        if locked is None or static is None:
            return None
        name = self.check.profile.model.name
        snapshot = locked.snapshots.get(name)
        if snapshot is None or snapshot == model:
            return None
        old = dataclasses.replace(_static_view(locked), snapshots={name: snapshot})
        new = dataclasses.replace(_static_view(static), snapshots={name: model})
        found = compare(old, new)
        drifts = tuple(d for d in found.drifts if d.where.startswith("snapshots."))
        return DriftReport(drifts=drifts, context=found.context, not_checked=(),
                           not_locked=())


def _without(instructions: str, notice: str) -> str:
    """``instructions`` without the per-run ``notice`` and the line break that joined it."""
    for joined in ("\n\n" + notice, "\n" + notice, notice + "\n\n", notice + "\n", notice):
        if joined in instructions:
            return instructions.replace(joined, "", 1)
    return instructions
