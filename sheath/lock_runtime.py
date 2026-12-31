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
holds no report text) and is raised out of the run once the turn ends. Either agent then stays
stopped for the conversation: each later request of it is stopped the same way (the top
agent's raises the warning again). Any other failure of the check is a one-line status event,
``sheath: the lock check failed: <reason>`` (any secret the profile's MCP servers declare
redacted), and the run goes on; the static drift is still reported. A check built with
``warn=False`` (the profile test runner's, through ``Sheath.from_profile(_lock_warn=False)``)
reports drift through the status event only, never as a ``SheathDriftWarning``, so no
warnings filter can make it abort the run.

Host additions are not locked, and never reported as drift. The ``from_profile`` keywords
the host supplied are named once per ``Sheath``, and a call's own overrides (``asolve``,
``aopen``) in that conversation's report, in a ``not locked: ...`` line. What they replace is
left out of the comparison: tools a host supplied (at build, per call or per run, such as
AG-UI frontend tools), the instructions as sent when instructions, behaviors, overrides,
bundles, config, spawn or sub-agents come from the host, and the built-in tools when one of
those but the instructions does; the deliver bundle's tools and text when ``on_publish``
switches it on; the model snapshot with a host client. What the host's
values leave out is still compared where it comes from the profile alone, as ``--static``
compares it: the agent's own instructions (unless the host's ``agent_instructions`` replace
them), its fragments and its built-in tools as the profile's overrides describe them.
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
# after subagents). on_status is never named: it changes nothing sent; nor is on_publish,
# unless an agent selects the deliver bundle, which it switches on (its tools and text).
_NAMED_BEFORE = ("tools", "subagents")
_NAMED_AFTER = ("subagent_middleware", "client", "client_factory", "config", "bundles",
                "agent_instructions", "behaviors", "prompt_overrides", "spawn", "screen",
                "trust_rules")
# Host values that replace what the top agent's instructions are rendered from; all but
# agent_instructions also change its built-in tools. Only the last three reach the roles.
_REPLACES_INSTRUCTIONS = frozenset({"agent_instructions", "behaviors", "prompt_overrides",
                                    "spawn", "bundles", "config", "subagents"})
_REPLACES_BUILTINS = _REPLACES_INSTRUCTIONS - {"agent_instructions"}
_REPLACES_ROLES = frozenset({"bundles", "config", "spawn"})
_DELIVER = "deliver"
_ON_PUBLISH = "on_publish (enables the deliver bundle)"
# What a role's task fails with when its drift was escalated: no report text, since a task's
# error reaches the model that delegated it.
ROLE_STOPPED = "sub-agent stopped: profile drift (see the lock report)"


def is_lock_notice(event: StatusEvent) -> bool:
    """Whether ``event`` is one the lock check gives a reader (a drift report, the no-lock
    notice, the ``not locked`` line or a check failure), not the ``model: <id>`` note."""
    return event.tool == "sheath" and event.message.startswith(
        (DRIFT_HEADER, _NO_LOCK, _NOT_LOCKED, FAILED))


def host_additions(host: Mapping[str, Any], *, deliver: bool = False) -> tuple[str, ...]:
    """The names for the ``not locked`` line of the ``from_profile`` keywords in ``host``
    (those the host supplied): ``agent_kwargs`` by its keys, ``default_options`` by each of
    its own, and each one that replaces a locked value marked so. ``on_publish`` is named
    only when ``deliver`` (an agent selects the deliver bundle, which it switches on)."""
    names = [k for k in _NAMED_BEFORE if k in host]
    for key, value in (host.get("agent_kwargs") or {}).items():
        if key == "default_options" and isinstance(value, Mapping) and value:
            names += [f"default_options.{k}" + (_OVERRIDES if k in _LOCKED_OPTIONS else "")
                      for k in value]
        else:
            names.append(key + (_OVERRIDES if key in _LOCKED_AGENT_KWARGS else ""))
    names += [k for k in _NAMED_AFTER if k in host]
    if deliver and "on_publish" in host:
        names.append(_ON_PUBLISH)
    return tuple(names)


def _failure(error: BaseException, profile: Any = None) -> str:
    """The one-line check failure for ``error``, with every secret ``profile``'s MCP servers
    declare redacted (an HTTP client's error quotes the URL it requested)."""
    reason = f"{type(error).__name__}: {error}"
    if profile is not None:
        try:
            from .lock_capture import declared_servers, redact_declared

            reason = redact_declared(reason, declared_servers(profile))
        except Exception:  # noqa: BLE001 - say less rather than fail
            reason = type(error).__name__
    return FAILED + " ".join(reason.split())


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

    def __init__(self, profile: Any, folder: str, host: Mapping[str, Any], *,
                 warn: bool = True) -> None:
        self.profile = profile
        self.folder = folder
        # False (the profile test runner's): drift is given as the status event only, never
        # as a SheathDriftWarning, so a host's warnings filter cannot turn it into an error.
        self.warn = warn
        self.delivering = _delivering(profile)
        self.not_locked = host_additions(host, deliver=bool(self.delivering))
        self.tools_replaced = "tools" in host
        self.roles_replaced = "subagents" in host
        self.replaced = frozenset(host) & _REPLACES_INSTRUCTIONS
        self.publishing = "on_publish" in host
        # A ready client the host gave may run another model than the profile's [model]: the
        # top agent's snapshot is not compared then. A client_factory alone serves only the
        # sub-agents (the top agent's client is still the profile's), so it is.
        self.client_given = "client" in host
        self.locked: Lock | None = None
        self.static: Lock | None = None
        self.static_drift: tuple[Any, ...] = ()
        self.static_context: tuple[str, ...] = ()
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
            found = compare(_static_view(locked), _static_view(static))
            self.static_drift, self.static_context = found.drifts, found.context
            self.locked, self.static = locked, static
        except Exception as e:  # noqa: BLE001 - the check never breaks the build
            self._fail(e)

    def _fail(self, error: BaseException) -> None:
        self.locked = self.static = None
        self._notice = _failure(error, self.profile)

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
                                       built=list(built))
            _add_middleware(conv.agent, _FirstRequest(state, ""))
            _add_middleware(conv.agent, _RunTools(state))
            if roles and self.locked is not None:
                for name in self.profile.subagents:
                    node = conv.session.delegation.node(name)
                    if node is not None and node.agent is not None:
                        _add_middleware(node.agent._inner, _FirstRequest(state, name))
        except Exception as e:  # noqa: BLE001
            conv.session.status_bus.emit(StatusEvent(tool="sheath",
                                                     message=_failure(e, self.profile)))

    # -- once per Sheath ------------------------------------------------------------------------
    def take_notice(self) -> str | None:
        with self._flags:
            notice, self._notice = self._notice, None
            return notice

    def take_first(self) -> bool:
        with self._flags:
            first, self._first = self._first, False
            return first


def _delivering(profile: Any) -> frozenset[str]:
    """The paths of the agents whose bundles select ``deliver`` (``""``: the top agent)."""
    from .bundles import selected_bundles

    def selects(bundles: tuple[str, ...]) -> bool:
        try:
            return _DELIVER in selected_bundles(bundles)
        except ValueError:      # an unknown bundle: building the agent says so
            return False

    out = {""} if selects(profile.bundles) else set()
    out.update(name for name, role in profile.subagents.items()
               if selects(role.bundles or profile.bundles))
    return frozenset(out)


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
                self._state.fail(e)
        await call_next()


class _FirstRequest(ChatMiddleware):
    """Hands the agent's first request of the conversation (and, for the top agent, its first
    response) to the check; every request goes on unchanged."""

    def __init__(self, state: _ConversationCheck, path: str) -> None:
        self._state, self._path = state, path
        self._seen = False
        # A role whose escalated drift stopped it stays stopped for the conversation (the top
        # agent's stop is the conversation's: ``_ConversationCheck.stopped``).
        self._stopped = False

    async def process(self, context: Any, call_next: Any) -> None:
        stopped = self._state.stopped if self._path == "" else None
        if stopped is not None:
            # A later request of the conversation (another ask, a follow-up AG-UI message)
            # after an escalated drift of its request or its model snapshot: never sent.
            raise SheathDriftWarning(*stopped.args)
        if self._stopped:
            # A later task on it, or a continued one: its drifted request is never sent.
            raise _RoleStopped(ROLE_STOPPED)
        if self._seen:
            await call_next()
            return
        self._seen = True
        if self._path == "":
            self._state.requested = True
            try:
                self._state.request(self._path, context)
            except SheathDriftWarning as e:
                self._state.stopped = e
                raise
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
                 call: Mapping[str, Any], built: list[Any]) -> None:
        self.check, self.session, self.scope = check, conv.session, scope
        self._deferred: list[BaseException] = conv._deferred_errors
        self.roles_checked = roles_checked
        self.call_names = host_additions(call, deliver=bool(check.delivering))
        self.replaced = check.replaced | (frozenset(call) & _REPLACES_INSTRUCTIONS)
        # on_publish switches the deliver bundle on for the agents that select it
        self.delivering = (check.delivering if check.publishing or "on_publish" in call
                           else frozenset())
        # Held by reference (id -> tool), so an id here stays that object's for the
        # conversation and can never be reused by another tool.
        self._built = {id(t): t for t in built}
        self._built_ids = set(self._built)
        self._run_tools: dict[int, Any] = {}
        self.requested = False         # the top agent's first request has been seen
        # The top agent's escalated drift (its request's, or its model snapshot's): every
        # later request of the conversation raises it again.
        self.stopped: SheathDriftWarning | None = None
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
                    self._run_tools[id(tool)] = tool

    # -- channels -------------------------------------------------------------------------------
    def emit(self, message: str) -> None:
        self.session.status_bus.emit(StatusEvent(tool="sheath", message=message))

    def give(self, report: DriftReport) -> None:
        """Report ``report``: a status event, then (with drift) the warning, which a host may
        have made an error: it is raised out of the run. Nothing else raises: a report that
        cannot be given becomes the check-failure line."""
        try:
            text = report.format(self.check.folder).rstrip("\n")
            if not text:
                return
            self.emit(text)
            if report.has_drift and self.check.warn:
                warnings.warn(text, SheathDriftWarning, stacklevel=2)
        except SheathDriftWarning:
            raise
        except Exception as e:  # noqa: BLE001 - the check never breaks the run
            self.fail(e)

    def fail(self, error: BaseException) -> None:
        """The one-line check failure, given as a status event (which itself never raises)."""
        try:
            self.emit(_failure(error, self.check.profile))
        except Exception:  # noqa: BLE001
            pass

    # -- the first request ----------------------------------------------------------------------
    def request(self, path: str, context: Any) -> None:
        check = self.check
        try:
            if path == "":
                notice = check.take_notice()
                if notice is not None:
                    self.emit(notice)
            report = self._request_report(path, context)
        except Exception as e:  # noqa: BLE001 - the check never breaks the run
            self.fail(e)
            # The static drift does not depend on this capture: the conversation still
            # gets it (the top agent's report holds it).
            report = self._static_report() if path == "" else None
        if report is not None:
            self.give(report)

    def _not_locked(self) -> tuple[str, ...]:
        """The top agent's ``not locked`` names: the Sheath's (in its first report only) and
        this conversation's own."""
        sheath_level = self.check.not_locked if self.check.take_first() else ()
        return tuple(dict.fromkeys((*sheath_level, *self.call_names)))

    def _static_report(self) -> DriftReport | None:
        if self.check.locked is None or self.check.static is None:
            return None
        return DriftReport(drifts=tuple(self.check.static_drift),
                           context=self.check.static_context, not_checked=(),
                           not_locked=self._not_locked())

    def _request_report(self, path: str, context: Any) -> DriftReport | None:
        check = self.check
        locked, static = check.locked, check.static
        if locked is None or static is None:
            return None
        statics = {a.path: a for a in static.agents}
        if path not in statics or not any(a.path == path for a in locked.agents):
            return None    # a role added or removed: the static report says so
        current_agent = self._capture(path, context, statics[path])
        old_agent = next(a for a in locked.agents if a.path == path)
        if path in self.delivering:
            # on_publish switched the deliver bundle on: its tools are the host's.
            def undelivered(agent: Any) -> Any:
                return dataclasses.replace(agent, tools=tuple(
                    t for t in agent.tools
                    if not (t.source == "builtin" and t.name in _deliver_tools())))
            old_agent, current_agent = undelivered(old_agent), undelivered(current_agent)
        if path == "" and check.tools_replaced:
            old_agent = dataclasses.replace(
                old_agent, tools=tuple(t for t in old_agent.tools if t.source == "builtin"))
        # What a host value replaced is the host's, not drift: leave it out of both sides.
        replaced = self.replaced if path == "" else self.replaced & _REPLACES_ROLES
        # The host's agent_instructions are sent in place of the profile's file, whose edits
        # are then not drift either.
        own_text = not (path == "" and "agent_instructions" in replaced)
        if replaced:
            def unsent(agent: Any) -> Any:
                return dataclasses.replace(agent, instructions=None, agent_instructions=(
                    agent.agent_instructions if own_text else None))
            old_agent, current_agent = unsent(old_agent), unsent(current_agent)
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
            locked_agent, static_agent = (next(a for a in locked.agents if a.path == path),
                                          statics[path])
            if not own_text:
                locked_agent = dataclasses.replace(locked_agent, agent_instructions=None)
                static_agent = dataclasses.replace(static_agent, agent_instructions=None)
            by_files = compare(
                dataclasses.replace(_static_view(locked), agents=(locked_agent,)),
                dataclasses.replace(_static_view(static), agents=(static_agent,)),
                static=True)
            drifts = tuple(dict.fromkeys(
                (*drifts, *(d for d in by_files.drifts if d.where.startswith("agents[")))))
        not_locked: tuple[str, ...] = ()
        if path == "":
            # The static drift in every conversation's report: each one runs on it.
            drifts = tuple(check.static_drift) + drifts
            not_locked = self._not_locked()
        return DriftReport(drifts=drifts, context=found.context, not_checked=(),
                           not_locked=not_locked)

    def _capture(self, path: str, context: Any, static_agent: Any) -> Any:
        """The agent's ``AgentLock`` from the request in ``context``, as the capture builds it."""
        from .lock_capture import _agent_lock, _roots, _sent
        from .testing import record_request

        owned = [*self.check._static_owners.get(path, []), *self.scope.owners.get(path, [])]
        sent = _sent(record_request(context.messages, context.options), owned,
                     external=self._external())
        # Per-run text is not locked.
        overrides = (self.check.profile.prompt_overrides if path == ""
                     else self.check.profile.subagents[path].prompt_overrides)
        sent = dataclasses.replace(sent, instructions=without_run_text(
            sent.instructions, self.session, overrides))
        if path in self.delivering:
            # The deliver bundle's text, switched on by the host's on_publish.
            from .prompts import render

            deliver = render("bundle.deliver", overrides)
            if deliver:
                sent = dataclasses.replace(sent,
                                           instructions=_without(sent.instructions, deliver))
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
        run_ids = set(self._run_tools)    # given to this run, not built into the agent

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
            self.fail(e)

    def response(self, model: Any) -> None:
        if self._responded or not isinstance(model, str) or not model:
            return
        self._responded = True
        self.emit(f"model: {model}")
        try:
            report = self._snapshot_report(model)
        except Exception as e:  # noqa: BLE001
            self.fail(e)
            return
        if report is not None:
            try:
                self.give(report)
            except SheathDriftWarning as e:
                self.stopped = e
                raise

    def _snapshot_report(self, model: str) -> DriftReport | None:
        locked, static = self.check.locked, self.check.static
        if locked is None or static is None or self.check.client_given:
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


def _deliver_tools() -> tuple[str, ...]:
    from .bundles import BUNDLE_TOOL_NAMES

    return tuple(BUNDLE_TOOL_NAMES[_DELIVER])


def without_run_text(instructions: str, session: Any, overrides: Any) -> str:
    """The ``instructions`` a request carried, without what belongs to the run and not to the
    agent's setup: the staged input trees' notice, which only a workspace with trees has."""
    from .input_trees import instruction

    notice = instruction(session.input_trees, overrides)
    return _without(instructions, notice) if notice else instructions


def _without(instructions: str, notice: str) -> str:
    """``instructions`` without the per-run ``notice`` and the line break that joined it."""
    for joined in ("\n\n" + notice, "\n" + notice, notice + "\n\n", notice + "\n", notice):
        if joined in instructions:
            return instructions.replace(joined, "", 1)
    return instructions
