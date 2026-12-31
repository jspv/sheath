"""Conversation: a stateful, multi-turn handle over a persistent workspace.

It keeps one workspace ``Session`` open across turns (so handles persist) and reuses one MAF
``AgentSession`` (so conversation history threads, MAF-managed). ``aask`` runs one turn under a
single-flight lock; ``aclose`` tears down MCP/bus and reaps the workspace unless ``reap_on_close``
is False. Async-first: a persistent agent + MCP connections require one stable event loop.
"""

from __future__ import annotations

import asyncio
from contextlib import aclosing
import logging
import time
from typing import TYPE_CHECKING, Any, AsyncIterator, Mapping

from agent_framework import ChatMiddleware

from .agui import AguiWrapper
from .config import SheathConfig
from .lock import SheathDriftWarning
from .publish import OnPublish
from .session import Session, _remove_root_locked
from .transcript import _error_text

if TYPE_CHECKING:
    from pathlib import Path

    from .api import Result
    from collections.abc import Callable, Iterable

    from .handles import Handle
    from .input_trees import InputTree


_log = logging.getLogger(__name__)

# How long ``aclose`` waits for a running turn before tearing down anyway.
_CLOSE_WAIT_S = 30.0
_CLOSED = "conversation is closed"

# ``Result.error`` of a run that raised nothing but did not finish.
_LIMIT_REACHED = "incomplete: the tool-loop limit was reached before the agent finished"
_EMPTY_ANSWER = "incomplete: the agent returned an empty answer"


def final_text(response: Any) -> str:
    """The run's answer: the text after its last tool result. A model often writes a line
    beside a tool call ("I'll fetch both pages first"); the framework's ``response.text``
    joins that narration with the answer, so it is left out here. The scan is by content, not
    by message: a hosted tool's result can share the answer's message (OpenAI Responses puts
    web_search_call, code_interpreter_call and mcp_call there), and the text after it in that
    message is kept. Each message's kept text is joined as the framework joins it. A run with
    no tool result answers with all of its text."""
    messages = list(getattr(response, "messages", None) or [])
    last = (-1, -1)
    for i, message in enumerate(messages):
        for j, content in enumerate(message.contents):
            # function_result, and a hosted tool's (mcp_server_tool_result, ...)
            if str(getattr(content, "type", "")).endswith("_result"):
                last = (i, j)
    parts = []
    for i, message in enumerate(messages[max(last[0], 0):], start=max(last[0], 0)):
        after = last[1] if i == last[0] else -1
        texts = [c.text for c in message.contents[after + 1:]
                 if getattr(c, "type", None) == "text" and c.text]
        if texts:
            parts.append(" ".join(texts))
    return "\n".join(parts)


def approval_needed(response: Any) -> str | None:
    """What a run that stopped at tools with ``approval_mode="always_require"`` needs, or None:
    ``tool 'pay' needs approval``."""
    contents = [c for m in getattr(response, "messages", None) or [] for c in m.contents]
    pending: list[tuple[str | None, str]] = []
    for c in contents:   # in order: a provider may use the id of an answered call again
        if str(c.type) == "function_approval_request" and c.function_call is not None:
            pending.append((c.function_call.call_id, c.function_call.name))
        elif str(c.type) == "function_result":
            pending = [p for p in pending if p[0] != c.call_id]
    names = list(dict.fromkeys(name for _, name in pending))
    if not names:
        return None
    if len(names) == 1:
        return f"tool {names[0]!r} needs approval"
    return f"tools {', '.join(map(repr, names))} need approval"


def _is_empty_answer(response: Any) -> bool:
    """Whether the run ended with no answer at all: no text, or only whitespace, after its last
    tool result, even if the provider reported an error in its place. Not empty: an answer of
    another kind (an image, a file, a structured value), a call or an approval request waiting for
    the host, a run a host's middleware ended at a tool (its last content is that tool's result),
    and a response that isn't the framework's."""
    messages = getattr(response, "messages", None)
    if messages is None or final_text(response).strip():
        return False
    contents = [c for message in messages for c in message.contents]
    if messages and messages[-1].contents and str(contents[-1].type).endswith("_result"):
        return False
    for content in reversed(contents):
        kind = str(content.type)
        if kind.endswith("_result"):
            break
        if kind not in ("text", "text_reasoning", "usage", "error"):
            return False
    try:
        return getattr(response, "value", None) is None
    except Exception:  # noqa: BLE001 - no text to parse a structured value from
        return True


class _ToolChoices(ChatMiddleware):
    """Records the top agent's model requests of one turn, to infer that the framework's
    tool-loop limit cut the run off.

    The framework does not report the limit. When one is reached it sends one last request with
    ``tool_choice="none"``, right after a tool result, and returns whatever text comes back.
    That is observed behavior of agent-framework-core 1.29.0, not a documented contract:
    ``test_framework_limit_signal`` pins it, and docs/ROADMAP.md says to verify it again on
    every framework upgrade. So this is best effort, and prefers a miss to a false alarm.
    """

    def __init__(self) -> None:
        self._requests: list[tuple[Any, bool]] = []   # (tool_choice, follows a tool result)
        self._failed = False

    def watch(self, agent: Any) -> None:
        """Put this ahead of the agent's own middleware (the framework reads the list per run),
        so it sees what the framework asked for, not what a host's middleware made of it."""
        if hasattr(agent, "middleware"):
            agent.middleware = [self, *(agent.middleware or [])]

    def start_turn(self) -> None:
        self._requests, self._failed = [], False

    async def process(self, context: Any, call_next: Any) -> None:
        try:
            messages = context.messages
            self._requests.append(((context.options or {}).get("tool_choice"),
                                   bool(messages) and messages[-1].role == "tool"))
        except Exception:  # noqa: BLE001 - never a reason to stop the request
            self._failed = True
        await call_next()

    def limit_reached(self, agent_session: Any) -> bool:
        """Whether the turn's last request was the limit's: tools off after a tool result, when
        the request before it had them on. Never for a conversation the provider stores: there
        the framework also sends such a request to hand over the results of a finished run."""
        if (self._failed or len(self._requests) < 2
                or agent_session.service_session_id is not None):
            return False
        (before, _), (last, after_tool) = self._requests[-2:]
        if isinstance(before, Mapping):
            before = before.get("mode")
        return last == "none" and after_tool and before != "none"


class Conversation:
    def __init__(self, conv_id: str, session: Session, agent: Any, agent_session: Any,
                 *, reap_on_close: bool = True) -> None:
        self.id = conv_id
        self.session = session
        self.agent = agent
        self.agent_session = agent_session
        self.reap_on_close = reap_on_close
        self.last_activity = time.monotonic()
        self._lock = asyncio.Lock()
        self._closed = False
        # Raised from the turn once it ends: an escalated lock drift of a sub-agent, which
        # stopped that sub-agent's task (sheath.lock_runtime).
        self._deferred_errors: list[BaseException] = []
        # Applied to a run's error text: a profile-built Sheath's redaction of the secrets
        # its MCP servers declare.
        self.redact: Callable[[str], str] | None = None
        self._tool_choices = _ToolChoices()
        self._tool_choices.watch(agent)
        self._agui = AguiWrapper(agent)     # keeps the pending AG-UI approvals between turns

    @classmethod
    async def acreate(cls, *, id: str, config: SheathConfig, client: Any,
                      tools: list | None = None, bundles: tuple[str, ...] = ("code", "files", "web"),
                      reap_on_close: bool = True,
                      agent_instructions: str | None = None,
                      on_publish: OnPublish | None = None,
                      agent_kwargs: dict[str, Any] | None = None,
                      subagents: Any | None = None,
                      spawn: Any | None = None,
                      behaviors: Any | None = None,
                      prompt_overrides: Any | None = None,
                      client_factory: Any | None = None,
                      subagent_middleware: Any | None = None,
                      secrets: Iterable[str] = (),
                      transcript_redact: Callable[[str], str] | None = None,
                      trust_rules: Any | None = None,
                      screen: Any | None = None,
                      _session: Session | None = None) -> "Conversation":
        """Open the workspace, build the agent once, start a MAF conversation thread.

        ``agent_instructions`` (the host's domain system prompt) is appended after sheath's
        operating manual by MAF: ``<core + bundle instructions>\\n\\n<agent_instructions>``.
        ``agent_kwargs`` are forwarded to ``Session.create_agent``; ``subagents``, ``spawn``,
        ``behaviors``, ``prompt_overrides``, ``client_factory`` and ``subagent_middleware`` likewise, and win over the same keys in
        ``agent_kwargs`` when given. ``secrets`` and ``transcript_redact`` keep text out of the
        transcript; ``trust_rules`` and ``screen`` are for the content screen
        (``Session.create``).

        ``_session`` is a workspace ``Session`` to use instead of opening one from ``config``;
        the conversation owns it from then on. The lock capture passes one with no sandbox.
        """
        extra = dict(agent_kwargs or {})
        if subagents is not None:
            extra["subagents"] = subagents
        if spawn is not None:
            extra["spawn"] = spawn
        if behaviors is not None:
            extra["behaviors"] = behaviors
        if prompt_overrides is not None:
            extra["prompt_overrides"] = prompt_overrides
        if client_factory is not None:
            extra["client_factory"] = client_factory
        if subagent_middleware is not None:
            extra["subagent_middleware"] = subagent_middleware
        session = (_session if _session is not None
                   else Session.create(config, on_publish=on_publish, bundles=bundles,
                                       secrets=secrets, transcript_redact=transcript_redact,
                                       trust_rules=trust_rules, screen=screen))
        await session.__aenter__()
        try:
            agent = await session.create_agent(client, agent_instructions=agent_instructions,
                                                tools=tools or [], bundles=bundles,
                                                **extra)
            agent_session = agent.create_session(session_id=id)
        except BaseException:
            await session.__aexit__(None, None, None)
            raise
        return cls(id, session, agent, agent_session, reap_on_close=reap_on_close)

    async def aask(self, question: str) -> "Result":
        """Run one turn (serialized per conversation). Returns a Result; errors are captured. A
        run that did not finish has an ``error`` too, beside any partial ``final_text``."""
        from .api import Result

        async with self._lock:
            if self._closed:   # e.g. queued behind aclose(): the workspace is gone
                return Result(final_text="", handles={}, files=[],
                              session_dir=self.session.root, error=f"RuntimeError: {_CLOSED}")
            # Raised from the turn that deferred it, or never: a turn cut short (cancelled,
            # or raised by the top agent's drift) leaves nothing for the next one.
            self._deferred_errors.clear()
            self.session.start_turn()
            self._tool_choices.start_turn()
            answer, error = "", None
            try:
                try:
                    response = await self.agent.run(question, session=self.agent_session)
                    answer = final_text(response)
                    error = self._incomplete(response)
                except SheathDriftWarning:
                    raise   # a host escalated lock drift to an error: it aborts the run
                except Exception as e:  # noqa: BLE001 - surface, don't crash the conversation
                    error = f"{type(e).__name__}: {e}"
                    if self.redact is not None:   # a profile's declared secrets (an HTTP
                        error = self.redact(error)  # error quotes the URL it requested)
                finally:
                    # Tasks belong to the turn: none keeps running once it ends.
                    await self.session.cancel_subagents()
                self.last_activity = time.monotonic()
                self._raise_deferred()
            except BaseException as e:   # that drift, or a cancelled turn: there is no Result
                self.session.finish_turn(_error_text(e))
                raise
            warnings = self.session.finish_turn(error)
            return Result(final_text=answer, handles=dict(self.session.handles),
                          files=self.session.artifacts, session_dir=self.session.root, error=error,
                          warnings=warnings)

    def _incomplete(self, response: Any) -> str | None:
        """Why a run that raised nothing did not finish, or None. A check that fails says None."""
        try:
            if needed := approval_needed(response):
                return f"incomplete: {needed}, which only an AG-UI client can give"
            if self._tool_choices.limit_reached(self.agent_session):
                return _LIMIT_REACHED
            return _EMPTY_ANSWER if _is_empty_answer(response) else None
        except Exception:  # noqa: BLE001 - best effort: never fails a run that succeeded
            _log.debug("conversation %s: the incomplete-run check failed", self.id, exc_info=True)
            return None

    def _raise_deferred(self) -> None:
        if self._deferred_errors:
            error = self._deferred_errors[0]
            self._deferred_errors.clear()
            raise error

    @property
    def busy(self) -> bool:
        """True while a turn (``aask`` or an AG-UI stream) holds this conversation."""
        return self._lock.locked()

    async def astream_agui(self, input_data: dict, **agui_kwargs: Any) -> AsyncIterator[Any]:
        """Run one AG-UI turn: serialized with every other turn on this conversation, and
        counted as activity at its start and its end so an idle TTL measures real idleness.

        The lock is released when the stream is exhausted **or closed**: a server that
        closes this generator on client disconnect frees the conversation for the next turn.
        """
        from . import agui

        async with self._lock:
            if self._closed:
                raise RuntimeError(_CLOSED)
            self._deferred_errors.clear()   # as in aask: only this turn's are raised
            self.session.start_turn()
            self._tool_choices.start_turn()   # only so that the records do not pile up
            self.last_activity = time.monotonic()
            with self.session.streams_end_here():
                try:
                    async with aclosing(agui.agui_event_stream(
                            self.agent, self.session.status_bus, input_data,
                            wrapper=self._agui, **agui_kwargs)) as events:
                        async for event in events:
                            yield event
                finally:
                    try:
                        # Tasks belong to the turn, also when the client disconnects mid-stream.
                        await self.session.cancel_subagents()
                    finally:
                        self.last_activity = time.monotonic()
            self._raise_deferred()   # the stream ran to its end

    @property
    def inputs(self) -> dict[str, "Handle"]:
        """User-provided inputs in this conversation's workspace, by ``input_id``."""
        return self.session.inputs

    def add_input(self, source: "Path | bytes", *, input_id: str, name: str,
                  content_type: str | None = None,
                  description: str | None = None,
                  trusted: bool | None = None) -> "Handle":
        """Ingest a user upload between turns (see ``Session.add_input``).

        Raises ``RuntimeError`` while a turn is running; use ``aadd_input`` to wait instead.
        """
        if self._closed:
            raise RuntimeError(_CLOSED)
        if self._lock.locked():
            raise RuntimeError("cannot add an input while a turn is running; use aadd_input()")
        return self.session.add_input(source, input_id=input_id, name=name,
                                      content_type=content_type, description=description,
                                      trusted=trusted)

    async def aadd_input(self, source: "Path | bytes", *, input_id: str, name: str,
                         content_type: str | None = None,
                         description: str | None = None,
                         trusted: bool | None = None) -> "Handle":
        """Ingest a user upload, waiting for any running turn to finish first. The copy runs
        in a worker thread so a large upload does not stall the event loop."""
        async with self._lock:
            if self._closed:
                raise RuntimeError(_CLOSED)
            return await asyncio.to_thread(
                self.session.add_input, source, input_id=input_id, name=name,
                content_type=content_type, description=description, trusted=trusted)

    @property
    def input_trees(self) -> dict[str, "InputTree"]:
        """Directory trees staged in this conversation's workspace, by ``input_id``."""
        return self.session.input_trees

    def add_input_tree(self, source: "Path | str", *, input_id: str,
                       description: str | None = None,
                       ignore: "Callable[[str], bool] | None" = None,
                       replace: bool = False,
                       trusted: bool | None = None) -> "InputTree":
        """Stage a directory read-only between turns (see ``Session.add_input_tree``).

        Raises ``RuntimeError`` while a turn is running; use ``aadd_input_tree`` to wait.
        """
        if self._closed:
            raise RuntimeError(_CLOSED)
        if self._lock.locked():
            raise RuntimeError("cannot add an input tree while a turn is running; "
                               "use aadd_input_tree()")
        return self.session.add_input_tree(source, input_id=input_id, description=description,
                                           ignore=ignore, replace=replace, trusted=trusted)

    async def aadd_input_tree(self, source: "Path | str", *, input_id: str,
                              description: str | None = None,
                              ignore: "Callable[[str], bool] | None" = None,
                              replace: bool = False,
                              trusted: bool | None = None) -> "InputTree":
        """Stage a directory read-only, waiting for any running turn to finish first. The copy
        runs in a worker thread so a large tree does not stall the event loop."""
        async with self._lock:
            if self._closed:
                raise RuntimeError(_CLOSED)
            return await asyncio.to_thread(
                self.session.add_input_tree, source, input_id=input_id,
                description=description, ignore=ignore, replace=replace, trusted=trusted)

    async def aclose(self) -> None:
        """Tear down the workspace (MCP + bus), then reap the root unless retained. Idempotent.

        Waits (up to ``_CLOSE_WAIT_S``) for a running turn to finish first, so the root is
        never removed under a turn that is still using it; turns queued behind the close see
        the conversation closed and do not run. If the wait times out, teardown proceeds
        anyway (logged), since a host closing a conversation must be able to reclaim it.
        """
        if self._closed:
            return
        self._closed = True   # mark closed up front: a teardown failure isn't retried
        acquired = False
        try:
            await asyncio.wait_for(self._lock.acquire(), timeout=_CLOSE_WAIT_S)
            acquired = True
        except TimeoutError:
            _log.warning("conversation %s: a turn was still running after %.0fs; closing "
                         "anyway", self.id, _CLOSE_WAIT_S)
        try:
            try:
                await self.session.release_subagents(self.agent_session)
            finally:
                await self.session.__aexit__(None, None, None)
        finally:
            try:
                if self.reap_on_close:
                    # In a worker thread, under io_lock: a sync file tool still in flight
                    # finishes before the directory goes.
                    await asyncio.to_thread(
                        _remove_root_locked, self.session.root, self.session.io_lock,
                        getattr(self.session.sandbox, "check_quarantine", None))
            except OSError:
                _log.warning("conversation %s: could not remove %s", self.id,
                             self.session.root, exc_info=True)
            finally:
                if acquired:
                    self._lock.release()
