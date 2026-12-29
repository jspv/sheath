"""AG-UI adapter: run the sheath as an AG-UI event stream, overlaying StatusBus events.

The official ``agent-framework-ag-ui`` package already maps a streaming MAF agent to AG-UI
events (text, tool calls, frontend tools, state, HITL). We reuse it and *overlay* the sheath's
own ``StatusBus`` -- mid-tool progress and MCP logging/progress that the official converter does
not carry -- as ``CustomEvent``s. ``agent-framework-ag-ui`` is an optional extra; this module
imports it (and ``ag_ui``) lazily so the sheath core never depends on it.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Collection

from .status import StatusBus, StatusEvent

if TYPE_CHECKING:
    from agent_framework_ag_ui import AgentFrameworkAgent


def status_to_agui(event: StatusEvent) -> Any:
    """Map a StatusEvent to an AG-UI ``CustomEvent(name="sheath.status", value=...)``.

    Lazily imports ``ag_ui`` so importing this module does not require the agui extra.
    """
    from ag_ui.core import CustomEvent

    return CustomEvent(
        name="sheath.status",
        value={"tool": event.tool, "message": event.message,
               "current": event.current, "total": event.total, "agent": event.agent},
    )


async def merge_status(events: AsyncIterator[Any], bus: StatusBus,
                       to_event: Callable[[StatusEvent], Any] = status_to_agui) -> AsyncIterator[Any]:
    """Yield ``events``, interleaving ``bus``'s StatusEvents (mapped via ``to_event``).

    StatusEvents may be emitted from a worker thread (sync tools run via ``asyncio.to_thread``),
    so the subscriber marshals onto the loop with ``call_soon_threadsafe`` (an ``asyncio.Queue``
    is not thread-safe). The next source event and the status queue are awaited together, so a
    status is yielded as soon as it lands, also while the source is blocked (a parent sitting in
    a wait tool). Source events keep their order; status queued before a source event is
    yielded ahead of it, and whatever is queued when the source ends is flushed. On early exit
    the pending source read is cancelled and awaited, then the source is closed. The subscriber
    is always removed on exit.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()

    def _sink(status_event: StatusEvent) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, to_event(status_event))

    next_event: asyncio.Future[Any] | None = None
    next_status: asyncio.Future[Any] | None = None
    unsubscribe = bus.subscribe(_sink)
    try:
        # Every pull of the source (and its close) runs in one Context: the agent run sets
        # context variables in one pull and resets them in a later one, which fails across
        # Contexts. Inside the try, so a source that is not iterable still unsubscribes.
        context = contextvars.copy_context()
        iterator = aiter(events)

        async def _pull() -> Any:
            return await anext(iterator)

        try:
            next_event = loop.create_task(_pull(), context=context)
            while True:
                if next_status is None:
                    next_status = asyncio.ensure_future(queue.get())
                await asyncio.wait({next_event, next_status},
                                   return_when=asyncio.FIRST_COMPLETED)
                if next_status.done():
                    status, next_status = next_status.result(), None
                    yield status
                if not next_event.done():
                    continue
                done, next_event = next_event, None
                try:
                    event = done.result()
                except StopAsyncIteration:
                    break
                while not queue.empty():              # status queued before this event
                    yield queue.get_nowait()
                yield event
                next_event = loop.create_task(_pull(), context=context)
        finally:
            # Stop the pending source read, then close the source deterministically on early
            # exit (aclose() on a generator that is still running raises).
            await _cancel(next_event)
            if hasattr(events, "aclose"):
                await loop.create_task(_aclose(events), context=context)
        if next_status is not None:
            await _cancel(next_status)
            if next_status.done() and not next_status.cancelled():
                yield next_status.result()
            next_status = None
        await asyncio.sleep(0)          # let any last call_soon_threadsafe put land
        while not queue.empty():
            yield queue.get_nowait()
    finally:
        await _cancel(next_status)
        unsubscribe()


async def _aclose(source: Any) -> None:
    await source.aclose()


async def _cancel(task: asyncio.Future[Any] | None) -> None:
    """Cancel ``task`` and wait for it to finish, without raising its outcome."""
    if task is None:
        return
    task.cancel()
    await asyncio.wait({task})
    if not task.cancelled():
        task.exception()                # retrieved, so it is never reported as unhandled


def _call_ids(m: dict[str, Any]) -> list[str]:
    return [tc.get("id") for tc in (m.get("toolCalls") or m.get("tool_calls") or []) if tc.get("id")]


def _result_id(m: dict[str, Any]) -> str | None:
    return m.get("toolCallId") or m.get("tool_call_id")


def repair_tool_message_order(messages: list[dict[str, Any]], *,
                              awaiting: Collection[str] = ()) -> list[dict[str, Any]]:
    """Reorder replayed AG-UI messages into a provider-valid tool-call/result sequence.

    Some AG-UI clients (e.g. CopilotKit) replay each backend tool *result* message *before* the
    assistant message that declared the calls. The OpenAI Responses/Chat APIs require the
    assistant ``tool_calls`` message first, immediately followed by its ``tool`` results -- the
    inverted order makes a ``function_call`` look like it has "no tool output" and the request
    400s. This rebuilds a valid ordering: each assistant tool-call message is emitted, then its
    results (in call order). Tool calls with no matching result are dropped (and an assistant
    message that becomes empty is dropped); orphan tool-result messages are dropped. Non-tool
    messages keep their relative order. Handles both camelCase (AG-UI) and snake_case keys.

    ``awaiting`` are the ids of calls to keep without a result, because this run adds it.
    """
    results_by_id: dict[str, list[dict[str, Any]]] = {}
    for m in messages:
        if m.get("role") == "tool" and _result_id(m):
            results_by_id.setdefault(_result_id(m), []).append(m)  # type: ignore[arg-type]

    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "tool":
            continue                                       # re-emitted right after its assistant call
        if role == "assistant" and _call_ids(m):
            keep = [tc for tc in (m.get("toolCalls") or m.get("tool_calls"))
                    if tc.get("id") in results_by_id or tc.get("id") in awaiting]
            if not keep:
                if not m.get("content"):
                    continue                               # assistant message was only orphan calls
                out.append({k: v for k, v in m.items() if k not in ("toolCalls", "tool_calls")})
                continue
            m = {**m, ("toolCalls" if "toolCalls" in m else "tool_calls"): keep}
            out.append(m)
            for tc in keep:
                out.extend(results_by_id.get(tc["id"], []))  # results immediately after the call
            continue
        out.append(m)
    return out


class AguiWrapper:
    """Keeps one ``AgentFrameworkAgent`` for ``agent`` between requests.

    The pending tool approvals live on that object, so a reply is only known to the one that
    sent the request. One ``AguiWrapper`` belongs to one conversation.
    """

    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self._options: dict[str, Any] = {}
        self._kept: Any = None

    def get(self, **agui_kwargs: Any) -> AgentFrameworkAgent:
        """The ``AgentFrameworkAgent`` for these options: the kept one while they are the same,
        else a new one that takes over the pending approvals. Raises a clear error if the agui
        extra is missing."""
        try:
            from agent_framework_ag_ui import AgentFrameworkAgent
        except ImportError as e:
            raise RuntimeError(
                "AG-UI support unavailable: install the 'agui' extra (e.g. `uv sync --extra agui`)"
            ) from e

        if self._kept is None or agui_kwargs != self._options:
            new = AgentFrameworkAgent(self._agent, **agui_kwargs)
            # Private to the framework: without it a change of options loses the approvals.
            if hasattr(self._kept, "_approval_state_store"):
                new._approval_state_store = self._kept._approval_state_store
            self._kept, self._options = new, agui_kwargs
        return self._kept


# The functions below read the approval state the framework keeps privately: see the upgrade
# checks in docs/ROADMAP.md.

def _ungroup_approvals(afa: AgentFrameworkAgent) -> None:
    """Let approvals asked for together be answered differently.

    agent-framework-core holds back such a group until it has every answer, but
    agent-framework-ag-ui 1.9.0 settles a rejection itself and never passes it on: approving
    one call and rejecting another then ran neither and asked again. The group is not
    needed here, since the AG-UI side already insists on an answer to every pending approval.
    """
    store = getattr(afa, "_approval_state_store", None)
    for state in getattr(store, "_tool_approval_states", {}).values():
        state.pop("already_approved_approval_request_groups", None)


_CANCELLED = "Error: Tool call invocation was cancelled by user."


def _is_approval_reply(m: dict[str, Any]) -> bool:
    """Whether a tool message is the user's decision (``{"accepted": ...}``), not a result."""
    content = m.get("content")
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError:
            return False
    return isinstance(content, dict) and "accepted" in content


def _settle_gated_calls(afa: AgentFrameworkAgent, input_data: dict[str, Any],
                        messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], set[str]]:
    """``messages`` with the known result of every gated call that already has one, and the ids
    of the calls this run will answer. Any other call without a result must not reach the
    model: a provider refuses the request."""
    store = getattr(afa, "_approval_state_store", None)
    thread_id = input_data.get("thread_id") or input_data.get("threadId")
    if store is None or not thread_id:
        return messages, set()
    from agent_framework_ag_ui._approval_state import approval_state_thread_id
    from agent_framework_ag_ui._run_common import _extract_resume_payload, _strict_resume_entries

    entries, _ = _strict_resume_entries(_extract_resume_payload(input_data))
    status = {e["interrupt_id"]: e["status"] for e in entries}
    replied = {_result_id(m) for m in messages if m.get("role") == "tool" and _is_approval_reply(m)}
    known: dict[str, str] = {}                  # call id -> result
    awaiting: set[str] = set()
    for call in store.lifecycle.occurrences_for_thread(
            thread_id=approval_state_thread_id(scope=None, thread_id=thread_id)):
        call_id = call.identity.call_id
        known.pop(call_id, None)                # an id used again: only the latest call counts
        if call.status == "cancelled" or (
                call.status == "pending" and status.get(call.active_interrupt_id) == "cancelled"):
            known[call_id] = _CANCELLED
        elif call.status == "pending":
            if call.active_interrupt_id in status or (not status and call_id in replied):
                # The ungated calls that came with it run now too.
                awaiting |= {call_id, *(r["function_call"]["call_id"]
                                        for r in call.already_approved_requests)}
        elif call.outcome is not None and call.outcome.replayable_results:
            known[call_id] = str(call.outcome.replayable_results[0].content.result)

    messages = [m for m in messages if not (
        m.get("role") == "tool" and _result_id(m) in known and _is_approval_reply(m))]
    have = {_result_id(m) for m in messages if m.get("role") == "tool"}
    messages += [{"id": f"settled-{i}", "role": "tool", "toolCallId": i, "content": result}
                 for i, result in known.items() if i not in have]
    return messages, awaiting


async def agui_event_stream(agent: Any, bus: StatusBus, input_data: dict[str, Any], *,
                            wrapper: AguiWrapper | None = None,
                            **agui_kwargs: Any) -> AsyncIterator[Any]:
    """Run ``agent`` via ``AgentFrameworkAgent(**agui_kwargs)`` and overlay ``bus``'s status.

    ``**agui_kwargs`` (e.g. ``state_schema``, ``predict_state_config``, ``require_confirmation``,
    ``name``, ``description``) pass straight to ``AgentFrameworkAgent``, and ``input_data``
    (messages, ``tools``, ``state``) passes to its ``.run`` -- so frontend tools, shared state
    and multi-turn all work. To resume a tool approval, pass the same ``wrapper`` on every request
    of a conversation: it keeps the pending approvals. Without one, each request starts with
    none. The replayed messages are first run through ``repair_tool_message_order`` so a client
    that emits tool results before their tool-call message does not 400 the provider. Raises a
    clear error if the agui extra is missing.
    """
    afa = (wrapper or AguiWrapper(agent)).get(**agui_kwargs)
    _ungroup_approvals(afa)
    messages = input_data.get("messages")
    if messages:
        messages, awaiting = _settle_gated_calls(afa, input_data, messages)
        input_data = {**input_data,
                      "messages": repair_tool_message_order(messages, awaiting=awaiting)}
    async with aclosing(merge_status(afa.run(input_data), bus, status_to_agui)) as merged:
        async for event in merged:
            yield event
