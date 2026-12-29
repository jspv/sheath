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
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Collection, Mapping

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


def _role(m: dict[str, Any]) -> str:
    return str(m.get("role", "")).lower()       # as the framework reads it


def _calls(m: dict[str, Any]) -> dict[str, str]:
    """The ids of the tool calls in an assistant message, each with the tool's name."""
    if _role(m) != "assistant":
        return {}
    return {tc["id"]: (tc.get("function") or {}).get("name", "")
            for tc in (m.get("toolCalls") or m.get("tool_calls") or []) if tc.get("id")}


def _result_id(m: dict[str, Any]) -> str | None:
    """The id of the call that a tool message is the result of; None for other messages."""
    return (m.get("tool_call_id") or m.get("toolCallId")) if _role(m) == "tool" else None


def repair_tool_message_order(messages: list[dict[str, Any]], *,
                              awaiting: Collection[str] = ()) -> list[dict[str, Any]]:
    """Put replayed AG-UI messages into a provider-valid tool-call/result sequence.

    Some AG-UI clients (e.g. CopilotKit 1.60) replay the result of an approved call after the
    reply that followed it. Providers want each ``tool_calls`` message followed at once by its
    results. A result goes to one call only: the nearest one before it with its id, and never
    one that comes after it, which would make an earlier call's output pass for the result of a
    later call. Tool calls with no result are dropped (and an assistant message that becomes
    empty is dropped); results with no call before them are dropped. Non-tool messages keep
    their relative order. Handles both camelCase (AG-UI) and snake_case keys.

    ``awaiting`` are the ids of calls to keep without a result, because this run adds it. Where
    an id was used more than once, that is the latest call with it.
    """
    results: list[dict[str, list[dict[str, Any]]]] = []    # for each message, by call id
    latest: dict[str, int] = {}                            # call id -> index of its message
    for i, m in enumerate(messages):
        results.append({call_id: [] for call_id in _calls(m)})
        latest.update(dict.fromkeys(results[i], i))
        call_id = _result_id(m)
        if call_id in latest:
            results[latest[call_id]][call_id].append(m)

    out: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        if _role(m) == "tool":
            continue                                       # re-emitted right after its call
        if results[i]:
            keep = {call_id for call_id, found in results[i].items()
                    if found or (call_id in awaiting and latest[call_id] == i)}
            if not keep:
                if not m.get("content"):
                    continue                               # assistant message was only orphan calls
                out.append({k: v for k, v in m.items() if k not in ("toolCalls", "tool_calls")})
                continue
            key = "toolCalls" if m.get("toolCalls") else "tool_calls"
            out.append({**m, key: [tc for tc in m[key] if tc.get("id") in keep]})
            for found in results[i].values():
                out.extend(found)                          # results immediately after the call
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
        # The framework's own confirm_changes calls for a predicted state change.
        self.state_confirmations: set[str] = set()
        # For each thread with a pending approval, the user messages of the request that asked.
        self.asked_with: dict[str, list[Any]] = {}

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


def _resume_entries(input_data: dict[str, Any]) -> dict[str, str] | None:
    """The status of each entry of the request's ``resume``, by interrupt id; None without one."""
    from agent_framework_ag_ui._run_common import _extract_resume_payload, _strict_resume_entries

    payload = _extract_resume_payload(input_data)
    if not payload:
        return None
    return {e["interrupt_id"]: e["status"] for e in _strict_resume_entries(payload)[0]}


def _gated_calls(afa: AgentFrameworkAgent, input_data: dict[str, Any]) -> tuple[Any, ...]:
    """The framework's records of the thread's gated calls, oldest first: pending, and settled
    ones for a while."""
    from agent_framework_ag_ui._approval_state import approval_state_thread_id

    store = getattr(afa, "_approval_state_store", None)
    thread_id = _thread_id(input_data)
    if store is None or not thread_id:
        return ()
    return store.lifecycle.occurrences_for_thread(
        thread_id=approval_state_thread_id(scope=None, thread_id=thread_id))


def _pending(afa: AgentFrameworkAgent, input_data: dict[str, Any]) -> dict[str, Any]:
    """The gated calls that wait for the user, by interrupt id."""
    return {call.active_interrupt_id: call for call in _gated_calls(afa, input_data)
            if call.status == "pending" and call.requires_client_resume}


def _thread_id(input_data: dict[str, Any]) -> str | None:
    return input_data.get("thread_id") or input_data.get("threadId")


def _user_ids(messages: list[dict[str, Any]]) -> list[Any]:
    return [m.get("id") for m in messages if _role(m) == "user"]


def _ends_with_new_message(messages: list[dict[str, Any]], known: list[Any]) -> bool:
    """Whether the last message is the user's and not one of ``known`` (``_user_ids`` of an
    earlier request). Without ids, one more user message than before makes it new."""
    if not messages or _role(messages[-1]) != "user":
        return False
    ids = _user_ids(messages)
    return ids[-1] not in known if ids[-1] else len(ids) > len(known)


def _settle_gated_calls(afa: AgentFrameworkAgent, input_data: dict[str, Any],
                        messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], set[str]]:
    """``messages`` with the known result of every gated call that already has one, and the ids
    of the calls this run will answer. Any other call without a result must not reach the
    model: a provider refuses the request."""
    latest: dict[str, tuple[int, str]] = {}     # call id -> where its latest call is, and its tool
    for i, m in enumerate(messages):
        latest.update({call_id: (i, name) for call_id, name in _calls(m).items()})

    status = _resume_entries(input_data) or {}
    known: dict[str, str] = {}                  # call id -> result
    awaiting: set[str] = set()
    not_run: set[str] = set()                   # a result the client has for these is not theirs
    for call in _gated_calls(afa, input_data):
        call_id = call.identity.call_id
        known.pop(call_id, None)                # an id used again: only the latest call counts
        awaiting.discard(call_id)
        not_run.discard(call_id)
        if latest.get(call_id, (0, ""))[1] != call.name:
            continue                            # the client dropped it: the id is another call's
        answer = status.get(call.active_interrupt_id) if call.status == "pending" else None
        if call.status == "pending":
            not_run.add(call_id)
        if call.status == "cancelled" or answer == "cancelled":
            known[call_id] = _CANCELLED
            not_run.add(call_id)
        elif answer:
            # The ungated calls that came with it run now too.
            ids = {call_id, *(r["function_call"]["call_id"]
                              for r in call.already_approved_requests)}
            awaiting |= ids
            not_run |= ids
        elif call.outcome is not None and call.outcome.replayable_results:
            known[call_id] = str(call.outcome.replayable_results[0].content.result)

    kept: list[dict[str, Any]] = []
    have: set[str] = set()
    for i, m in enumerate(messages):
        call_id = _result_id(m)
        if call_id in latest and i > latest[call_id][0]:
            if call_id in not_run or (call_id in known and _reads_as_approval(_output(m))):
                continue
            have.add(call_id)
        kept.append(m)
    kept += [{"id": f"settled-{i}", "role": "tool", "toolCallId": i, "content": result}
             for i, result in known.items() if i not in have]
    return kept, awaiting


def _output(m: dict[str, Any]) -> Any:
    """The output in a tool message, where the framework looks for it."""
    return m.get("result") if m.get("content") is None else m["content"]


def _reads_as_approval(output: Any) -> bool:
    """Whether the framework could take ``output`` for the user's answer to an approval: an
    object, or JSON text of one, with the key ``accepted``."""
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except json.JSONDecodeError:
            return False
        except (ValueError, RecursionError):    # too large to read here; perhaps not there
            return True
    return isinstance(output, Mapping) and "accepted" in output


def _wrap_outputs(messages: list[dict[str, Any]],
                  state_confirmations: Collection[str]) -> list[dict[str, Any]]:
    """``messages`` (repaired) with every tool output that reads as an approval put under a key
    ``result``. The framework takes such a tool message for the user's answer, but a tool, and
    so the model or a web page, can write one: only ``resume`` may approve. It also drops the
    output, which leaves the call without a result.

    ``state_confirmations`` are the calls that the framework itself made to confirm a predicted
    state change. Their results stay as they are: it reads the answer from them.
    """
    out = []
    calls: dict[str, str] = {}                  # of the last message with calls
    for m in messages:
        calls = _calls(m) or calls
        if _role(m) == "tool" and _reads_as_approval(_output(m)) and not (
                _result_id(m) in state_confirmations
                and calls.get(_result_id(m)) == "confirm_changes"):
            output = _output(m)
            if isinstance(output, str):
                try:
                    output = json.loads(output)
                except (ValueError, RecursionError):
                    pass                        # stays text
            m = {**{k: v for k, v in m.items() if k != "result"},
                 "content": json.dumps({"result": output})}
        out.append(m)
    return out


def _state_confirmation(event: Any) -> list[str]:
    """The ids of the framework's own ``confirm_changes`` calls that a finished run asks for.
    Read from its interrupts, which neither the model nor a tool can write."""
    interrupts = getattr(getattr(event, "outcome", None), "interrupts", None) or []
    data = [(i.metadata or {}).get("agent_framework") or {} for i in interrupts]
    return [d["confirmation_tool_call_id"] for d in data if d.get("confirmation_tool_call_id")]


async def agui_event_stream(agent: Any, bus: StatusBus, input_data: dict[str, Any], *,
                            wrapper: AguiWrapper | None = None,
                            **agui_kwargs: Any) -> AsyncIterator[Any]:
    """Run ``agent`` via ``AgentFrameworkAgent(**agui_kwargs)`` and overlay ``bus``'s status.

    ``**agui_kwargs`` (e.g. ``state_schema``, ``predict_state_config``, ``require_confirmation``,
    ``name``, ``description``) pass straight to ``AgentFrameworkAgent``, and ``input_data``
    (messages, ``tools``, ``state``) passes to its ``.run`` -- so frontend tools, shared state
    and multi-turn all work. To resume a tool approval, pass the same ``wrapper`` on every request
    of a conversation: it keeps the pending approvals. Without one, each request starts with
    none. Only a ``resume`` entry approves a call. A request without one that ends with a new user
    message cancels what is pending and goes on. The replayed messages are first run through
    ``repair_tool_message_order`` so a client that puts tool results out of place does not 400 the
    provider. Raises a clear error if the agui extra is missing.
    """
    wrapper = wrapper or AguiWrapper(agent)
    afa = wrapper.get(**agui_kwargs)
    _ungroup_approvals(afa)
    # The framework's endpoint sets these keys itself. From a client they would bring in stored
    # messages, and hide approvals, behind the checks below.
    input_data = {k: v for k, v in input_data.items() if not str(k).startswith("__ag_ui_")}
    messages = input_data.get("messages") or []
    thread_id = _thread_id(input_data)
    pending = _pending(afa, input_data)
    if pending and _resume_entries(input_data) is None and _ends_with_new_message(
            messages, wrapper.asked_with.get(thread_id, [])):
        cancel = [{"interruptId": i, "status": "cancelled"} for i in sorted(pending)]
        # A run of its own, since the framework ends a run that only cancels. The client asked
        # for one run, so it sees the events of the second one only.
        events = [e async for e in afa.run({**input_data, "messages": [], "resume": cancel})]
        if any(e.type == "RUN_ERROR" for e in events):
            for event in events:
                yield event
            return
        for call in pending.values():
            # The framework raises on a late answer to a cancelled call that still lists these.
            call.already_approved_requests = ()
        pending = {}
    if messages:
        repaired, awaiting = _settle_gated_calls(afa, input_data, messages)
        repaired = repair_tool_message_order(repaired, awaiting=awaiting)
        input_data = {**input_data,
                      "messages": _wrap_outputs(repaired, wrapper.state_confirmations)}
    try:
        async with aclosing(merge_status(afa.run(input_data), bus, status_to_agui)) as merged:
            async for event in merged:
                wrapper.state_confirmations.update(_state_confirmation(event))
                yield event
    finally:
        now = _pending(afa, input_data)
        if now.keys() - pending.keys():
            wrapper.asked_with[thread_id] = _user_ids(messages)
        elif not now:
            wrapper.asked_with.pop(thread_id, None)
