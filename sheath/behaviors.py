"""Opt-in agent behaviors (plan, todos, verify) and the todo store they use.

Todo state lives on the workspace ``Session`` rather than on a conversation's
``AgentSession``, so a list outlives a single run and is shared by everything built over
the workspace.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agent_framework import AgentSession, TodoItem, TodoProvider, TodoStore

TODO_SOURCE_ID = "sheath_todos"


@dataclass(frozen=True)
class Behaviors:
    """Which opt-in behaviors an agent has. All off by default."""

    plan: bool = False
    todos: bool = False
    verify: bool = False

    def __post_init__(self) -> None:
        for name in ("plan", "todos", "verify"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"Behaviors.{name} must be a bool")


def todo_key(path: str, session: AgentSession | None) -> str | None:
    """The key of one agent's todo list: ``""`` for the top agent, ``path#session_id`` for a
    sub-agent (each of its runs has its own list), ``None`` for a sub-agent with no session."""
    if path == "":
        return ""
    if session is None:
        return None
    return f"{path}#{session.session_id}"


def open_todos(lists: dict, key: str | None) -> list[TodoItem]:
    """The incomplete todos at ``key``."""
    if key is None or key not in lists:
        return []
    return [i for i in lists[key][0] if not i.is_complete]


def todos_open(lists: dict, path: str) -> Callable[..., bool]:
    """``should_continue`` for the verify gate: True while the agent at ``path`` has open todos
    on the loop's ``session``."""

    def _should_continue(**kwargs: Any) -> bool:
        return bool(open_todos(lists, todo_key(path, kwargs.get("session"))))

    return _should_continue


def todos_open_message(lists: dict, path: str) -> Callable[..., str | None]:
    """``next_message`` for the verify gate: the agent's open todos and how to close them."""

    def _next_message(**kwargs: Any) -> str | None:
        items = open_todos(lists, todo_key(path, kwargs.get("session")))
        if not items:
            return None
        lines = "\n".join(f"- {item.id}: {item.title}" for item in items)
        return (f"You still have {len(items)} open todo(s):\n{lines}\n\nFinish and check each "
                "one, then mark it complete with todos_complete, or remove it with todos_remove "
                "if it no longer applies. Only then give your final answer.")

    return _next_message


def todo_provider(instructions: str, store: TodoStore) -> TodoProvider:
    """The framework's todo tools over ``store``, with ``instructions`` as their wording.

    The framework puts its own wording in place of an empty ``instructions``, so a host that
    blanked ``behavior.todos`` out (``Override(replace="")``) gets a provider that adds none.
    """
    if instructions:
        return TodoProvider(TODO_SOURCE_ID, instructions=instructions, store=store)
    return _SilentTodoProvider(TODO_SOURCE_ID, store=store)


class _SilentTodoProvider(TodoProvider):
    """A ``TodoProvider`` that adds the todo tools and list but no instructions."""

    async def before_run(self, *, agent: Any, session: Any, context: Any, state: Any) -> None:
        before = len(context.instructions)
        await super().before_run(agent=agent, session=session, context=context, state=state)
        # What the framework added past ``before`` is its own default wording: drop it.
        del context.instructions[before:]


class WorkspaceTodoStore(TodoStore):
    """Todo lists kept in a dict owned by the workspace ``Session``.

    ``load_state`` and ``save_state`` never await, so the read-modify-write in each of the
    framework's todo tools cannot interleave with another coroutine. Keep it that way.
    """

    def __init__(self, lists: dict[str, tuple[list[TodoItem], int]], path: str) -> None:
        self._lists = lists
        self._path = path

    async def load_state(self, session, *, source_id: str) -> tuple[list[TodoItem], int]:
        key = todo_key(self._path, session)
        if key is None or key not in self._lists:
            return [], 1
        items, next_id = self._lists[key]
        return list(items), next_id

    async def save_state(self, session, items, *, next_id: int, source_id: str) -> None:
        key = todo_key(self._path, session)
        if key is None:
            raise ValueError("a sub-agent's todo list needs a session")
        self._lists[key] = (list(items), next_id)
