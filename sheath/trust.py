"""Trust labels: whether what the model reads came from somewhere the host has vouched for.

The vocabulary of the content screen, so it imports nothing of sessions, handles or tools.
Everything here fails closed: what is unknown, missing or unreadable is untrusted or marked.

``call_label`` is the label of one tool call, from the host's settings (``ToolTrust``) or, for
sheath's own tools, from a table. A tool nobody marked is untrusted.

Two things are kept. ``TrustMark`` is one flag per session root, "this workspace holds untrusted
content", which only ever goes from unset to set. ``CallTrust`` is what one tool call learns
about what it read, reached through a ``contextvars`` lookup so a tool need not be handed it.
"""

from __future__ import annotations

import contextvars
import copy
import inspect
import json
import logging
import os
import stat
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from types import FunctionType, MappingProxyType
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse
from weakref import WeakKeyDictionary

from .config import _check_names
from .nofollow import folder_at, open_file, replace_file
from .workspace import STATE_DIR, ControlFileError, read_control_file, state_dir

if TYPE_CHECKING:
    from agent_framework import FunctionTool

_log = logging.getLogger("sheath.trust")

TRUSTED = "trusted"      # the host has said so: a declaration, not a finding
UNTRUSTED = "untrusted"
DERIVED = "derived"      # cannot be tied to one source; its label follows the workspace mark
REPORTED = "reported"    # the tool says as it runs what it read

# Least trusted first. Any label not here counts as untrusted.
_ORDER = (UNTRUSTED, DERIVED, TRUSTED)


def _known(label: str) -> str:
    return label if label in _ORDER else UNTRUSTED


def _least(labels: list[str]) -> str:
    return min(map(_known, labels), key=_ORDER.index, default=UNTRUSTED)


def urls_label(urls: Sequence[str], trusted: Sequence[str]) -> str:
    """The label of what was fetched by way of ``urls``: trusted only if there is one and each is
    ``https`` on a host named in ``trusted``, whole. Letter case and a final dot make no
    difference. Not ``http``: anyone on the way can change that, and the model picks the URL."""
    names = {_host(name) for name in trusted} - {""}
    try:
        parts = [urlparse(url) for url in urls]
        vouched = [p.scheme == "https" and _host(p.hostname or "") in names for p in parts]
    except ValueError:     # not a URL
        return UNTRUSTED
    return TRUSTED if vouched and all(vouched) else UNTRUSTED


def _host(name: str) -> str:
    return name.lower().removesuffix(".")


# --- sheath's own tools -----------------------------------------------------------------------

_OWN_LABELS = {
    "web_search": UNTRUSTED, "web_extract": UNTRUSTED,
    "fetch_url": REPORTED, "read_document": REPORTED, "inspect_handle": REPORTED,
    "read_file": REPORTED, "edit_file": REPORTED, "search": REPORTED,
    "list_files": DERIVED, "run_python": DERIVED,
    "publish_handle": DERIVED,      # its errors can quote the data it converts
    "write_file": TRUSTED, "publish_file": TRUSTED,
    # What other agents of the session wrote, or a list of it.
    **dict.fromkeys((
        "background_agents_start_task", "background_agents_wait_for_first_completion",
        "background_agents_get_task_results", "background_agents_get_all_tasks",
        "background_agents_continue_task", "background_agents_clear_completed_task",
        "spawn_subagent", "send_message", "wait_for_message", "set_message_permissions",
    ), DERIVED),
}

# The functions sheath made, and the tool each is. Not an attribute alone: a host can set one,
# and functools.wraps copies it to the host's own function.
_own: WeakKeyDictionary[FunctionType, str] = WeakKeyDictionary()

_TODO_MODULE = "agent_framework._harness._todo"


def mark_builtin(fn: FunctionType, name: str) -> FunctionType:
    """Record that ``fn``, this very function, is sheath's own tool ``name``."""
    fn.sheath_builtin = name    # type: ignore[attr-defined]
    _own[fn] = name
    return fn


def _own_label(fn: Any) -> str | None:
    """The label of a call to ``fn`` if it is one of sheath's own tools or of the framework's
    todo tools, which hold what the agent wrote."""
    if type(fn) is not FunctionType:
        return None
    if fn in _own:
        return _OWN_LABELS.get(_own[fn], UNTRUSTED)
    # The module it was defined in: ``__module__`` is copied by functools.wraps too.
    return TRUSTED if fn.__globals__.get("__name__") == _TODO_MODULE else None


def is_own_tool(function: FunctionTool) -> bool:
    """Whether ``function`` runs one of sheath's own tools, itself and not a host's wrapper."""
    fn = getattr(function, "func", None)
    return type(fn) is FunctionType and fn in _own


# --- the host's tools -------------------------------------------------------------------------

# Given a call's arguments, whether what this call returns is trusted. Only True counts.
TrustRule = Callable[[dict[str, Any]], bool]


@dataclass(frozen=True)
class ToolTrust:
    """Which of an agent's tools the host trusts. All names are exact; one that no tool has does
    nothing until there is such a tool. A tool with a rule is judged by the rule alone.

    A rule gets the arguments the model gave. One that it left out is absent from the dict, though
    the tool may have a default for it: test for the value you want, never for the absence of a
    bad one. Nor is an argument there that the host itself fills in for an MCP tool with
    ``function_invocation_kwargs``.

    A rule for an MCP tool is asked only if the server gets every argument as it is, so not about
    a call with one that the tool's schema does not name, even if the host allowed it with
    ``additional_tool_argument_names``, with a name the framework keeps for itself (``session``,
    ``options``, ``conversation_id``, ...), or with a value that JSON cannot carry, such as an
    infinite number. Such a call is untrusted."""

    tools: tuple[str, ...] = ()                                          # the host's tools
    mcp_tools: Mapping[str, tuple[str, ...]] = field(default_factory=dict)   # by server name
    # By a host tool's name, or (server, tool). An MCP tool's name is the server's own for it.
    rules: Mapping[str | tuple[str, str], TrustRule] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_names("trusted tools", self.tools)
        if not isinstance(self.mcp_tools, Mapping):
            raise ValueError(f"trusted MCP tools must be a mapping of server name to tool names, "
                             f"got {self.mcp_tools!r}")
        _check_names("the server names of trusted MCP tools", tuple(self.mcp_tools))
        for server, names in self.mcp_tools.items():
            _check_names(f"the trusted tools of MCP server {server!r}", names)
        if not isinstance(self.rules, Mapping):
            raise ValueError(f"trust rules must be a mapping, got {type(self.rules).__name__}")
        for key, rule in self.rules.items():
            pair = isinstance(key, tuple) and len(key) == 2
            if not all(isinstance(name, str) and name for name in (key if pair else (key,))):
                raise ValueError(f"a trust rule is for a tool's name or a (server, tool) pair of "
                                 f"names, got {key!r}")
            if not callable(rule):
                raise ValueError(f"the trust rule for {key!r} must be callable, "
                                 f"got {type(rule).__name__}")
        for name in (*self.tools, *self.rules):
            if name in _OWN_LABELS:
                raise ValueError(f"{name!r} is a tool of sheath's own, and its trust is fixed; "
                                 "only the host's tools can be marked as trusted")
        # Copies no one else holds: what is trusted must not change afterwards.
        for attribute, value in (
                ("tools", tuple(self.tools)),
                ("mcp_tools", MappingProxyType({k: tuple(v) for k, v in self.mcp_tools.items()})),
                ("rules", MappingProxyType(dict(self.rules)))):
            object.__setattr__(self, attribute, value)

    def for_server(self, name: str) -> ToolTrust:
        """Only what is set for the MCP server ``name``."""
        return ToolTrust(
            mcp_tools={k: v for k, v in self.mcp_tools.items() if k == name},
            rules={k: v for k, v in self.rules.items() if isinstance(k, tuple) and k[0] == name})

    def servers(self) -> set[str]:
        """The MCP servers that something is set for."""
        return {*self.mcp_tools, *(key[0] for key in self.rules if isinstance(key, tuple))}

    def unmatched(self, functions: Iterable[FunctionTool],
                  server: str | None = None) -> tuple[str, ...]:
        """The names set here that none of ``functions`` has: the tools of the MCP server
        ``server``, or the host's own for ``None``. Worth a warning: a rule under a wrong name
        leaves the tool it was meant for to the lists."""
        if server is None:
            named = [*self.tools, *(key for key in self.rules if isinstance(key, str))]
            have = {function.name for function in functions}
        else:
            named = [*self.mcp_tools.get(server, ()),
                     *(key[1] for key in self.rules
                       if isinstance(key, tuple) and key[0] == server)]
            have = {mcp_name(function) for function in functions}
        return tuple(dict.fromkeys(name for name in named if name not in have))


_NOTHING_TRUSTED = ToolTrust()


def _properties(function: FunctionTool) -> Mapping[str, Any]:
    properties = getattr(function, "additional_properties", None)
    return properties if isinstance(properties, Mapping) else {}


def mcp_name(function: FunctionTool) -> str | None:
    """What its MCP server calls the tool ``function``; ``None`` if it is not a server's tool."""
    # MAF's private names for the tool's name before tool_name_prefix, and for the mark that it
    # is a tool and not one of the server's prompts. Read only here.
    properties = _properties(function)
    name, is_tool = properties.get("_mcp_remote_name"), properties.get("_mcp_is_tool")
    return name if isinstance(name, str) and name and is_tool is True else None


def call_label(function: FunctionTool, arguments: Any) -> str:
    """The label of a call to ``function``, decided before it runs: ``trusted``, ``untrusted``,
    ``derived`` or ``reported``. A tool's settings are on the object itself: ``sheath_trust``,
    and ``sheath_mcp_server`` (the server's name, or "") if sheath connected it over MCP."""
    own = _own_label(getattr(function, "func", None))
    if own is not None:
        return own
    trust = getattr(function, "sheath_trust", None)
    if not isinstance(trust, ToolTrust):
        trust = _NOTHING_TRUSTED
    properties = _properties(function)
    key: str | tuple[str, str]
    mcp = _is_mcp(function, properties)
    if mcp:
        server, name = getattr(function, "sheath_mcp_server", None), mcp_name(function)
        if not (isinstance(server, str) and server and name):
            return UNTRUSTED
        key, listed = (server, name), name in trust.mcp_tools.get(server, ())
    else:
        key = function.name
        # MAF's key for a tool that vouches for itself. Not for MCP: MAF can set it there from
        # what the server says.
        listed = key in trust.tools or properties.get("source_integrity") == TRUSTED
    rule = trust.rules.get(key)
    if rule is not None:
        listed = _passes(rule, key, arguments, function if mcp else None)
    return TRUSTED if listed else UNTRUSTED


def _is_mcp(function: FunctionTool, properties: Mapping[str, Any]) -> bool:
    """Whether an MCP server is behind ``function``, also one that sheath did not connect."""
    return (hasattr(function, "sheath_mcp_server")
            or any(isinstance(key, str) and key.startswith("_mcp") for key in properties))


def _sends_all(function: FunctionTool, arguments: Mapping[str, Any]) -> bool:
    """Whether the server gets every one of ``arguments`` in a call to the MCP tool ``function``.
    MAF drops some without a word, so the model could show a rule one thing and the server
    another. Only their names are looked at here. Raises if MAF's list is gone."""
    from agent_framework import _mcp  # local: heavy; loaded by now, as there is an MCP tool

    properties = function.parameters().get("properties")
    declared = set(properties) if isinstance(properties, Mapping) else set()
    # A parameter of the function itself takes the argument of that name, or replaces it: ``ctx``.
    own = {p.name for p in inspect.signature(function.func).parameters.values()
           if p.kind is not p.VAR_KEYWORD}
    return set(arguments) <= declared - _mcp._MCP_FRAMEWORK_DENYLIST - own


def _passes(rule: TrustRule, key: str | tuple[str, str], arguments: Any,
            mcp_function: FunctionTool | None) -> bool:
    """Whether ``rule`` returns True, and nothing else, for a copy of ``arguments``.
    ``mcp_function`` is the tool if it is an MCP server's."""
    try:
        if arguments is None:
            arguments = {}
        elif hasattr(arguments, "model_dump"):
            arguments = arguments.model_dump(exclude_unset=True)   # what the function is given
        if not isinstance(arguments, Mapping):
            raise TypeError("arguments that are not a mapping")
        if mcp_function is not None and not _sends_all(mcp_function, arguments):
            _log.warning("the trust rule for %s was not asked, as the server would not get every "
                         "argument: the call is untrusted", key)
            return False
        if mcp_function is not None:
            # A copy of what is sent. Raises for what JSON cannot carry: the MCP client sends an
            # infinite number, which the model can write as 1e400, as null.
            arguments = json.loads(json.dumps(dict(arguments), allow_nan=False,
                                              ensure_ascii=False).encode())
        else:
            arguments = copy.deepcopy(dict(arguments))
        result: Any = rule(arguments)
        if inspect.iscoroutine(result):
            result.close()
            _log.warning("the trust rule for %s is async, which is not supported: "
                         "the call is untrusted", key)
    except Exception as e:  # noqa: BLE001 - the host's code; its message can quote an argument
        _log.warning("the trust rule for %s failed (%s): the call is untrusted", key,
                     type(e).__name__)
        return False
    return result is True


# --- one call ---------------------------------------------------------------------------------

def _no_verdict(handle_id: str) -> str | None:
    return None


@dataclass
class CallTrust:
    """One tool call's label, and what the tool noted while it ran."""

    label: str
    labels: list[str] = field(default_factory=list)          # of what a REPORTED tool read
    handles: dict[str, str] = field(default_factory=dict)    # id -> label: text in the result
    only_handles: bool = False
    verdict_of: Callable[[str], str | None] = _no_verdict

    def note(self, label: str) -> None:
        self.labels.append(label)

    def note_handle(self, handle_id: str, label: str) -> None:
        """A handle's text is in the result. Its label only ever gets less trusted."""
        self.handles[handle_id] = _least([label, self.handles.get(handle_id, TRUSTED)])

    def effective(self) -> str:
        """``label``; for a REPORTED call, the least trusted of what was noted."""
        return _least(self.labels) if self.label == REPORTED else self.label

    def raised(self) -> None:
        """The tool raised, so the model gets the framework's fixed text and nothing of what was
        read. A REPORTED tool that had noted nothing, such as one given a wrong file name, then
        counts as derived. Only once the call is over: until then nothing noted is untrusted."""
        if self.label == REPORTED and not self.labels and not self.handles:
            self.note(DERIVED)


# A mutable object, not values: sync tools run in a worker thread on a copy of the context,
# which shares the object but would not carry a new value back.
_call: contextvars.ContextVar[CallTrust | None] = contextvars.ContextVar(
    "sheath_call_trust", default=None)


def current_call() -> CallTrust | None:
    return _call.get()


@contextmanager
def bind_call(call: CallTrust | None) -> Iterator[CallTrust | None]:
    """Make ``call`` the one notes go to during this block, or none (restores with ``set``, like
    ``status.bind_bus``)."""
    prev = _call.get()
    _call.set(call)
    try:
        yield call
    finally:
        _call.set(prev)


def note_label(label: str) -> None:
    """Note the label of something the running tool call read. No-op outside a call."""
    call = _call.get()
    if call is not None:
        call.note(label)


def note_handle(handle_id: str, label: str) -> None:
    """Note a handle whose text is in the running call's result. No-op outside a call."""
    call = _call.get()
    if call is not None:
        call.note_handle(handle_id, label)


def claim_only_handles(claim: bool = True) -> None:
    """Say whether the running call's result has no text besides that of the handles noted and
    sheath's own words and numbers. A URL, a file name, a column name or an error from elsewhere
    is such text. Called last, by whoever has the whole result. No-op outside a call."""
    call = _call.get()
    if call is not None:
        call.only_handles = claim


# --- the workspace ----------------------------------------------------------------------------

_STATE_FILE = "trust"
_CLEAN = b"clean"
_MARKED = b"marked"


class TrustMark:
    """Whether the session root ``root`` holds untrusted content, kept in ``.sheath/trust``.

    The file says ``clean`` or ``marked``, and anything else, no file included, is marked. It
    is read each time, so every session on the root sees a mark as soon as it is set.
    """

    def __init__(self, root: Path) -> None:
        self._root = Path(root).resolve()
        self._file = state_dir(self._root) / _STATE_FILE
        self._set = False   # holds for this object even if the file could not be written
        self._saved = False

    def start(self, *, clean: bool) -> None:
        """Called as a session opens. ``clean`` is for a root sheath has just made, empty; it
        never clears a mark, or replaces anything already there."""
        if not clean:
            self.set()
            return
        try:
            # O_EXCL: a mark another session writes meanwhile is not overwritten.
            fd = open_file(self._root, self._file, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                           _STATE_FILE)
            with os.fdopen(fd, "wb") as f:
                f.write(_CLEAN)
        except FileExistsError:
            pass
        except (OSError, ValueError) as e:   # no file, or a part of one: marked
            _log.warning("the workspace trust state could not be written (%s)", type(e).__name__)

    def set(self) -> None:
        """Mark the workspace. There is no way back. Cheap once the file says so: it is called
        for every untrusted handle, and a write waits for the disk."""
        self._set = True
        if self._saved:
            return
        try:
            replace_file(self._root, self._file, _MARKED, None)
            self._saved = True
        except (OSError, ValueError) as e:
            _log.warning("the workspace trust mark could not be written (%s)", type(e).__name__)
            # A "clean" left behind would tell other sessions otherwise; no file means marked.
            with suppress(OSError, ValueError), folder_at(self._root, (STATE_DIR,)) as folder:
                os.unlink(_STATE_FILE, dir_fd=folder)

    @property
    def marked(self) -> bool:
        if self._set:
            return True
        try:
            # The read below refuses a linked file, but would go through a linked folder.
            if not stat.S_ISDIR(os.lstat(self._file.parent).st_mode):
                return True
            return read_control_file(self._file.parent, _STATE_FILE, len(_MARKED)) != _CLEAN
        except (ControlFileError, OSError):
            return True

    def resolve(self, label: str) -> str:
        """``trusted`` or ``untrusted``: derived text follows the mark."""
        if label == DERIVED:
            return UNTRUSTED if self.marked else TRUSTED
        return TRUSTED if label == TRUSTED else UNTRUSTED
