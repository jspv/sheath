"""Trust labels: whether what the model reads came from somewhere the host has vouched for.

The vocabulary of the content screen, so it imports nothing of sessions, handles or tools.
Everything here fails closed: what is unknown, missing or unreadable is untrusted or marked.

Two things are kept. ``TrustMark`` is one flag per session root, "this workspace holds untrusted
content", which only ever goes from unset to set. ``CallTrust`` is what one tool call learns
about what it read, reached through a ``contextvars`` lookup so a tool need not be handed it.
"""

from __future__ import annotations

import contextvars
import logging
import os
import stat
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path

from .nofollow import folder_at, open_file, replace_file
from .workspace import STATE_DIR, ControlFileError, read_control_file, state_dir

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


def hosts_label(hosts: Sequence[str], trusted: Sequence[str]) -> str:
    """The label of what was fetched by way of ``hosts``: trusted only if there is one and each is
    named in ``trusted``, whole. Letter case and a final dot make no difference."""
    names = {_host(name) for name in trusted} - {""}
    return TRUSTED if hosts and all(_host(host) in names for host in hosts) else UNTRUSTED


def _host(name: str) -> str:
    return name.lower().removesuffix(".")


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


# A mutable object, not values: sync tools run in a worker thread on a copy of the context,
# which shares the object but would not carry a new value back.
_call: contextvars.ContextVar[CallTrust | None] = contextvars.ContextVar(
    "sheath_call_trust", default=None)


def current_call() -> CallTrust | None:
    return _call.get()


@contextmanager
def bind_call(call: CallTrust) -> Iterator[CallTrust]:
    """Make ``call`` the one notes go to during this block (restores with ``set``, like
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
