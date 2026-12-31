"""The session transcript: an append-only audit log that explains how an answer was produced.

One JSON object per line in ``<root>/.sheath/transcript.jsonl``. It is not a resume file. Each
line has ``v`` (1), ``ts`` (UTC, ISO 8601), ``event`` and ``agent`` (``null`` for the top agent),
then the event's own fields, listed in ``_EVENTS``.

What is recorded is untrusted: the model, its tools and its scripts choose it. So no value can
end a line early (lines are ASCII, with everything else escaped), raise into the run, or grow a
line past ``MAX_LINE_BYTES``. What had to be left out is replaced by text that says so.
"""

from __future__ import annotations

import collections
import collections.abc
import enum
import fcntl
import hashlib
import itertools
import json
import logging
import math
import os
import re
import stat
import sys
import threading
import time
import types
import weakref
from collections.abc import Awaitable, Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, quote_plus

from . import status, workspace
from .config import check_transcript_mode
from .handles import Handle, HandleStore
from .runtime._normalize import TooLarge, _type_name, _Walk

if TYPE_CHECKING:
    from .prompts import PromptOverrides
    from .session import Session

FILE_NAME = "transcript.jsonl"
VERSION = 1

# The running tool call as (call id, tool name): what the handles created meanwhile come from.
CURRENT_CALL: ContextVar[tuple[str, str] | None] = ContextVar("sheath_current_call", default=None)

# --- limits ------------------------------------------------------------------------------------
_FIELD_BYTES = 128 * 1024               # of JSON per field; text cut as below always fits
_LINE_BYTES = 4 * _FIELD_BYTES          # of JSON for all fields together
MAX_LINE_BYTES = _LINE_BYTES + 64 * 1024  # with the markers for what was left out
_MAX_FIELDS = 32
_TEXT_END = 5000                        # characters kept at each end of a long text
_KEY_END = 100                          # the same for a dict key
# Redactors see a text of up to 2 * SCAN_CHARS characters whole. Of a longer one they see only
# that many at each end, and the _MARGIN characters next to the part they did not see are then
# thrown away. So a secret of up to _MARGIN characters is redacted or gone, never kept in part.
_MARGIN = 16 * 1024
SCAN_CHARS = _TEXT_END + _MARGIN
_SCAN_BUDGET = 1_000_000                # characters redacted per field; later text is left out
_WALK_BUDGET = 2_000_000                # about the bytes of converted objects per event
_MIN_WALK = 1000                        # an object this small is converted even after that
_MAX_FAILED_WALKS = 100                 # objects per event that turn out not to be convertible
_SHORT = 200                            # characters of a text that is always written
_MAX_DEPTH = 32
_MAX_CELLS = 2000                       # a larger frame or array is recorded as its shape
_MIN_ROOM = 256                         # a container stops here, leaving room for its marker
_LOCK_PATIENCE_S = 2.0                  # waiting for the file lock, in all; see _lock_file
MAX_LABELS = 20                         # handle labels per event
_LABEL_SOURCE_CHARS = 60
_LABEL_SCAN_CHARS = 300_000             # text searched for handle ids per value
_LABEL_NODES = 10_000                   # values looked at while searching

_REDACTION_FAILED = "[redaction failed]"
_PLAIN = (str, int, float, bool, type(None), list, tuple, dict)
_DROP = object()
_log = logging.getLogger(__name__)


# --- what metadata mode keeps ------------------------------------------------------------------
# Each check gets a field's value and returns what to write, or _DROP. They check the type too,
# so content passed under the wrong name stays out.

def _name(value: Any, redact: Callable[[str], str]) -> Any:
    if not isinstance(value, str):
        return _DROP
    return value if len(value) <= 200 else f"<{len(value)} characters omitted>"


def _number(value: Any, redact: Callable[[str], str]) -> Any:
    return value if type(value) in (int, float) else _DROP


def _digest(value: Any, redact: Callable[[str], str]) -> Any:
    """A SHA-256. One is written as it is in both modes, past the redactors: it is there to be
    compared, and a short secret can be part of it by chance."""
    return value if type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) else _DROP


def _flag(value: Any, redact: Callable[[str], str]) -> Any:
    return value if type(value) is bool else _DROP


def _source(value: Any, redact: Callable[[str], str]) -> Any:
    return _cut_urls(redact(value)) if type(value) is str else _DROP


def _labels(value: Any, redact: Callable[[str], str]) -> Any:
    if type(value) is not list:
        return _DROP
    return [item for item in value[:MAX_LABELS] if _name(item, redact) is item]


def _token_counts(value: Any, redact: Callable[[str], str]) -> Any:
    if not isinstance(value, dict):
        return _DROP
    return {k: v for k, v in itertools.islice(value.items(), 50)
            if type(v) in (int, float) and type(k) is str and "token" in k
            and re.fullmatch(r"[a-z0-9_./-]{1,64}", k)}


# Every event and its fields. None: content, left out in metadata mode, as is any field or event
# that is not listed.
_EVENTS: dict[str, dict[str, Callable[[Any, Callable[[str], str]], Any] | None]] = {
    "session": {"sheath": _name, "model": _name},
    "turn_start": {"task": None},
    "model": {"text": None, "usage": _token_counts, "error": None, "seconds": _number,
              "instructions_sha256": _name, "tools_sha256": _name},
    "tool_call": {"id": _name, "name": _name, "arguments": None, "handles": _labels},
    "tool_result": {"id": _name, "name": _name, "result": None, "error": None,
                    "seconds": _number, "ok": _flag, "handles": _labels},
    "handle": {"id": _name, "kind": _name, "path": None, "source": _source, "bytes": _number,
               "preview": None, "schema": None, "n_rows": _number, "n_cols": _number,
               "input_id": _name, "content_type": None, "description": None, "note": None,
               "schema_omitted": _number, "created_by": _name},
    "screen": {"tool": _name, "action": _name, "verdict": _name, "score": _number,
               "sha256": _digest, "bytes": _number, "screen": _name, "tokens": _number,
               "seconds": _number, "error": _name},
    "turn_end": {"answer": None, "error": None, "seconds": _number, "ok": _flag},
    "result": {"error": None, "warnings": None, "ok": _flag},
}


_URL_TOOL = re.compile(r"(web_extract|fetch_url)\((.*)", re.DOTALL)
_HOST = re.compile(r"(\[[0-9A-Fa-f:.]+\]|[\w.-]+)(?::[0-9]*)?")


def _cut_urls(source: str) -> str:
    """``source`` with a URL cut to its scheme and host. Everything after the host is dropped:
    where a URL with spaces or brackets in it ends is anyone's guess. What a URL tool was given
    is taken for a URL whatever it looks like, and left out if no host can be made out."""
    if call := _URL_TOOL.match(source):
        host = _url_host(call[2].removesuffix(")").strip())
        return f"{call[1]}({host})" if host else call[1]
    start = source.find("://")
    if start < 0 or "?" in source[:start]:
        out = source.split("?", 1)[0]
    else:
        authority = re.split(r"[/?#\\\s]", source[start + 3:], maxsplit=1)[0]
        host = re.match(r"\[[0-9A-Fa-f:.]+\]|[\w.-]+", authority.rsplit("@", 1)[-1])
        out = source[:start + 3] + (host[0] if host else "")
    return out + ")" if out.count("(") > out.count(")") else out


def _url_host(url: str) -> str:
    """The host in ``url``, after its scheme if that is http or https; "" if that is unclear."""
    scheme = re.match(r"[A-Za-z][A-Za-z0-9+.-]{0,30}://", url)
    rest = url[scheme.end():] if scheme else url.removeprefix("//")
    host = _HOST.fullmatch(re.split(r"[/?#\\\s]", rest, maxsplit=1)[0].rsplit("@", 1)[-1])
    if host is None or not (scheme or "." in host[1] or ":" in host[1]):
        return ""   # without a scheme, one bare word could be anything
    return (scheme[0] if scheme and scheme[0].lower() in ("http://", "https://") else "") + host[1]


# --- values ------------------------------------------------------------------------------------

class _RedactionFailed(Exception):
    pass


# Containers the converter copies before it looks at what they hold.
_COPIED = (list, tuple, dict, set, frozenset, collections.deque, collections.UserList,
           collections.UserDict, collections.ChainMap, collections.abc.MappingView,
           types.MappingProxyType)


class _Quiet(_Walk):
    """The converter, but for looking only: it reads no iterator, and gives raw bytes and large
    tables as a short description. It does at most about ``max_bytes`` of work."""

    def check_length(self, obj: Any) -> None:
        if isinstance(obj, _COPIED) and len(obj) > self.max_bytes:   # an item is a byte or more
            raise TooLarge(self.max_bytes)

    def scan(self, obj: Any, depth: int, active: set[int]) -> tuple[int, int]:
        self.check_length(obj)
        return super().scan(obj, depth, active)

    def iterate(self, source: Any, depth: int) -> Any:
        return f"<{_type_name(source)}, not read>"

    def compound(self, obj: Any, depth: int) -> Any:
        name = _type_name(obj)
        if isinstance(obj, (bytes, bytearray, memoryview)):   # as base64 it could hide a secret
            n = obj.nbytes if isinstance(obj, memoryview) else len(obj)
            return f"<{name}, {n} bytes>"
        if isinstance(obj, range):
            return f"range({obj.start}, {obj.stop}, {obj.step})"
        pd, np = sys.modules.get("pandas"), sys.modules.get("numpy")
        tables = (np.ndarray,) if np is not None else ()
        if pd is not None and hasattr(pd, "api"):
            tables += (pd.DataFrame, pd.Series, pd.Index, pd.api.extensions.ExtensionArray)
        if isinstance(obj, tables) and obj.size > _MAX_CELLS:
            return f"<{name}, shape {tuple(map(int, obj.shape))}>"
        self.check_length(obj)
        return super().compound(obj, depth)


class _Converter:
    """Turns objects into plain JSON data, with one limit on the work for all of them. Each may
    use half of what is left, so one that is too large leaves enough for those after it."""

    def __init__(self, budget: int = _WALK_BUDGET) -> None:
        self.left = budget
        self.failed = 0

    def plain(self, obj: Any) -> Any:
        """``obj`` as plain data, or text saying why it is not here. Never the message of an
        exception: it can quote values."""
        if type(obj) in _PLAIN:
            return obj
        if issubclass(type(obj), str) and not issubclass(type(obj), enum.Enum):
            return str.__str__(obj)
        reason = "not recorded"
        if self.failed < _MAX_FAILED_WALKS:
            walk = _Quiet(max(_MIN_WALK, self.left // 2))
            try:
                return walk.convert(obj, 0)
            except TooLarge:
                walk.size = walk.max_bytes   # the work may be more than was counted
                reason = "too large to record"
                self.failed += 1
            except (Exception, SystemExit):  # noqa: BLE001 - its methods may raise anything
                self.failed += 1
            finally:
                self.left = max(0, self.left - walk.size)
        return f"<{_type_name(obj)}, {reason}>"


class _Field:
    """Makes one field's value ready for JSON: plain data, redacted, and cut to ``room`` bytes."""

    def __init__(self, redact: Callable[[str], str], room: int = _FIELD_BYTES,
                 converter: _Converter | None = None) -> None:
        self.redact = redact
        self.room = room
        self.plain = (converter or _Converter()).plain
        self.scan = _SCAN_BUDGET
        self.active: set[int] = set()

    def full(self) -> bool:
        return self.room < _MIN_ROOM or self.scan <= 0

    def value(self, obj: Any, depth: int = 0) -> Any:
        obj = self.plain(obj)
        self.room -= 16
        if obj is None or type(obj) is bool:
            return obj
        if type(obj) is str:
            return self.text(obj)
        if type(obj) is int:
            bits = obj.bit_length()
            self.room -= bits // 3
            return obj if bits < 4096 else f"<integer of {bits} bits>"
        if type(obj) is float:
            return obj if math.isfinite(obj) else repr(obj)
        if id(obj) in self.active:
            return "<circular reference>"
        if depth >= _MAX_DEPTH:
            return "<nested too deeply>"
        self.active.add(id(obj))
        try:
            return self.mapping(obj, depth) if type(obj) is dict else self.items(obj, depth)
        finally:
            self.active.discard(id(obj))

    def items(self, obj: Any, depth: int) -> list:
        out: list = []
        for item in obj:
            if self.full():
                out.append(f"<{len(obj) - len(out)} more items omitted>")
                break
            out.append(self.value(item, depth + 1))
        return out

    def mapping(self, obj: dict, depth: int) -> dict:
        out: dict[str, Any] = {}
        used: dict[str, int] = {}

        def unique(name: str) -> str:   # two keys can be alike once redacted or cut
            shown, n = name, used.get(name, 1)
            while shown in out:
                n += 1
                shown = f"{name} ({n})"
            used[name] = n
            return shown

        # At once, as another thread may be changing it; more could not fit anyway.
        for key, value in list(itertools.islice(obj.items(), _FIELD_BYTES // 16)):
            if self.full():
                break
            name = unique(self.text(self.key(key), _KEY_END))
            out[name] = self.value(value, depth + 1)
        if len(out) < len(obj):
            out[unique("…")] = f"<{len(obj) - len(out)} more items omitted>"
        return out

    def key(self, key: Any) -> str:
        if issubclass(type(key), str) and not issubclass(type(key), enum.Enum):
            return str.__str__(key)
        data = self.plain(collections.UserDict({key: None}))   # writes keys as json.dumps would
        return next(iter(data)) if type(data) is dict and data else (
            f"<{_type_name(key)}, not recorded>")

    def text(self, text: str, end: int = _TEXT_END) -> str:
        """``text``, redacted, then cut to its two ends if it is long."""
        out = f"<{len(text)} characters omitted>"
        short = len(text) <= _SHORT   # such as a description from plain()
        if self.scan > 0 or short:
            self.scan -= min(len(text), 2 * SCAN_CHARS)
            try:
                shown = _redact_and_cut(text, end, self.redact)
            except _RedactionFailed:
                shown = _REDACTION_FAILED
            if short or len(json.dumps(shown)) <= max(self.room, len(out)):
                out = shown
        self.room -= len(json.dumps(out)) + 4
        return out


def _redact_and_cut(text: str, end: int, redact: Callable[[str], str]) -> str:
    if len(text) <= 2 * SCAN_CHARS:
        shown = redact(text)
        if len(shown) <= 2 * end:
            return shown
        head, tail, total = shown[:end], shown[-end:], len(shown)
    else:
        head = redact(text[:SCAN_CHARS])[:-_MARGIN][:end]
        tail = redact(text[-SCAN_CHARS:])[_MARGIN:][-end:]
        total = len(text)
    return f"{head}\n… {max(0, total - len(head) - len(tail))} characters omitted …\n{tail}"


def redact_values(values: Iterable[str | None]) -> Callable[[str], str]:
    """A redactor for known secrets; empty ones are ignored. Recorded text is often JSON or CSV
    itself (a tool's result, a preview), so the forms a secret takes there and in a URL are
    replaced too."""
    forms: set[str] = set()
    for value in filter(None, values):
        for text in (value, json.dumps(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1]):
            forms |= {text, json.dumps(text)[1:-1], text.replace('"', '""'), repr(text)[1:-1],
                      repr('"' + text)[2:-1],   # with its ' escaped, if it has any
                      quote(text, safe="", errors="replace"), quote_plus(text, errors="replace")}
    ordered = sorted(forms, key=len, reverse=True)   # one may contain another

    def redact(text: str) -> str:
        for form in ordered:
            text = text.replace(form, "[redacted]")
        return text

    return redact


# --- the writer ----------------------------------------------------------------------------------

class Transcript:
    """Appends events to the transcript of the workspace ``root``.

    ``mode`` is ``"full"``, ``"metadata"`` (names, ids, sizes and timings, but no content) or
    ``"off"`` (writes nothing). No method raises. If the file cannot be written, ``on_failure``
    is called once with a message and nothing more is written. Safe to use from any thread, and
    by several writers of one workspace; a forked child does not write.
    """

    def __init__(self, root: Path, mode: str, *, on_failure: Callable[[str], None]) -> None:
        check_transcript_mode(mode)
        self._root = Path(root)
        self._mode = mode
        self._on_failure = [on_failure]       # taken out when used, so it is used once
        self._redactors: tuple[Callable[[str], str], ...] = ()
        self._stopped = mode == "off"
        self._pid = os.getpid()
        self._lock = threading.Lock()         # around the file only: never call out under it
        self._redacting = threading.local()
        self._fd: int | None = None
        self._path = ""                       # of the open file
        self._closer: weakref.finalize | None = None
        self._patience = _LOCK_PATIENCE_S
        self._streams: dict[_Ending, None] = {}   # not read to their end yet, oldest first

    def add_redactor(self, fn: Callable[[str], str]) -> None:
        """Pass every string that is written through ``fn``, after the redactors added before."""
        self._redactors += (fn,)

    def write(self, event: str, *, agent: str | None = None, **fields: Any) -> None:
        """Record ``event``. ``agent`` is the path of a sub-agent, ``None`` for the top agent."""
        if self._stopped or getattr(self._redacting, "now", False):   # by a redactor: a loop
            return
        if os.getpid() != self._pid:   # the lock may be held by a thread that isn't here
            self._warn("this process is a fork of the one that opened it")
            return
        event = event if isinstance(event, str) else "unknown"
        try:
            try:
                line = self._line(event, agent, fields)
            except (Exception, SystemExit):  # noqa: BLE001 - what is recorded may do anything
                line = json.dumps({
                    **self._start(), "agent": None, "error": "this event could not be recorded",
                    "event": event if event in _EVENTS else "unknown"})
            self._append(line.encode("ascii") + b"\n")
        except Exception as e:  # noqa: BLE001 - a log must not fail the run
            self._warn(getattr(e, "strerror", None) or str(e) or type(e).__name__)

    def handle_created(self, handle: Handle) -> None:
        """Record what ``handle`` holds and which tool call made it. For
        ``HandleStore.on_create``. Uses only the handle's record, never its file."""
        if self._stopped:
            return
        call, agent = self._under_way()
        known = isinstance(call, tuple) and len(call) == 2 and all(
            isinstance(part, str) for part in call)
        created_by = " ".join(call) if known else "host"
        try:
            described = self._summary(handle)
        except (Exception, SystemExit):  # noqa: BLE001
            described = {"id": getattr(handle, "id", None)}
        self.write("handle", agent=agent, **described, created_by=created_by)

    def screened(self, tool: str, **fields: Any) -> None:
        """Record what the content screen found or did in a result of ``tool``."""
        self.write("screen", agent=self._under_way()[1], tool=tool, **fields)

    def _under_way(self) -> tuple[Any, str | None]:
        """The tool call that is running, if it is one of this transcript, and its agent."""
        call, agent, recorded = CURRENT_CALL.get(), status.current_agent(), _RECORDED_CALL.get()
        if recorded is not None:
            transcript, own, tagged = recorded
            if agent == tagged:   # not inside a sub-agent that the call runs
                agent = own if transcript is self else None
            if transcript is not self:   # another session's tool uses this one, as a host does
                call = None
        return call, agent

    def labels_for(self, value: Any, store: HandleStore) -> list[str]:
        """``labels_for`` with this transcript's redactors: what to pass as ``handles``."""
        return [] if self._stopped else labels_for(value, store, redact=self._redact_or_say)

    def close(self) -> None:
        """Close the file. Later events are ignored."""
        if os.getpid() != self._pid:
            return
        self._abandon_streams()
        with self._lock:
            self._stopped = True
            self._close_file()

    @contextmanager
    def streams_end_here(self) -> Iterator[None]:
        """A stream begun in this block that nobody has read to its end when the block ends was
        abandoned, and is recorded so. Nothing else tells: a stream that is just dropped runs
        no hook."""
        before = set(self._streams)
        try:
            yield
        finally:
            self._abandon_streams(before)

    def _abandon_streams(self, but: Iterable[_Ending] = ()) -> None:
        for ending in reversed(list(self._streams)):   # a model request before its run
            if ending not in but:
                ending.failed("the stream was not read to its end")

    # -- building a line

    def _start(self) -> dict[str, Any]:
        return {"v": VERSION, "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}

    def _line(self, event: str, agent: str | None, fields: dict[str, Any]) -> str:
        known = _EVENTS.get(event, {})
        converter = _Converter()
        names = _Field(self._redact, converter=converter)
        record = self._start()
        record["event"] = event if event in _EVENTS else names.value(event)
        record["agent"] = names.value(agent)
        room, written, omitted = _LINE_BYTES, 0, 0
        for name, value in fields.items():
            if name in ("v", "ts"):
                continue
            if self._mode != "full":
                try:
                    value = known[name](value, self._redact_or_say) if known.get(name) else _DROP
                except (Exception, SystemExit):  # noqa: BLE001
                    value = _DROP
                if value is _DROP:
                    continue
            if written >= _MAX_FIELDS or room < _MIN_ROOM:
                omitted += 1
                continue
            digest = known.get(name) is _digest and _digest(value, self._redact) is value
            field = _Field(str if digest else self._redact, min(room, _FIELD_BYTES), converter)
            start = field.room
            try:
                shown = field.value(value)
            except (Exception, SystemExit):  # noqa: BLE001
                shown = "<not recorded>"
            key = name if name in known else names.text(name, _KEY_END)
            while key in record:   # nothing may replace another field
                key += "_"
            record[key] = shown
            room -= start - field.room
            written += 1
        if omitted:
            record["fields_omitted"] = omitted
        line = json.dumps(record, allow_nan=False)   # ASCII: no line separator can be in it
        if len(line) >= MAX_LINE_BYTES:
            raise ValueError("the line is too long")
        return line

    def _summary(self, handle: Handle) -> dict[str, Any]:
        """What ``handle.summary()`` shows, redacted before it cuts anything."""
        changes: dict[str, Any] = {}
        if handle.schema is not None and len(handle.schema) > 1000:   # it can show fewer
            changes["schema"] = dict(itertools.islice(handle.schema.items(), 1000))
            changes["n_cols"] = len(handle.schema) if handle.n_cols is None else handle.n_cols
        if self._redactors:
            for name in ("source", "note", "preview", "description", "content_type", "path",
                         "input_id"):
                text = getattr(handle, name)
                if isinstance(text, str):
                    changes[name] = _Field(self._redact).text(text)
            if handle.ends is not None:
                changes["ends"] = tuple(_Field(self._redact).text(text) for text in handle.ends)
        return (replace(handle, **changes) if changes else handle).view()

    def _redact(self, text: str) -> str:
        if not self._redactors:
            return text
        self._redacting.now = True
        try:
            for fn in self._redactors:
                text = fn(text)
                if not isinstance(text, str):
                    raise TypeError("a redactor must return a string")
            return str.__str__(text)
        except (Exception, SystemExit):  # noqa: BLE001 - a host's function
            raise _RedactionFailed from None
        finally:
            self._redacting.now = False

    def _redact_or_say(self, text: str) -> str:
        return _Field(self._redact).text(text)

    # -- the file

    def _warn(self, reason: str) -> None:
        self._stopped = True
        try:
            on_failure = self._on_failure.pop()
        except IndexError:
            return
        try:
            on_failure(f"the session transcript ({workspace.STATE_DIR}/{FILE_NAME}) stopped: "
                       f"{reason}. The run goes on, but its later events are not recorded.")
        except (Exception, SystemExit):  # noqa: BLE001
            _log.warning("on_failure raised", exc_info=True)

    def _append(self, line: bytes) -> None:
        """Write one whole line at the end of the file, on a line of its own."""
        with self._lock:
            if self._stopped:
                return
            try:
                if self._fd is None:
                    self._fd = self._open()
                    self._closer = weakref.finalize(self, os.close, self._fd)
                    self._closer.atexit = False
                fd = self._fd
                locked = self._lock_file(fd)
                try:
                    st = os.fstat(fd)
                    if not self._in_place(st):
                        raise OSError("the file was moved or removed")
                    if st.st_size and os.pread(fd, 1, st.st_size - 1) != b"\n":
                        line = b"\n" + line   # a crash or a full disk cut the last one short
                    rest = memoryview(line)
                    while rest:
                        rest = rest[os.write(fd, rest):]
                finally:
                    if locked:
                        fcntl.flock(fd, fcntl.LOCK_UN)
            except BaseException:
                self._stopped = True   # before another thread can get the lock
                self._close_file()
                raise

    def _in_place(self, st: os.stat_result) -> bool:
        """Whether the open file is still the one at the transcript's path."""
        try:
            there = os.lstat(self._path)
        except (FileNotFoundError, NotADirectoryError):
            return False
        return (there.st_dev, there.st_ino) == (st.st_dev, st.st_ino)

    def _open(self) -> int:
        """Open the file, creating it if needed. Sandboxed code of the local tier could have put
        anything in its place: only the user's own regular file with no other name will do."""
        state = workspace.state_dir(self._root)
        self._path = os.path.join(state, FILE_NAME)
        try:
            os.mkdir(state)
        except FileExistsError:
            pass
        folder = os.open(state, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            # NONBLOCK: a FIFO must not block. Read access is for the last byte.
            flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
            for attempt in itertools.count():
                try:
                    fd = os.open(FILE_NAME, flags, 0o600, dir_fd=folder)
                    break
                except FileNotFoundError:   # macOS, when another process creates it just now
                    if attempt == 20:
                        raise
                    time.sleep(0.001)
        finally:
            os.close(folder)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_uid != os.geteuid():
                raise OSError("the path does not hold a regular file of this user with one name")
            if stat.S_IMODE(st.st_mode) != 0o600:
                os.fchmod(fd, 0o600)
        except BaseException:
            os.close(fd)
            raise
        return fd

    def _close_file(self) -> None:
        if self._closer is not None:
            self._closer()
        self._closer = self._fd = None

    def _lock_file(self, fd: int) -> bool:
        """Keep other writers out during a write that takes several steps. Whoever can read the
        file, sandboxed code included, can also hold this lock. So the time spent waiting is
        limited over all writes, not for each, and then a write goes ahead without the lock: one
        done in a single step, the normal case, stays whole anyway."""
        started = time.monotonic()
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                got = True
            except BlockingIOError:
                got = False
            except OSError:   # a filesystem without locks
                return False
            waited = time.monotonic() - started
            if got or waited > self._patience:
                self._patience = min(_LOCK_PATIENCE_S,
                                     max(0, self._patience - waited) + (0.01 if got else 0))
                return got
            time.sleep(0.0005)


# --- handle labels -------------------------------------------------------------------------------

# An id between quotes, which may be escaped (JSON inside JSON). Every repeat is bounded and the
# id is matched possessively, so a search is linear.
_QUOTED_ID = re.compile(r"""(["'`])([A-Za-z0-9][A-Za-z0-9_.-]{0,63}+)(?=\\{0,8}\1)""")


def handle_label(handle: Handle, *, redact: Callable[[str], str] | None = None) -> str:
    """A handle in a few words, such as ``h3 (dataframe, 48,210 rows, from run_python)``. The
    source is shortened, so it must go through ``redact`` first: a later redactor would not
    know what is left of a secret."""
    size = f"{handle.bytes:,} bytes" if handle.n_rows is None else f"{handle.n_rows:,} rows"
    source = _label_source(handle.source, redact)
    return f"{handle.id} ({handle.kind}, {size}{f', from {source}' if source else ''})"


def _label_source(source: Any, redact: Callable[[str], str] | None) -> str:
    """A short form of ``source``: with URLs cut to the host, or only the part before the first
    bracket, or nothing. Never cut at a length: part of a secret would escape redaction."""
    if not isinstance(source, str):
        return ""
    if redact is not None:
        try:
            source = redact(source)
        except (Exception, SystemExit):  # noqa: BLE001 - a host's function
            return ""
    name, bracket, _ = source.partition("(")
    is_url = "://" in source or _URL_TOOL.match(source)
    short = _cut_urls(source) if is_url or "?" not in source else ""
    for text in (short, name if bracket and "?" not in name and "://" not in name else ""):
        if text and len(text) <= _LABEL_SOURCE_CHARS and text.isprintable():
            return text
    return ""


def labels_for(value: Any, store: HandleStore, *,
               redact: Callable[[str], str] | None = None) -> list[str]:
    """Labels of the handles that ``value`` mentions, in order: at most ``MAX_LABELS``.

    A mention is a handle's id in quotes inside a string, or as a whole string or dict key.
    Looks at a bounded amount of ``value``, consumes no iterator and never raises. For
    ``redact`` see ``handle_label``; ``Transcript.labels_for`` passes its own."""
    found: dict[str, str] = {}
    try:
        for text in _strings(value):
            for hid in itertools.chain([text] if len(text) <= 64 else [],
                                       (m[2] for m in _QUOTED_ID.finditer(text))):
                handle = None if hid in found else store.find(hid)
                if handle is not None:
                    found[hid] = handle_label(handle, redact=redact)
                    if len(found) == MAX_LABELS:
                        return list(found.values())
    except (Exception, SystemExit):  # noqa: BLE001 - what is recorded may do anything
        _log.debug("could not look for handles", exc_info=True)
    return list(found.values())


def _strings(value: Any) -> Iterator[str]:
    """The strings in ``value``, dict keys included, up to the limits on a search."""
    left = _LABEL_SCAN_CHARS
    converter = _Converter(2 * left)
    pending: list[Iterator[Any]] = [iter((value,))]
    for _ in range(_LABEL_NODES):
        while pending and (item := next(pending[-1], _DROP)) is _DROP:
            pending.pop()
        if not pending or left <= 0:
            return
        item = converter.plain(item)
        if type(item) is str:
            yield item[:left]
            left -= len(item)
        elif type(item) in (list, tuple):
            pending.append(iter(item))
        elif type(item) is dict:
            pending.append(itertools.chain.from_iterable(item.items()))


# --- recording runs ------------------------------------------------------------------------------

_SECRET_NAMES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")
# The tool call under way: the transcript it is in, its agent there, and the ambient agent tag
# (``status``) at the time. The tag alone does not tell: it is also there for what a sub-agent's
# tool opens, such as a session of its own.
_RECORDED_CALL: ContextVar[tuple[Transcript, str | None, str | None] | None] = ContextVar(
    "sheath_recorded_call", default=None)
# The counts of sub-agents left, in ``spawn_subagent``'s description.
_SPAWNS_LEFT = re.compile(r"(Sub-agent budget: |you may create )\d+")
_MAX_ASKED = 1000   # tool calls remembered while nothing has run them


def environment_secrets() -> list[str]:
    """The values of the variables whose names say they are secret, in the environment and in
    ``./.env``, where sheath and its clients look for keys too. A file that cannot be read gave
    them none either."""
    from ._dotenv import dotenv_values

    named = list(os.environ.items())
    try:
        named += dotenv_values().items()
    except (OSError, ValueError):
        pass
    return [value for name, value in named
            if value and len(value) >= 8 and name.upper().endswith(_SECRET_NAMES)]


def record_agent(session: Session, agent: Any, path: str = "") -> None:
    """Record that ``agent`` is at work, and its model. ``path`` is empty for the top agent."""
    if session.transcript is not None:
        from . import __version__

        session.transcript.write("session", agent=path or None, sheath=__version__,
                                 model=_quietly(_model, agent.client))


def transcript_middleware(session: Session, path: str = "",
                          overrides: PromptOverrides | None = None) -> list:
    """What records the runs of the agent at ``path`` (empty: the top agent), built with the
    prompt ``overrides``, in ``session.transcript``; nothing without a transcript. In this
    order: agent, chat and function middleware for outside any other, and chat middleware for
    inside it. It only watches: it changes no request, result, exception or stream, and a
    failure to record is not seen by the run."""
    if session.transcript is None:
        return []
    from agent_framework import agent_middleware, chat_middleware, function_middleware

    recorder = _Recorder(session, session.transcript, path, overrides)

    # Functions, not the methods: the framework marks what it is given.
    @agent_middleware
    async def record_turn(context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        await recorder.turn(context, call_next)

    @chat_middleware
    async def record_request(context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        await recorder.request(context, call_next)

    @function_middleware
    async def record_call(context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        await recorder.call(context, call_next)

    @chat_middleware
    async def record_setup(context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        _quietly(recorder.sending, context)
        await call_next()

    return [record_turn, record_request, record_call, record_setup]


def _quietly(fn: Callable[..., Any], *args: Any) -> Any:
    """``fn(*args)``, or ``None`` if that fails: recording must not fail the run."""
    try:
        return fn(*args)
    except Exception:  # noqa: BLE001
        _log.debug("could not record", exc_info=True)
        return None


class _Recorder:
    """Records the runs of one agent. Several may be under way at once."""

    def __init__(self, session: Session, transcript: Transcript, path: str,
                 overrides: PromptOverrides | None) -> None:
        self.session = session
        self.transcript = transcript
        self.path = path
        self.agent = path or None   # as events name it
        self.overrides = overrides
        self.described = not path   # the top agent's ``session`` event is written at the start
        self.setup: dict[str, str] = {}   # the digests last recorded
        # Of the requests under way, by the id of their context, those of what was sent.
        self.sent: dict[int, dict[str, str]] = {}
        # The model's tool calls that no tool has run yet: call id -> (name, arguments, whether
        # recorded). Most run at once. One of an unknown tool, with invalid arguments the
        # framework refuses, or left to the host never gets to ``call``.
        self.asked: dict[str, tuple[str, Any, bool]] = {}

    def write(self, event: str, **fields: Any) -> None:
        self.transcript.write(event, agent=self.agent, **fields)

    # -- the middleware

    async def turn(self, context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        if not self.described:
            self.described = True
            record_agent(self.session, context.agent, self.path)
        self.write("turn_start", task=_quietly(_task, context.messages))
        await self._watch(context, call_next, "turn_end", self._turn_done, self._leftover_calls)

    async def request(self, context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        _quietly(self._results_from_elsewhere, context.messages)
        sent = self.sent[id(context)] = {}
        try:
            await self._watch(context, call_next, "model", self._request_done,
                              lambda: self._new_setup(sent))
        finally:
            self.sent.pop(id(context), None)

    def sending(self, context: Any) -> None:
        """The request in ``context`` goes to the model like this."""
        sent = self.sent.get(id(context))
        if sent is not None:
            sent.update(_setup_digests(context, self.session, self.overrides))

    async def _watch(self, context: Any, call_next: Callable[[], Awaitable[None]], event: str,
                     describe: Callable[[Any], dict[str, Any]],
                     before: Callable[[], dict[str, str] | None]) -> None:
        from agent_framework import MiddlewareTermination, ResponseStream

        ending = _Ending(self.transcript, self.agent, event, describe, before)

        def reached(result: Any) -> None:
            if isinstance(result, ResponseStream):
                _quietly(ending.follow, result)
            else:
                ending.done(result)

        try:
            await call_next()
        except MiddlewareTermination as e:   # a normal end; the framework picks the result so
            reached(context.result if context.result is not None else e.result)
            raise
        except BaseException as e:
            ending.failed(e)
            raise
        reached(context.result)

    async def call(self, context: Any, call_next: Callable[[], Awaitable[None]]) -> None:
        from agent_framework import MiddlewareTermination

        name = str(context.function.name)
        call_id = str(context.metadata.get("call_id", "?"))
        if not self.asked.pop(call_id, ("", None, False))[2]:
            self._write_call(call_id, name, context.arguments)
        started = time.monotonic()

        def done(result: Any) -> None:
            self._write_result(call_id, name, _quietly(_shown, result), started=started)

        outer, outer_recorded = CURRENT_CALL.get(), _RECORDED_CALL.get()
        CURRENT_CALL.set((call_id, name))
        _RECORDED_CALL.set((self.transcript, self.agent, status.current_agent()))
        try:
            await call_next()
        except MiddlewareTermination as e:
            done(context.result if context.result is not None else e.result)
            raise
        except BaseException as e:
            self._write_result(call_id, name, error=_error_text(e), started=started)
            raise
        finally:
            CURRENT_CALL.set(outer)
            _RECORDED_CALL.set(outer_recorded)
        done(context.result)

    # -- what they write

    def _write_call(self, call_id: str, name: str, arguments: Any) -> None:
        self.write("tool_call", id=call_id, name=name, arguments=arguments,
                   handles=self._labels(arguments))

    def _write_result(self, call_id: str, name: str, result: Any = None, *,
                      error: str | None = None, started: float | None = None,
                      rejected: bool = False) -> None:
        fields: dict[str, Any] = {"id": call_id, "name": name,
                                  "ok": error is None and not rejected}
        if error is not None:
            fields["error"] = error
        if error is None or result is not None:
            fields["result"] = result
        if started is not None:
            fields["seconds"] = _since(started)
        self.write("tool_result", **fields, handles=self._labels(result))

    def _new_setup(self, sent: dict[str, str]) -> dict[str, str]:
        """The digests of the request just ended, if they are not those last recorded."""
        if not sent or sent == self.setup:
            return {}
        self.setup = dict(sent)
        return sent

    def _labels(self, value: Any) -> list[str]:
        return _quietly(self.transcript.labels_for, value, self.session.store) or []

    def _request_done(self, response: Any) -> dict[str, Any]:
        for message in getattr(response, "messages", None) or ():
            for content in message.contents:
                if content.type == "function_call" and content.call_id:
                    while len(self.asked) >= _MAX_ASKED:
                        self.asked.pop(next(iter(self.asked)), None)
                    self.asked[content.call_id] = (
                        str(content.name), _quietly(content.parse_arguments), False)
        return {"text": _text(response), "usage": getattr(response, "usage_details", None)}

    def _turn_done(self, response: Any) -> dict[str, Any]:
        from .conversation import final_text

        return {"answer": final_text(response)}

    def _leftover_calls(self) -> None:
        """At the end of a turn, record the calls that nothing ran: those left to the host,
        whose answer comes with a later turn, if at all, and those a failure cut off."""
        for call_id, (name, arguments, written) in list(self.asked.items()):
            if not written:
                self.asked[call_id] = (name, arguments, True)
                self._write_call(call_id, name, arguments)

    def _results_from_elsewhere(self, messages: Any) -> None:
        """Record the results, in a request's messages, of calls that never got to ``call``."""
        if not self.asked:
            return
        from agent_framework._types import _APPROVAL_REJECTION_RESULT_KEY as REJECTED

        for message in messages:
            for content in message.contents:
                if content.type != "function_result" or content.call_id not in self.asked:
                    continue
                name, arguments, written = self.asked.pop(content.call_id)
                if not written:
                    self._write_call(content.call_id, name, arguments)
                self._write_result(content.call_id, name, _shown(content),
                                   error=content.exception,
                                   rejected=bool(content.additional_properties.get(REJECTED)))


class _Ending:
    """How one agent run or model request ends. Recorded once, by whatever comes first."""

    def __init__(self, transcript: Transcript, agent: str | None, event: str,
                 describe: Callable[[Any], dict[str, Any]],
                 before: Callable[[], dict[str, str] | None]) -> None:
        self.transcript = transcript
        self.agent = agent
        self.event = event
        self.describe = describe
        self.before = before   # writes what belongs ahead of this event; may give it fields
        self.started = time.monotonic()
        self.stream: Callable[[], Any] = lambda: None
        self.written = False

    def follow(self, stream: Any) -> None:
        """Record the end of ``stream`` when its reader gets there. Uses its hooks alone."""
        self.stream = weakref.ref(stream)
        self.transcript._streams[self] = None
        stream.with_cleanup_hook(self._read)

    def _read(self) -> None:
        """The cleanup hook: the stream ended, failed or was closed. Only after an end does its
        final response follow. The hook for that is added here to be the last one, so that it
        gets what the reader gets, after any change a host's own hooks make."""
        stream = self.stream()
        error = getattr(stream, "_stream_error", None)   # as the framework's telemetry reads it
        if error is not None:
            self.failed(error)
            return
        try:
            stream.with_result_hook(self.done)
        except RuntimeError:   # sealed against changes, which this hook does not make
            _quietly(lambda: stream._result_hooks.append(self.done))

    def done(self, response: Any) -> None:   # returns None: as a hook, that changes nothing
        self._write(ok=True, **(_quietly(self.describe, response) or {}))

    def failed(self, error: BaseException | str) -> None:
        fields = {"error": error if isinstance(error, str) else _error_text(error)}
        if self.event == "model" and (part := _quietly(self._part)):
            fields["text"] = part
        self._write(ok=False, **fields)

    def _part(self) -> str:
        """The text that came before a stream failed; its reader may have seen it."""
        stream = self.stream()
        return "" if stream is None else "".join(u.text for u in stream.updates)

    def _write(self, *, ok: bool, **fields: Any) -> None:
        self.transcript._streams.pop(self, None)
        if self.written:
            return
        self.written = True
        fields.update(_quietly(self.before) or {})
        if self.event == "turn_end":
            fields["ok"] = ok
        self.transcript.write(self.event, agent=self.agent, **fields,
                              seconds=_since(self.started))


def _since(started: float) -> float:
    return round(time.monotonic() - started, 3)


def _error_text(error: BaseException) -> str:
    try:
        text = str(error)
    except Exception:  # noqa: BLE001 - a tool's own exception class
        text = "<no message>"
    if not text and type(error).__name__ == "CancelledError":
        text = "stopped before it finished"
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def _text(response: Any) -> str:
    return str(getattr(response, "text", None) or "")


def _task(messages: Any) -> str:
    """What a run was asked. A host may send the whole conversation again with each question, so
    only the last message counts; if that isn't the user's, no question was asked."""
    last = messages[-1] if messages else None
    if last is None:
        return ""
    if str(last.role) == "user":
        return "\n".join(map(_content_text, last.contents))
    return f"<no new question: the last message is from {last.role}>"


def _shown(result: Any) -> Any:
    """A tool's result as the model receives it. The framework joins the texts in the same way;
    what is not text is only named. Values it has yet to turn into text are left as they are."""
    if getattr(result, "type", None) == "function_result":
        result = result.items or result.result
    items = result if isinstance(result, list) else [result]
    if not items or not all(hasattr(item, "type") and hasattr(item, "media_type")
                            for item in items):
        return result
    return "\n".join(filter(None, map(_content_text, items)))


def _content_text(content: Any) -> str:
    if content.type == "text":
        return content.text or ""
    uri = content.uri if isinstance(content.uri, str) else ""
    kind = content.media_type or content.type
    return f"<{kind}, {len(uri):,} characters as a data URI>" if uri.startswith("data:") else (
        f"<{kind}>")


def _model(client: Any) -> str:
    model = getattr(client, "model", None)
    return model if isinstance(model, str) else type(client).__name__


def _setup_digests(context: Any, session: Session,
                   overrides: PromptOverrides | None) -> dict[str, str]:
    """Digests of the instructions and tools in a model request: the same for the same setup in
    any workspace and any turn. They are read as the profile lock reads them."""
    from .lock_capture import _roots, _scrub
    from .lock_runtime import without_run_text
    from .testing import record_request

    roots = _roots(session.root)

    def digest(text: str) -> str:
        return hashlib.sha256(_scrub(text, roots).encode("utf-8", "surrogatepass")).hexdigest()

    request = record_request(context.messages, context.options)
    tools = []
    for tool in request.tool_list:
        description = tool.description
        if tool.name == "spawn_subagent":
            description = _SPAWNS_LEFT.sub(r"\1<n>", description)
        # A provider's own tool may be a plain dict, with no name to find.
        own = json.dumps(tool.tool, sort_keys=True, default=str) if isinstance(
            tool.tool, dict) else ""
        tools.append((tool.name, description, tool.parameters or "", own))
    return {"instructions_sha256": digest(without_run_text(request.instructions, session,
                                                           overrides)),
            "tools_sha256": digest(json.dumps(sorted(tools)))}
