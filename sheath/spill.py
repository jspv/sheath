"""Spill: turn large tool results into handles via MAF result_parser.

A plugged-in capability (a plain tool function, an MCP server tool or a sub-agent) returns any
Python value; MAF calls our ``result_parser`` on it *before serialization*. The text the model
gets back is at most ``spill_threshold_bytes`` of UTF-8, or the summary of a handle holding the
value, or a readable error. The sheath's own built-in tools are NOT given this parser -- they
already manage their own output.
"""

from __future__ import annotations

import base64
import copy
import enum
import inspect
import json
import logging
import mimetypes
import re
import sys
from collections.abc import Iterator
from typing import Any, Callable, NamedTuple
from urllib.parse import unquote_to_bytes

from agent_framework import FunctionTool
from agent_framework._types import Content

from .handles import _SUMMARY_CHARS, Handle
from .runtime._normalize import (
    Normalized,
    TooLarge,
    Unconvertible,
    normalize,
    normalize_parsed,
)
from .session import Session, printable_label
from .status import report_progress
from .trust import ToolTrust, claim_only_handles, current_call

_log = logging.getLogger(__name__)

_MAX_LABEL_CHARS = 20  # of a trust label or a verdict


def _is_text(item: Any) -> bool:
    return isinstance(item, Content) and isinstance(item.text, str)


def _payload(text: str) -> Any:
    """The dict or list that ``text`` holds as JSON, else ``text`` itself."""
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        return text
    return parsed if isinstance(parsed, (dict, list)) else text


def _size(text: str) -> float:
    """UTF-8 bytes of ``text``; infinite if it is not valid Unicode, so it never fits."""
    try:
        return len(text.encode())
    except UnicodeEncodeError:
        return float("inf")


def _json_within(value: Any, limit: int) -> str | None:
    """``json.dumps(value)``, or ``None`` once it is longer than ``limit``. Written piece by
    piece, so a huge value (or one that repeats itself endlessly) costs no more than that."""
    pieces, size = [], 0
    for piece in json.JSONEncoder().iterencode(value):
        pieces.append(piece)
        size += len(piece)  # ASCII
        if size > limit:
            return None
    return "".join(pieces)


def _wire_text(obj: Any, limit: int) -> str | None:
    """What the framework itself sends for a value that is already plain JSON, if that fits.
    Never reads an iterator: ``json`` refuses one unread."""
    try:
        if obj is not None and _json_within(obj, limit) is None:
            return None
        (content,) = FunctionTool.parse_result(obj)
        text = str.__str__(content.text)
    except Exception:  # noqa: BLE001 - not plain JSON; the object's own code may raise anything
        return None
    return text if _size(text) <= limit else None


class _Part(NamedTuple):
    content: Content
    # "text": the result's own text. "notice": a handle summary or an error, in place of data.
    # "other": not text.
    role: str
    handle: Handle | None = None  # the one whose summary a notice is


def _total(parts: list[_Part]) -> float:
    """UTF-8 bytes of the text in ``parts``, which the framework joins with newlines."""
    return sum(_size(p.content.text) + 1 for p in parts if p.role != "other") - 1


class _Spiller:
    """Turns the results of one tool into what the model sees."""

    def __init__(self, session: Session, name: str, source: str | None = None,
                 trust: str | None = None, own: Callable[[Any], Any] | None = None) -> None:
        self.session = session
        self.name = printable_label(name)
        self.source = source or f"tool:{self.name}"
        self.trust = trust   # of the handles made here; None: as the running call has it
        self.own = own       # the tool's own parser, which comes first
        self.threshold = session.config.spill_threshold_bytes
        self.limit = session.config.max_spill_bytes

    def parse(self, result: Any) -> list[Content]:
        """What fits is left as the tool's own parser made it, if there is one."""
        if self.own is not None:
            result = self.own(result)
        parts = self.parse_parts(result, self.own is not None)
        shown = parts[0].handle if len(parts) == 1 else None
        claim_only_handles(shown is not None and shown.shows_only_itself and shown.has_auto_id)
        return [p.content for p in parts]

    def parse_parts(self, result: Any, parsed: bool) -> list[_Part]:
        if isinstance(result, Content):
            return self.parts([result])
        if not (isinstance(result, (list, tuple))
                and any(isinstance(item, Content) for item in result)):
            return [self.value(result)]
        if not parsed and isinstance(result, list) and all(map(_is_text, result)):
            return [self.joined("".join(c.text for c in result))]
        return self.parts(list(result))

    # --- one value ---------------------------------------------------------------------------

    def value(self, obj: Any, *, raw: str | None = None) -> _Part:
        """One text part for any value. ``raw`` is the text ``obj`` was parsed from, if any."""
        described = self.described_handle(obj)
        if described is not None:
            return _summary(described)
        if not isinstance(obj, str) or isinstance(obj, enum.Enum):
            text = _wire_text(obj, self.threshold)
            if text is not None:
                return _Part(Content.from_text(text), "text")
        # From here on ``obj`` itself must not be read again: normalize() uses up iterators.
        def convert() -> _Part:
            if raw is None or isinstance(obj, str):
                n = normalize(obj, max_bytes=self.limit)
            else:
                n = normalize_parsed(obj, _size(raw), max_bytes=self.limit)
            if raw is not None and n.note:  # not kept whole as JSON, e.g. nested too deeply
                return self.stored_text(raw)
            text, n = self.shown(obj, n)
            return self.store(n) if text is None else _Part(Content.from_text(text), "text")

        def convert_or_keep() -> _Part:
            try:
                return convert()
            except TooLarge:  # JSON can take more room than the text it came from
                if raw is None:
                    raise
                return self.stored_text(raw)

        return self.guarded(convert_or_keep, obj)

    def joined(self, text: str) -> _Part:
        """One text part for the text of several, read as JSON when it is."""
        if len(text) > self.limit:  # before spending memory on parsing it
            return self.too_large()
        return self.value(_payload(text), raw=text)

    def described_handle(self, obj: Any) -> Handle | None:
        """The handle of this session whose summary ``obj`` is, exactly. During a call that has a
        ``CallTrust`` it may have any ``trust`` and ``screen``, or none: the handle can have been
        screened since. The model gets the handle's own summary, never ``obj``: a lookalike must
        not carry anything into context."""
        if type(obj) is not dict or not isinstance(obj.get("id"), str):
            return None
        handle = self.session.store.find(obj["id"])
        if handle is None:
            return None
        labels = {}
        if current_call() is not None:   # a long summary was cut to leave room for just these
            labels = {key: obj[key] for key in ("trust", "screen")
                      if isinstance(obj.get(key), str) and len(obj[key]) <= _MAX_LABEL_CHARS}
        try:
            return handle if obj == handle.view(labels=labels) else None
        except Exception:  # noqa: BLE001 - values that cannot be compared
            return None

    def shown(self, obj: Any, n: Normalized) -> tuple[str | None, Normalized]:
        """``(text, n)``: the converted value as text for the model, with its note, or ``None``
        if it has to be stored. ``n`` changes only when showing the value used it up."""
        note = n.note
        if n.kind == "dataframe":
            if n.value is obj:
                return None, n  # a DataFrame always becomes a handle: it exists to be analyzed
            if max(n.value.size, len(n.value)) > self.threshold:
                return None, n  # each value takes at least a byte
            one_shot = any(isinstance(cell, Iterator) for i in range(n.value.shape[1])
                           for cell in n.value.iloc[:, i])
            cells = normalize([n.value], max_bytes=self.limit)
            note = cells.note
            text = _json_within(_as_array(obj, cells.value[0]), self.threshold)
            if one_shot:
                n = Normalized("json", cells.value[0], note)
        elif n.kind == "json":
            text = _json_within(n.value, self.threshold)
        elif n.kind == "binary":
            text = (FunctionTool.parse_result(n.value)[0].text
                    if len(n.value) <= self.threshold else None)
        else:
            text = n.value
        if text is not None and note:
            text = f"{text}\n[note: {note}]"
        return (text if text is not None and _size(text) <= self.threshold else None), n

    # --- several parts -----------------------------------------------------------------------

    def parts(self, items: list) -> list[_Part]:
        """The parts of a result, in order. What fits is unchanged; otherwise all the text goes
        into one handle, whose summary stands where the first text was."""
        out, room = [], self.threshold
        for item in items:
            if _is_text(item):
                out.append(_Part(item, "text"))
            elif isinstance(item, Content):
                part, used = self.other(item, room)
                room -= used
                out.append(part)
            else:
                out.append(self.value(item))
        # Content items are pieces of one text; values converted here are not.
        glue = "" if all(isinstance(item, Content) for item in items) else "\n"
        if _total([p for p in out if p.role == "text"]) > self.threshold:
            out = _merge(out, {"text"}, glue, self.joined)
        if _total(out) > self.threshold:  # with the summaries of other parts
            out = _merge(out, {"text"}, glue, self.stored_text)
        # Only summaries and errors are left. One may be this long whatever the threshold is.
        if _total(out) > max(self.threshold, _SUMMARY_CHARS):
            out = _merge(out, {"notice"}, "\n", self.stored_text)
        if len(items) == 1:  # a lone Content may carry data for the host, e.g. AG-UI state
            out[0].content.additional_properties = items[0].additional_properties
        return out

    def other(self, item: Content, room: int) -> tuple[_Part, int]:
        """A part that is not text, and how much of ``room`` it takes. Images always pass: the
        framework hands them to the model as images, never as text."""
        uri = item.uri if isinstance(item.uri, str) else ""
        is_data = uri.startswith("data:")
        media_type = (item.media_type or "").split(";")[0].strip().lower()
        if is_data and media_type.startswith("image/"):
            return _Part(item, "other"), 0
        if is_data and len(uri) <= room:
            return _Part(item, "other"), len(uri)
        used = 0

        def convert() -> _Part:
            nonlocal used
            if is_data:
                return self.store(normalize(data_uri_bytes(uri), max_bytes=self.limit),
                                  ext=mimetypes.guess_extension(media_type) or ".bin")
            n = normalize(item, max_bytes=self.limit)  # leaves out what is for the host only
            shown = _json_within(n.value, room)
            if shown is None or not isinstance(n.value, dict):  # too long, or not measurable
                return self.store(n)
            used = len(shown)
            return _Part(item, "other")

        part = self.guarded(convert, item)
        return part, used

    # --- storing -----------------------------------------------------------------------------

    def stored_text(self, text: str) -> _Part:
        return self.guarded(lambda: self.store(normalize(text, max_bytes=self.limit)), text)

    def store(self, n: Normalized, *, ext: str | None = None) -> _Part:
        handle = self.session.store.put_normalized(n, self.source, ext=ext, max_bytes=self.limit,
                                                   trust=self.trust)
        report_progress(f"stored {handle.bytes} bytes as {handle.id}", tool=self.name)
        return _summary(handle)

    def guarded(self, convert: Callable[[], _Part], obj: Any) -> _Part:
        """``convert()``, or an error the model can act on. Neither the error nor the log says
        why: an exception's text can quote the data."""
        try:
            return convert()
        except TooLarge:
            return self.too_large()
        except Unconvertible:
            kind = printable_label(type(obj).__name__)
            _log.warning("%s returned a %s that could not be read", self.name, kind)
            return _notice(f"Error: {self.name} returned a {kind} that could not be read.")

    def too_large(self) -> _Part:
        what = f"returned more than the {self.limit}-byte limit (max_spill_bytes)"
        self.session.warn_result(self.name, f"{what}; the result was not stored")
        return _notice(f"Error: {self.name} {what}. "
                       "Ask for a smaller page or add a filter, then call it again.")


def _merge(parts: list[_Part], roles: set[str], glue: str,
           make: Callable[[str], _Part]) -> list[_Part]:
    """``parts`` with those in ``roles`` replaced, where the first one stood, by one part made
    from their joined text."""
    chosen = [i for i, p in enumerate(parts) if p.role in roles]
    if not chosen:
        return parts
    made = make(glue.join(parts[i].content.text for i in chosen))
    return [made if i == chosen[0] else p for i, p in enumerate(parts)
            if i == chosen[0] or p.role not in roles]


def _notice(text: str) -> _Part:
    return _Part(Content.from_text(text), "notice")


def _summary(handle: Handle) -> _Part:
    return _notice(json.dumps(handle.summary()))._replace(handle=handle)


def _as_array(obj: Any, split: dict[str, Any]) -> Any:
    """``{"columns", "index", "data"}`` of a small array or Series as the model should see it:
    an array's columns and row numbers were made up for the frame, so they are left out."""
    pd, np = sys.modules["pandas"], sys.modules.get("numpy")
    if isinstance(obj, pd.Series):
        return split
    if split["columns"] == ["value"]:
        return [row[0] for row in split["data"]]
    if np is not None and isinstance(obj, np.ndarray) and not obj.dtype.names:
        return split["data"]
    return split


def data_uri_bytes(uri: str) -> bytes:
    """The content of a data URI. Raises ``Unconvertible`` if it is malformed."""
    head, comma, body = uri.partition(",")
    # An odd number of quotes, not counting escaped ones: this comma is in a quoted name.
    if not comma or re.sub(r"\\.", "", head).count('"') % 2:
        raise Unconvertible("invalid data URI")
    try:
        if not head.lower().endswith(";base64"):
            return unquote_to_bytes(body)
        return base64.b64decode("".join(body.split()), validate=True)
    except ValueError:  # bad base64, or text that is not valid Unicode
        raise Unconvertible("invalid data URI") from None


def make_spill_parser(session: Session, tool_name: str) -> Callable[[Any], list[Content]]:
    """A MAF ``result_parser``: large returns become handles, the rest is sent as text."""
    return _Spiller(session, tool_name).parse


def has_spill_parser(function: FunctionTool) -> bool:
    """Whether the results of ``function`` are what ``_Spiller.parse`` returns, as opposed to
    those of a tool that only calls one like it."""
    return isinstance(getattr(function.result_parser, "__self__", None), _Spiller)


def spill_text(session: Session, name: str, text: str, *, source: str,
               trust: str | None = None) -> str:
    """``text`` for the model: as it is, or the summary of a handle holding it when it is over
    the threshold, or an error when it is over ``max_spill_bytes``. ``source`` is recorded on
    the handle, and ``trust`` is its label, as for ``HandleStore.put``."""
    return _Spiller(session, name, source, trust).value(text).content.text


def spill_tool(session: Session, fn: Callable, trust: ToolTrust | None = None) -> FunctionTool:
    """A FunctionTool whose return is spilled. A plain callable is wrapped under its own name
    and docstring. An agent-framework ``FunctionTool`` is copied with its name, description,
    schema and function kept; the copy's parser spills (after the tool's own parser, when it
    has one). The original is left untouched. Either way the
    result's ``sheath_origin`` names what it was made from (the callable, or the original
    tool), so a tool a caller supplied can be told apart from a built-in one. ``trust`` is
    what its agent trusts, for ``sheath.trust.call_label``; ``None``: nothing."""
    trust = trust or ToolTrust()
    if isinstance(fn, FunctionTool):
        return _spilling_copy(session, fn, trust)
    name = getattr(fn, "__name__", "tool")
    out = FunctionTool(
        func=fn,
        name=name,
        description=inspect.cleandoc(fn.__doc__ or ""),
        result_parser=make_spill_parser(session, name),
    )
    out.sheath_origin = fn
    out.sheath_trust = trust
    return out


def _spilling_copy(session: Session, tool: FunctionTool, trust: ToolTrust) -> FunctionTool:
    own = tool.result_parser
    out = copy.copy(tool)
    if own is None or callable(own):     # else SKIP_PARSING: the tool asked for its raw return
        out.result_parser = _Spiller(session, tool.name, own=own).parse
    out.sheath_origin = tool
    out.sheath_trust = trust
    return out


def looks_like_mcp(tool: Any) -> bool:
    """Duck-typed MCP detection: connectable, closeable, exposes ``.functions``.

    Avoids coupling to MAF's MCP class names and lets tests use a fake. Plain callables
    have no ``.functions`` attribute, so there are no false positives.
    """
    return (
        callable(getattr(tool, "connect", None))
        and callable(getattr(tool, "close", None))
        and hasattr(tool, "functions")
    )
