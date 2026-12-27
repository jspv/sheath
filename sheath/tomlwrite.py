"""A small TOML writer for the subset the profile lock uses.

The standard library reads TOML (``tomllib``) but does not write it. This emits
tables, arrays of tables, inline tables, strings, bools, ints, floats and
arrays so that ``tomllib.loads(dumps(doc)) == doc`` exactly, including for
arbitrary strings (quotes, backslashes, control characters, CRLF, non-BMP).

Layout rules: keys keep the order given, except that within a table all plain
values come before its sub-tables (TOML requires it). A ``dict`` value becomes
a ``[table]``; a non-empty ``list`` of dicts becomes ``[[array.of.tables]]``;
a dict inside any other array, or one wrapped in :class:`Inline`, is emitted
inline.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

__all__ = ["Inline", "Multiline", "dumps"]

_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+\Z")


class Inline(dict):
    """A dict emitted as an inline table (``{ a = 1 }``) instead of a ``[table]``."""


class Multiline(str):
    """A string always emitted as a multi-line basic string (its text starts on the next
    line), even when it holds no newline, so an edit to it diffs as its own lines."""


def _escape_char(ch: str, newline: bool = True) -> str:
    o = ord(ch)
    if ch == "\\":
        return "\\\\"
    if ch == '"':
        return '\\"'
    if ch == "\n":
        return "\n" if newline else "\\n"
    if ch == "\r":
        return "\\r"
    if ch == "\t":
        return "\\t"
    if ch == "\b":
        return "\\b"
    if ch == "\f":
        return "\\f"
    if o < 0x20 or o == 0x7F:
        return f"\\u{o:04X}"
    if 0xD800 <= o <= 0xDFFF:
        raise ValueError("lone surrogate cannot be written as TOML")
    return ch


def _string(s: str) -> str:
    if "\n" in s or isinstance(s, Multiline):
        # A newline right after the opening delimiter is trimmed by the reader,
        # so always emit one: the body then round-trips exactly.
        return '"""\n' + "".join(_escape_char(c) for c in s) + '"""'
    return '"' + "".join(_escape_char(c) for c in s) + '"'


def _key(k: str) -> str:
    if not isinstance(k, str):
        raise TypeError(f"TOML keys must be strings, not {type(k).__name__}")
    if _BARE_KEY.match(k):
        return k
    return '"' + "".join(_escape_char(c, newline=False) for c in k) + '"'


def _value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError(f"cannot write non-finite float {v!r} as TOML")
        return repr(v)
    if isinstance(v, str):
        return _string(v)
    if isinstance(v, Mapping):
        if not v:
            return "{}"
        return "{ " + ", ".join(f"{_key(k)} = {_value(x)}" for k, x in v.items()) + " }"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    raise TypeError(f"cannot write {type(v).__name__} as TOML")


def _is_table(v: Any) -> bool:
    return isinstance(v, Mapping) and not isinstance(v, Inline)


def _is_table_array(v: Any) -> bool:
    return (
        isinstance(v, (list, tuple))
        and len(v) > 0
        and all(_is_table(x) for x in v)
    )


def _emit(table: Mapping[str, Any], path: tuple[str, ...], out: list[str]) -> None:
    for k, v in table.items():
        if not (_is_table(v) or _is_table_array(v)):
            out.append(f"{_key(k)} = {_value(v)}")
    for k, v in table.items():
        sub = (*path, k)
        dotted = ".".join(_key(p) for p in sub)
        if _is_table(v):
            out.append("")
            out.append(f"[{dotted}]")
            _emit(v, sub, out)
        elif _is_table_array(v):
            for item in v:
                out.append("")
                out.append(f"[[{dotted}]]")
                _emit(item, sub, out)


def dumps(doc: Mapping[str, Any]) -> str:
    """Serialize ``doc`` to TOML text that ``tomllib`` reads back equal."""
    out: list[str] = []
    _emit(doc, (), out)
    while out and out[0] == "":
        out.pop(0)
    return "\n".join(out) + "\n"
