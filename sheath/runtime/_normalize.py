"""Turn any Python value into a frame, JSON, text or bytes.

Runs in the host on tool and MCP data, and in the sandbox (this directory is on sys.path, so
it is imported as top-level ``_normalize``). Hence: no sheath imports, only the standard
library at module level, and pandas/NumPy/Pydantic are used only if something else already
imported them. The input is untrusted: every call into its own methods may raise or lie.
"""

from __future__ import annotations

import base64
import dataclasses
import datetime
import enum
import json
import sys
import types
import uuid
from dataclasses import dataclass
from decimal import Decimal
from pathlib import PurePath
from typing import Any

MAX_DEPTH = 100
ITER_MAX_BYTES = 100 * 1024 * 1024  # generator cap when the caller sets no max_bytes
_MAX_INT_BITS = 10_000  # beyond this, int -> decimal text raises (in json.dumps too)
_FRAME_NOTE = "frame stored as JSON; rebuild it with pd.DataFrame(**load(id))"
_UNHANDLED = object()


@dataclass(frozen=True)
class Normalized:
    kind: str  # "dataframe" | "json" | "text" | "binary"
    value: Any
    note: str | None = None


class TooLarge(ValueError):
    def __init__(self, limit: int) -> None:
        super().__init__(f"value is larger than {limit} bytes")
        self.limit = limit


class Unconvertible(ValueError):
    pass


class _Unsafe(Exception):
    """Too deep or self-referencing: the whole value falls back to str()."""


def normalize(obj: Any, *, max_bytes: int | None = None) -> Normalized:
    walk = _Walk(max_bytes)
    try:
        if isinstance(obj, str) and not isinstance(obj, enum.Enum):
            text = str.__str__(obj)
            walk.count(_utf8_len(text))
            return Normalized("text", text)
        if isinstance(obj, (bytes, bytearray, memoryview)):
            walk.count(obj.nbytes if isinstance(obj, memoryview) else len(obj))
            return Normalized("binary", bytes(obj))
        frame = _as_frame(obj)
        if frame is not None:
            if max_bytes is not None and int(frame.memory_usage(deep=True).sum()) > max_bytes:
                raise TooLarge(max_bytes)
            note = None if frame is obj else f"stored as a dataframe from {_type_name(obj)}"
            return Normalized("dataframe", frame, note)
        try:
            value = walk.convert(obj, 0)
        except _Unsafe:
            if walk.consumed:  # str() would show a spent generator, not its items
                raise Unconvertible("too deep or self-referencing, and holds a generator")
            walk = _Walk(max_bytes)
            text = walk.stringify(obj)
            return Normalized("text", text, walk.note())
        if walk.top_kind == "text":
            return Normalized("text", value, walk.note())
        first = None
        if walk.top_kind is None and type(obj) not in (dict, list, int, float, bool, type(None)):
            first = f"stored as JSON from {_type_name(obj)}"
        return Normalized("json", value, walk.note(first))
    except (TooLarge, Unconvertible):
        raise
    except Exception as e:  # includes RecursionError and MemoryError
        raise Unconvertible(f"could not convert the value ({type(e).__name__})") from None


def frame_as_json(df: Any, *, max_bytes: int | None = None) -> Normalized:
    """A frame Parquet rejects, as {"columns", "index", "data"} (keeps duplicate columns)."""
    walk = _Walk(max_bytes)
    try:
        value = walk.convert(df, 0)
        return Normalized("json", value, walk.note(_FRAME_NOTE))
    except (TooLarge, Unconvertible):
        raise
    except Exception as e:  # _Unsafe too: str() of a frame is truncated, so no text fallback
        raise Unconvertible(f"could not convert the frame ({type(e).__name__})") from None


class _Walk:
    """One conversion to JSON: recursion with a depth limit, cycle set and byte count."""

    def __init__(self, max_bytes: int | None) -> None:
        self.max_bytes = max_bytes
        self.size = 0
        self.active: set[int] = set()
        self.notes: dict[str, None] = {}  # ordered set
        self.consumed = False  # a generator has been read
        self.top_kind: str | None = None  # set if the top value went to to_dict/.text/str

    def count(self, n: int) -> None:
        self.size += n
        if self.max_bytes is not None and self.size > self.max_bytes:
            raise TooLarge(self.max_bytes)

    def note(self, first: str | None = None) -> str | None:
        return "; ".join(([first] if first else []) + list(self.notes)) or None

    def convert(self, obj: Any, depth: int) -> Any:
        if depth > MAX_DEPTH:
            raise _Unsafe
        try:
            value = self.scalar(obj, depth)
        except (TooLarge, Unconvertible, _Unsafe):
            raise
        except Exception:
            value = _UNHANDLED
        if value is not _UNHANDLED:
            return value
        if id(obj) in self.active:
            raise _Unsafe
        self.active.add(id(obj))
        try:
            return self.compound(obj, depth)
        finally:
            self.active.discard(id(obj))

    def scalar(self, obj: Any, depth: int) -> Any:
        pd, np = sys.modules.get("pandas"), sys.modules.get("numpy")
        if obj is None or obj is True or obj is False:
            self.count(4)
            return obj
        if pd is not None and (obj is pd.NA or obj is pd.NaT):
            self.count(4)
            return None
        if isinstance(obj, enum.Enum):
            return self.convert(obj.value, depth + 1)
        if isinstance(obj, str):
            return self.string(str.__str__(obj))
        if isinstance(obj, int):
            number = int.__index__(obj)
            bits = number.bit_length()
            if bits > _MAX_INT_BITS:
                self.notes["large integer stored as a hex string"] = None
                return self.string(hex(number))
            self.count(bits // 3 + 1)
            return number
        if isinstance(obj, float):
            self.count(8)
            return float.__float__(obj)
        if isinstance(obj, (Decimal, uuid.UUID, PurePath, complex, datetime.timedelta)):
            return self.string(str(obj))
        if isinstance(obj, (datetime.date, datetime.time)):
            return self.string(obj.isoformat())
        if isinstance(obj, (bytes, bytearray, memoryview)):
            self.count(obj.nbytes if isinstance(obj, memoryview) else len(obj))
            return base64.b64encode(bytes(obj)).decode("ascii")
        if np is not None and isinstance(obj, np.generic):
            if isinstance(obj, (np.datetime64, np.timedelta64)):
                return self.string(str(obj))
            if obj.dtype.names:
                return _UNHANDLED
            item = obj.item()
            if isinstance(item, np.generic):  # e.g. long double has no Python equivalent
                return self.string(str(obj))
            return self.convert(item, depth)
        return _UNHANDLED

    def string(self, text: str) -> str:
        self.count(_utf8_len(text) + 2)
        return text

    def compound(self, obj: Any, depth: int) -> Any:
        if isinstance(obj, types.GeneratorType):
            return self.generator(obj, depth)
        try:
            shape, data = _expand(obj, self.max_bytes)
        except TooLarge:
            raise
        except Exception:
            shape, data = None, None
        self.count(2)
        if shape == "map":
            return self.mapping(data, depth)
        if shape == "seq":
            return [self.convert(item, depth + 1) for item in data]
        if shape == "set":
            return self.ordered_set(data, depth)
        if shape == "value":  # a plain stand-in (model_dump, tolist)
            return self.convert(data, depth + 1)
        return self.unknown(obj, depth)

    def generator(self, obj: Any, depth: int) -> list:
        self.consumed = True
        start, items = self.size, []
        self.count(2)
        while True:
            try:
                item = next(obj)
            except StopIteration:
                return items
            except Exception as e:  # returning the items so far would silently lose the rest
                raise Unconvertible(f"the generator raised {type(e).__name__}") from None
            items.append(self.convert(item, depth + 1))
            if self.max_bytes is None and self.size - start > ITER_MAX_BYTES:
                raise TooLarge(ITER_MAX_BYTES)

    def mapping(self, pairs: list, depth: int) -> dict:
        try:
            names = [str.__str__(k) if isinstance(k, str) else str(k) for k, _ in pairs]
        except Exception:
            raise _Unsafe from None
        if len(set(names)) < len(names):
            self.notes["colliding dict keys stored as __pairs__"] = None
            return {"__pairs__": [[self.convert(k, depth + 2), self.convert(v, depth + 2)]
                                  for k, v in pairs]}
        out = {}
        for name, (_, value) in zip(names, pairs):
            self.count(_utf8_len(name) + 3)
            out[name] = self.convert(value, depth + 1)
        return out

    def ordered_set(self, items: list, depth: int) -> list:
        converted = [self.convert(item, depth + 1) for item in items]
        order = _natural_order(items)
        if order is None:  # hash order differs between processes; the JSON text does not
            keys = [json.dumps(c, sort_keys=True) for c in converted]
            order = sorted(range(len(keys)), key=keys.__getitem__)
        return [converted[i] for i in order]

    def unknown(self, obj: Any, depth: int) -> Any:
        """to_dict(), then a string .text, then str()."""
        try:
            data, found = obj.to_dict(), True
        except Exception:
            data, found = None, False
        if found:
            self.notes[f"stored as JSON from {_type_name(obj)}; may be incomplete"] = None
            if depth == 0:
                self.top_kind = "json"
            return self.convert(data, depth + 1)
        if depth == 0:
            self.top_kind = "text"
        try:
            text = obj.text
            text = str.__str__(text) if isinstance(text, str) else None
        except Exception:
            text = None
        if text is None:
            return self.stringify(obj)
        self.notes[_text_note(obj)] = None
        return self.string(text)

    def stringify(self, obj: Any) -> str:
        try:
            text = str.__str__(str(obj))
        except Exception as e:
            raise Unconvertible(f"str() raised {type(e).__name__}") from None
        self.notes[_text_note(obj)] = None
        return self.string(text)


def _expand(obj: Any, max_bytes: int | None) -> tuple[str | None, Any]:
    """One level of a container as (shape, children); (None, None) if it is not one."""
    pd, np = sys.modules.get("pandas"), sys.modules.get("numpy")
    pydantic = sys.modules.get("pydantic")
    if isinstance(obj, dict):
        return "map", list(obj.items())
    if isinstance(obj, tuple):
        fields = getattr(obj, "_fields", None)  # namedtuple
        if isinstance(fields, tuple) and len(fields) == len(obj):
            return "map", list(zip(fields, obj))
        return "seq", list(obj)
    if isinstance(obj, list):
        return "seq", list(obj)
    if isinstance(obj, (set, frozenset)):
        return "set", list(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return "map", [(f.name, getattr(obj, f.name)) for f in dataclasses.fields(obj)]
    if pydantic is not None and isinstance(obj, pydantic.BaseModel):
        return "value", obj.model_dump()
    if pd is not None and isinstance(obj, (pd.DataFrame, pd.Series)):
        if isinstance(obj, pd.Series):
            obj = _series_frame(obj)
        # Per column: df.values would upcast ints to float in a mixed-dtype frame.
        columns = [obj.iloc[:, i].tolist() for i in range(obj.shape[1])]
        rows = [[column[r] for column in columns] for r in range(len(obj))]
        return "map", [("columns", list(obj.columns)), ("index", list(obj.index)),
                       ("data", rows)]
    if np is not None and isinstance(obj, np.ndarray):
        if max_bytes is not None and obj.nbytes > max_bytes:
            raise TooLarge(max_bytes)  # before tolist() multiplies the memory
        if obj.dtype.names:
            return "map", [(name, obj[name]) for name in obj.dtype.names]
        if obj.dtype.kind in "mM":  # tolist() would give bare integers at ns precision
            return "value", obj.astype(str).tolist()
        return "value", obj.tolist()
    return None, None


def _as_frame(obj: Any) -> Any:
    """The DataFrame for frame-like values, else None (the value then goes to JSON)."""
    pd, np = sys.modules.get("pandas"), sys.modules.get("numpy")
    if pd is None:
        return None
    try:
        if isinstance(obj, pd.DataFrame):
            return obj
        if isinstance(obj, pd.Series):
            return _series_frame(obj)
        if np is not None and isinstance(obj, np.ndarray):
            if obj.dtype.names:
                return pd.DataFrame(obj) if obj.ndim == 1 else None
            if obj.ndim == 1:
                return pd.DataFrame({"value": obj})
            if obj.ndim == 2:
                return pd.DataFrame(obj, columns=[str(i) for i in range(obj.shape[1])])
    except Exception:
        return None
    return None


def _series_frame(series: Any) -> Any:
    return series.to_frame("value") if series.name is None else series.to_frame()


def _natural_order(items: list) -> list[int] | None:
    """Sorted positions for an all-string or all-number set, else None."""
    np = sys.modules.get("numpy")
    numbers = (int, float, Decimal) + ((np.number,) if np is not None else ())
    try:
        if not (all(isinstance(i, str) for i in items)
                or all(isinstance(i, numbers) and i == i for i in items)):  # NaN: unsortable
            return None
        return sorted(range(len(items)), key=items.__getitem__)
    except Exception:
        return None


def _utf8_len(text: str) -> int:
    return len(text) if text.isascii() else len(text.encode("utf-8", "surrogatepass"))


def _type_name(obj: Any) -> str:
    try:
        return str(type(obj).__name__)[:80]
    except Exception:
        return "object"


def _text_note(obj: Any) -> str:
    return f"stored as text from {_type_name(obj)}; may be incomplete"
