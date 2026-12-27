"""Turn any Python value into a frame, JSON, text or bytes.

Runs in the host on tool and MCP data, and in the sandbox (this directory is on sys.path, so
it is imported as top-level ``_normalize``). Hence: no sheath imports, only the standard
library at module level, and pandas/NumPy/Pydantic are used only if something else already
imported them. The input is untrusted: every call into its own methods may raise or lie.
"""

from __future__ import annotations

import base64
import collections
import collections.abc
import dataclasses
import datetime
import enum
import functools
import io
import itertools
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
# Shared data is converted once, but serializing writes it out every time. With no max_bytes,
# this is how much those repeats may add; distinct data is not limited.
_REPEAT_BYTES = 1 << 30
_MAX_INT_BITS = 10_000  # beyond this, int -> decimal text raises (in json.dumps too)
_FRAME_NOTE = "frame stored as JSON; rebuild it with pd.DataFrame(**load(id))"
_UNHANDLED = object()
_MISSING = object()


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
            fallback = _Walk(max_bytes)
            fallback.read = walk.read  # spent iterators are shown from what was read
            text = fallback.stringify(obj)
            return Normalized("text", text, fallback.note())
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
        return Normalized("json", value, walk.note(_frame_note(df)))
    except (TooLarge, Unconvertible):
        raise
    except Exception as e:  # _Unsafe too: str() of a frame is truncated, so no text fallback
        raise Unconvertible(f"could not convert the frame ({type(e).__name__})") from None


class _Walk:
    """One conversion to JSON. Each distinct container is converted (or rendered) once, so the
    work is linear in distinct objects; a repeat reuses the result and adds its size."""

    def __init__(self, max_bytes: int | None) -> None:
        self.max_bytes = max_bytes
        self.size = 0
        self.repeated = 0  # the part of size that came from reuse
        self.deepest = 0
        self.active: set[int] = set()
        self.notes: dict[str, None] = {}  # ordered set
        self.top_kind: str | None = None  # set if the top value went to to_dict/.text/str
        # All keyed by id(source); each entry holds its source, which keeps the id valid.
        self.memo: dict[int, tuple] = {}  # (source, value, size, height)
        self.iterators: dict[int, tuple] = {}  # the same, for one-shot iterators
        self.read: dict[int, list] = {}  # iterator: [source or None when spent, items, pending]
        self.rendered: dict[int, Any] = {}  # fallback text: containers already written

    def count(self, n: int) -> None:
        self.size += n
        if self.max_bytes is not None and self.size > self.max_bytes:
            raise TooLarge(self.max_bytes)

    def repeat(self, size: int) -> None:
        self.count(size)
        self.repeated += size
        if self.max_bytes is None and self.repeated > _REPEAT_BYTES:
            raise TooLarge(_REPEAT_BYTES)

    def note(self, first: str | None = None) -> str | None:
        return "; ".join(([first] if first else []) + list(self.notes)) or None

    def reach(self, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise _Unsafe
        self.deepest = max(self.deepest, depth)

    def convert(self, obj: Any, depth: int) -> Any:
        self.reach(depth)
        try:
            value = self.scalar(obj, depth)
        except (TooLarge, Unconvertible, _Unsafe):
            raise
        except Exception:
            value = _UNHANDLED
        if value is not _UNHANDLED:
            return value
        return self.container(obj, depth)

    def container(self, obj: Any, depth: int) -> Any:
        key = id(obj)
        if key in self.active:
            raise _Unsafe
        hit = self.memo.get(key) or self.iterators.get(key)
        if hit is not None:
            _, value, size, height = hit
            self.reach(depth + height)
            self.repeat(size)
            return value
        start, outer, self.deepest = self.size, self.deepest, depth
        self.active.add(key)
        try:
            value = self.compound(obj, depth)
        finally:
            self.active.discard(key)
        entry = (obj, value, self.size - start, self.deepest - depth)
        (self.iterators if key in self.read else self.memo)[key] = entry
        self.deepest = max(outer, self.deepest)
        return value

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
        if isinstance(obj, (bytes, bytearray, memoryview)):
            raw = obj.nbytes if isinstance(obj, memoryview) else len(obj)
            self.count(4 * ((raw + 2) // 3) + 2)  # as base64, with quotes
            return base64.b64encode(bytes(obj)).decode("ascii")
        try:
            shape, data = _expand(obj, self.max_bytes)
        except (TooLarge, Unconvertible):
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
        if shape == "dumped":
            self.notes[f"{_type_name(obj)} was dumped with its own serializers; "
                       "may be incomplete"] = None
        if shape in ("value", "dumped"):  # a stand-in (model dump, tolist)
            return self.convert(data, depth + 1)
        if shape == "iter":
            return self.iterate(obj, data, depth)
        return self.unknown(obj, depth)

    def iterate(self, obj: Any, source: Any, depth: int) -> list:
        items: list = []
        read = [source, items, ()]
        if not isinstance(obj, range):  # a range can be read again
            self.read[id(obj)] = read
        begin = self.size
        while True:
            try:
                item = next(source)
            except StopIteration:
                read[0] = None
                return items
            except Exception as e:  # returning the items so far would silently lose the rest
                raise Unconvertible(f"the iterator raised {type(e).__name__}") from None
            read[2] = (item,)
            # Items get a memo of their own: a generator may refill the same buffers, and
            # temporaries should not be kept alive after their item.
            outer, self.memo = self.memo, {}
            self.count(1)  # so that no item is free, however small
            items.append(self.convert(item, depth + 1))
            self.memo = outer
            read[2] = ()
            if self.max_bytes is None and self.size - begin > ITER_MAX_BYTES:
                raise TooLarge(ITER_MAX_BYTES)

    def mapping(self, pairs: list, depth: int) -> dict:
        try:
            names = [str.__str__(k) if isinstance(k, str) else self.key_text(k)
                     for k, _ in pairs]
        except (TooLarge, Unconvertible):
            raise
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

    def key_text(self, key: Any) -> str:
        """str(key), rendered here if the key is a container."""
        if _parts(key) is None:
            return str(key)
        before, out = self.size, []
        self.render(key, out, set(), {})
        self.size = before  # mapping() counts the name
        return "".join(out)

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
        """The str() fallback; containers are rendered here so that it stays linear."""
        try:
            if id(obj) not in self.read and _parts(obj) is None:
                text = self.string(str.__str__(str(obj)))
            else:
                out: list[str] = []
                self.render(obj, out, set(), self.rendered)
                text = "".join(out)
        except (TooLarge, Unconvertible):
            raise
        except Exception as e:
            raise Unconvertible(f"str() raised {type(e).__name__}") from None
        self.notes[_text_note(obj)] = None
        return text

    def render(self, obj: Any, out: list[str], ancestors: set[int], done: dict) -> None:
        """Append repr(obj) to ``out``, writing each container in ``done`` only once."""
        def put(piece: str) -> None:
            self.count(_utf8_len(piece))
            out.append(piece)

        key = id(obj)
        if key in ancestors:
            put("[...]" if isinstance(obj, list) else "{...}" if isinstance(obj, dict)
                else "(...)" if isinstance(obj, tuple) else "...")
            return
        if key in done:
            put(f"<repeated {_type_name(obj)}>")
            return
        read = self.read.get(key)
        if read is not None:  # an iterator: what was read, then whatever is left
            source, items, pending = read
            opening, closing = "[", "]"
            children = ((None, i) for i in itertools.chain(items, pending, source or ()))
        else:
            parts = _parts(obj)
            if parts is None:
                text = repr(obj)
                put(text)
                if len(text) > 1000:
                    done[key] = obj
                return
            opening, closing, children = parts
        if read is not None or children:
            done[key] = obj
        ancestors.add(key)
        begin = self.size
        put(opening)
        for i, (label, value) in enumerate(children):
            if i:
                put(", ")
            if isinstance(label, str):  # a field name
                put(f"{label}=")
            elif label is not None:  # (key,) of a mapping
                self.render(label[0], out, ancestors, done)
                put(": ")
            self.render(value, out, ancestors, done)
            if read is not None and self.max_bytes is None and self.size - begin > ITER_MAX_BYTES:
                raise TooLarge(ITER_MAX_BYTES)
        put(closing)
        ancestors.discard(key)


def _record(obj: Any, for_text: bool) -> tuple[str, Any] | None:
    """A dataclass or Pydantic model as ("map", field pairs), ("value", root) or ("dumped", ...).

    Excluded fields never appear. ``for_text`` also drops repr=False fields.
    """
    pydantic = sys.modules.get("pydantic")
    cls = type(obj)
    is_dataclass = dataclasses.is_dataclass(obj) and not isinstance(obj, type)
    if not is_dataclass and not (pydantic is not None and isinstance(obj, pydantic.BaseModel)):
        return None
    try:
        infos = getattr(cls, "__pydantic_fields__", None)
        if infos is None:  # a standard-library dataclass
            return "map", [(f.name, getattr(obj, f.name)) for f in dataclasses.fields(obj)
                           if f.repr or not for_text]
        if _has_serializer(cls):  # it may redact, so only Pydantic's own dump will do
            # JSON mode also applies when_used="json"; serialize_as_any would skip
            # serializers declared on types, here and in every model nested inside.
            return "dumped", cls.__pydantic_serializer__.to_python(obj, mode="json")
        if not is_dataclass and isinstance(obj, pydantic.RootModel):
            return "value", obj.root
        pairs = []
        for name, info in infos.items():
            value = getattr(obj, name, _MISSING)  # unset after model_construct()
            exclude_if = getattr(info, "exclude_if", None)
            if (value is _MISSING or info.exclude or (exclude_if and exclude_if(value))
                    or (for_text and info.repr is False)):
                continue
            pairs.append((name, value))
        pairs.extend((getattr(obj, "__pydantic_extra__", None) or {}).items())
        for name, computed in cls.__pydantic_decorators__.computed_fields.items():
            if for_text and computed.info.repr is False:
                continue
            value = getattr(obj, name)
            exclude_if = getattr(computed.info, "exclude_if", None)
            if not (exclude_if and exclude_if(value)):
                pairs.append((name, value))
        return "map", pairs
    except Exception as e:  # any other route might show an excluded field
        raise Unconvertible(f"could not read the fields ({type(e).__name__})") from None


@functools.lru_cache(maxsize=1024)
def _has_serializer(cls: type) -> bool:
    """Whether the class serializes anything its own way. True if that can't be determined.

    Reads the core schema, which also covers serializers inherited or declared inside a field's
    type (list[Annotated[...]], TypedDict, ...). Pydantic's own (SecretStr, URLs) don't count.
    Nested models are skipped: each is checked when its instance is reached.
    """
    try:
        config = getattr(cls, "model_config", None) or getattr(cls, "__pydantic_config__", None)
        if (config or {}).get("serialize_by_alias"):
            return True
        todo, seen = [cls.__pydantic_core_schema__], set()
        while todo:
            node = todo.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, (list, tuple)):
                todo.extend(node)
            if not isinstance(node, dict):
                continue
            custom = node.get("serialization")
            if custom is not None and custom.get("type") != "any":
                module = getattr(custom.get("function"), "__module__", None) or ""
                if not module.startswith("pydantic."):
                    return True
            inner = node.get("cls")
            if (node.get("type") in ("model", "dataclass") and inner is not cls
                    and hasattr(inner, "__pydantic_fields__")):
                continue
            todo.extend(value for key, value in node.items()
                        if key not in ("cls", "default", "metadata", "serialization"))
        return False
    except Exception:
        return True


def _parts(obj: Any) -> tuple[str, str, list] | None:
    """(opening, closing, [(label, child)]) for values rendered child by child, else None.

    That is anything whose repr recurses, or could show a model's repr (which ignores
    serializers and exclude=True).
    """
    np, pd = sys.modules.get("numpy"), sys.modules.get("pandas")
    name = type(obj).__name__
    if isinstance(obj, enum.Enum) and _parts(obj.value) is not None:
        return f"{name}(", ")", [(None, obj.value)]
    if pd is not None:
        if isinstance(obj, (pd.DataFrame, pd.Series, pd.MultiIndex)):
            return f"{name}(", ")", _split(obj)
        if isinstance(obj, (pd.Index, pd.api.extensions.ExtensionArray)):
            return f"{name}(", ")", [(None, obj.tolist())]
    plain = [(None, child) for child in obj] if isinstance(
        obj, (list, tuple, set, frozenset, collections.deque, collections.UserList,
              collections.abc.ValuesView, collections.abc.KeysView,
              collections.abc.ItemsView)) else None
    if isinstance(obj, (dict, types.MappingProxyType, collections.UserDict,
                        collections.ChainMap)):
        return "{", "}", [((key,), value) for key, value in obj.items()]
    if isinstance(obj, tuple):
        fields = getattr(obj, "_fields", None)
        if isinstance(fields, tuple) and len(fields) == len(obj):
            return f"{name}(", ")", list(zip(fields, obj))
        return "(", ",)" if len(obj) == 1 else ")", plain
    if isinstance(obj, (list, collections.UserList)):
        return "[", "]", plain
    if isinstance(obj, set) and plain:
        return "{", "}", plain
    if isinstance(obj, (set, frozenset)):
        return f"{name}({{" if plain else f"{name}(", "})" if plain else ")", plain
    if plain is not None:  # deque and dict views
        return f"{name}([", "])", plain
    own_str = dataclasses.is_dataclass(obj) and type(obj).__str__ is not object.__str__
    if own_str and not hasattr(obj, "__pydantic_fields__"):
        return None
    record = _record(obj, True)
    if record is not None:
        shape, data = record
        if shape != "map":
            data = list(data.items()) if isinstance(data, dict) else [(None, data)]
        return f"{name}(", ")", data
    if isinstance(obj, types.SimpleNamespace):
        return "namespace(", ")", list(vars(obj).items())
    if isinstance(obj, BaseException):
        return f"{name}(", ")", [(None, arg) for arg in obj.args]
    if np is not None and isinstance(obj, np.ndarray) and obj.dtype.hasobject:
        return "array(", ")", [(None, obj.tolist())]
    return None


def _expand(obj: Any, max_bytes: int | None) -> tuple[str | None, Any]:
    """One level of a container as (shape, children); (None, None) if it is not one."""
    pd, np = sys.modules.get("pandas"), sys.modules.get("numpy")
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
    record = _record(obj, False)
    if record is not None:
        return record
    if pd is not None:
        if isinstance(obj, (pd.DataFrame, pd.Series, pd.MultiIndex)):
            try:
                return "map", _split(obj)
            except Exception as e:  # to_dict() or str() would drop labels or rows
                raise Unconvertible(f"could not split the frame ({type(e).__name__})") from None
        if isinstance(obj, (pd.Index, pd.api.extensions.ExtensionArray)):
            return "value", obj.tolist()
    if isinstance(obj, range):
        return "iter", iter(obj)  # a list() of it could be astronomically long
    if isinstance(obj, (collections.deque, collections.abc.MappingView)):
        return "seq", list(obj)
    if isinstance(obj, collections.abc.Iterator) and not isinstance(obj, io.IOBase):
        return "iter", obj
    if np is not None and isinstance(obj, np.ndarray):
        if max_bytes is not None and obj.nbytes > max_bytes:
            raise TooLarge(max_bytes)  # before tolist() multiplies the memory
        if obj.dtype.names:
            return "map", [(name, obj[name]) for name in obj.dtype.names]
        if obj.dtype.kind in "mM":  # tolist() would give bare integers at ns precision
            return "value", obj.astype(str).tolist()
        return "value", obj.tolist()
    return None, None


def _split(obj: Any) -> list:
    """A frame, Series or MultiIndex as the pairs of {"columns", "index", "data"}."""
    pd = sys.modules["pandas"]
    if isinstance(obj, pd.MultiIndex):
        obj = obj.to_frame(index=False, allow_duplicates=True)
    elif isinstance(obj, pd.Series):
        obj = _series_frame(obj)
    multi = isinstance(obj.columns, pd.MultiIndex)
    if obj.index.nlevels > 1 or obj.index.name is not None:
        if not multi:  # e.g. categorical columns refuse a new label
            obj = obj.set_axis(obj.columns.astype(object), axis=1)
        obj = obj.reset_index(allow_duplicates=True)  # so no label or name is lost
    # Per column: df.values would upcast ints to float in a mixed-dtype frame.
    columns = [obj.iloc[:, i].tolist() for i in range(obj.shape[1])]
    rows = [[column[r] for column in columns] for r in range(len(obj))]
    pairs = [("columns", list(obj.columns)), ("index", list(obj.index)), ("data", rows)]
    if multi or obj.columns.name is not None:
        pairs.append(("column_names", list(obj.columns.names)))
    return pairs


def _frame_note(df: Any) -> str:
    """How to rebuild what _split() produced."""
    pd = sys.modules.get("pandas")
    if pd is not None and isinstance(df, (pd.DataFrame, pd.Series)):
        if isinstance(df, pd.DataFrame) and isinstance(df.columns, pd.MultiIndex):
            columns = "pd.MultiIndex.from_tuples(d['columns'],names=d['column_names'])"
        elif isinstance(df, pd.DataFrame) and df.columns.name is not None:
            columns = "pd.Index(d['columns'],name=d['column_names'][0])"
        else:
            return _FRAME_NOTE
        return ("frame stored as JSON; rebuild: d=load(id); "
                f"df=pd.DataFrame(d['data'],d['index'],{columns})")
    return _FRAME_NOTE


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
        if isinstance(obj, pd.MultiIndex):
            return obj.to_frame(index=False, allow_duplicates=True)
        if isinstance(obj, pd.Index):
            return pd.DataFrame({"value" if obj.name is None else obj.name: obj})
        if isinstance(obj, pd.api.extensions.ExtensionArray):
            return pd.DataFrame({"value": obj})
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
