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
_LONG = 1024  # longer strings count as repeats when the same object comes round again
_KEY_LIMIT = 10_000  # the most text a non-string dict key may become
_SUBCLASS_NOTE = "Pydantic models: fields declared only by a subclass are left out"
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


class _Refused(Exception):
    """A model that must not be handed to Pydantic; the message is our own words."""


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
        self.scanned: dict[int, tuple] = {}  # inside models: (source, bytes, values)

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
            return self.string(str.__str__(obj), obj)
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

    def string(self, text: str, source: Any = None) -> str:
        if len(text) <= _LONG:
            self.count(_utf8_len(text) + 2)
            return text
        source = text if source is None else source
        hit = self.memo.get(id(source))
        if hit is not None:
            self.repeat(hit[2])
        else:
            size = _utf8_len(text) + 2
            self.count(size)
            self.memo[id(source)] = (source, text, size, 0)
        return text

    def compound(self, obj: Any, depth: int) -> Any:
        if isinstance(obj, (bytes, bytearray, memoryview)):
            raw = obj.nbytes if isinstance(obj, memoryview) else len(obj)
            self.count(4 * ((raw + 2) // 3) + 2)  # as base64, with quotes
            return base64.b64encode(bytes(obj)).decode("ascii")
        if _is_model(obj):
            return self.convert(self.dump(obj), depth + 1)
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
        if shape == "value":  # a plain stand-in (tolist)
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
            # Items get memos of their own: a generator may refill the same objects, and
            # temporaries should not be kept alive after their item.
            outer = self.memo, self.rendered, self.scanned
            self.memo, self.rendered, self.scanned = {}, {}, {}
            start = self.size
            items.append(self.convert(item, depth + 1))
            self.memo, self.rendered, self.scanned = outer
            # No item is free: each one costs memory however little text it becomes.
            floor = 8 if item is None or isinstance(item, (str, bytes, int, float)) else 64
            self.count(max(0, floor - (self.size - start)))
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
            self.string(name)
            self.count(1)
            out[name] = self.convert(value, depth + 1)
        return out

    def key_text(self, key: Any) -> str:
        """str(key), bounded; containers and models are rendered, without repeat markers."""
        if isinstance(key, (bytes, tuple, frozenset)) and len(key) > _KEY_LIMIT:
            raise Unconvertible("a dict key is too long")
        if isinstance(key, enum.Enum) and not _holds_model(key.value):
            text = str(key)
        elif _is_model(key) or _parts(key) is not None:
            writer, out = _Walk(_KEY_LIMIT), []
            try:
                writer.render(key, out, set(), None)
            except TooLarge:
                raise Unconvertible("a dict key is too long") from None
            self.notes.update(writer.notes)
            text = "".join(out)
        else:
            text = str(key)
        if len(text) > _KEY_LIMIT:
            raise Unconvertible("a dict key is too long")
        return text

    def dump(self, obj: Any) -> Any:
        """A model as Pydantic writes it, or a placeholder saying why it can't be."""
        name, too_large = _type_name(obj), []

        def fallback(unknown: Any) -> Any:  # what Pydantic doesn't know: an array, a frame, ...
            walk = _Walk(self.max_bytes)
            try:
                value = walk.convert(unknown, 0)
            except TooLarge as e:
                too_large.append(e)  # Pydantic would bury it in its own error
                raise
            self.notes.update(walk.notes)
            return value

        repeated = self.repeated
        try:
            self.scan(obj, 0, set())
            data = _call_dump(obj, fallback)
        except TooLarge:
            raise
        except Exception as e:  # never the message: it can quote values
            if too_large:
                raise too_large[0] from None
            self.repeated = repeated
            reason = str(e) if isinstance(e, _Refused) else type(e).__name__
            self.notes[f"{name} could not be written as JSON; may be incomplete"] = None
            return f"[{name} could not be written as JSON: {reason}]"
        self.notes[_SUBCLASS_NOTE] = None
        return data

    def scan(self, obj: Any, depth: int, active: set[int]) -> tuple[int, int]:
        """(bytes, values) a model's raw data expands to, before Pydantic expands it.

        Reads without consuming or printing anything. A cycle, an iterator or deep nesting
        raises _Refused. Bytes are counted as the walk counts them. Repeats are charged at
        least 8 bytes per value, since Pydantic builds each one in memory.
        """
        children = None
        if isinstance(obj, str):
            size = len(obj) + 2
        elif isinstance(obj, (bytes, bytearray)):
            size = 4 * ((len(obj) + 2) // 3) + 2
        elif obj is None or isinstance(obj, (bool, float)):
            return (8 if isinstance(obj, float) else 4), 1
        elif isinstance(obj, int):
            return int.bit_length(obj) // 3 + 1, 1
        elif isinstance(obj, collections.abc.Iterator):
            raise _Refused("it holds an unread iterator")
        else:
            children = _raw_children(obj)
            if children is None:  # a leaf to us: an array, a frame or some other object
                return int(getattr(obj, "nbytes", 16)), 1
        if children is None and size <= _LONG:
            return size, 1
        key = id(obj)
        if key in active:
            raise _Refused("it refers to itself")
        if depth > MAX_DEPTH:
            raise _Refused("it is nested too deeply")
        if key in self.scanned:
            _, size, values = self.scanned[key]
            self.repeated += max(size, 8 * values)
            if self.max_bytes is None and self.repeated > _REPEAT_BYTES:
                raise TooLarge(_REPEAT_BYTES)
            return size, values
        values = 1
        if children is not None:
            active.add(key)
            size = 2
            for child in children:
                child_size, child_values = self.scan(child, depth + 1, active)
                size, values = size + child_size, values + child_values
                if self.max_bytes is not None and self.size + size > self.max_bytes:
                    raise TooLarge(self.max_bytes)
            active.discard(key)
        if self.max_bytes is not None and self.size + size > self.max_bytes:
            raise TooLarge(self.max_bytes)
        self.scanned[key] = (obj, size, values)
        return size, values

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
            if id(obj) not in self.read and not _is_model(obj) and _parts(obj) is None:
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

    def render(self, obj: Any, out: list[str], ancestors: set[int], done: dict | None) -> None:
        """Append repr(obj) to ``out``, writing each container in ``done`` only once.

        With ``done`` None (a dict key) everything is written in full. A model is written as
        Pydantic dumps it.
        """
        def put(piece: str) -> None:
            self.count(_utf8_len(piece))
            out.append(piece)

        key = id(obj)
        if key in ancestors:
            put("[...]" if isinstance(obj, list) else "{...}" if isinstance(obj, dict)
                else "(...)" if isinstance(obj, tuple) else "...")
            return
        if done is not None and key in done:
            put(f"<repeated {_type_name(obj)}>")
            return
        if _is_model(obj):
            self.render(self.dump(obj), out, ancestors, done)
            if done is not None:
                done[key] = obj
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
                if done is not None and len(text) > _LONG:
                    done[key] = obj
                return
            opening, closing, children = parts
        if done is not None and (read is not None or children):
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
            # Items of an iterator may be one object refilled, so each gets its own marks.
            self.render(value, out, ancestors, done if read is None else {})
            if read is not None and self.max_bytes is None and self.size - begin > ITER_MAX_BYTES:
                raise TooLarge(ITER_MAX_BYTES)
        put(closing)
        ancestors.discard(key)


def _is_model(obj: Any) -> bool:
    """A Pydantic model or Pydantic dataclass instance: only Pydantic may write it."""
    pydantic = sys.modules.get("pydantic")
    if pydantic is None:
        return False
    if isinstance(obj, pydantic.BaseModel):
        return True
    return (dataclasses.is_dataclass(obj) and not isinstance(obj, type)
            and hasattr(type(obj), "__pydantic_serializer__"))


def _call_dump(obj: Any, fallback: Any) -> Any:
    # warnings=False: Pydantic's serialization warnings quote values.
    options = {"mode": "json", "fallback": fallback, "warnings": False}
    pydantic = sys.modules["pydantic"]
    if not isinstance(obj, pydantic.BaseModel):
        return type(obj).__pydantic_serializer__.to_python(obj, **options)
    try:
        return obj.model_dump(**options)
    except TypeError:
        if type(obj).model_dump is pydantic.BaseModel.model_dump:
            raise
        return obj.model_dump()  # an override with its own signature; never bypass it


def _raw_children(obj: Any) -> list | None:
    """What an object holds, read without calling its properties; None for a leaf."""
    np = sys.modules.get("numpy")
    if isinstance(obj, (dict, types.MappingProxyType, collections.UserDict,
                        collections.ChainMap)):
        return [*obj.keys(), *obj.values()]
    if isinstance(obj, (list, tuple, set, frozenset, collections.deque, collections.UserList,
                        collections.abc.MappingView)):
        return list(obj)
    if _is_model(obj) and not dataclasses.is_dataclass(obj):
        return [*vars(obj).values(), *(obj.__pydantic_extra__ or {}).values()]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return [getattr(obj, f.name, None) for f in dataclasses.fields(obj)]
    if isinstance(obj, types.SimpleNamespace):
        return list(vars(obj).values())
    if isinstance(obj, enum.Enum):
        return [obj.value]
    if np is not None and isinstance(obj, (np.ndarray, np.void)) and obj.dtype.hasobject:
        return [obj.tolist()]
    return None


def _holds_model(value: Any, depth: int = 0) -> bool:
    if _is_model(value):
        return True
    children = _raw_children(value) if depth < 5 else None
    return any(_holds_model(child, depth + 1) for child in children or ())


def _parts(obj: Any) -> tuple[str, str, list] | None:
    """(opening, closing, [(label, child)]) for values rendered child by child, else None.

    That is anything whose repr recurses, or could show a model's repr (which ignores
    serializers and exclude=True). Models themselves are handled by their dump.
    """
    np, pd = sys.modules.get("numpy"), sys.modules.get("pandas")
    name = type(obj).__name__
    if isinstance(obj, enum.Enum) and (_holds_model(obj.value) or _parts(obj.value)):
        return f"{name}(", ")", [(None, obj.value)]
    if np is not None and isinstance(obj, np.void) and obj.dtype.names:
        return f"{name}(", ")", [(n, obj[n]) for n in obj.dtype.names]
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
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        if type(obj).__str__ is not object.__str__:
            return None
        return f"{name}(", ")", [(f.name, getattr(obj, f.name))
                                 for f in dataclasses.fields(obj) if f.repr]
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
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return "map", [(f.name, getattr(obj, f.name)) for f in dataclasses.fields(obj)]
    if np is not None and isinstance(obj, np.void) and obj.dtype.names:
        return "map", [(name, obj[name]) for name in obj.dtype.names]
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
