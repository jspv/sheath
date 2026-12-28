"""Turn any Python value into a frame, JSON, text or bytes.

Runs in the host on tool and MCP data, and in the sandbox (this directory is on sys.path, so
it is imported as top-level ``_normalize``). Hence: no sheath imports, only the standard
library at module level, and pandas/NumPy/Pydantic/the agent framework are used only if something else
already imported them. The input is untrusted: every call into its own methods may raise or lie.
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
from pathlib import Path, PurePath
from typing import Any

MAX_DEPTH = 100
# pyarrow 27 opens no file whose schema is over 100 levels deep, and a list takes two.
_PARQUET_DEPTH = 49
ITER_MAX_BYTES = 100 * 1024 * 1024  # generator cap when the caller sets no max_bytes
# Shared data is converted once, but serializing writes it out every time. This is how much
# those repeats may add when max_bytes doesn't stop them first; distinct data is not limited.
_REPEAT_BYTES = 1 << 30
# Limits on a frame kept as Parquet, so that the host can read the file again within its limits
# on time and memory: each column takes some of both.
PARQUET_MAX_FOOTER_BYTES = 16 * 1024 * 1024
PARQUET_MAX_COLUMNS = 100_000
_MAX_REPEATS = 1 << 25  # list items that shared cells may add before Parquet is refused
_MANY = 1 << 20  # items on one level before parquet_can_hold() looks for repeated values
_LONG = 1024  # longer strings count as repeats when the same object comes round again
_KEY_LIMIT = 10_000  # the most text a non-string dict key may become
_KEY_DATA = 10_000_000  # about the longest text str() of a dataclass key may build on the way
_KEY_REFUSED = "it has a dict key that can't be written safely"
_SUBCLASS_NOTE = "Pydantic models: fields declared only by a subclass are left out"
_MAX_INT_BITS = 10_000  # beyond this, int -> decimal text raises (in json.dumps too)
_FRAME_NOTE = "frame stored as JSON; rebuild it with pd.DataFrame(**load(id))"
# What the agent framework leaves out when it sends a Content to a model: data for the host.
_HOST_ONLY = ("additional_properties", "raw_representation")
_UNHANDLED = object()
_MAPPINGS = (dict, types.MappingProxyType, collections.UserDict, collections.ChainMap)
_SCALARS = (type(None), int, float, complex, str, bytes, Decimal, uuid.UUID, PurePath,
            datetime.date, datetime.time, datetime.timedelta)
# Keys Pydantic writes without str(), which would show a model's raw fields. PurePath is not one.
_MODEL_KEYS = (type(None), int, float, str, bytes, Decimal, uuid.UUID, Path,
               datetime.date, datetime.time, datetime.timedelta)


# The types whose items pyarrow reads, with NumPy arrays and structured scalars.
_FOLLOWED = (list, tuple, dict, set, frozenset, collections.deque, collections.abc.MappingView)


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
        value = walk.convert(obj, 0)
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


def quick_json(obj: Any) -> str | None:
    """What ``normalize()`` would give as JSON, several times faster, for ordinary nested data;
    ``None`` for anything else. (Except that an integer over ``_MAX_INT_BITS`` is written as it
    is, if Python agrees to.)"""
    walk = _Walk(None)
    try:
        if _is_ordinary(obj):
            return json.dumps(obj, default=lambda value: walk.scalar(value, 0))
    except Exception:  # e.g. a huge int; normalize() deals with it
        pass
    return None


def normalize_parsed(value: Any, size: float, *, max_bytes: int) -> Normalized:
    """``normalize(value, max_bytes=max_bytes)``, several times faster for ordinary data.
    ``value`` is a dict or list that ``json.loads()`` made from ``size`` bytes of UTF-8, and is
    returned itself where ``normalize()`` would make an equal copy."""
    # normalize() counts no value as more than twice its text: a float is 8 bytes, and takes at
    # least 4 with the comma or bracket after it. So a value this small is not too large for it.
    if 2 * size <= max_bytes and _is_ordinary(value, max_int_bits=_MAX_INT_BITS):
        return Normalized("json", value)
    return normalize(value, max_bytes=max_bytes)


_MAPS = {dict, collections.defaultdict, collections.OrderedDict, collections.Counter}
_CONTAINERS = _MAPS | {list, tuple}
_ATOMS = {str, int, float, bool, type(None)}


def _is_ordinary(obj: Any, max_int_bits: int | None = None) -> bool:
    """Whether ``obj`` is only builtin containers of scalars, with keys JSON keeps apart, no
    deeper than the converter allows, and with no container met twice on a level (so shared
    references can't multiply). With ``max_int_bits``, also whether no plain int is longer. Reads
    a level at a time and in C, and little but types, to stay cheap."""
    chain, compress = itertools.chain, itertools.compress
    if type(obj) not in _CONTAINERS:
        return False
    level = [obj]
    for _ in range(MAX_DEPTH):
        maps = [c for c in level if type(c) in _MAPS]
        if set(map(type, chain.from_iterable(maps))) - {str} and not all(
                set(map(type, m)) in ({str}, {int}) for m in maps if m):
            return False
        values = [*map(dict.values, maps), *(c for c in level if type(c) not in _MAPS)]
        found = set(map(type, chain.from_iterable(values)))
        if max_int_bits is not None and int in found:
            is_int = map({int}.__contains__, map(type, chain.from_iterable(values)))
            if max(map(int.bit_length,
                       compress(chain.from_iterable(values), is_int))) > max_int_bits:
                return False
        others = found - _ATOMS
        if not all(t in _CONTAINERS or _is_scalar(t) for t in others):
            return False
        if others.isdisjoint(_CONTAINERS):
            return True
        nested = map(_CONTAINERS.__contains__, map(type, chain.from_iterable(values)))
        level = list(filter(None, compress(chain.from_iterable(values), nested)))
        if not level:
            return True
        if len(set(map(id, level))) < len(level):
            return False
    return False


def _is_scalar(cls: type) -> bool:
    """A type that json writes, or that the converter turns into one value json writes."""
    pd, np = sys.modules.get("pandas"), sys.modules.get("numpy")
    if issubclass(cls, (enum.Enum, bytes)) or (np is not None and issubclass(cls, np.void)):
        return False
    return (issubclass(cls, _SCALARS)
            or (np is not None and issubclass(cls, np.generic))
            or (pd is not None and cls is type(pd.NA)))


def frame_as_json(df: Any, *, max_bytes: int | None = None) -> Normalized:
    """A frame Parquet rejects, as {"columns", "index", "data"} (keeps duplicate columns)."""
    walk = _Walk(max_bytes)
    try:
        value = walk.convert(df, 0)
        return Normalized("json", value, walk.note(_frame_note(df)))
    except (TooLarge, Unconvertible):
        raise
    except Exception as e:
        raise Unconvertible(f"could not convert the frame ({type(e).__name__})") from None


def parquet_can_hold(df: Any) -> bool:
    """False if pyarrow must not be given this frame: it follows nested values with no limit, so
    one that contains itself overflows the C stack and kills the process, and shared lists can
    multiply without end. A file nested deeper than this could not be read back anyway. Use
    ``frame_as_json()`` for such a frame. Reads only columns and labels of Python objects."""
    np = sys.modules["numpy"]
    level = [_objects(part) for part in (df.index, df.columns)]
    level += [_objects(df.iloc[:, i]) for i, dtype in enumerate(df.dtypes) if dtype.kind == "O"]
    level += [list(df.index.names), list(df.columns.names)]
    kinds: dict[type, bool] = {}

    def nested(items: Any) -> list:
        """The values in ``items`` (a function giving a new iterator) that hold others."""
        for cls in set(map(type, items())) - kinds.keys():
            kinds[cls] = issubclass(cls, _FOLLOWED + (np.ndarray, np.void))
        return list(itertools.compress(items(), map(kinds.__getitem__, map(type, items()))))

    weights = None  # how often each item list in level occurs; None: once
    for _ in range(_PARQUET_DEPTH + 1):
        if weights is None:
            found = nested(lambda: itertools.chain.from_iterable(level))
            counts = None
        else:
            found, counts = [], []
            for items, weight in zip(level, weights):
                inner = nested(lambda: iter(items))
                found += inner
                counts += [weight] * len(inner)
        if not found:
            return True
        lists = list(map(_items, found))
        total = sum(map(len, lists))
        if counts is not None or (total > _MANY and len(set(map(id, found))) < len(found)):
            # Look at each distinct value once, however often it occurs.
            times: dict[int, int] = collections.Counter()
            distinct = dict(zip(map(id, found), lists))
            for key, count in zip(map(id, found), counts or [1] * len(found)):
                times[key] += count
            level, weights = list(distinct.values()), [times[key] for key in distinct]
            repeats = sum((n - 1) * len(items) for n, items in zip(weights, level))
            if repeats > _MAX_REPEATS:
                return False
        else:
            level = lists
    return False


def parquet_fits(path: Path) -> bool:
    """Whether the Parquet file just written keeps to the limits on a handle."""
    import pyarrow.parquet as pq

    with path.open("rb") as f:
        f.seek(-8, io.SEEK_END)
        footer = int.from_bytes(f.read(4), "little")
    return (footer <= PARQUET_MAX_FOOTER_BYTES
            and pq.read_metadata(path).num_columns <= PARQUET_MAX_COLUMNS)


def _objects(values: Any) -> Any:
    """The Python objects in a column or an index, or nothing if its type holds none."""
    pd, np = sys.modules["pandas"], sys.modules["numpy"]
    if isinstance(values, pd.MultiIndex):
        return [item for level in values.levels for item in _objects(level)]
    dtype = values.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return _objects(dtype.categories)
    if dtype.kind != "O" or isinstance(
            dtype, (pd.StringDtype, pd.ArrowDtype, pd.PeriodDtype, pd.IntervalDtype)):
        return ()
    return values.to_numpy() if isinstance(dtype, np.dtype) else np.asarray(values, dtype=object)


def _items(obj: Any) -> Any:
    """What pyarrow reads out of a nested value; a subclass's own methods don't count."""
    if type(obj) in (list, tuple):
        return obj
    np = sys.modules["numpy"]
    if isinstance(obj, np.void):
        return obj.tolist() if obj.dtype.names else ()
    if isinstance(obj, np.ndarray):
        return obj.ravel() if obj.dtype.kind == "O" else obj.tolist() if obj.dtype.names else ()
    if isinstance(obj, dict):
        return dict.values(obj)
    for kind in (list, tuple, set, frozenset, collections.deque):
        if isinstance(obj, kind):
            return list(kind.__iter__(obj))
    return list(obj)  # a dict view


class _Walk:
    """One conversion to JSON. Each distinct container is converted once, so the work is linear
    in distinct objects; a repeat reuses the result and adds its size. What can't be written (a
    cycle, or past MAX_DEPTH) becomes a marker where it stands."""

    def __init__(self, max_bytes: int | None) -> None:
        self.max_bytes = max_bytes
        self.size = 0
        self.repeated = 0  # what shared references added, here or inside Pydantic
        self.deepest = 0
        self.active: set[int] = set()
        self.notes: dict[str, None] = {}  # ordered set
        self.top_kind: str | None = None  # set if the top value went to to_dict/.text/str
        self.truncations = 0  # depth markers written, to spot cut-off values
        # What Pydantic couldn't write (or a framework object held), by the token that stands for
        # it in the dump; and the tokens by id(object).
        self.tokens: dict[str, Any] = {}
        self.issued: dict[int, str] = {}
        self.new_token = map(f"<{uuid.uuid4().hex}-{{}}>".format, itertools.count()).__next__
        # All keyed by id(source); each entry holds its source, which keeps the id valid.
        # (source, value, size, height, depth it was cut off at or None)
        self.memo: dict[int, tuple] = {}
        self.iterators: dict[int, tuple] = {}  # the same, for one-shot iterators
        # Inside models: (source, bytes of JSON, bytes Pydantic builds) or (source, depth, why not)
        self.scanned: dict[int, tuple] = {}
        self.refused: dict[int, tuple] = {}
        self.read = 0  # values scanned
        self.surveyed: dict[int, tuple] = {}  # inside keys, see _survey()

    def count(self, n: int) -> None:
        self.size += n
        if self.max_bytes is not None and self.size > self.max_bytes:
            raise TooLarge(self.max_bytes)

    def repeat(self, size: int) -> None:
        self.count(size)
        self.expand(size)

    def expand(self, size: int) -> None:
        """Bound what shared references add. Under max_bytes this only stops wasted work, such as
        dumping models that then fail: a value costs up to 8 bytes per byte of JSON."""
        self.repeated += size
        if self.repeated > max(_REPEAT_BYTES, 16 * (self.max_bytes or 0)):
            raise TooLarge(_REPEAT_BYTES if self.max_bytes is None else self.max_bytes)

    def note(self, first: str | None = None) -> str | None:
        return "; ".join(([first] if first else []) + list(self.notes)) or None

    def marker(self, text: str, cause: str) -> str:
        self.notes[f"{cause}; may be incomplete"] = None
        self.count(len(text) + 2)
        return text

    def too_deep(self) -> str:
        self.truncations += 1
        return self.marker("<nested too deeply>", f"nested more than {MAX_DEPTH} levels")

    def convert(self, obj: Any, depth: int) -> Any:
        if type(obj) is str:
            obj = self.tokens.get(obj, obj)
        if depth > MAX_DEPTH:
            return self.too_deep()
        self.deepest = max(self.deepest, depth)
        try:
            value = self.scalar(obj, depth)
        except (TooLarge, Unconvertible):
            raise
        except Exception:
            value = _UNHANDLED
        if value is not _UNHANDLED:
            return value
        return self.container(obj, depth)

    def container(self, obj: Any, depth: int) -> Any:
        key = id(obj)
        if key in self.active:
            return self.marker("<circular reference>", "contains a circular reference")
        hit = self.memo.get(key)
        if hit is not None and hit[4] is not None and depth < hit[4]:
            hit = None  # cut off deeper down; more of it fits here
        hit = hit or self.iterators.get(key)  # which can't be read again
        if hit is not None:
            _, value, size, height, cut = hit
            if depth + height > MAX_DEPTH:
                return self.too_deep()
            self.deepest = max(self.deepest, depth + height)
            self.truncations += cut is not None
            self.repeat(size)
            return value
        start, truncations = self.size, self.truncations
        outer, self.deepest = self.deepest, depth
        self.active.add(key)
        try:
            value = self.compound(obj, depth)
        finally:
            self.active.discard(key)
        one_shot = isinstance(obj, collections.abc.Iterator) and not isinstance(obj, io.IOBase)
        (self.iterators if one_shot else self.memo)[key] = (
            obj, value, self.size - start, self.deepest - depth,
            depth if self.truncations != truncations else None)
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
            self.memo[id(source)] = (source, text, size, 0, None)
        return text

    def compound(self, obj: Any, depth: int) -> Any:
        if isinstance(obj, (bytes, bytearray, memoryview)):
            raw = obj.nbytes if isinstance(obj, memoryview) else len(obj)
            self.count(4 * ((raw + 2) // 3) + 2)  # as base64, with quotes
            return base64.b64encode(bytes(obj)).decode("ascii")
        if _is_model(obj):
            return self.convert(self.dump(obj), depth + 1)
        if _is_framework(obj):
            if depth == 0:
                self.top_kind = "json"
            self.count(2)
            return self.convert(self.framework_dict(obj), depth + 1)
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
            return self.iterate(data, depth)
        return self.unknown(obj, depth)

    def iterate(self, source: Any, depth: int) -> list:
        items: list = []
        begin = self.size
        while True:
            try:
                item = next(source)
            except StopIteration:
                return items
            except Exception as e:  # returning the items so far would silently lose the rest
                raise Unconvertible(f"the iterator raised {type(e).__name__}") from None
            # Items get memos of their own: a generator may refill the same objects, and
            # temporaries should not be kept alive after their item.
            outer = self.memo, self.scanned, self.refused, self.surveyed
            self.memo, self.scanned, self.refused, self.surveyed = {}, {}, {}, {}
            tokens = len(self.tokens)
            start = self.size
            items.append(self.convert(item, depth + 1))
            self.memo, self.scanned, self.refused, self.surveyed = outer
            while len(self.tokens) > tokens:
                del self.issued[id(self.tokens.popitem()[1])]
            # No item is free: each one costs memory however little text it becomes.
            floor = 8 if item is None or isinstance(item, (str, bytes, int, float)) else 64
            self.count(max(0, floor - (self.size - start)))
            if self.max_bytes is None and self.size - begin > ITER_MAX_BYTES:
                raise TooLarge(ITER_MAX_BYTES)

    def mapping(self, pairs: list, depth: int) -> dict:
        start, names = self.size, []
        try:
            for key, _ in pairs:
                if type(key) is str:
                    key = self.tokens.get(key, key)
                if isinstance(key, str):
                    name = str.__str__(key)
                    self.string(name)
                else:
                    name = self.key_text(key, depth + 1)
                    # Long text is mostly shared parts, written out again for each key.
                    (self.repeat if len(name) > _LONG else self.count)(_utf8_len(name) + 2)
                self.count(1)
                names.append(name)
        except (TooLarge, Unconvertible):
            raise
        except Exception as e:
            raise Unconvertible(f"a dict key raised {type(e).__name__}") from None
        if len(set(names)) < len(names):
            self.size = start
            self.notes["colliding dict keys stored as __pairs__"] = None
            return {"__pairs__": [[self.convert(k, depth + 2), self.convert(v, depth + 2)]
                                  for k, v in pairs]}
        return {name: self.convert(value, depth + 1) for name, (_, value) in zip(names, pairs)}

    def key_text(self, key: Any, depth: int) -> str:
        """str(key), bounded; but containers in full, and any model as Pydantic writes it."""
        if isinstance(key, enum.Enum):
            plain = not _survey(key, self.surveyed)[0]
        else:
            plain = isinstance(key, _SCALARS)
        text = str(key) if plain else self.key_form(key, depth)
        if len(text) > _KEY_LIMIT:
            raise Unconvertible("a dict key is too long")
        return text

    def key_form(self, key: Any, depth: int) -> str:
        """A key in Python's notation, without ever building more than the limit."""
        left = _KEY_LIMIT

        def spend(n: int) -> None:
            nonlocal left
            left -= n
            if left < 0:
                raise Unconvertible("a dict key is too long")

        def join(parts: Any) -> str:  # of (prefix, value)
            written = []
            for prefix, value in parts:
                spend(len(prefix) + 2)
                written.append(prefix + form(value))
            return ", ".join(written)

        def leaf(text: str) -> str:
            spend(len(text))
            return text

        def form(obj: Any) -> str:
            if isinstance(obj, (str, bytes, tuple, frozenset)) and len(obj) > left:
                spend(len(obj))
            name, is_enum = _type_name(obj), isinstance(obj, enum.Enum)
            if isinstance(obj, _SCALARS) and not is_enum:
                return leaf(repr(obj))
            if is_enum or not isinstance(obj, (tuple, frozenset, list, dict)):
                holds_model, length = _survey(obj, self.surveyed)
                if not holds_model:
                    if length > _KEY_DATA:
                        raise Unconvertible("a dict key is too long")
                    return leaf(repr(obj) if is_enum else str(obj))
                if is_enum:
                    return f"{name}({form(obj.value)})"
                if _is_model(obj) or not dataclasses.is_dataclass(obj):
                    size = self.size
                    value = self.convert(obj, depth)
                    self.size = size  # what counts is the key's text
                    return form(value)
            shape, data = _contents(obj)
            if shape == "set":
                texts = [join([("", item)]) for item in data]
                order = _natural_order(data)  # hash order differs between processes
                texts = sorted(texts) if order is None else [texts[i] for i in order]
                return f"{name}({{{', '.join(texts)}}})" if texts else f"{name}()"
            if isinstance(obj, dict):
                return "{" + join((f"{form(k)}: ", v) for k, v in data) + "}"
            if shape == "map":  # a dataclass or namedtuple
                hidden = ({f.name for f in dataclasses.fields(obj) if not f.repr}
                          if dataclasses.is_dataclass(obj) else ())
                return f"{name}({join((f'{k}=', v) for k, v in data if k not in hidden)})"
            if isinstance(obj, list):
                return f"[{join(('', v) for v in data)}]"
            return f"({join(('', v) for v in data)}{',' if len(data) == 1 else ''})"

        return form(key)

    def token(self, obj: Any) -> str:
        """Text that stands for ``obj`` until the walk meets it and converts ``obj`` itself."""
        token = self.issued.get(id(obj))
        if token is None:
            token = self.issued[id(obj)] = self.new_token()
            self.tokens[token] = obj
        return token

    def framework_dict(self, obj: Any) -> Any:
        """An agent framework object as its to_dict() writes it, without the host-only fields.

        to_dict(exclude=...) does not reach every object nested inside, so to_dict() runs on a
        stand-in where all but plain data is a token; the walk then converts what each stands for.
        """
        name = _type_name(obj)
        try:
            try:
                data = _framework_dump(self.stand_in(obj))
            except Exception:  # its to_dict() needs the real parts
                data = _without_host_only(_framework_dump(obj))
        except Exception as e:  # not str(obj): it may show what to_dict() would have left out
            self.notes[f"{name} could not be written as JSON; may be incomplete"] = None
            return f"[{name} could not be written as JSON: {type(e).__name__}]"
        self.notes[f"stored as JSON from {name}; may be incomplete"] = None
        return data

    def stand_in(self, obj: Any) -> Any:
        swapped: dict[int, Any] = {}  # by id, so a container that holds itself ends

        def swap(value: Any) -> Any:
            if _is_leaf(value) or _is_opaque(value):
                return value
            if type(value) not in (list, tuple, dict) or (
                    type(value) is dict and not all(map(_is_leaf, value))):
                return self.token(value)
            if id(value) not in swapped:
                if type(value) is dict:
                    new = swapped[id(value)] = {}
                    new.update((k, swap(v)) for k, v in value.items())
                else:
                    new = swapped[id(value)] = []
                    new.extend(map(swap, value))
            return swapped[id(value)]

        fields = dict(vars(obj))
        if "additional_properties" in fields:
            fields["additional_properties"] = {}  # some to_dict() methods merge it in
        if "raw_representation" in fields:
            fields["raw_representation"] = None
        if "annotations" in fields:  # plain dicts with host-only entries of their own
            fields["annotations"] = _without_host_only(fields["annotations"])
        copy = object.__new__(type(obj))
        vars(copy).update({name: swap(value) for name, value in fields.items()})
        return copy

    def dump(self, obj: Any) -> Any:
        """A model as Pydantic writes it, or a placeholder saying why it can't be.

        Pydantic hands what it doesn't know (an array, a frame, ...) to fallback, which only
        leaves a token. The walk converts the object where it meets the token, so one set of
        limits, active objects and results covers everything.
        """
        name, read = _type_name(obj), self.read
        try:
            self.scan(obj, 0, set())
            data = _call_dump(obj, self.token)
        except TooLarge:
            raise
        except Exception as e:  # never the message: it can quote values
            self.count(self.read - read)  # or a generator could have shared data read for ever
            reason = str(e) if isinstance(e, _Refused) else type(e).__name__
            self.notes[f"{name} could not be written as JSON; may be incomplete"] = None
            return f"[{name} could not be written as JSON: {reason}]"
        self.notes[_SUBCLASS_NOTE] = None
        return data

    def scan(self, obj: Any, depth: int, active: set[int]) -> tuple[int, int]:
        """(bytes of JSON, bytes Pydantic builds) for a model's data, before it is dumped.

        Reads what Pydantic will expand, without consuming or printing anything. A cycle, an
        iterator, deep nesting or an unsafe key raises _Refused. The second number is what each
        repeat costs; it leaves out long strings, which the walk counts when it meets them.
        """
        self.read += 1
        if isinstance(obj, (str, bytes, bytearray)):
            size = len(obj) + 2
            return size, 8 if isinstance(obj, str) and size > _LONG else max(8, size)
        if obj is None or isinstance(obj, (bool, float)):
            return (8 if isinstance(obj, float) else 4), 8
        if isinstance(obj, int) and not isinstance(obj, enum.Enum):
            return int.bit_length(obj) // 3 + 1, 8
        if isinstance(obj, collections.abc.Iterator):
            raise _Refused("it holds an unread iterator")
        children = _dumped_children(obj)
        if children is None:  # becomes a token, or a short text
            return 1, 8
        key = id(obj)
        if key in active:
            raise _Refused("it refers to itself")
        if depth > MAX_DEPTH:
            raise _Refused("it is nested too deeply")
        if key in self.scanned:
            _, size, built = self.scanned[key]
            self.expand(built)
            return size, built
        if key in self.refused and depth >= self.refused[key][1]:
            raise _Refused(self.refused[key][2])
        size, built = 2, 64
        active.add(key)
        try:
            if isinstance(obj, dict):
                built += self.check_keys(obj)
            for child in children:
                child_size, child_built = self.scan(child, depth + 1, active)
                size, built = size + child_size, built + child_built
                if self.max_bytes is not None and self.size + size > self.max_bytes:
                    raise TooLarge(self.max_bytes)
        except _Refused as e:
            self.refused[key] = (obj, depth, str(e))
            raise
        finally:
            active.discard(key)
        self.scanned[key] = (obj, size, built)
        return size, built

    def check_keys(self, data: dict) -> int:
        """Refuse keys that Pydantic would write with str(), or write alike; else their length."""
        keys = list(dict.keys(data))
        if all(type(key) is str for key in keys):
            return 0
        texts, length = set(), 0
        for key in keys:
            parts = list(tuple.__iter__(key)) if isinstance(key, tuple) else [key]
            parts = [part.value if isinstance(part, enum.Enum) else part for part in parts]
            # A tuple may repeat a long string; measure it before anyone writes it out.
            long = isinstance(key, tuple) and _KEY_LIMIT < sum(
                len(part) if isinstance(part, (str, bytes)) else 1 for part in parts)
            if long or not all(isinstance(part, _MODEL_KEYS) for part in parts):
                raise _Refused(_KEY_REFUSED)
            text = str(key)
            texts.add(text)
            length += len(text)
            self.expand(len(text))
        # Pydantic's text is not str(): an Enum gives its value, True gives "true".
        written = sys.modules["pydantic_core"].to_jsonable_python(
            dict.fromkeys(keys), inf_nan_mode="null")
        if min(len(texts), len(written)) < len(keys):
            raise _Refused(_KEY_REFUSED)
        return length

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
            if isinstance(obj, BaseException) and _survey(obj, self.surveyed)[0]:
                # str() would show what the objects in its args leave out.
                self.notes[f"stored as JSON from {_type_name(obj)}; may be incomplete"] = None
                if depth == 0:
                    self.top_kind = "json"
                return self.convert({"type": _type_name(obj), "args": list(obj.args)}, depth + 1)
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


def _is_model(obj: Any) -> bool:
    """A Pydantic model or Pydantic dataclass instance: only Pydantic may write it."""
    pydantic = sys.modules.get("pydantic")
    if pydantic is None:
        return False
    if isinstance(obj, pydantic.BaseModel):
        return True
    return (dataclasses.is_dataclass(obj) and not isinstance(obj, type)
            and hasattr(type(obj), "__pydantic_serializer__"))


def _is_framework(obj: Any) -> bool:
    """An agent framework object (or a subclass of one) that serializes itself."""
    if "agent_framework" not in sys.modules or not callable(getattr(type(obj), "to_dict", None)):
        return False
    return any(str(cls.__module__).startswith("agent_framework") for cls in type(obj).__mro__)


def _is_leaf(obj: Any) -> bool:
    return isinstance(obj, (enum.Enum, *_SCALARS)) and not hasattr(type(obj), "to_dict")


def _is_opaque(obj: Any) -> bool:
    """Neither data nor a container, such as a client or a function. The framework's to_dict()
    knows whether to leave it out; the walk could only write its str()."""
    if isinstance(obj, type):
        return True
    if isinstance(obj, (types.SimpleNamespace, BaseException)) or dataclasses.is_dataclass(obj):
        return False
    return not any(hasattr(type(obj), name) for name in ("to_dict", "__iter__", "__getitem__"))


def _framework_dump(obj: Any) -> Any:
    try:
        return obj.to_dict(exclude=set(_HOST_ONLY))
    except TypeError:  # some take no options
        return obj.to_dict()


def _without_host_only(data: Any) -> Any:
    """Serialized data without the host-only fields, by name, at any depth."""
    if isinstance(data, dict):
        return {k: _without_host_only(v) for k, v in data.items() if k not in _HOST_ONLY}
    if isinstance(data, (list, tuple)):
        return [_without_host_only(item) for item in data]
    return data


def _call_dump(obj: Any, fallback: Any) -> Any:
    # warnings=False: Pydantic's serialization warnings quote values.
    options = {"mode": "json", "fallback": fallback, "warnings": False}
    base = sys.modules["pydantic"].BaseModel
    if not isinstance(obj, base):
        return type(obj).__pydantic_serializer__.to_python(obj, **options)
    if type(obj).model_dump is base.model_dump:
        return obj.model_dump(**options)
    # An override may have its own signature; never bypass it. JSON mode if at all possible:
    # some redaction applies only there.
    for accepted in (options, {"mode": "json"}):
        try:
            return obj.model_dump(**accepted)
        except TypeError:
            pass
    return obj.model_dump()


def _contents(obj: Any) -> tuple[str, list] | None:
    """A plain container as ("map", pairs), ("seq", items) or ("set", items), else None."""
    if isinstance(obj, _MAPPINGS):
        return "map", list(obj.items())
    if isinstance(obj, types.SimpleNamespace):
        return "map", list(vars(obj).items())
    if isinstance(obj, tuple):
        fields = getattr(obj, "_fields", None)  # namedtuple
        if isinstance(fields, tuple) and len(fields) == len(obj):
            return "map", list(zip(fields, obj))
        return "seq", list(obj)
    if isinstance(obj, (list, collections.UserList, collections.deque,
                        collections.abc.MappingView)):
        return "seq", list(obj)
    if isinstance(obj, (set, frozenset)):
        return "set", list(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return "map", [(f.name, getattr(obj, f.name)) for f in dataclasses.fields(obj)]
    return None


def _dumped_children(obj: Any) -> list | None:
    """What Pydantic writes out of an object; None if it doesn't look inside.

    Reads builtin containers with their own methods, as Pydantic does, not a subclass's.
    """
    if _is_model(obj):
        shown = [getattr(obj, name, None) for name in _shown_fields(type(obj))]
        return shown + list((getattr(obj, "__pydantic_extra__", None) or {}).values())
    if isinstance(obj, enum.Enum):
        return [obj.value]
    if isinstance(obj, dict):
        return [part for pair in dict.items(obj) for part in pair]
    for kind in (list, tuple, set, frozenset, collections.deque):
        if isinstance(obj, kind):
            return list(kind.__iter__(obj))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return [getattr(obj, f.name) for f in dataclasses.fields(obj)]
    return None


def _shown_fields(cls: type) -> list[str]:
    """Declared fields without exclude=True. In a field typed as a parent class, the parent's
    declaration decides, so a field counts as excluded only if every class says so."""
    declared = [getattr(base, "__pydantic_fields__", {}) for base in cls.__mro__]
    return [name for name in declared[0]
            if not all(fields[name].exclude is True for fields in declared if name in fields)]


def _survey(obj: Any, seen: dict[int, tuple]) -> tuple[bool, int]:
    """(may hold a model or a framework object, about how long its text is), reading each
    object once."""
    if isinstance(obj, (str, bytes)) and not isinstance(obj, enum.Enum):
        return False, len(obj) + 2
    if isinstance(obj, _SCALARS) and not isinstance(obj, enum.Enum):
        return False, 8
    if _is_model(obj) or _is_framework(obj):
        return True, 1
    if id(obj) in seen:
        return seen[id(obj)][1:]
    seen[id(obj)] = (obj, True, 1)  # met again inside itself: assume the worst
    if isinstance(obj, enum.Enum):
        shape, data = "value", obj.value
    elif isinstance(obj, BaseException):
        shape, data = "seq", list(obj.args)
    else:
        shape, data = _expand(obj, None)
    if shape == "map":
        data = [part for pair in data for part in pair]
    elif shape == "value":
        data = [data]
    elif shape not in ("seq", "set"):  # not a container, or an iterator, which stays unread
        data = []
    holds_model, length = False, 8
    for part in data:
        inner, size = _survey(part, seen)
        holds_model, length = holds_model or inner, length + size
    seen[id(obj)] = (obj, holds_model, length)
    return holds_model, length


def _expand(obj: Any, max_bytes: int | None) -> tuple[str | None, Any]:
    """One level of a container as (shape, children); (None, None) if it is not one."""
    pd, np = sys.modules.get("pandas"), sys.modules.get("numpy")
    found = _contents(obj)
    if found is not None:
        return found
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
