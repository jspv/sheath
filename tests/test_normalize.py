"""The converter: any Python value -> frame, JSON, text or bytes (sheath/runtime/_normalize.py)."""

import base64
import collections
import dataclasses
import datetime as dt
import enum
import io
import itertools
import json
import os
import subprocess
import sys
import textwrap
import time
import uuid
from collections import namedtuple
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Iterable

import numpy as np
import pandas as pd
import pydantic
import pytest

from sheath.runtime import _normalize
from sheath.runtime._normalize import (
    ITER_MAX_BYTES,
    MAX_DEPTH,
    TooLarge,
    Unconvertible,
    frame_as_json,
    normalize,
)


@dataclasses.dataclass
class Point:
    x: int
    y: int


Pair = namedtuple("Pair", "x y")


class Model(pydantic.BaseModel):
    x: int
    y: int


class Row(pydantic.BaseModel):
    id: int


class Color(enum.Enum):
    RED = "red"


class Opaque:
    def __str__(self):
        return "opaque!"


@pytest.fixture(autouse=True)
def _within_five_seconds():
    start = time.monotonic()
    yield
    assert time.monotonic() - start < 5


def rebuilt(n):
    return pd.DataFrame(**n.value)


# --- types -------------------------------------------------------------------

@pytest.mark.parametrize("obj, value", [
    ((1, 2), [1, 2]),
    ({3, 1, 2}, [1, 2, 3]),
    (Point(1, 2), {"x": 1, "y": 2}),
    (Pair(1, 2), {"x": 1, "y": 2}),
    (Model(x=1, y=2), {"x": 1, "y": 2}),
    ([Row(id=1)], [{"id": 1}]),
    ({"n": np.int64(5)}, {"n": 5}),
    ({"d": Decimal("1.10")}, {"d": "1.10"}),
    ({1: "a"}, {"1": "a"}),
    ({1: "a", "1": "b"}, {"__pairs__": [[1, "a"], ["1", "b"]]}),
    ((i for i in range(3)), [0, 1, 2]),
])
def test_json_values(obj, value):
    n = normalize(obj)
    assert (n.kind, n.value) == ("json", value)
    json.dumps(n.value)


@pytest.mark.parametrize("obj, value", [
    (np.float32(0.5), 0.5),
    (np.bool_(True), True),
    (dt.datetime(2026, 1, 2, 3, 4), "2026-01-02T03:04:00"),
    (dt.date(2026, 1, 2), "2026-01-02"),
    (pd.Timestamp("2026-01-02"), "2026-01-02T00:00:00"),
    (pd.NaT, None),
    (pd.NA, None),
    (np.datetime64("2026-01-02T00:00:00.000000000"), "2026-01-02T00:00:00.000000000"),
    (np.array([[["2026-01-02"]]], dtype="datetime64[ns]"),
     [[["2026-01-02T00:00:00.000000000"]]]),
    (Color.RED, "red"),
    (uuid.UUID(int=1), "00000000-0000-0000-0000-000000000001"),
    (PurePosixPath("/a/b"), "/a/b"),
    (1 + 2j, "(1+2j)"),
    (b"\x00\xff", base64.b64encode(b"\x00\xff").decode()),
    pytest.param(10 ** 5000, hex(10 ** 5000), id="huge-int"),
])
def test_scalars_inside_json(obj, value):
    n = normalize([obj])
    assert n.value == [value]
    json.dumps(n.value)


def test_text_and_bytes():
    assert normalize("hi") == _normalize.Normalized("text", "hi")
    for obj in (b"ab", bytearray(b"ab"), memoryview(b"ab")):
        n = normalize(obj)
        assert (n.kind, n.value) == ("binary", b"ab")


def test_dataframe_passes_through():
    df = pd.DataFrame({"a": [1]})
    n = normalize(df)
    assert n.kind == "dataframe" and n.value is df and n.note is None


def test_series_keeps_index():
    n = normalize(pd.Series([1, 2], index=["a", "b"]))
    assert n.kind == "dataframe"
    assert list(n.value.columns) == ["value"]
    assert list(n.value.index) == ["a", "b"]


def test_arrays():
    one = normalize(np.arange(3))
    assert (one.kind, list(one.value.columns)) == ("dataframe", ["value"])
    two = normalize(np.arange(4).reshape(2, 2))
    assert (two.kind, list(two.value.columns)) == ("dataframe", ["0", "1"])
    cube = np.arange(8).reshape(2, 2, 2)
    three = normalize(cube)
    assert (three.kind, three.value) == ("json", cube.tolist())
    rec = normalize(np.array([(1, 2.0)], dtype=[("a", "i4"), ("b", "f8")]))
    assert (rec.kind, list(rec.value.columns)) == ("dataframe", ["a", "b"])
    grid = normalize(np.array([[(1,)]], dtype=[("a", "i4")]))
    assert (grid.kind, grid.value) == ("json", {"a": [[1]]})


@pytest.mark.parametrize("df", [
    pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"]),
    pd.DataFrame({"m": [1, "a", None], "n": [2**62 + 1, 1, 2], "f": [1.5, 2.0, 3.0]}),
])
def test_frame_as_json_is_lossless(df):
    n = frame_as_json(df)
    assert n.kind == "json"
    assert "pd.DataFrame(**load(id))" in n.note
    json.dumps(n.value)
    assert rebuilt(n).values.tolist() == df.values.tolist()
    assert n.value["data"][0] == [df.iloc[0, i] for i in range(df.shape[1])]


def test_nested_frames_keep_duplicate_labels():
    df = pd.DataFrame([[1, 2]], columns=["a", "a"])
    s = pd.Series([1, 2], index=["k", "k"])
    n = normalize({"df": df, "s": s})
    assert n.value["df"] == {"columns": ["a", "a"], "index": [0], "data": [[1, 2]]}
    assert n.value["s"] == {"columns": ["value"], "index": ["k", "k"], "data": [[1], [2]]}


@pytest.mark.parametrize("obj, name", [
    ((1,), "tuple"), ({1}, "set"), (pd.Series([1]), "Series"),
])
def test_container_note_names_the_type(obj, name):
    assert name in normalize(obj).note


@pytest.mark.parametrize("obj", [{"a": 1}, [1], "a"])
def test_plain_values_have_no_note(obj):
    assert normalize(obj).note is None


def test_unknown_object_becomes_text():
    n = normalize(Opaque())
    assert (n.kind, n.value) == ("text", "opaque!")
    assert n.note == "stored as text from Opaque; may be incomplete"


def test_nested_unknown_object_carries_the_note():
    n = normalize((Opaque(),))
    assert n.value == ["opaque!"]
    assert n.note == ("stored as JSON from tuple; "
                      "stored as text from Opaque; may be incomplete")


def test_to_dict_and_text_are_preferred_over_str():
    class HasDict:
        def to_dict(self):
            return {"a": (1,)}

    class HasText:
        text = "body"

    d, t = normalize(HasDict()), normalize(HasText())
    assert (d.kind, d.value) == ("json", {"a": [1]})
    assert "may be incomplete" in d.note
    assert (t.kind, t.value) == ("text", "body")
    assert t.note == "stored as text from HasText; may be incomplete"


def test_colliding_keys_are_noted():
    assert "__pairs__" in normalize({1: "a", "1": "b"}).note


# --- limits ------------------------------------------------------------------

def test_defaults():
    assert MAX_DEPTH == 100
    assert ITER_MAX_BYTES == 100 * 1024 * 1024


@pytest.mark.parametrize("obj", [
    "x" * 101, b"x" * 101, ["x" * 60, "y" * 60], {"k" * 101: 1}, Decimal("1" * 101),
    pd.DataFrame({"a": range(100)}), np.arange(100),
])
def test_over_max_bytes(obj):
    with pytest.raises(TooLarge) as e:
        normalize(obj, max_bytes=100)
    assert e.value.limit == 100


def test_frame_as_json_over_max_bytes():
    with pytest.raises(TooLarge):
        frame_as_json(pd.DataFrame({"a": range(100)}), max_bytes=100)


# --- hostile input -----------------------------------------------------------

def test_cycle_falls_back_to_text():
    a: list = []
    a.append(a)
    d: dict = {}
    d["d"] = d
    for obj, text in ((a, "[[...]]"), (d, "{'d': {...}}")):
        n = normalize(obj)
        assert (n.kind, n.value) == ("text", text)
        assert "may be incomplete" in n.note


def test_shared_reference_is_not_a_cycle():
    x = [1]
    assert normalize([x, x]).value == [[1], [1]]


def test_over_max_depth_falls_back_to_text():
    obj: list = []
    for _ in range(MAX_DEPTH + 5):
        obj = [obj]
    n = normalize({"ok": 1, "deep": obj})
    assert n.kind == "text" and n.value.startswith("{'ok': 1")


def test_generator_that_raises_is_unconvertible():
    def broken():
        yield 1
        raise KeyError("boom")

    with pytest.raises(Unconvertible):
        normalize(broken())


def test_consumed_generator_never_falls_back_to_its_repr():
    a: list = []
    a.append(a)
    with pytest.raises(Unconvertible):
        normalize(x for x in [1, a])


def test_broken_objects():
    def boom(*_):
        raise RuntimeError("boom")

    class BadDict:
        to_dict = boom

        def __str__(self):
            return "fine"

    class AllBad:
        to_dict = boom
        text = property(boom)
        __str__ = __repr__ = boom

    class BadClass:
        __class__ = property(boom)
        __str__ = __repr__ = boom

    class Recurses:
        def __str__(self):
            return str(self)

    class Hungry:
        def __str__(self):
            raise MemoryError

    assert normalize(BadDict()).value == "fine"
    for obj in (AllBad(), [AllBad()], {AllBad(): 1}, BadClass(), Recurses(), Hungry()):
        with pytest.raises(Unconvertible):
            normalize(obj)


def test_set_order_is_stable():
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import _normalize; "
            "print(json.dumps(_normalize.normalize("
            "{frozenset({'a', 'b'}), ('c', 1), 'd', 2}).value))")
    runtime = str(Path(_normalize.__file__).parent)
    out = [subprocess.run([sys.executable, "-c", code, runtime], check=True, text=True,
                          capture_output=True, env={**os.environ, "PYTHONHASHSEED": seed}).stdout
           for seed in ("1", "2")]
    assert out[0] == out[1]


def test_imports_only_the_standard_library():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import _normalize; "
            "_normalize.normalize({'a': (1,)}); "
            "print([m for m in ('pandas', 'numpy', 'pydantic', 'sheath') if m in sys.modules])")
    runtime = str(Path(_normalize.__file__).parent)
    r = subprocess.run([sys.executable, "-c", code, runtime], check=True, text=True,
                       capture_output=True)
    assert r.stdout.strip() == "[]"


# --- hang-prone inputs: a subprocess with a timeout, so a regression fails instead of hanging

def outcome(body: str) -> str:
    """Run ``body`` (which sets ``obj``, and may set ``limit``); how normalize() ended."""
    code = "\n".join([
        "import itertools, sys", "sys.path.insert(0, sys.argv[1])", "import _normalize",
        "limit = None", textwrap.dedent(body),
        "try:",
        "    print(_normalize.normalize(obj, max_bytes=limit).kind)",
        "except _normalize.TooLarge as e:",
        "    print('TooLarge', e.limit)",
        "except _normalize.Unconvertible:",
        "    print('Unconvertible')",
    ])
    runtime = str(Path(_normalize.__file__).parent)
    return subprocess.run([sys.executable, "-c", code, runtime], check=True, text=True,
                          capture_output=True, timeout=4).stdout.strip()


def test_extreme_nesting():
    assert outcome("""
        obj = []
        for _ in range(1_000_000):
            obj = [obj]
    """) in ("text", "Unconvertible")


def test_generator_stops_at_the_cap():
    assert outcome("""
        def endless():
            for n in itertools.count():
                assert n < 6
                yield "x" * 1_000_000
        obj, limit = endless(), 5_000_000
    """) == "TooLarge 5000000"


@pytest.mark.parametrize("item", ['""', 'b""', "bytearray()", "0", "None", "[]", "()"])
@pytest.mark.parametrize("limit", [1000, None])
def test_endless_empty_items_are_capped(item, limit):
    assert outcome(f"""
        _normalize.ITER_MAX_BYTES = 1000
        def endless():
            while True:
                yield {item}
        obj, limit = [endless()], {limit}
    """) in (("TooLarge 1000",) if limit else ("TooLarge 1000", "Unconvertible"))


@pytest.mark.parametrize("source", [
    "itertools.count()", "itertools.repeat(b'')", "itertools.cycle([1])", "range(10**15)",
])
def test_endless_iterators_are_capped(source):
    assert outcome(f"""
        _normalize.ITER_MAX_BYTES = 1000
        obj = {source}
    """) == "TooLarge 1000"


SHARED = {
    "clique": """
        lists = [[] for _ in range(13)]
        for one in lists:
            one.extend(lists)
        obj = lists[0]
    """,
    "doubling": """
        obj = [0]
        for _ in range(60):
            obj = [obj, obj]
    """,
    "deep doubling": """
        obj = [0]
        for _ in range(150):
            obj = [obj, obj]
    """,
    "dict doubling": """
        obj = {}
        for _ in range(150):
            obj = {"a": obj, "b": obj}
    """,
    "doubling key": """
        key = (0,)
        for _ in range(60):
            key = (key, key)
        class Key(tuple):
            __hash__ = object.__hash__
        obj = {Key(key): 1}
    """,
    "doubling dataclasses": """
        import dataclasses
        @dataclasses.dataclass
        class Node:
            a: object
            b: object
        obj = 0
        for _ in range(150):
            obj = Node(obj, obj)
    """,
    "big leaf": """
        obj = b"x" * 1_000_000
        for _ in range(40):
            obj = [obj, obj]
    """,
}


@pytest.mark.parametrize("name", SHARED)
def test_shared_expansion_is_bounded(name):
    assert outcome(SHARED[name]) == "Unconvertible"
    capped = outcome(textwrap.dedent(SHARED[name]) + "limit = 10_000")
    assert capped in ("TooLarge 10000", "Unconvertible")


def test_legitimate_large_data_is_not_rejected():
    row = {f"c{i}": i for i in range(30)}
    assert len(normalize([row] * 20_000).value) == 20_000
    rows = [[i] for i in range(100_000)]
    assert normalize({"a": rows, "b": rows}).value["b"] == rows
    cyclic: list = [[i] for i in range(100_000)]
    cyclic.append(cyclic)
    n = normalize(cyclic)
    assert n.kind == "text" and n.value.endswith("[99999], [...]]")


@pytest.mark.parametrize("obj", [
    (1,), {"a": [1, "b'c", None]}, {1}, set(), frozenset({2}), collections.deque([1]),
    Point(1, 2), Pair(1, 2), Model(x=1, y=2),
])
def test_fallback_text_matches_str(obj):
    holder: list = [obj]
    holder.append(holder)
    assert normalize(holder).value == str(holder)


def test_bytes_are_counted_as_encoded():
    with pytest.raises(TooLarge):
        normalize([b"x" * 90], max_bytes=100)


# --- pydantic ----------------------------------------------------------------

class Base(pydantic.BaseModel):
    a: int


class Derived(Base):
    extra: str


def test_pydantic_subclass_fields_are_kept():
    class Holder(pydantic.BaseModel):
        items: list[Base]
        more: dict[str, Iterable[Base]]

    obj = Holder(items=[Derived(a=1, extra="kept")], more={"k": [Derived(a=2, extra="too")]})
    assert normalize(obj).value == {"items": [{"a": 1, "extra": "kept"}],
                                    "more": {"k": [{"a": 2, "extra": "too"}]}}


def test_pydantic_iterable_field_keeps_its_values():
    class Holder(pydantic.BaseModel):
        xs: Iterable[int]

    n = normalize(Holder(xs=[1, 2]))
    assert n.value == {"xs": [1, 2]}
    assert "incomplete" not in n.note


# --- labels ------------------------------------------------------------------

def over_the_wire(df):
    n = frame_as_json(df)
    return json.loads(json.dumps(n.value)), n.note


def rebuild(df):
    """Follow the note exactly as a script would."""
    loaded, note = over_the_wire(df)
    scope = {"pd": pd, "load": lambda _: loaded, "id": "h"}
    code = note.split("rebuild: ")
    if len(code) == 2:
        exec(code[1], scope)
        return scope["df"]
    assert note.endswith("pd.DataFrame(**load(id))")
    return pd.DataFrame(**loaded)


def labels(df):
    return list(df.columns), list(df.columns.names), list(df.index), df.values.tolist()


def moved(df):
    return df.reset_index(allow_duplicates=True)


@pytest.mark.parametrize("n", [2, 3])
def test_multiindex_rows_are_moved_into_columns(n):
    index = pd.MultiIndex.from_tuples([("x", i) for i in range(n)])
    df = pd.DataFrame({"m": range(n)}, index=index)
    out = rebuild(df)
    assert list(out.columns) == ["level_0", "level_1", "m"]
    assert out.values.tolist() == [["x", i, i] for i in range(n)]


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("names", [[None, None], ["u", "v"]])
def test_multiindex_columns_are_rebuilt(n, names):
    columns = pd.MultiIndex.from_tuples([("x", f"c{i}") for i in range(n)], names=names)
    df = pd.DataFrame([range(n), range(n)], columns=columns)
    assert labels(rebuild(df)) == labels(df)


def test_multiindex_on_both_axes():
    df = pd.DataFrame(
        [[1, 2], [3, 4]],
        index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["k", None]),
        columns=pd.MultiIndex.from_tuples([("x", "p"), ("y", "q")]))
    assert labels(rebuild(df)) == labels(moved(df))


@pytest.mark.parametrize("name", ["when", "m"])  # "m" duplicates a column
def test_named_index_is_kept(name):
    df = pd.DataFrame({"m": [1, "a"]}, index=pd.Index([7, 8], name=name))
    out = rebuild(df)
    assert list(out.columns) == [name, "m"]
    assert out.values.tolist() == [[7, 1], [8, "a"]]


def test_column_index_name_is_kept():
    df = pd.DataFrame([[1, "a"]], columns=pd.Index(["p", "q"], name="u"))
    assert labels(rebuild(df)) == labels(df)


def test_categorical_columns_with_a_named_index():
    df = pd.DataFrame([[1]], columns=pd.CategoricalIndex(["p"]),
                      index=pd.Index([9], name="k"))
    assert rebuild(df).values.tolist() == [[9, 1]]


def test_a_frame_that_cannot_be_split_is_not_truncated():
    df = pd.DataFrame([[1, 2]], columns=["a", "a"], index=pd.Index([9], name="k"))

    class Broken(pd.DataFrame):
        def set_axis(self, *args, **kwargs):
            raise RuntimeError("boom")

    for convert in (frame_as_json, lambda d: normalize([d])):
        with pytest.raises(Unconvertible):
            convert(Broken(df))


# --- values that str() would lose --------------------------------------------

WORDS = [f"v{i}" for i in range(1000)]


@pytest.mark.parametrize("obj", [
    pd.Index(WORDS), pd.array(WORDS, dtype="str"), pd.Categorical(WORDS),
    pd.Series(WORDS).unique(),
], ids=["index", "string-array", "categorical", "unique"])
def test_pandas_arrays_keep_every_value(obj):
    top = normalize(obj)
    assert top.kind == "dataframe"
    assert top.value["value"].tolist() == WORDS
    assert normalize({"k": obj}).value == {"k": WORDS}


def test_index_names_are_kept():
    named = normalize(pd.Index([1], name="k"))
    assert list(named.value.columns) == ["k"]
    multi = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["x", "y"])
    assert list(normalize(multi).value.columns) == ["x", "y"]
    assert normalize([multi]).value[0]["columns"] == ["x", "y"]


@pytest.mark.parametrize("obj, value", [
    (map(str, [1, 2]), ["1", "2"]),
    (zip("ab", [1, 2]), [["a", 1], ["b", 2]]),
    (itertools.chain([1], [2]), [1, 2]),
    (iter([1, 2]), [1, 2]),
    (range(3), [0, 1, 2]),
    (collections.deque([1, 2]), [1, 2]),
    ({"a": 1}.keys(), ["a"]),
    ({"a": 1}.values(), [1]),
    ({"a": 1}.items(), [["a", 1]]),
], ids=["map", "zip", "chain", "listiter", "range", "deque", "keys", "values", "items"])
def test_iterables_become_lists(obj, value):
    assert normalize(obj).value == value


@pytest.mark.parametrize("handle", [io.StringIO("a\nb\n"), io.BytesIO(b"a\nb\n")])
def test_files_are_not_consumed(handle):
    n = normalize([handle])
    assert handle.tell() == 0
    assert "may be incomplete" in n.note


def test_range_is_not_treated_as_consumed():
    a: list = [range(3)]
    a.append(a)
    assert normalize(a).value == "[range(0, 3), [...]]"
