"""The converter: any Python value -> frame, JSON, text or bytes (sheath/runtime/_normalize.py)."""

import base64
import collections
import dataclasses
import datetime as dt
import enum
import functools
import io
import itertools
import json
import os
import subprocess
import sys
import textwrap
import time
import tracemalloc
import types
import uuid
from collections import namedtuple
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Iterable

import numpy as np
import pandas as pd
import pydantic
import pydantic.dataclasses
import pytest
from typing_extensions import TypedDict

from sheath.runtime import _normalize
from sheath.runtime._normalize import (
    ITER_MAX_BYTES,
    MAX_DEPTH,
    TooLarge,
    Unconvertible,
    frame_as_json,
    normalize,
    parquet_can_hold,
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

def test_cycle_is_marked_and_the_rest_kept():
    a: list = [1]
    a.append(a)
    d: dict = {"a": 1}
    d["self"] = d
    for obj, value in ((a, [1, "<circular reference>"]),
                       (d, {"a": 1, "self": "<circular reference>"})):
        n = normalize(obj)
        assert (n.kind, n.value) == ("json", value)
        assert n.note == "contains a circular reference; may be incomplete"


def test_shared_reference_is_not_a_cycle():
    x = [1]
    assert normalize([x, x]).value == [[1], [1]]


def test_over_max_depth_is_marked_and_the_rest_kept():
    obj: list = []
    for _ in range(MAX_DEPTH + 5):
        obj = [obj]
    n = normalize({"ok": 1, "deep": obj})
    assert n.value["ok"] == 1
    assert "<nested too deeply>" in json.dumps(n.value)
    assert n.note == "nested more than 100 levels; may be incomplete"


def test_generator_that_raises_is_unconvertible():
    def broken():
        yield 1
        raise KeyError("boom")

    with pytest.raises(Unconvertible):
        normalize(broken())


def test_generator_items_survive_a_cycle():
    a: list = []
    a.append(a)
    mark = ["<circular reference>"]
    assert normalize(x for x in [1, a, 2]).value == [1, mark, 2]
    assert normalize([map(str, [1, 2]), a]).value == [["1", "2"], mark]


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

def outcome(body: str, timeout: float = 4) -> str:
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
                          capture_output=True, timeout=timeout).stdout.strip()


def test_extreme_nesting():
    assert outcome("""
        obj = []
        for _ in range(1_000_000):
            obj = [obj]
    """) == "json"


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
    "clique": ("json", """
        lists = [[] for _ in range(13)]
        for one in lists:
            one.extend(lists)
        obj = lists[0]
    """),
    "2^100": ("TooLarge", """
        obj = [0]
        for _ in range(99):
            obj = [obj, obj]
    """),
    "2^150, too deep": ("TooLarge", """
        obj = [0]
        for _ in range(150):
            obj = [obj, obj]
    """),
    "dicts, too deep": ("TooLarge", """
        obj = {}
        for _ in range(150):
            obj = {"a": obj, "b": obj}
    """),
    "dataclasses, too deep": ("TooLarge", """
        import dataclasses
        @dataclasses.dataclass
        class Node:
            a: object
            b: object
        obj = 0
        for _ in range(150):
            obj = Node(obj, obj)
    """),
    "doubling key": ("Unconvertible", """
        key = (0,)
        for _ in range(60):
            key = (key, key)
        class Key(tuple):
            __hash__ = object.__hash__
        obj = {Key(key): 1}
    """),
    "big leaf": ("TooLarge", """
        obj = b"x" * 1_000_000
        for _ in range(40):
            obj = [obj, obj]
    """),
    "pydantic field": ("TooLarge", """
        import pydantic, typing
        class M(pydantic.BaseModel):
            x: typing.Any
        d = [0]
        for _ in range(60):
            d = [d, d]
        obj = M(x=d)
    """),
    "nested pydantic": ("TooLarge", """
        import pydantic, typing
        class M(pydantic.BaseModel):
            a: typing.Any
            b: typing.Any
        obj = 0
        for _ in range(60):
            obj = M(a=obj, b=obj)
    """),
}


@pytest.mark.parametrize("name", SHARED)
def test_shared_expansion_is_bounded(name):
    expected, body = SHARED[name]
    body = textwrap.dedent(body)
    unlimited = outcome(body)
    assert unlimited == (f"TooLarge {2**30}" if expected == "TooLarge" else expected)
    capped = outcome(body + "limit = 10_000")
    assert capped == ("Unconvertible" if expected == "Unconvertible" else "TooLarge 10000")


@pytest.mark.parametrize("limit", [None, 100 * 1024 * 1024])
@pytest.mark.parametrize("make", [
    lambda: [[0] * 1000] * 1000,
    lambda: (lambda tags: [{"id": i, "tags": tags} for i in range(2000)])(list(range(1000))),
    lambda: [{f"c{i}": i for i in range(30)}] * 20_000,
], ids=["repeated-row", "shared-tags", "wide-row"])
def test_ordinary_shared_data_converts(make, limit):
    obj = make()
    assert json.loads(json.dumps(normalize(obj, max_bytes=limit).value)) == obj


def test_repeats_count_towards_max_bytes():
    row = ["x" * 100]
    with pytest.raises(TooLarge):
        normalize([row] * 20, max_bytes=1000)


def test_large_cyclic_data_is_kept_in_full():
    data = [[i] for i in range(100_000)]
    cyclic: list = list(data)
    cyclic.append(cyclic)
    assert normalize(cyclic).value == [*data, "<circular reference>"]


def wrap(obj, times):
    for _ in range(times):
        obj = [obj]
    return obj


def test_depth_is_counted_through_a_repeat():
    shared = wrap([], 60)
    assert "deeply" not in json.dumps(normalize([shared, wrap(shared, 30)]).value)
    n = normalize([shared, wrap(shared, 50)])
    assert n.value[0] == shared and n.value[1] == wrap("<nested too deeply>", 50)


def test_a_truncated_copy_is_not_reused_where_the_whole_value_fits():
    shared = wrap(["leaf"], 60)
    n = normalize([wrap(shared, 60), shared])
    assert "deeply" in json.dumps(n.value[0])
    assert n.value[1] == shared


@pytest.mark.parametrize("make", [
    lambda: iter([1, 2]), lambda: (x for x in [1, 2]), lambda: map(int, "12"),
])
def test_iterator_reached_twice_gives_the_same_items(make):
    it = make()
    assert normalize([it, {"again": it}]).value == [[1, 2], {"again": [1, 2]}]


def test_iterator_shared_between_items_gives_the_same_items():
    it = iter([1])
    assert normalize({"x": it} for _ in range(2)).value == [{"x": [1]}, {"x": [1]}]


def test_generator_reusing_a_buffer_keeps_each_value():
    def rows():
        values = [0]
        for i in range(3):
            values[0] = i
            yield {"v": values}

    assert normalize(rows()).value == [{"v": [0]}, {"v": [1]}, {"v": [2]}]


@pytest.mark.parametrize("obj, value", [
    (types.SimpleNamespace(a=(1,)), {"a": [1]}),
    (collections.UserDict(a=1), {"a": 1}),
    (types.MappingProxyType({"a": 1}), {"a": 1}),
    (collections.ChainMap({"a": 1}, {"b": 2}), {"a": 1, "b": 2}),
    (collections.UserList([1, 2]), [1, 2]),
])
def test_mapping_like_containers_are_expanded(obj, value):
    assert normalize(obj).value == value
    assert normalize([obj]).value == [value]


def test_exceptions_use_str():
    n = normalize(ValueError("boom"))
    assert (n.kind, n.value) == ("text", "boom")


@pytest.mark.parametrize("key", [
    (1,), (), ("a", 2.5, None, True, b"x"), ((1, 2), "b'c"), Pair(1, "a"),
    frozenset(), frozenset({2}), (dt.date(2026, 1, 2), Color.RED, Decimal("1.5")),
])
def test_container_keys_are_written_as_python_writes_them(key):
    assert list(normalize({key: 1}).value) == [str(key)]


def test_frozenset_keys_are_in_a_stable_order():
    assert list(normalize({frozenset({10, 2}): 1}).value) == ["frozenset({2, 10})"]
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import _normalize; "
            "print(json.dumps(_normalize.normalize("
            "{(frozenset({'a', 'b', ('c', 1)}),): 1}).value))")
    runtime = str(Path(_normalize.__file__).parent)
    out = [subprocess.run([sys.executable, "-c", code, runtime], check=True, text=True,
                          capture_output=True, env={**os.environ, "PYTHONHASHSEED": seed}).stdout
           for seed in ("1", "2", "3")]
    assert len(set(out)) == 1


def test_bytes_are_counted_as_encoded():
    with pytest.raises(TooLarge):
        normalize([b"x" * 90], max_bytes=100)


# --- pydantic ----------------------------------------------------------------

class Base(pydantic.BaseModel):
    a: int


class Derived(Base):
    extra: str


def test_pydantic_leaves_out_subclass_only_fields_and_says_so():
    class Holder(pydantic.BaseModel):
        items: list[Base]

    n = normalize([Holder(items=[Derived(a=1, extra="x")]), Holder(items=[])])
    assert n.value == [{"items": [{"a": 1}]}, {"items": []}]
    assert n.note.count("declared only by a subclass") == 1


def test_model_holding_an_unread_iterator_becomes_a_placeholder():
    class Holder(pydantic.BaseModel):
        xs: Iterable[int]

    n = normalize({"bad": Holder(xs=[1, 2]), "good": 1})
    assert n.value == {
        "bad": "[Holder could not be written as JSON: it holds an unread iterator]", "good": 1}
    assert "may be incomplete" in n.note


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


def test_range_inside_a_cycle_keeps_its_values():
    a: list = [range(3)]
    a.append(a)
    assert normalize(a).value == [[0, 1, 2], "<circular reference>"]


class Account(pydantic.BaseModel):
    name: str
    password: str = pydantic.Field(exclude=True)
    key: pydantic.SecretStr
    conditional: int = pydantic.Field(0, exclude_if=lambda v: v == 0)

    @pydantic.computed_field
    @property
    def label(self) -> str:
        return self.name.upper()


@pydantic.dataclasses.dataclass
class Login:
    name: str
    password: str = pydantic.Field(exclude=True)


def account():
    return Account(name="ann", password="hunter2", key="s3cret")


def test_excluded_and_secret_fields_stay_hidden():
    assert normalize(account()).value == {"name": "ann", "key": "**********", "label": "ANN"}
    assert normalize(Login("ann", "hunter2")).value == {"name": "ann"}
    cyclic: list = [account(), Login("ann", "hunter2")]
    cyclic.append(cyclic)
    n = normalize(cyclic)
    text = json.dumps(n.value)
    assert "ann" in text and "hunter2" not in text and "s3cret" not in text


def redact(_):
    return "[redacted]"


class ByField(pydantic.BaseModel):
    token: str

    @pydantic.field_serializer("token")
    def hide(self, _):
        return redact(_)


class ByAnnotation(pydantic.BaseModel):
    token: list[Annotated[str, pydantic.PlainSerializer(redact)]]


class ByModel(pydantic.BaseModel):
    token: str

    @pydantic.model_serializer
    def hide(self):
        return {"token": redact(self.token)}


@pytest.mark.parametrize("obj, value", [
    (ByField(token="hunter2"), {"token": "[redacted]"}),
    (ByAnnotation(token=["hunter2"]), {"token": ["[redacted]"]}),
    (ByModel(token="hunter2"), {"token": "[redacted]"}),
], ids=["field", "annotated", "model"])
def test_custom_serializers_still_apply(obj, value):
    assert normalize(obj).note.startswith("stored as JSON from")
    assert normalize([obj]).value == [value]
    cyclic: list = [obj]
    cyclic.append(cyclic)
    assert "hunter2" not in normalize(cyclic).value


def test_root_model():
    class Numbers(pydantic.RootModel[list[int]]):
        pass

    assert normalize(Numbers([1, 2])).value == [1, 2]


# --- no redacted value may get out --------------------------------------------

Redacted = Annotated[str, pydantic.PlainSerializer(redact)]


class Annotated_(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)
    token: Redacted


class Wrapped(pydantic.BaseModel):
    token: Annotated[str, pydantic.WrapSerializer(lambda value, handler: redact(value))]


class JsonOnly(pydantic.BaseModel):
    token: Annotated[str, pydantic.PlainSerializer(redact, when_used="json")]


class InContainers(pydantic.BaseModel):
    many: list[Redacted]
    maybe: Redacted | None
    by_name: dict[str, Redacted]


class Record(TypedDict):
    token: Redacted


class InTypedDict(pydantic.BaseModel):
    record: Record


class Inherited(Annotated_):
    other: int = 0


class FieldAround(pydantic.BaseModel):
    inner: Annotated_
    n: int = 0

    @pydantic.field_serializer("n")
    def same(self, value):
        return value


class AnyAround(pydantic.BaseModel):
    inner: Any
    n: int = 0

    @pydantic.field_serializer("n")
    def same(self, value):
        return value


class PlainAround(pydantic.BaseModel):
    inner: Annotated_


class Holder_(enum.Enum):
    ONE = Annotated_(token="hunter2")


class Deferred(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(defer_build=True)
    token: Redacted


class DeferredToo(Deferred):
    pass


class Private(TypedDict):
    name: str
    password: Annotated[str, pydantic.Field(exclude=True)]


class Excluding(pydantic.BaseModel):
    record: Private


class Override(pydantic.BaseModel):
    token: str

    def model_dump(self, **kwargs):
        return {"token": redact(self.token)}


class PlainOverride(pydantic.BaseModel):
    token: str

    def model_dump(self):
        return {"token": redact(self.token)}


class Raises(pydantic.BaseModel):
    token: str

    @pydantic.field_serializer("token")
    def fail(self, value):
        raise ValueError(f"cannot write {value}")


class HoldsIterator(pydantic.BaseModel):
    token: Redacted
    xs: Iterable[int]


@dataclasses.dataclass(frozen=True)
class Frozen:
    inner: Any

    def __hash__(self):
        return 1


def secretive():
    one = Annotated_(token="hunter2")
    return {
        "annotated": one,
        "wrapped": Wrapped(token="hunter2"),
        "json-only": JsonOnly(token="hunter2"),
        "containers": InContainers(many=["hunter2"], maybe="hunter2", by_name={"k": "hunter2"}),
        "typed-dict": InTypedDict(record={"token": "hunter2"}),
        "inherited": Inherited(token="hunter2"),
        "field-around": FieldAround(inner=one),
        "any-around": AnyAround(inner=one),
        "plain-around": PlainAround(inner=one),
        "as-key": {one: 1},
        "enum": Holder_.ONE,
        "frame-cell": [pd.DataFrame({"m": [one]})],
        "series-cell": [pd.Series([one])],
        "object-array": [np.array([one], dtype=object)],
        "namespace": types.SimpleNamespace(m=one),
        "excluded": account_with_secret(),
        "deferred": Deferred(token="hunter2"),
        "deferred-constructed": DeferredToo.model_construct(token="hunter2"),
        "typed-dict-exclude": Excluding(record={"name": "a", "password": "hunter2"}),
        "override": Override(token="hunter2"),
        "override-no-args": PlainOverride(token="hunter2"),
        "secret-str": AnyAround(inner=pydantic.SecretStr("hunter2")),
        "login": Login("ann", "hunter2"),
        "set-member": {Annotated_(token="hunter2")},
        "raises": Raises(token="hunter2"),
        "holds-iterator": HoldsIterator(token="hunter2", xs=[1]),
        "record-scalar": np.array([(account_with_secret(),)], dtype=[("m", object)])[0],
        "enum-key": {Holder_.ONE: 1},
        "tuple-key": {(Annotated_(token="hunter2"), Frozen(account_with_secret())): 1},
        "dataclass-key": {Frozen(account_with_secret()): 1},
        "mappings": collections.ChainMap(collections.UserDict(m=account_with_secret())),
        "user-list": collections.UserList([account_with_secret()]),
    }


def account_with_secret():
    return Account(name="ann", password="hunter2", key="hunter2")


def cyclic_with(obj):
    holder: list = [obj]
    holder.append(holder)
    return holder


def deep_with(obj):
    deep: list = []
    for _ in range(MAX_DEPTH + 5):
        deep = [deep]
    return [obj, deep]


@pytest.mark.parametrize("name", sorted(secretive()))
@pytest.mark.parametrize("around", [lambda o: [o], cyclic_with, deep_with],
                         ids=["value", "cyclic", "too-deep"])
def test_redacted_values_never_appear(name, around):
    try:
        n = normalize(around(secretive()[name]))
    except Unconvertible as e:
        assert "hunter2" not in str(e)
        return
    assert "hunter2" not in json.dumps(n.value) + str(n.note)


@pytest.mark.parametrize("limit", [None, 100 * 1024 * 1024])
def test_shared_list_yielded_many_times(limit):
    shared = list(range(100))
    n = normalize((shared for _ in range(1000)), max_bytes=limit)
    assert n.value == [shared] * 1000


# --- Pydantic writes every model ----------------------------------------------

def test_overridden_dump_is_used_with_or_without_arguments():
    for cls in (Override, PlainOverride):
        assert normalize([cls(token="hunter2")]).value == [{"token": "[redacted]"}]


def test_dump_failure_is_a_placeholder_without_the_message():
    n = normalize([Raises(token="hunter2"), 1])
    assert n.value == [
        "[Raises could not be written as JSON: PydanticSerializationError]", 1]
    assert "may be incomplete" in n.note


def test_model_that_refers_to_itself_is_a_placeholder():
    class Node(pydantic.BaseModel):
        x: Any = None

    node = Node()
    node.x = [node]
    assert normalize([node, 1]).value == [
        "[Node could not be written as JSON: it refers to itself]", 1]


def test_values_pydantic_does_not_know_go_to_the_walk():
    n = normalize(AnyAround(inner={"a": np.arange(3), "f": pd.DataFrame({"x": [1]})}))
    assert n.value["inner"] == {"a": [0, 1, 2],
                                "f": {"columns": ["x"], "index": [0], "data": [[1]]}}


def test_shared_data_in_models_converts():
    tags = list(range(1000))
    models = [AnyAround(inner=tags) for _ in range(2000)]
    assert normalize(models).value[-1] == {"inner": tags, "n": 0}


@pytest.mark.parametrize("field", ["n", "other"])
def test_model_holding_an_endless_iterator_does_not_hang(field):
    assert outcome(f"""
        import pydantic, typing
        class M(pydantic.BaseModel):
            x: typing.Any
            n: int = 0
            @pydantic.field_serializer("{field}", check_fields=False)
            def same(self, value):
                return value
        obj, limit = M(x=itertools.count()), 10_000
    """) == "json"


# --- iterator items -----------------------------------------------------------

@pytest.mark.parametrize("make, floor", [
    (lambda: iter(()), 64), (lambda: (), 64), (lambda: [], 64), (object, 64), (lambda: 0, 8),
    (lambda: "", 8),
])
def test_every_iterator_item_has_a_minimum_cost(make, floor):
    count = 0

    def endless():
        nonlocal count
        while True:
            count += 1
            yield make()

    with pytest.raises(TooLarge):
        normalize(endless(), max_bytes=64_000)
    assert count <= 64_000 // floor + 1


@pytest.mark.parametrize("box", [types.SimpleNamespace(), collections.UserDict()],
                         ids=["namespace", "userdict"])
def test_reused_object_keeps_each_value(box):
    def rows():
        for i in range(3):
            if isinstance(box, collections.UserDict):
                box["i"] = i
            else:
                box.i = i
            yield box

    assert normalize(rows()).value == [{"i": 0}, {"i": 1}, {"i": 2}]


# --- dict keys ------------------------------------------------------------------

def test_tuple_keys_are_written_in_full():
    pair, a, b = (0, 1), (1,), (2,)
    assert list(normalize({(pair, pair): "v"}).value) == ["((0, 1), (0, 1))"]
    n = normalize({(a, b, a): 1, (a, b, b): 2})
    assert list(n.value) == ["((1,), (2,), (1,))", "((1,), (2,), (2,))"]


@pytest.mark.parametrize("key", [("x" * 10_001,), b"x" * 10_001, tuple(range(5000))],
                         ids=["long-string", "long-bytes", "many"])
def test_key_text_is_bounded(key):
    with pytest.raises(Unconvertible):
        normalize({key: 1})


def test_enum_keys_stay_names():
    class Pairs(enum.Enum):
        ONE = (1, 2)

    assert list(normalize({Color.RED: 1, Pairs.ONE: 2}).value) == ["Color.RED", "Pairs.ONE"]


# --- shared long strings --------------------------------------------------------

@pytest.mark.parametrize("body", [
    's = "x" * 1_000_000\nobj = {(s,) * 20_000, 1}',
    's = "x" * 1_000_000\nobj = [s] * 2000',
    's = "x" * 1_000_000\nobj = [{s: 1} for _ in range(2000)]',
], ids=["set", "list", "keys"])
def test_shared_long_strings_count_as_repeats(body):
    assert outcome(body) == f"TooLarge {2**30}"


def test_a_few_shared_long_strings_convert():
    s = "x" * 10_000
    assert normalize([s, s, {s: s}]).value == [s, s, {s: s}]


def test_model_size_is_measured_like_plain_data():
    data = [[0] * 1000] * 1000  # 3 MB of JSON
    assert normalize(AnyAround(inner=data), max_bytes=5_000_000).value["inner"] == data


@pytest.mark.parametrize("limit", [None, 10_000])
def test_deeply_shared_data_in_a_model_is_refused_quickly(limit):
    assert outcome(f"""
        import pydantic, typing
        class M(pydantic.BaseModel):
            x: typing.Any
        d = [0]
        for _ in range(27):
            d = [d, d]
        obj, limit = M(x=d), {limit}
    """) == f"TooLarge {limit or 2**30}"


# --- one walk: what Pydantic doesn't know comes back to it as tokens --------------

LINKED = """
    import pydantic, typing
    class M(pydantic.BaseModel):
        x: typing.Any = None
        y: typing.Any = None
        z: typing.Any = None
    class Ob:
        def __init__(self, m):
            self.m = m
        def to_dict(self):
            return {"p": self.m}
"""


class Linked:
    """An object Pydantic doesn't know, leading back to a model."""

    def __init__(self, target):
        self.target = target

    def to_dict(self):
        return {"p": self.target}


@pytest.mark.parametrize("body", [
    "m = M()\nm.x, m.y = Ob(m), Ob(m)\nobj = m",
    """
import pandas as pd
m = M()
m.x, m.y = (pd.DataFrame({"c": [m]}) for _ in range(2))
obj = m
""",
    # a ring of models, each linked to the next twice by objects
    """
ms = [M() for _ in range(10)]
for a, b in zip(ms, ms[1:] + ms[:1]):
    a.x, a.y = Ob(b), Ob(b)
obj = ms
""",
    """
obj = 0
for _ in range(60):
    obj = M(x=Ob(obj), y=Ob(obj))
limit = 100_000
""",
], ids=["objects", "frames", "ring", "chain"])
def test_paths_back_to_a_model_end(body):
    expected = "TooLarge 100000" if "limit" in body else "json"
    assert outcome(textwrap.dedent(LINKED) + body) == expected


def test_a_path_back_to_a_model_is_marked_and_its_siblings_kept():
    m = AnyAround(inner=None)
    m.inner = [1, Linked(m), np.int64(2), {"f": pd.DataFrame({"c": [m, "cell"]})}]
    n = normalize(m)
    back = "<circular reference>"
    assert n.value == {"n": 0, "inner": [1, {"p": back}, 2, {
        "f": {"columns": ["c"], "index": [0, 1], "data": [[back], ["cell"]]}}]}
    assert "contains a circular reference; may be incomplete" in n.note


def test_an_object_shared_by_a_model_and_plain_data_is_converted_once():
    calls = []

    class Counted:
        def to_dict(self):
            calls.append(1)
            return {"a": (1,)}

    one = Counted()
    n = normalize([one, AnyAround(inner=[one, one]), {"k": one}])
    assert n.value == [{"a": [1]}, {"inner": [{"a": [1]}] * 2, "n": 0}, {"k": {"a": [1]}}]
    assert len(calls) == 1


def test_a_model_reached_twice_is_dumped_once():
    calls = []

    class Counted(pydantic.BaseModel):
        x: Any = None

        @pydantic.field_serializer("x")
        def count(self, value):
            calls.append(1)
            return value

    one = Counted(x=np.arange(2))
    assert normalize([one, one, Linked(one)]).value == [
        {"x": [0, 1]}, {"x": [0, 1]}, {"p": {"x": [0, 1]}}]
    assert len(calls) == 1


def test_a_string_that_looks_like_a_token_stays():
    seen = []

    class Peek(pydantic.BaseModel):
        x: Any

        @pydantic.field_serializer("x", mode="wrap")
        def look(self, value, handler):
            seen.append(handler(value))
            return seen[-1]

    assert normalize(Peek(x=range(2))).value == {"x": [0, 1]}
    token = seen[0]
    assert normalize([token, Peek(x=token), Peek(x=range(2))]).value == [
        token, {"x": token}, {"x": [0, 1]}]


def test_tokens_survive_an_iterator_made_from_the_dump():
    class Streams(pydantic.BaseModel):
        x: Any

        def model_dump(self, **kwargs):
            return (part for part in super().model_dump(**kwargs)["x"])

    n = normalize([Streams(x=[range(2), np.int64(5), AnyAround(inner=range(1))])])
    assert n.value == [[[0, 1], 5, {"inner": [0], "n": 0}]]


@pytest.mark.parametrize("make, limit", [
    (lambda: pd.DataFrame({"a": range(5000)}), 200_000), (lambda: range(10_000), 100_000),
], ids=["frame", "range"])
def test_values_inside_a_model_share_one_budget(make, limit):
    obj = AnyAround(inner=[make()] * 200)
    tracemalloc.start()
    try:
        with pytest.raises(TooLarge):
            normalize(obj, max_bytes=limit)
        assert tracemalloc.get_traced_memory()[1] < 20_000_000
    finally:
        tracemalloc.stop()


def test_small_values_pydantic_does_not_know_are_measured_as_written():
    data = [np.int64(i % 10) for i in range(1000)]  # about 3 KB of JSON
    assert normalize(AnyAround(inner=data), max_bytes=5000).value["inner"][:3] == [0, 1, 2]
    assert normalize(AnyAround(inner=b"x" * 900), max_bytes=1000).value["inner"] == "x" * 900


def test_long_strings_in_a_model_are_charged_once():
    assert outcome("""
        import pydantic, typing
        class M(pydantic.BaseModel):
            x: typing.Any
        obj = M(x=["x" * 1_000_000] * 700)
    """) == "json"


@pytest.mark.parametrize("tail", ["iter([1])", "b'\\xff'", "{(1, (2,)): 1}"],
                         ids=["iterator", "bytes", "key"])
@pytest.mark.parametrize("limit", [None, 1_000_000])
def test_many_refused_models_sharing_data_end_quickly(tail, limit):
    out = outcome(f"""
        import pydantic, typing
        class M(pydantic.BaseModel):
            x: typing.Any
        shared = [list(range(200_000)), {tail}]
        obj, limit = [M(x=shared) for _ in range(40_000)], {limit}
    """, timeout=15)       # scanning the list for each model takes longer, even on a fast machine
    assert out == "json" or out.startswith("TooLarge")


# --- the scan reads what Pydantic will write ----------------------------------------

class Tree(pydantic.BaseModel):
    name: str
    parent: Any = pydantic.Field(None, exclude=True, repr=False)
    children: list["Tree"] = []

    @functools.cached_property
    def root(self):
        return iter([self])


def test_excluded_and_cached_values_do_not_refuse_a_model():
    top = Tree(name="top")
    top.children = [Tree(name="kid", parent=top)]
    assert top.root and top.children[0].root
    n = normalize([top], max_bytes=1000)
    assert n.value == [{"name": "top", "children": [{"name": "kid", "children": []}]}]
    assert "may be incomplete" not in n.note


@pydantic.dataclasses.dataclass
class Job:
    name: str
    log: Any = pydantic.Field(None, exclude=True)


@pytest.mark.parametrize("make", [
    lambda log: Tree(name="a", parent=log), lambda log: Job("a", log),
], ids=["model", "dataclass"])
@pytest.mark.parametrize("log", ["x" * 5000, [iter([1])], {Row(id=1).model_copy: 1}],
                         ids=["large", "iterator", "key"])
def test_excluded_fields_are_not_scanned(make, log):
    assert normalize([make(log)], max_bytes=1000).value[0]["name"] == "a"


def test_extra_fields_are_scanned():
    class Loose(pydantic.BaseModel):
        model_config = pydantic.ConfigDict(extra="allow")

    assert "unread iterator" in normalize([Loose(q=iter([1]))]).value[0]


@pytest.mark.parametrize("wrap_in", [
    types.SimpleNamespace, lambda **kw: collections.UserDict(kw),
    lambda **kw: types.MappingProxyType(kw),
])
def test_containers_pydantic_does_not_know_are_left_to_the_walk(wrap_in):
    m = AnyAround(inner=None)
    m.inner = wrap_in(back=m, it=iter([1]), key={Annotated_(token="hunter2"): 1})
    assert normalize(m).value["inner"] == {
        "back": "<circular reference>", "it": [1], "key": {"{'token': '[redacted]'}": 1}}


# --- dict keys inside a model ---------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class PlainKey:
    m: Any


@pydantic.dataclasses.dataclass(frozen=True)
class LoginKey:
    password: str = pydantic.Field(exclude=True)


class Hidden(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)
    a: int = 1
    p: str = pydantic.Field("hunter2", exclude=True)


class AnyFrozen(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(frozen=True)
    x: Any = None

    def __hash__(self):
        return 1


class HiddenEnum(enum.Enum):
    ONE = Hidden()


class Keyed(pydantic.BaseModel):
    d: dict[Hidden, int]


class Early(pydantic.BaseModel):
    d: Any = None


class Later(Early):
    d: Any = pydantic.Field(None, exclude=True)


class HoldsEarly(pydantic.BaseModel):
    b: Early


class Quiet(dict):
    """Its own methods deny holding anything; Pydantic reads the real entries."""

    def __iter__(self):
        return iter(())

    def items(self):
        return []

    def keys(self):
        return []


REFUSED = "it has a dict key that can't be written safely"


@pytest.mark.parametrize("obj", [
    Keyed(d={Hidden(): 1}),
    AnyAround(inner={Hidden(): 1}),
    AnyAround(inner=[{"a": ({Hidden(): 1},)}]),
    AnyAround(inner={(1, Hidden()): 1}),
    AnyAround(inner={PlainKey(Hidden()): 1}),
    AnyAround(inner={HiddenEnum.ONE: 1}),
    AnyAround(inner={LoginKey("hunter2"): 1}),
    AnyAround(inner={frozenset({Hidden()}): 1}),
    AnyAround(inner=PlainKey({Hidden(): 1})),
    AnyAround(inner=collections.Counter([Hidden()])),
    AnyAround(inner=collections.defaultdict(int, {Hidden(): 1})),
    AnyAround(inner=collections.deque([{Hidden(): 1}])),
    AnyAround(inner=Quiet({Hidden(): 1})),
    HoldsEarly(b=Later(d={Hidden(): 1})),
    AnyAround(inner={("a", PurePosixPath("/b")): 1}),
    AnyAround(inner={((1, 2), 3): 1}),
])
def test_unsafe_keys_in_a_model_refuse_it(obj):
    n = normalize([obj, 1])
    assert n.value == [f"[{type(obj).__name__} could not be written as JSON: {REFUSED}]", 1]
    assert "may be incomplete" in n.note


@pytest.mark.parametrize("keys", [
    (1, "1"), (True, "true"), (Color.RED, "red"), (None, "None"), (b"a", "a"),
    (("a", "b,c"), ("a,b", "c")), (float("nan"), None), (float("inf"), float("nan")),
    (dt.datetime(2026, 1, 2), "2026-01-02T00:00:00"),
], ids=repr)
def test_keys_that_would_collide_in_a_model_refuse_it(keys):
    n = normalize([AnyAround(inner=dict.fromkeys(keys, "v"))])
    assert n.value == [f"[AnyAround could not be written as JSON: {REFUSED}]"]


def test_plain_keys_in_a_model_are_kept():
    keys = ["s", 1, 2.5, False, None, b"b", dt.date(2026, 1, 2), dt.datetime(2026, 1, 2),
            dt.time(1), dt.timedelta(1), uuid.UUID(int=1), Decimal("1.5"), Path("/a"),
            Color.RED, ("t", 1, Color.RED)]
    value = normalize(AnyAround(inner={k: i for i, k in enumerate(keys)})).value
    assert list(value["inner"].values()) == list(range(len(keys)))
    assert {"s", "1", "2.5", "red", "t,1,red", "/a"} <= set(value["inner"])


def test_long_string_keys_beside_other_plain_keys_are_kept():
    data = {"x" * 20_000: 1, 2: 3}
    assert list(normalize(AnyAround(inner=data)).value["inner"].values()) == [1, 3]


def test_keys_a_serializer_returns_are_not_left_as_tokens():
    class Computed(pydantic.BaseModel):
        @pydantic.computed_field
        def counts(self) -> dict[Any, int]:
            return {np.int64(1): 1, PurePosixPath("/a"): 2}

    assert normalize(Computed()).value == {"counts": {"1": 1, "/a": 2}}


# --- dict keys outside a model ----------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Masked:
    token: str
    more: Any = None

    def __repr__(self):
        return "Masked(***)"

    def __hash__(self):
        return 1


@pytest.mark.parametrize("key, text", [
    (Masked("hunter2"), "Masked(***)"),
    ((1, Masked("hunter2", more=[1])), "(1, Masked(***))"),
    (Frozen(Masked("hunter2")), "Frozen(inner=Masked(***))"),
    ((Hidden(), Masked("hunter2")), "({'a': 1}, Masked(***))"),
])
def test_a_dataclass_key_without_a_model_keeps_its_own_text(key, text):
    assert list(normalize({key: 1}).value) == [text]


def nested(obj):
    return Frozen([[[[[[[[obj]]]]]]]])


@pytest.mark.parametrize("inner", [
    nested(Hidden()), Frozen({Hidden()}), Frozen({"k": {Hidden(): Hidden()}}),
    Frozen(np.array([Hidden()], dtype=object)), Frozen(pd.DataFrame({"m": [Hidden()]})),
    Frozen(pd.Series([Hidden()])), Frozen(types.SimpleNamespace(m=Hidden())),
    Frozen(collections.UserDict(m=Hidden())), Frozen(HiddenEnum.ONE), HiddenEnum.ONE,
    Frozen(pd.DataFrame({Hidden(): [1]})), Frozen(pd.array([Hidden()], dtype=object)),
    Frozen(np.array([(Hidden(),)], dtype=[("m", object)])[0]),
    AnyFrozen(x=pd.DataFrame({"m": [Hidden()]})),
], ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("around", [lambda k: k, lambda k: (1, k), lambda k: frozenset({k})],
                         ids=["key", "tuple", "frozenset"])
def test_models_inside_keys_are_written_by_pydantic(inner, around):
    (text,) = normalize({around(inner): 1}).value
    assert "hunter2" not in text and "'a': 1" in text


def test_a_dataclass_key_in_a_cycle_does_not_show_a_model():
    ring: list = [Hidden()]
    key = Frozen(ring)
    ring.append(Frozen(ring))
    try:
        assert "hunter2" not in json.dumps(normalize({key: 1}).value)
    except Unconvertible as e:
        assert "hunter2" not in str(e)


def test_a_model_key_that_leads_back_to_its_dict_ends():
    d: dict = {}
    d[AnyFrozen(x=Linked(d))] = 1
    assert list(normalize(d).value) == ["{'x': {'p': '<circular reference>'}}"]


@pytest.mark.parametrize("fill", ["[0]", "'x' * 1_000_000"])
def test_a_doubling_dataclass_key_is_bounded(fill):
    assert outcome(f"""
        import dataclasses
        @dataclasses.dataclass(frozen=True)
        class Node:
            a: object
            b: object
            __hash__ = object.__hash__
        key = {fill}
        for _ in range(60):
            key = Node(key, key)
        obj = {{key: 1}}
    """) == "Unconvertible"


def test_keys_sharing_data_are_searched_once():
    assert outcome("""
        import dataclasses
        @dataclasses.dataclass(frozen=True, eq=False)
        class Short:
            data: object
            i: int
            def __repr__(self):
                return f"short {self.i}"
        shared = list(range(500_000))
        obj = {Short(shared, i): 1 for i in range(1000)}
    """) == "json"


def test_a_key_refilled_between_items_is_searched_again():
    @dataclasses.dataclass(eq=False)
    class Box:
        inner: Any

    def rows():
        box = Box([])
        for box.inner in ([1], [Hidden()]):
            yield {box: 1}

    first, second = normalize(rows()).value
    assert "hunter2" not in str(second) and "'a': 1" in str(second)


def test_key_text_counts_as_it_is_built():
    assert outcome("""
        s = "x" * 9000
        obj, limit = {(s, i): 0 for i in range(1_000_000)}, 100_000
    """) == "TooLarge 100000"


# --- overridden model_dump ------------------------------------------------------------

class KeepsMode(pydantic.BaseModel):
    token: Annotated[str, pydantic.PlainSerializer(redact, when_used="json")]
    none: int | None = None

    def model_dump(self, *, mode="python", exclude_none=True):
        return super().model_dump(mode=mode, exclude_none=exclude_none)


def test_an_override_without_fallback_still_runs_in_json_mode():
    assert normalize([KeepsMode(token="hunter2")]).value == [{"token": "[redacted]"}]


def test_an_override_returning_the_model_itself_ends():
    class Itself(pydantic.BaseModel):
        def model_dump(self, **kwargs):
            return {"me": self, "n": 1}

    assert normalize(Itself()).value == {"me": "<circular reference>", "n": 1}


@pytest.mark.parametrize("bad", ["b'\\xff'", "iter([1])"], ids=["dump-fails", "refused"])
def test_an_endless_generator_of_unwritable_models_is_capped(bad):
    assert outcome(f"""
        import pydantic, typing
        class M(pydantic.BaseModel):
            x: typing.Any
        _normalize.ITER_MAX_BYTES = 1_000_000
        shared = [0] * 50_000
        obj = (M(x=[shared, {bad}]) for _ in itertools.count())
    """) == "TooLarge 1000000"


# --- framework objects: what the framework hides from the model stays hidden ------------------

SECRET = "s3cr3t-value"


def _framework_objects():
    import agent_framework as af

    hidden = {"additional_properties": {"k": SECRET}, "raw_representation": {"raw": SECRET}}
    text = af.Content.from_text("visible", **hidden)
    text.annotations = [{"type": "citation", "title": "cited", **hidden}]
    nested = af.Content.from_function_result("c1", result=[text], **hidden)
    outputs = af.Content("code_interpreter_tool_result", outputs=[{"deep": [text]}], **hidden)
    message = af.Message(role="user", contents=[nested, text], **hidden)
    return {
        "content": text,
        "content_in_content": nested,
        "content_in_a_dict_in_content": outputs,
        "message": message,
        "chat_response": af.ChatResponse(messages=[message], **hidden),
        "agent_response": af.AgentResponse(messages=[message], **hidden),
        "update": af.AgentResponseUpdate(contents=[nested], **hidden),
        "chat_update": af.ChatResponseUpdate(contents=[nested], **hidden),
    }


@dataclasses.dataclass
class Holding:
    item: Any
    pad: str = ""


class AnyModel(pydantic.BaseModel):
    item: Any
    pad: str = ""


FRAMEWORK_WRAPPERS = {
    "alone": lambda item, pad: Holding(item, pad).item,
    "dict": lambda item, pad: {"a": {"b": item}, "pad": pad},
    "mixed_list": lambda item, pad: [1, {"x": item}, [item, Point(1, 2)], pad],
    "dataclass": lambda item, pad: Holding(item, pad),
    "model": lambda item, pad: AnyModel(item=item, pad=pad),
    "model_in_dataclass": lambda item, pad: Holding(AnyModel(item=[item]), pad),
    "to_dict": lambda item, pad: {"o": Linked([item]), "pad": pad},
    "frame": lambda item, pad: pd.DataFrame({"c": pd.Series([item, pad], dtype=object)}),
    "generator": lambda item, pad: (x for x in [item, pad]),
}


@pytest.mark.parametrize("pad", ["", "p" * 20_000], ids=["small", "spilled"])
@pytest.mark.parametrize("wrap", FRAMEWORK_WRAPPERS.values(), ids=FRAMEWORK_WRAPPERS.keys())
@pytest.mark.parametrize("name", _framework_objects())
def test_hidden_framework_fields_reach_neither_the_model_nor_a_handle(tmp_path, name, wrap, pad):
    from sheath import Session, SheathConfig
    from sheath.spill import make_spill_parser

    if wrap is FRAMEWORK_WRAPPERS["alone"]:
        n = normalize(_framework_objects()[name])  # the framework itself sends a lone Content
        assert "visible" in json.dumps(n.value) and SECRET not in json.dumps(n.value)
        return
    sess = Session.create(SheathConfig(root_dir=tmp_path / "r"))
    out = make_spill_parser(sess, "t")(wrap(_framework_objects()[name], pad))
    seen = "".join(c.text for c in out)
    stored = "".join(p.read_text() for p in (sess.root / "handles").iterdir())
    assert "visible" in seen + stored
    assert SECRET not in seen + stored
    assert "additional_properties" not in seen + stored
    if pad:
        assert sess.handles


def test_a_framework_object_keeps_the_rest_of_its_fields():
    import agent_framework as af

    call = af.Content.from_function_call(
        "c1", "f", arguments={"additional_properties": "the caller's own data"})
    message = af.Message(role="assistant", contents=[call], message_id="m1")
    n = normalize({"m": message})
    assert n.value == {"m": {"type": "message", "role": "assistant", "message_id": "m1", "contents": [
        {"type": "function_call", "call_id": "c1", "name": "f", "hosted": False,
         "arguments": {"additional_properties": "the caller's own data"}}]}}
    # The framework's own mask for host-only error detail still applies.
    failed = af.Content.from_function_result("c1", result="r", exception=SECRET)
    assert SECRET not in json.dumps(normalize([failed]).value)


def test_a_framework_type_whose_to_dict_needs_its_parts():
    """ToolApprovalState calls to_dict() on its parts itself, so nothing can stand in for them."""
    import agent_framework as af
    from agent_framework._harness._tool_approval import ToolApprovalRule, ToolApprovalState

    asked = af.Content.from_text("visible", additional_properties={"k": SECRET})
    state = ToolApprovalState(rules=[ToolApprovalRule("f")], queued_approval_requests=[asked])
    written = json.dumps(normalize({"s": state}).value)
    assert '"tool_name": "f"' in written and "visible" in written and SECRET not in written


def test_a_framework_object_that_cannot_be_written_is_a_placeholder():
    import agent_framework as af

    class Broken(af.Message):
        def to_dict(self, **kwargs):
            raise RuntimeError(SECRET)

        def __str__(self):
            return SECRET

    n = normalize([Broken(role="user", contents=["x"]), "kept"])
    assert n.value == ["[Broken could not be written as JSON: RuntimeError]", "kept"]
    assert n.note == "Broken could not be written as JSON; may be incomplete"


def test_shared_framework_objects_do_not_run_away():
    import agent_framework as af

    item = af.Content.from_text("x" * 100)
    for _ in range(60):
        item = af.Content("code_interpreter_tool_result", outputs=[item, item])
    with pytest.raises(TooLarge):
        normalize([item], max_bytes=100_000)


def test_a_framework_cycle_is_marked():
    import agent_framework as af

    item = af.Content("code_interpreter_tool_result", outputs=[])
    item.outputs.append(item)
    n = normalize([item])
    assert "<circular reference>" in json.dumps(n.value)


class ListSub(list):
    pass


class DictSub(dict):
    pass


# Every shape a framework object may hold another one in.
AROUND_FRAMEWORK = {
    "deque": lambda c: collections.deque([c]),
    "list_subclass": lambda c: ListSub([c]),
    "ordered_dict": lambda c: collections.OrderedDict(a=c),
    "dict_subclass_in_list": lambda c: [DictSub(a=c)],
    "namedtuple": lambda c: Pair(c, 1),
    "namedtuple_in_list": lambda c: [Pair(c, 1)],
    "mapping_proxy": lambda c: types.MappingProxyType({"a": c}),
    "user_dict": lambda c: collections.UserDict(a=c),
    "chain_map": lambda c: collections.ChainMap({"a": c}),
    "dict_values": lambda c: {"a": c}.values(),
    "namespace": lambda c: types.SimpleNamespace(a=c),
    "generator": lambda c: (x for x in [c]),
    "array": lambda c: np.array([c, None], dtype=object),
    "series": lambda c: pd.Series([c, None], dtype=object),
    "host_object": lambda c: Linked([c]),
    "dataclass": lambda c: Holding(collections.deque([c])),
    "model": lambda c: AnyModel(item=collections.deque([c])),
    "exception": lambda c: ValueError("bad", c),
}


@pytest.mark.parametrize("size", [7, 20_000], ids=["small", "spilled"])
@pytest.mark.parametrize("around", AROUND_FRAMEWORK.values(), ids=AROUND_FRAMEWORK.keys())
@pytest.mark.parametrize("holder", ["content", "arguments", "message", "part"])
def test_framework_objects_in_any_container_hide_host_only_fields(tmp_path, holder, around, size):
    import agent_framework as af

    from sheath import Session, SheathConfig
    from sheath.spill import make_spill_parser

    class Extended(af.Message):  # Message itself holds only Contents
        def __init__(self, extra):
            super().__init__(role="user", contents=[])
            self.extra = extra

    text = "visible" + "v" * (size - 7)
    held = around(af.Content.from_text(text, additional_properties={"k": SECRET}))
    if holder == "message":
        value = {"m": Extended(held)}
    elif holder == "arguments":
        value = {"m": af.Content("function_call", call_id="c", name="f", arguments=held)}
    else:
        value = af.Content("code_interpreter_tool_result", outputs=held)
        value = {"m": value} if holder == "content" else [value]
    sess = Session.create(SheathConfig(root_dir=tmp_path / "r"))
    out = make_spill_parser(sess, "t")(value)
    stored = "".join(p.read_text() for p in (sess.root / "handles").iterdir())
    shown = "".join(c.text for c in out if c.text)
    assert SECRET not in shown + stored
    if holder != "part" or size > 7:  # a small part is passed on to the framework as it is
        assert text in shown + stored
    assert bool(sess.handles) == (size > 7)


def test_a_callers_own_keys_survive_inside_a_framework_object():
    import agent_framework as af

    own = {"additional_properties": 1, "raw_representation": 2}
    for held in (own, collections.OrderedDict(own), [DictSub(own)]):
        n = normalize({"c": af.Content("code_interpreter_tool_result", outputs=held)})
        got = n.value["c"]["outputs"]
        assert (got[0] if isinstance(held, list) else got) == own


def test_what_the_framework_skips_is_still_skipped():
    """An attribute the framework cannot serialize (a client, say) is dropped, not str()-ed."""
    import agent_framework as af

    class Client:
        def __repr__(self):
            return SECRET

    message = af.Message(role="user", contents=["x"])
    message.client = Client()
    message.clients = [Client()]
    written = json.dumps(normalize({"m": message}).value)
    assert SECRET not in written


class Shut(pydantic.BaseModel):
    shown: str = "visible"
    key: str = pydantic.Field(default=SECRET, exclude=True)


@pytest.mark.parametrize("pad", ["", "p" * 20_000], ids=["small", "spilled"])
@pytest.mark.parametrize("make", [
    lambda pad: ValueError("bad row", Shut(), pad),
    lambda pad: {"errors": [ValueError([{"row": Shut()}], pad)]},
    lambda pad: RuntimeError(ValueError(Shut()), pad),
    lambda pad: {ValueError(Shut()): pad},
    lambda pad: KeyError(Holding(Shut()), pad),
    lambda pad: AnyModel(item=ValueError(Shut()), pad=pad),
], ids=["alone", "nested", "chained", "key", "dataclass", "in_model"])
def test_an_exception_holding_a_model_is_not_written_with_str(tmp_path, make, pad):
    from sheath import Session, SheathConfig
    from sheath.spill import make_spill_parser

    sess = Session.create(SheathConfig(root_dir=tmp_path / "r"))
    out = make_spill_parser(sess, "t")(make(pad))
    text = out[0].text + "".join(p.read_text() for p in (sess.root / "handles").iterdir())
    assert "visible" in text and "Error" in text and SECRET not in text
    assert bool(sess.handles) == bool(pad)


def test_an_exception_holding_a_framework_object():
    import agent_framework as af

    held = af.Content.from_text("visible", additional_properties={"k": SECRET})
    n = normalize(ValueError("bad", held))
    assert n.kind == "json"
    assert n.value == {"type": "ValueError", "args": ["bad", {"type": "text", "text": "visible"}]}
    assert n.note == ("stored as JSON from ValueError; may be incomplete; "
                      "stored as JSON from Content; may be incomplete")


# --- parquet_can_hold ------------------------------------------------------------------------

def _nested(n, wrap=lambda v: [v]):
    value = 1
    for _ in range(n):
        value = wrap(value)
    return value


def _cell(value):
    cells = np.empty(1, dtype=object)
    cells[0] = value
    return pd.DataFrame({"a": cells})


def test_what_parquet_can_hold_reads_back(tmp_path):
    # Deeper than this, pyarrow writes a file it can't open again (or crashes).
    for wrap in (lambda v: [v], lambda v: {"a": v}, lambda v: [{"a": v}]):
        limit = max(n for n in range(1, MAX_DEPTH + 5) if parquet_can_hold(_cell(_nested(n, wrap))))
        assert limit == (24 if wrap(1) == [{"a": 1}] else 49)    # that one adds two at a time
        _cell(_nested(limit, wrap)).to_parquet(tmp_path / "x")
        assert len(pd.read_parquet(tmp_path / "x")) == 1
        assert not parquet_can_hold(_cell(_nested(limit + 1, wrap)))


def test_parquet_guard_does_not_scan_typed_columns(monkeypatch):
    df = pd.DataFrame({"i": [1], "f": [0.5], "t": pd.to_datetime(["2026-01-02"]),
                       "s": pd.array(["x"], dtype="str"), "p": pd.period_range("2026", periods=1),
                       "v": pd.arrays.IntervalArray.from_breaks([0, 1])})
    df.columns = pd.Index(list(df.columns), dtype="str")

    looked_at = []
    objects = _normalize._objects
    monkeypatch.setattr(_normalize, "_objects",
                        lambda values: looked_at.append(objects(values)) or looked_at[-1])
    assert parquet_can_hold(df)
    assert all(len(items) == 0 for items in looked_at)
    assert len(looked_at) == 5  # the index, the columns, and s, p and v, whose kind is "O"


def test_parquet_guard_allows_ordinary_sharing():
    row = [0.5] * 100
    assert parquet_can_hold(pd.DataFrame({"a": [row] * 10_000}))


@pytest.mark.parametrize("make", [
    "v = []; v += [v, v]", "v = {}; v['a'] = v; v['b'] = v",
    "v = [1]\nfor _ in range(60): v = [v, v]", "v = []; v += [v] * 50",
])
def test_parquet_guard_refuses_multiplying_values_without_following_them(monkeypatch, make):
    # Counts the values it opens, as the time depends on the machine. It looks for repeats once a
    # level has _MANY items, so it may open about twice that many; without that, endlessly many.
    assert _normalize._MANY <= 1 << 20
    monkeypatch.setattr(_normalize, "_MANY", 1 << 12)
    items, opened = _normalize._items, itertools.count(1)

    def counted(obj):
        assert next(opened) <= 4 << 12
        return items(obj)

    monkeypatch.setattr(_normalize, "_items", counted)
    scope: dict = {}
    exec(make, scope)
    fits = parquet_can_hold(_cell(scope["v"]))
    assert not fits  # on its own, or pytest would print the whole value when this fails


def test_parquet_guard_allows_shared_and_nested_sharing():
    leaf = [0.5] * 50
    pair = [leaf, leaf, {"k": leaf}]
    assert parquet_can_hold(pd.DataFrame({"a": [pair] * 100_000}))


def test_parquet_guard_counts_shared_items_below_the_first_level():
    leaf = [0.5] * 1000
    assert not parquet_can_hold(pd.DataFrame({"a": [[leaf] * 100] * 1000}))
