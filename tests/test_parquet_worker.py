"""Parquet files that sandboxed code wrote are opened only by a helper process.

Each hostile file here has killed the process that opened it, or used gigabytes. The tests that
open one therefore run in a process of their own, with a timeout.
"""

import asyncio
import base64
import contextlib
import datetime
import decimal
import errno
import gc
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sheath import Session, SheathConfig, parquet_worker
from sheath.handles import HandleStore, HandleTamperedError
from sheath.nofollow import folder_at
from sheath.parquet_worker import (
    ParquetReaderFailedError,
    ParquetRefusedError,
    ParquetWorker,
    ParquetWorkerUnavailableError,
)

# --- the hostile files ------------------------------------------------------------------------


def _varint(n):
    out = b""
    while n > 127:
        out += bytes([n & 127 | 128])
        n >>= 7
    return out + bytes([n])


def _schema_element(name, children=0, leaf=False):
    """One entry of a Parquet schema in Thrift's compact encoding."""
    out = b"\x15" + _varint(4) if leaf else b""           # type: INT64
    out += bytes([(2 if leaf else 3) << 4 | 5, 2])        # repetition: OPTIONAL
    out += b"\x18" + _varint(len(name)) + name
    return out + (b"\x15" + _varint(children * 2) if children else b"") + b"\0"


def _parquet(meta):
    return b"PAR1" + meta + len(meta).to_bytes(4, "little") + b"PAR1"


def _deep_schema(path, depth):
    elements = (_schema_element(b"s", 1) + _schema_element(b"a", 1) * depth
                + _schema_element(b"v", leaf=True))
    path.write_bytes(_parquet(b"\x15\x02" + b"\x19\xfc" + _varint(depth + 2) + elements
                              + b"\x16\0" + b"\x19\x0c" + b"\0"))        # no rows


def _extension(path, name, storage, value):
    # pyarrow parses this metadata with a recursive JSON parser.
    field = pa.field("a", storage, metadata={"ARROW:extension:name": name,
                                             "ARROW:extension:metadata": "[" * 200_000})
    pq.write_table(pa.table([pa.array([value], storage)], schema=pa.schema([field])), path)


def _patched(path, table, old, new, **options):
    """A Parquet file with ``old`` replaced by ``new`` in its footer, and the length put right."""
    pq.write_table(table, path, store_schema=False, **options)
    data = path.read_bytes()
    split = len(data) - 8 - int.from_bytes(data[-8:-4], "little")
    footer = data[split:-8]
    assert old in footer
    at = footer.rindex(old)
    footer = footer[:at] + new + footer[at + len(old):]
    path.write_bytes(data[:split] + footer + len(footer).to_bytes(4, "little") + b"PAR1")


def _short_statistics(path, groups):
    _patched(path, pa.table({"a": pa.array([1, 2] * groups, pa.int32())}),
             b"\x28\x04\x02\0\0\0", b"\x28\x03\0\0\0", row_group_size=2)


def _histogram(path):
    # In the second row group, which no preview reads: a histogram of definition levels.
    _patched(path, pa.table({"a": [1, 2, None] * 20}), b"\x19\x26\x14\x28", b"\x19\x16\x14",
             row_group_size=30)


def _wrong_type(path):
    # ColumnMetaData for "s": type BYTE_ARRAY (6) becomes BOOLEAN.
    pq.write_table(pa.table({"a": [1, 2], "s": ["x", "y"]}), path, store_schema=False)
    data = bytearray(path.read_bytes())
    data[data.rindex(b"\x15\x0c\x19", 0, data.rindex(b"\x18\x01s")) + 1] = 0
    path.write_bytes(data)


def _expanding(path, n):
    # Under 1 KB: run-length encoding makes one row hold a list of n structs.
    items = pa.StructArray.from_arrays([pa.repeat(pa.scalar(0), n)], ["a"])
    pq.write_table(pa.table({"l": pa.ListArray.from_arrays(pa.array([0, n], pa.int32()), items)}),
                   path)


def _repeated_text(path):
    # One stored value of 1 MB stands for 8000 rows: 8 GB of text.
    text = pa.DictionaryArray.from_arrays(pa.repeat(pa.scalar(0, pa.int32()), 8_000),
                                          pa.array(["x" * 1_000_000]))
    pq.write_table(pa.table({"s": text}), path, store_schema=False)


def _repeated_numbers(path):
    # One-byte numbers, but a null makes pandas use eight bytes for each: 5.6 GB.
    column = pa.concat_arrays([pa.nulls(1, pa.int8()), pa.repeat(pa.scalar(1, pa.int8()),
                                                                 7_000_000)])
    with pq.ParquetWriter(path, pa.schema([("n", pa.int8())])) as writer:
        for _ in range(100):
            writer.write_table(pa.table({"n": column}))


_INTERVAL = pa.struct([("left", pa.int64()), ("right", pa.int64())])


def _pandas_type(path, name, metadata, storage=pa.int64(), value=1, columns=1):
    # Types pandas registers with pyarrow. It parses their metadata in Python.
    fields = [pa.field(f"a{i}", storage, metadata={"ARROW:extension:name": name,
                                                   "ARROW:extension:metadata": metadata})
              for i in range(columns)]
    pq.write_table(pa.table([pa.array([value] * 2, storage)] * columns,
                            schema=pa.schema(fields)), path)


def _pandas_metadata(path, change):
    """A frame with a column "a", whose pandas metadata ``change`` edits or replaces."""
    table = pa.Table.from_pandas(pd.DataFrame({"a": pd.date_range("2026", periods=2, tz="UTC")}))
    metadata = json.loads(table.schema.metadata[b"pandas"])
    metadata = change(metadata) or json.dumps(metadata)
    pq.write_table(table.replace_schema_metadata({"pandas": metadata}), path)


def _column(**fields):
    return lambda metadata: metadata["columns"][0].update(fields)


def _column_index(dtype):
    return lambda metadata: metadata.update(column_indexes=[
        {"name": None, "field_name": None, "pandas_type": dtype, "numpy_type": dtype,
         "metadata": None}])


def _index(descriptor):
    return lambda metadata: metadata.update(index_columns=[descriptor])


def _colliding_index(path):
    # Python hashes all these decimals alike, so building the index is quadratic. The first few
    # rows are harmless. 400 KB held the host for 13 s.
    values = [decimal.Decimal(i + 7) for i in range(5)]
    values += [decimal.Decimal(i * (2**61 - 1)) for i in range(1, 40_000)]
    ones = [1] * len(values)
    column = {"pandas_type": "x", "numpy_type": "object", "metadata": None}
    metadata = {"index_columns": ["a", "b"], "column_indexes": [],
                "columns": [column | {"name": c, "field_name": c} for c in "abc"]}
    table = pa.table({"a": pa.array(values, pa.decimal128(38, 0)), "b": ones, "c": ones})
    pq.write_table(table.replace_schema_metadata({"pandas": json.dumps(metadata)}), path)


def _cast_when_loaded(path):
    # 600 million booleans in a few megabytes, which pandas is told to make eight bytes each.
    column = {"name": "a", "field_name": "a", "pandas_type": "x", "metadata": None,
              "numpy_type": "double[pyarrow]"}
    metadata = {"index_columns": [], "column_indexes": [], "columns": [column]}
    schema = pa.schema([("a", pa.bool_())], metadata={"pandas": json.dumps(metadata)})
    rows = 1 << 26
    table = pa.table([pa.repeat(pa.scalar(True), rows)], schema=schema)
    with pq.ParquetWriter(path, schema) as writer:
        for _ in range(9):
            writer.write_table(table, row_group_size=rows)


def _metadata_in_arrow_schema(path):
    # The pandas metadata is only where Arrow keeps its copy of the schema.
    _pandas_metadata(path, _column(numpy_type="1" * 10**6))
    schema = pq.read_schema(path)
    plain = schema.remove_metadata()
    with pq.ParquetWriter(path, plain, store_schema=False) as writer:
        writer.write_table(pa.table([[None]], schema=plain))
        writer.add_key_value_metadata(
            {"ARROW:schema": base64.b64encode(schema.serialize().to_pybytes())})


def _many_timezones(path):
    column = pa.array([1, 2], pa.timestamp("ns", "UTC"))
    pq.write_table(pa.table({f"c{i}": column for i in range(30_000)}), path)


_written: dict[str, bytes] = {}  # some take seconds to make
_ALL = {"adopt", "reopen", "inspect", "stats", "get"}
# name: (writer, the uses that must be refused; the others may work or be refused)
_HOSTILE = {
    "deep-schema": (lambda p: _deep_schema(p, 1_000), _ALL),
    "deeper-schema": (lambda p: _deep_schema(p, 100_000), _ALL),
    "tensor-metadata": (lambda p: _extension(p, "arrow.fixed_shape_tensor",
                                             pa.list_(pa.int32(), 2), [1, 2]), _ALL),
    "opaque-metadata": (lambda p: _extension(p, "arrow.opaque", pa.int32(), 1), _ALL),
    "short-statistics": (lambda p: _short_statistics(p, 1), {"stats"}),
    "short-statistics-later": (lambda p: _short_statistics(p, 2), {"stats"}),
    "histogram": (_histogram, {"stats"}),
    "wrong-type": (_wrong_type, {"stats"}),
    "expanding": (lambda p: _expanding(p, 10_000_000), set()),
    "expanding-more": (lambda p: _expanding(p, 100_000_000), {"get"}),
    "repeated-text": (_repeated_text, {"get"}),
    "repeated-numbers": (_repeated_numbers, {"get"}),
    "period-digits": (lambda p: _pandas_type(p, "pandas.period",
                                             '{"freq":"' + "1" * 20_000 + '"}'), {"get"}),
    "many-periods": (lambda p: _pandas_type(p, "pandas.period", '{"freq":"' + "1" * 900 + '"}',
                                            columns=500), {"get"}),
    "period-depth": (lambda p: _pandas_type(p, "pandas.period", "[" * 300_000), {"get"}),
    "interval-subtype": (lambda p: _pandas_type(
        p, "pandas.interval", '{"subtype":"' + "1" * 20_000 + '","closed":"left"}', _INTERVAL,
        {"left": 1, "right": 2}), set()),             # pandas 3.1 reads it, quickly
    "interval-depth": (lambda p: _pandas_type(p, "pandas.interval", "[" * 300_000, _INTERVAL,
                                              {"left": 1, "right": 2}), {"get"}),
    "timezone": (lambda p: _pandas_metadata(p, _column(metadata={"timezone": "x" * 10**6})),
                 {"get"}),
    "dtype-digits": (lambda p: _pandas_metadata(p, _column(numpy_type="1" * 10**6)), {"get"}),
    "dtype-period": (lambda p: _pandas_metadata(
        p, _column(numpy_type="period[" + "1" * 30_000 + "]")), {"get"}),
    "dtype-interval": (lambda p: _pandas_metadata(p, _column(numpy_type="interval[" * 20_000)),
                       {"get"}),
    "column-index-dtype": (lambda p: _pandas_metadata(p, _column_index("1" * 10**6)), {"get"}),
    "column-index-timezone": (lambda p: _pandas_metadata(p, _column_index("datetimetz")),
                              {"get"}),
    "range-index": (lambda p: _pandas_metadata(p, _index(
        {"kind": "range", "name": None, "start": 0, "stop": "9" * 20_000, "step": 1})), {"get"}),
    "index-of-lists": (lambda p: _pandas_metadata(p, _index([["a"]])), {"get"}),
    "metadata-depth": (lambda p: _pandas_metadata(p, lambda m: "[" * 300_000), {"get"}),
    "colliding-index": (_colliding_index, {"get"}),
    "cast-when-loaded": (_cast_when_loaded, {"get"}),
    "metadata-in-arrow-schema": (_metadata_in_arrow_schema, {"get"}),
    "many-timezones": (_many_timezones, set()),
    "attributes-list": (lambda p: pq.write_table(pa.table({"a": [1]}).replace_schema_metadata(
        {"PANDAS_ATTRS": "[1]"}), p), {"get"}),
    "attributes-depth": (lambda p: pq.write_table(pa.table({"a": [1]}).replace_schema_metadata(
        {"PANDAS_ATTRS": "[" * 300_000}), p), {"get"}),
    "endless-structs": (lambda p: p.write_bytes(_parquet(b"\x1c" * 100_000)), _ALL),
    "missing-items": (lambda p: p.write_bytes(_parquet(b"\x19\xfc" + _varint(2**40))), _ALL),
    "empty": (lambda p: p.write_bytes(b""), _ALL),
}

# Refused after 10 s by any other use, so these are only tried with two.
_SLOW = {"period-digits", "dtype-digits", "dtype-period", "dtype-interval",
         "column-index-dtype", "metadata-in-arrow-schema"}

_USE = """
import json, os, resource, shutil, sys, time
from pathlib import Path
from sheath import Session, SheathConfig, parquet_worker
from sheath.handles import Handle, HandleStore
from sheath.parquet_worker import ParquetRefusedError
from sheath.tools.inspect import inspect_handle
use = sys.argv[1]
os.makedirs("handles"), os.makedirs(".sheath")
if use == "adopt":
    store = HandleStore(".")
    try:
        store.adopt_file(id="x", kind="dataframe", src=Path("p"), source="s")
        refused = False
    except ValueError as e:
        refused = str(e)
        assert os.listdir("handles") == [], os.listdir("handles")
else:
    os.rename("p", "handles/x.parquet")
    record = dict(id="x", kind="dataframe", path="handles/x.parquet", source="s")
    if use == "reopen":
        Path(".sheath/manifest.json").write_text(json.dumps({"x": record}))
    session = Session.create(SheathConfig(root_dir=".", allow_importable_root=True))
    store = session.store
    if use == "reopen":
        refused = "x" not in store.manifest()
    else:
        store._handles["x"] = Handle(**record, bytes=1, preview="")
        if use == "get":
            load = parquet_worker.load
            def timed(file):
                start = time.monotonic()
                try:
                    return load(file)
                finally:
                    took.append(time.monotonic() - start)
            parquet_worker.load, took = timed, []
            try:
                store.get("x")
                refused = False
            except ParquetRefusedError as e:
                refused = str(e)
            parquet_worker.load = load
            assert bool(took) != bool(refused), (took, refused)   # nothing fails only here
            assert sum(took) < 10, took                # 5 s in the worker, and some leeway
        else:
            out = inspect_handle(session, "x", rows=100, stats=use == "stats")
            json.dumps(out)
            refused = out.get("error", False)
# Whatever happened, the next file works.
ok = store.adopt_file(id="ok", kind="dataframe", src=Path("ok"), source="s")
assert ok.n_rows == 2 and len(store.get("ok")) == 2
if sys.platform == "darwin":
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 20
else:   # there, ru_maxrss counts what the process that started this one ever used
    status = Path("/proc/self/status").read_text()
    peak = int(status.split("VmHWM:")[1].split()[0]) >> 10
print(json.dumps({"refused": refused, "mb": peak}))
"""


def _run(tmp_path, code, *args, timeout=60, **kwargs):
    proc = subprocess.run([sys.executable, "-W", "ignore", "-c", textwrap.dedent(code), *args],
                          cwd=tmp_path, capture_output=True, text=True, timeout=timeout, **kwargs)
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-1500:])
    return proc.stdout


@pytest.mark.parametrize("name, use", [
    (name, use) for name in _HOSTILE for use in ("adopt", "reopen", "inspect", "stats", "get")
    if name not in _SLOW or use in ("adopt", "get")])
def test_hostile_file_never_harms_the_host(tmp_path, name, use):
    write, must_refuse = _HOSTILE[name]
    if name not in _written:
        write(tmp_path / "p")
        _written[name] = (tmp_path / "p").read_bytes()
    (tmp_path / "p").write_bytes(_written[name])
    pq.write_table(pa.table({"a": [1, 2]}), tmp_path / "ok")
    out = json.loads(_run(tmp_path, _USE, use))
    assert out["refused"] or use not in must_refuse, out
    assert out["mb"] < (4600 if use == "get" and not out["refused"] else 600), out


def test_hostile_file_from_a_script_does_not_stop_the_run(tmp_path):
    out = _run(tmp_path, """
        import os
        from sheath import Session, SheathConfig
        session = Session.create(SheathConfig(root_dir=os.getcwd(), allow_importable_root=True))
        res = session.sandbox.run_code('''
        import json, os, pyarrow as pa, pyarrow.parquet as pq
        run = os.environ["SHEATH_RUN_DIR"]
        t = pa.list_(pa.int32(), 2)
        f = pa.field("a", t, metadata={"ARROW:extension:name": "arrow.fixed_shape_tensor",
                                       "ARROW:extension:metadata": "[" * 200000})
        pq.write_table(pa.table([pa.array([[1, 2]], t)], schema=pa.schema([f])), run + "/p")
        with open(run + "/new_handles.jsonl", "w") as out:
            out.write(json.dumps({"id": "bad", "kind": "dataframe", "file": "p"}) + "\\\\n")
        save("good", __import__("pandas").DataFrame({"a": [1]}))
        '''.replace("\\n        ", "\\n"))
        print(res.new_handles, res.error)
    """)
    assert out.startswith("['good'] sheath: 1 handle record(s) rejected") and "bad (" in out


# --- ordinary files ---------------------------------------------------------------------------

@pytest.fixture
def worker():
    w = ParquetWorker()
    yield w
    w.close()


def _check(w, path):
    with path.open("rb") as file:
        w.check(path, file)


@pytest.fixture
def ok(tmp_path):
    pd.DataFrame({"a": [1, 2]}).to_parquet(tmp_path / "ok")
    return tmp_path / "ok"


def _pid(w):
    return w._running[0].pid


def _gone(pid, seconds=10):
    """Whether the process has exited and been reaped."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def test_worker_describes_as_the_host_does(tmp_path, worker):
    frames = [pd.DataFrame({"a": range(50), "s": ["é"] * 50}), pd.DataFrame(),
              pd.DataFrame({"l": [[1, 2]] * 1000, "d": [{"k": 1}] * 1000}),
              pd.DataFrame({"t": pd.date_range("2026", periods=3),
                            "c": pd.Categorical(["a", "b", "a"])}),
              pd.DataFrame({f"c{i}": [i] for i in range(300)})]
    for i, df in enumerate(frames):
        df.to_parquet(tmp_path / f"{i}")
        assert worker.describe(tmp_path / f"{i}") == parquet_worker.describe(tmp_path / f"{i}")


@pytest.mark.parametrize("wrap", [lambda v: [v], lambda v: {"k": v}])
def test_deepest_allowed_nesting_fits_the_workers_small_stack(tmp_path, worker, wrap):
    path = tmp_path / "p"
    for depth in (95, 49):
        value = 1
        for _ in range(depth):
            value = wrap(value)
        pd.DataFrame({"a": [value]}).to_parquet(path)
        try:
            pq.read_schema(path)
            break
        except OSError:                     # pyarrow 27 opens no list this deep
            assert depth == 95
    assert worker.describe(path)["n_rows"] == 1
    assert worker.inspect(path, 5, True)["head"]
    _check(worker, path)


def test_short_lists_still_have_a_preview(tmp_path, worker):
    path = tmp_path / "p"
    pd.DataFrame({"a": [[1, 2, 3]] * 500_000}).to_parquet(path)
    assert worker.describe(path)["preview"].startswith("a\n[1 2 3]\n")
    assert worker.inspect(path, 2, False)["head"] == [{"a": [1, 2, 3]}] * 2


def test_a_row_of_many_items_has_no_preview(tmp_path, worker):
    _expanding(tmp_path / "p", 2_000_000)
    described = worker.describe(tmp_path / "p")
    assert "preview omitted: first 1 rows hold" in described["preview"]
    assert described["n_rows"] == 1 and described["schema"] == {"l": "object"}
    out = worker.inspect(tmp_path / "p", 5, True)
    assert out["head"] == [] and "list items" in out["head_omitted"] and out["stats"]


def test_widest_frame_save_keeps_as_parquet_is_accepted(tmp_path, worker):
    # As wide as the footer limit on writing allows, or nearly.
    from sheath.runtime._normalize import PARQUET_MAX_FOOTER_BYTES, parquet_fits
    names = [f"gene_{i:06d}" for i in range(30_000)]
    path = tmp_path / "p"
    pd.DataFrame([[0.5] * len(names)] * 3, columns=names).to_parquet(path)
    footer = int.from_bytes(path.read_bytes()[-8:-4], "little")
    assert parquet_fits(path) and footer > PARQUET_MAX_FOOTER_BYTES * 0.6
    assert worker.describe(path)["n_cols"] == len(names)
    assert worker.inspect(path, 100, True)["stats"]
    _check(worker, path)


def test_two_hundred_handles_take_only_seconds(tmp_path):
    session = Session.create(SheathConfig(root_dir=tmp_path))
    start = time.monotonic()
    res = session.sandbox.run_code("import pandas as pd\nfor i in range(200):\n"
                                   "    save(f'x{i}', pd.DataFrame({'a': [i]}))\n")
    assert len(res.new_handles) == 200 and res.error is None
    assert time.monotonic() - start < 20       # a process for each would take 40 s or more
    session.store.close()


# --- loading a whole file ---------------------------------------------------------------------

def test_large_frame_round_trips(tmp_path):
    # 400 MB of numbers in memory, and what pandas needs to load them is more than the worker
    # may use. In a process of its own, so that the memory is given back.
    out = _run(tmp_path, """
        import numpy as np, pandas as pd
        from sheath.handles import HandleStore
        store = HandleStore(".")
        df = pd.DataFrame(np.arange(50_000_000.0).reshape(-1, 10)).rename(columns=str)
        assert df.memory_usage().sum() >= 400_000_000
        h = store.put(df, source="s")
        assert h.kind == "dataframe"
        print(store.get(h.id).equals(df))
    """)
    assert out == "True\n"


def _arrow(values, kind):
    return pd.array(values, pd.ArrowDtype(kind))


def _geo_field():
    # Coordinate systems are described in the type's metadata, at some length.
    return pa.field("g", pa.binary(), metadata={
        "ARROW:extension:name": "geoarrow.wkb",
        "ARROW:extension:metadata": json.dumps({"crs": {"members": ["WGS 84"] * 1000}})})


_ORDINARY = {
    "wide": pd.DataFrame({f"c{i}": range(5000) for i in range(400)}),
    "nulls": pd.DataFrame({"a": [1, None] * 5000, "b": [True, None] * 5000, "c": [b"x"] * 10_000}),
    "paths": pd.DataFrame({"a.b": [1], "a": [{"b": 2}]}),                 # the same path twice
    "index": pd.DataFrame({"a": [1, 2]}, index=pd.MultiIndex.from_tuples([(1, "x"), (2, "y")])),
    "no-rows": pd.DataFrame({"a": []}),
    "nothing": pd.DataFrame(),
    "column-levels": pd.DataFrame([[1, 2]], columns=pd.MultiIndex.from_product([["a"], [1, 2]])),
    "long-names": pd.DataFrame({"n" * 20_000: [1]}, index=pd.Index([5], name="i" * 20_000)),
    "category": pd.Categorical(["x", "y"] * 50_000),
    "interval": pd.arrays.IntervalArray.from_breaks(range(100_001)),
    "period": pd.period_range("2026", periods=100_000, freq="s"),
    "timezone": pd.date_range("2026", periods=100_000, freq="s", tz="America/New_York"),
    "Int64": pd.array([1, None] * 50_000, "Int64"),
    "Float32": pd.array([1.5, None] * 50_000, "Float32"),
    "boolean": pd.array([True, None] * 50_000, "boolean"),
    "string": pd.array(["some text"] * 100_000, "string"),
    "arrow-date": _arrow([datetime.date(2026, 1, 1)] * 100_000, pa.date32()),
    "arrow-binary": _arrow([b"abc"] * 100_000, pa.binary()),
}


@pytest.mark.parametrize("name", _ORDINARY)
def test_ordinary_frames_come_back_equal(tmp_path, name):
    df = _ORDINARY[name]
    store = HandleStore(tmp_path)
    if not isinstance(df, pd.DataFrame):
        # pandas itself changes the type of some indexes on the way.
        h = store.put(pd.DataFrame({"n": 1}, index=pd.Index(df)), source="s")
        pd.testing.assert_frame_equal(store.get(h.id), pd.read_parquet(tmp_path / h.path))
        df = pd.DataFrame({"x": df, "n": 1})
    h = store.put(df, source="s")
    assert h.kind == "dataframe"
    pd.testing.assert_frame_equal(store.get(h.id), df)
    store.close()


def test_nested_values_and_attributes_come_back(tmp_path):
    df = pd.DataFrame({"l": [[1, 2]] * 3000, "d": [{"k": [1], "m": {"n": "x"}}] * 3000})
    df.attrs = {"from": "a test"}
    store = HandleStore(tmp_path)
    loaded = store.get(store.put(df, source="s").id)
    store.close()
    assert loaded["l"].map(list).tolist() == df["l"].tolist() and loaded.attrs == df.attrs
    assert loaded["d"][2999]["m"] == {"n": "x"}


def _adopted(tmp_path, table):
    pq.write_table(table, tmp_path / "p")
    store = HandleStore(tmp_path / "r")
    store.adopt_file(id="x", kind="dataframe", src=tmp_path / "p", source="s")
    return store


def test_geo_columns_with_long_metadata_load(tmp_path):
    store = _adopted(tmp_path, pa.table([pa.array([b"point"] * 3)], schema=pa.schema([_geo_field()])))
    assert store.get("x")["g"].tolist() == [b"point"] * 3
    store.close()


def _requests(monkeypatch):
    seen = []
    exchange = parquet_worker._exchange
    monkeypatch.setattr(parquet_worker, "_exchange",
                        lambda proc, request: (seen.append(request | {"pid": proc.pid}),
                                               exchange(proc, request))[1])
    return seen


def test_only_a_whole_read_may_take_more(tmp_path, ok, worker, monkeypatch):
    seen = _requests(monkeypatch)
    worker.describe(ok)
    worker.inspect(ok, 1, True)
    _check(worker, ok)
    monkeypatch.setattr(parquet_worker, "LOAD_BYTES_PER_SECOND", 1000)
    larger = tmp_path / "larger"
    pd.DataFrame({"a": np.random.default_rng(0).random(2500)}).to_parquet(larger)
    _check(worker, larger)
    monkeypatch.setattr(parquet_worker, "LOAD_BYTES_PER_SECOND", 1)
    _check(worker, ok)
    assert [r["memory"] >> 30 for r in seen] == [1, 1, 4, 4, 4]
    assert [r["seconds"] for r in seen] == [10, 10, 5, 5 + larger.stat().st_size // 1000, 60]


def test_holes_in_a_file_buy_no_time(tmp_path, ok, worker, monkeypatch):
    data, sparse = ok.read_bytes(), tmp_path / "sparse"
    split = len(data) - 8 - int.from_bytes(data[-8:-4], "little")
    with sparse.open("wb") as f:
        f.write(data[:split])
        f.seek(3_000_000_000)
        f.write(data[split:])                                       # the footer
    if sparse.stat().st_blocks * 512 > 1_000_000_000:
        pytest.skip("this filesystem has no sparse files")
    seen = _requests(monkeypatch)
    _check(worker, sparse)
    assert seen[0]["seconds"] == 5


def test_every_whole_read_gets_a_process_of_its_own(ok, worker, monkeypatch):
    # An earlier file can leave the answers to slow questions in the caches of pandas.
    seen = _requests(monkeypatch)
    worker.describe(ok)
    _check(worker, ok)
    _check(worker, ok)
    worker.describe(ok)
    assert len({r["pid"] for r in seen}) == 4
    assert all(_gone(r["pid"], 0) for r in seen[:3])


def test_the_check_uses_the_settings_of_the_host(tmp_path, worker, monkeypatch):
    # Six million texts take 60 MB, or 400 MB as Python objects.
    path = tmp_path / "p"
    pq.write_table(pa.table({"s": pa.array(range(10**9, 10**9 + 6_000_000)).cast(pa.string())}),
                   path, compression="none", use_dictionary=False)
    monkeypatch.setattr(parquet_worker, "MAX_LOAD_BYTES", 500_000_000)
    seen = _requests(monkeypatch)
    with pd.option_context("future.infer_string", True):
        _check(worker, path)
    with pd.option_context("future.infer_string", False):
        with pytest.raises(ParquetRefusedError, match="MiB of memory"):
            _check(worker, path)
    assert seen[0]["threads"] == [pa.cpu_count(), pa.io_thread_count()]


def test_the_check_reads_a_deprecated_setting_without_a_warning(ok, worker, monkeypatch):
    # As pandas 3 does for "future.infer_string".
    real = pd.get_option

    def get_option(name):
        warnings.warn(f"{name} is deprecated", DeprecationWarning, stacklevel=2)
        return real(name)

    monkeypatch.setattr(pd, "get_option", get_option)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        _check(worker, ok)


def test_the_engine_is_always_pyarrow(tmp_path):
    store = HandleStore(tmp_path)
    h = store.put(pd.DataFrame({"a": [1]}), source="s")
    with pd.option_context("io.parquet.engine", "fastparquet"):
        assert len(store.get(h.id)) == 1
    store.close()


def test_arrow_opens_the_file_itself(tmp_path, ok, monkeypatch):
    # Arrow's threads can let go of a Python file after the frame is returned. If the program was
    # exiting by then, it never ended: about one run in four of a script like _USE, which is too
    # random to test. So this pins the cause.
    given = []
    read = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet",
                        lambda file, **kwargs: (given.append(file), read(file, **kwargs))[1])
    with ok.open("rb") as file:
        assert parquet_worker.load(file)["a"].tolist() == [1, 2]
    assert [isinstance(file, pa.NativeFile) for file in given] == [True]


def test_load_reads_the_open_file_wherever_its_path_leads(tmp_path):
    path = tmp_path / "p"
    df = pd.DataFrame({"a": np.arange(200_000.0), "s": "x"})
    df.to_parquet(path)
    path.chmod(0o400)
    with path.open("rb") as file:
        file.seek(0, os.SEEK_END)
        pd.testing.assert_frame_equal(parquet_worker.load(file), df)
        pd.DataFrame({"other": [1]}).to_parquet(tmp_path / "new")
        (tmp_path / "new").replace(path)                 # the open file has no name any more
        frames = []
        threads = [threading.Thread(target=lambda: frames.extend(
            parquet_worker.load(file) for _ in range(5))) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert len(frames) == 20 and all(frame.equals(df) for frame in frames)


def test_load_leaves_no_descriptor_open(ok):
    def count():
        return len(os.listdir("/dev/fd"))

    with ok.open("rb") as file:
        parquet_worker.load(file)
        before = count()
        for _ in range(50):
            parquet_worker.load(file)
        deadline = time.monotonic() + 10          # Arrow's threads close them, a little later
        while count() > before and time.monotonic() < deadline:
            time.sleep(0.02)
        assert count() <= before


def test_get_fails_clearly_where_an_open_file_cannot_be_opened_again(tmp_path, monkeypatch):
    store = HandleStore(tmp_path)
    h = store.put(pd.DataFrame({"a": [1]}), source="s")
    monkeypatch.setattr(pa, "OSFile", lambda path: open("/nonexistent" + path, "rb"))
    with pytest.raises(ParquetRefusedError, match="'h1'.*No such file.*/dev/fd/.*run_python"):
        store.get(h.id)
    store.close()


class _HostType(pa.ExtensionType):
    def __init__(self):
        super().__init__(pa.binary(), "geoarrow.wkb")

    def __arrow_ext_serialize__(self):
        return b""

    @classmethod
    def __arrow_ext_deserialize__(cls, storage, metadata):
        if not metadata:
            raise ValueError("no metadata")
        return cls()


@pytest.mark.parametrize("wrap", [
    lambda f: (f, b"x"), lambda f: (pa.field("a", pa.struct([f])), {"g": b"x"}),
    lambda f: (pa.field("a", pa.list_(f)), [b"x"]),
], ids=["column", "struct", "list"])
def test_a_type_only_the_host_has_registered_is_refused(tmp_path, wrap):
    # Loading it would run code here that the worker did not.
    field, value = wrap(_geo_field())
    store = _adopted(tmp_path, pa.table([pa.array([value], field.type)], schema=pa.schema([field])))
    pa.register_extension_type(_HostType())
    try:
        with pytest.raises(ParquetRefusedError, match="'geoarrow.wkb'.*registered.*run_python"):
            store.get("x")
    finally:
        pa.unregister_extension_type("geoarrow.wkb")
    assert len(store.get("x")) == 1
    store.close()


@pytest.mark.parametrize("change", ["edited", "replaced"])
def test_a_file_that_changes_after_the_check_is_not_loaded(tmp_path, monkeypatch, change):
    store = _adopted(tmp_path, pa.table({"a": np.random.default_rng(0).random(100_000)}))
    path = tmp_path / "r" / "handles" / "x.parquet"
    exchange = parquet_worker._exchange

    def then_change(proc, request):
        reply = exchange(proc, request)
        before = path.stat()
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 1                        # where the digest doesn't look
        if change == "replaced":
            path.rename(tmp_path / "old")
            (tmp_path / "old").unlink()
        with path.open("r+b" if change == "edited" else "wb") as f:
            f.write(data)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        return reply

    monkeypatch.setattr(parquet_worker, "_exchange", then_change)
    monkeypatch.setattr(parquet_worker, "load", None)
    with pytest.raises(ParquetRefusedError, match="changed while it was being read"):
        store.get("x")
    store.close()


def test_get_verifies_the_digest_again_after_the_check(tmp_path, monkeypatch):
    store = HandleStore(tmp_path)
    h = store.put(pd.DataFrame({"a": [1]}), source="s")
    monkeypatch.setattr(ParquetWorker, "check",
                        lambda self, path, file: path.write_bytes(b"other"))
    monkeypatch.setattr(parquet_worker, "load", None)
    with pytest.raises(HandleTamperedError):
        store.get(h.id)


def test_get_of_a_frame_that_is_too_large_suggests_run_python(tmp_path):
    _expanding(tmp_path / "p", 100_000_000)
    store = HandleStore(tmp_path / "r")
    store.adopt_file(id="x", kind="dataframe", src=tmp_path / "p", source="s")
    with pytest.raises(ParquetRefusedError, match="'x'.*(MiB of memory|took more).*run_python"):
        store.get("x")
    store.close()


# --- opening a store again --------------------------------------------------------------------

def test_reopening_has_a_time_budget(tmp_path, monkeypatch, caplog):
    from sheath import handles

    store = HandleStore(tmp_path)
    for i in range(5):
        store.put(pd.DataFrame({"a": [i]}), source="s")
    text = store.put("hello", source="s")
    clock = [0.0]
    describe = ParquetWorker.describe

    def slow(self, path):
        clock[0] += 12
        return describe(self, path)

    with monkeypatch.context() as m:
        m.setattr(handles.time, "monotonic", lambda: clock[0])
        m.setattr(ParquetWorker, "describe", slow)
        again = HandleStore(tmp_path)
    assert list(again.manifest()) == ["h1", "h2", "h3", text.id]      # 12, 24, 36 s, then no more
    (record,) = caplog.records
    assert "2 handle(s)" in record.message and "30 s" in record.message
    with pytest.raises(KeyError):
        again.get("h4")
    assert again.put("more", source="s").id == "h7"
    later = HandleStore(tmp_path)
    assert len(later.manifest()) == 7 and later.get("h5")["a"].tolist() == [4]


# --- the process ------------------------------------------------------------------------------

def test_one_process_serves_many_requests(ok, worker):
    worker.describe(ok)
    pid = _pid(worker)
    worker.inspect(ok, 1, False)
    assert _pid(worker) == pid


def test_a_process_that_died_while_idle_is_replaced(ok, worker):
    worker.describe(ok)
    pid = _pid(worker)
    os.kill(pid, signal.SIGKILL)
    assert worker.describe(ok)["n_rows"] == 2
    assert _pid(worker) != pid and _gone(pid)


def test_a_file_gets_one_more_try_after_a_used_process_dies(tmp_path, ok, worker):
    # An earlier file may have damaged that process, which says nothing of this one.
    worker.describe(ok)
    pid = _pid(worker)
    os.kill(pid, signal.SIGSTOP)
    threading.Timer(0.3, os.kill, (pid, signal.SIGKILL)).start()
    assert worker.describe(ok)["n_rows"] == 2
    assert _gone(pid)


def test_a_new_process_killed_during_a_request_refuses_only_that_file(tmp_path, ok, worker,
                                                                      monkeypatch):
    receive, pids = parquet_worker._receive, []

    def kill_first(proc, seconds, memory):
        if pids:
            os.kill(proc.pid, signal.SIGKILL)  # the request has just been sent
        reply = receive(proc, seconds, memory)
        pids.append(proc.pid)                  # it is ready
        return reply

    monkeypatch.setattr(parquet_worker, "_receive", kill_first)
    _expanding(tmp_path / "slow", 15_000_000)
    with pytest.raises(ParquetRefusedError, match="crashed the Parquet reader"):
        worker.describe(tmp_path / "slow")
    monkeypatch.undo()
    assert _gone(pids[0]) and worker.describe(ok)["n_rows"] == 2


def test_a_hanging_process_is_stopped(ok, worker, monkeypatch):
    worker.describe(ok)
    pid = _pid(worker)
    os.kill(pid, signal.SIGSTOP)
    monkeypatch.setattr(parquet_worker, "MAX_SECONDS", 0.5)
    start = time.monotonic()
    with pytest.raises(ParquetRefusedError, match="took more than 0.5 s"):
        worker.describe(ok)
    assert time.monotonic() - start < 8 and _gone(pid)      # the usual limit is 10 s
    monkeypatch.undo()
    assert worker.describe(ok)["n_rows"] == 2


def test_close_ends_a_request_in_progress(ok, worker):
    worker.describe(ok)
    os.kill(_pid(worker), signal.SIGSTOP)
    threading.Timer(0.3, worker.close).start()
    start = time.monotonic()
    with pytest.raises(ParquetRefusedError):
        worker.describe(ok)
    assert time.monotonic() - start < 8                      # as above


def test_process_is_stopped_on_close_and_a_later_request_starts_another(ok, worker):
    worker.describe(ok)
    pid = _pid(worker)
    worker.close()
    worker.close()
    assert _gone(pid, 0.1)
    assert worker.describe(ok)["n_rows"] == 2


def test_process_is_stopped_with_its_owner(ok):
    w = ParquetWorker()
    w.describe(ok)
    pid = _pid(w)
    del w
    gc.collect()
    assert _gone(pid, 1)


def test_process_is_stopped_when_unused(ok, worker, monkeypatch):
    monkeypatch.setattr(parquet_worker, "_IDLE_SECONDS", 0.3)
    worker.describe(ok)
    pid = _pid(worker)
    assert _gone(pid, 5)
    assert worker.describe(ok)["n_rows"] == 2


@pytest.mark.parametrize("how", ["pass", "os._exit(0)", "os.kill(os.getpid(), 9)"])
def test_process_does_not_outlive_the_host(tmp_path, ok, how):
    proc = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
        import os
        from sheath.parquet_worker import ParquetWorker
        w = ParquetWorker()
        w.describe({str(ok)!r})
        print(w._running[0].pid, flush=True)
        {how}
    """)], capture_output=True, text=True, timeout=60)
    assert _gone(int(proc.stdout), 10)


def test_closing_a_session_stops_its_process(tmp_path):
    for close in ("aclose", "cleanup"):
        session = Session.create(SheathConfig(root_dir=tmp_path / close))
        h = session.store.put(pd.DataFrame({"a": [1]}), source="s")
        session.store.inspect_dataframe(h.id, 1, False)
        pid = _pid(session.store._parquet)
        done = getattr(session, close)()
        if done is not None:
            asyncio.run(done)
        assert _gone(pid, 0.1)


def test_process_gets_nothing_from_the_hosts_environment(tmp_path, ok, monkeypatch):
    evil = tmp_path / "evil"
    evil.mkdir()
    for name in ("pyarrow", "pandas", "json", "sitecustomize", "usercustomize"):
        (evil / f"{name}.py").write_text(f"open({str(evil / 'ran')!r}, 'w')")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setenv("PYTHONPATH", str(evil))
    monkeypatch.setenv("PYTHONUSERBASE", str(evil))
    monkeypatch.chdir(evil)
    started = []
    popen = subprocess.Popen

    def spy(argv, **kwargs):
        started.append((argv, kwargs))
        return popen(argv, **kwargs)

    monkeypatch.setattr(parquet_worker.subprocess, "Popen", spy)
    w = ParquetWorker()
    assert w.describe(ok)["n_rows"] == 2
    w.close()
    ((argv, kwargs),) = started
    assert argv[:2] == [sys.executable, "-I"] and kwargs["cwd"] == "/"
    assert set(kwargs["env"]) == {"PATH", "ARROW_DEFAULT_MEMORY_POOL", "OMP_NUM_THREADS",
                                  "OPENBLAS_NUM_THREADS"}
    assert not (evil / "ran").exists()


def test_sessions_and_threads_do_not_disturb_each_other(tmp_path, ok):
    _deep_schema(tmp_path / "bad", 100_000)
    workers = [ParquetWorker() for _ in range(3)]
    problems = []

    def use(w, n):
        try:
            for i in range(10):
                if (i + n) % 4 == 0:
                    with pytest.raises(ParquetRefusedError):
                        w.describe(tmp_path / "bad")
                assert w.describe(ok)["n_rows"] == 2
        except BaseException as e:  # noqa: BLE001 - reported below
            problems.append(e)

    threads = [threading.Thread(target=use, args=(w, n)) for w in workers for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    for w in workers:
        w.close()
    assert problems == [] and not any(t.is_alive() for t in threads)


# --- a reader that misbehaves -----------------------------------------------------------------

_READY = "import json, sys\nprint('{\"ready\": true}', flush=True)\n"


def _fake(tmp_path, monkeypatch, body):
    script = tmp_path / "fake" / "fake.py"      # apart from any workspace in tmp_path
    script.parent.mkdir(exist_ok=True)
    script.write_text(body)
    monkeypatch.setattr(parquet_worker, "__file__", str(script))


@pytest.mark.parametrize("reply, reason", [
    ("print('[' * 100000)", "malformed answer"),
    ("print('not json')", "malformed answer"),
    ("print('[]')", "malformed answer"),
    ("print('{\"id\": \"0\", \"n_rows\": 1}')", "malformed answer"),      # for no request made
    ("sys.stdout.write('x' * 50_000_000)", "answer is too large"),
    ("sys.exit()", "crashed"),
    ("x = bytearray(b'1' * 600_000_000); input()", "MiB of memory"),
])
def test_unusable_reply_is_refused(tmp_path, ok, worker, monkeypatch, reply, reason):
    monkeypatch.setattr(parquet_worker, "MAX_MEMORY_BYTES", 300_000_000)
    _fake(tmp_path, monkeypatch, _READY + f"input()\n{reply}\nsys.stdout.flush()\ninput()\n")
    with pytest.raises(ParquetRefusedError, match=reason):
        worker.describe(ok)
    assert worker._running == []


_GOOD = {"preview": "a\n1\n", "schema": {"a": "int64"}, "n_rows": 1, "n_cols": 1}


@pytest.mark.parametrize("change", [
    {"preview": 1}, {"preview": "x" * 1000}, {"preview": None}, {"schema": []},
    {"schema": {"a": 1}}, {"schema": {"a" * 200: "x"}}, {"schema": {"a": "x" * 200}},
    {"schema": {str(i): "x" for i in range(201)}}, {"n_rows": -1}, {"n_rows": True},
    {"n_rows": 1.5}, {"n_rows": "1"}, {"n_rows": 1 << 64}, {"n_cols": None},
])
def test_description_of_the_wrong_shape_is_refused(ok, worker, monkeypatch, change):
    monkeypatch.setattr(worker, "_ask", lambda request: _GOOD | change)
    with pytest.raises(ParquetRefusedError, match="malformed"):
        worker.describe(ok)


_COLUMN = {"min": 1, "max": 2, "null_count": 0}


@pytest.mark.parametrize("change", [
    {"head": {}}, {"head": [1]}, {"head": [{}] * 3}, {"head": [{"a": "x" * 20_001}]},
    {"head_omitted": 5}, {"stats": None}, {"stats": {"a": 1}},
    {"stats": {"a": _COLUMN | {"min": []}}}, {"stats": {"a": _COLUMN | {"max": "x" * 201}}},
    {"stats": {"a": _COLUMN | {"null_count": -1}}}, {"stats": {"a": _COLUMN | {"min": 10**50}}},
])
def test_rows_and_statistics_of_the_wrong_shape_are_refused(ok, worker, monkeypatch, change):
    good = {"head": [{"a": 1}], "stats": {"a": _COLUMN}}
    monkeypatch.setattr(worker, "_ask", lambda request: good)
    assert worker.inspect(ok, 2, True) == good
    monkeypatch.setattr(worker, "_ask", lambda request: good | change)
    with pytest.raises(ParquetRefusedError, match="malformed"):
        worker.inspect(ok, 2, True)


def test_text_from_the_reader_is_cleaned(tmp_path, ok, worker, monkeypatch):
    monkeypatch.setattr(worker, "_ask", lambda request: _GOOD | {"preview": "a\ud800"})
    assert worker.describe(ok)["preview"] == "a?"
    monkeypatch.undo()
    _fake(tmp_path, monkeypatch, _READY + "r = json.loads(input())\n"
          "print(json.dumps({'id': r['id'], 'error': 'bad\\n\\x1b[31m' + 'x' * 5000}), flush=True)\n"
          "input()\n")
    with pytest.raises(ParquetRefusedError) as e:
        worker.describe(ok)
    assert str(e.value).startswith("bad??[31mx") and len(str(e.value)) <= 200


def test_error_shows_no_path(tmp_path, worker):
    (tmp_path / "bad").write_bytes(b"x" * 100)
    for use in (worker.describe, lambda path: _check(worker, path)):
        with pytest.raises(ParquetRefusedError) as e:
            use(tmp_path / "bad")
        assert str(tmp_path) not in str(e.value)


# --- no reader at all -------------------------------------------------------------------------

@pytest.mark.parametrize("cause", ["no-python", "no-pyarrow", "exits"])
def test_without_a_reader_files_are_refused_not_opened_here(tmp_path, ok, monkeypatch, cause):
    root = tmp_path / "r"
    store = HandleStore(root)
    kept = store.put(pd.DataFrame({"a": [1]}), source="s")
    text = store.put("hello", source="s")
    with monkeypatch.context() as m:
        if cause == "no-python":
            m.setattr(sys, "executable", "/nonexistent/python")
        else:
            _fake(tmp_path, m, "" if cause == "exits" else
                  "print('{\"error\": \"ModuleNotFoundError: No module named pyarrow\"}')")
        m.setattr(pq, "ParquetFile", None)
        m.setattr(pd, "read_parquet", None)
        with pytest.raises(ParquetWorkerUnavailableError, match="could not start"):
            store.get(kept.id)
        with pytest.raises(ValueError, match="could not start"):
            store.adopt_file(id="x", kind="dataframe", src=ok, source="s")
        # A store opened meanwhile lacks the handle, but does not forget it.
        again = HandleStore(root)
        assert list(again.manifest()) == [text.id]
        assert again.put("more", source="s").id == "h3"
    later = HandleStore(root)
    assert sorted(later.manifest()) == [kept.id, text.id, "h3"]
    assert len(later.get(kept.id)) == 1


# --- the same code in both processes ----------------------------------------------------------

_STATE = """
import json, sys
import pyarrow.parquet as pq
schema = pq.read_schema("types")
print(json.dumps([[repr(type(f.type)) for f in schema],
                  [str(t) for t in schema.empty_table().to_pandas().dtypes],
                  sorted(m for m in sys.modules if m.split(".")[0] in ("pandas", "pyarrow"))]))
"""


def test_worker_and_host_know_the_same_types(tmp_path):
    # pandas registers extension types only once it reads or writes a file.
    fields = [("pandas.period", pa.int64(), '{"freq":"D"}'),
              ("pandas.interval", _INTERVAL, '{"subtype":"int64","closed":"left"}'),
              ("arrow.uuid", pa.binary(16), ""), ("arrow.json", pa.string(), ""),
              ("arrow.bool8", pa.int8(), ""), ("arrow.py_extension_type", pa.int8(), ""),
              ("arrow.fixed_shape_tensor", pa.list_(pa.int32(), 2), '{"shape":[2]}'),
              ("someone.elses", pa.int8(), "")]
    schema = pa.schema([pa.field(name, kind, metadata={"ARROW:extension:name": name,
                                                       "ARROW:extension:metadata": metadata})
                        for name, kind, metadata in fields])
    pq.write_table(schema.empty_table(), tmp_path / "types")
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "p")
    host = json.loads(_run(tmp_path, "import pandas as pd\npd.read_parquet('p')" + _STATE))
    worker = json.loads(_run(
        tmp_path, "from sheath import parquet_worker\nparquet_worker._prepare()" + _STATE))
    assert worker[:2] == host[:2]
    assert "ArrowPeriodType" in host[0][0] and host[1][0] == "period[D]"
    assert not set(host[2]) - set(worker[2])


def test_worker_describes_pandas_types_by_name(tmp_path, worker):
    df = pd.DataFrame({"p": pd.period_range("2026", periods=2, freq="D"),
                       "i": pd.interval_range(0, 2)})
    df.to_parquet(tmp_path / "p")
    assert worker.describe(tmp_path / "p")["schema"] == {
        "p": "period[D]", "i": "interval[int64, right]"}


def test_get_raises_a_readable_error_whatever_the_host_hits(tmp_path, monkeypatch):
    store = HandleStore(tmp_path)
    h = store.put(pd.DataFrame({"a": [1]}), source="s")

    def boom(path):
        raise RecursionError("too deep")

    monkeypatch.setattr(parquet_worker, "load", boom)
    with pytest.raises(ParquetRefusedError, match="'h1'.*too deep.*run_python"):
        store.get(h.id)
    store.close()


# --- nothing that save() reported is lost without a word --------------------------------------

@pytest.mark.parametrize("failure", ["_TooSlow", "_Broken"])
def test_reopening_keeps_a_handle_the_reader_failed_on(tmp_path, monkeypatch, caplog, failure):
    store = HandleStore(tmp_path)
    for i in range(4):
        store.put(pd.DataFrame({"a": [i]}), source="s")
    (tmp_path / "handles" / "h3.parquet").write_bytes(b"not a table")
    exchange = parquet_worker._exchange

    def fail(proc, request):
        if "h2" in request["path"]:
            raise getattr(parquet_worker, failure)("no luck")
        return exchange(proc, request)

    with monkeypatch.context() as m:
        m.setattr(parquet_worker, "_exchange", fail)
        again = HandleStore(tmp_path)
    assert list(again.manifest()) == ["h1", "h4"]
    (record,) = caplog.records
    assert "1 handle(s)" in record.message and "no luck" in record.message
    again.put("more", source="s")
    # h2 is back, and h3, whose content was refused, is gone.
    assert sorted(HandleStore(tmp_path).manifest()) == ["h1", "h2", "h4", "h5"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read everything")
@pytest.mark.parametrize("value", [pd.DataFrame({"a": [1]}), "text"], ids=["frame", "text"])
def test_reopening_keeps_a_handle_that_cannot_be_opened_now(tmp_path, caplog, value):
    store = HandleStore(tmp_path)
    kept, other = store.put(value, source="s"), store.put({"k": 1}, source="s")
    store.close()
    (tmp_path / kept.path).chmod(0)
    again = HandleStore(tmp_path)
    assert list(again.manifest()) == [other.id]
    assert "1 handle(s)" in caplog.text and "Permission denied" in caplog.text
    assert again.put("more", source="s").id == "h3"
    again.close()
    (tmp_path / kept.path).chmod(0o644)
    assert sorted(HandleStore(tmp_path).manifest()) == ["h1", "h2", "h3"]


def test_starting_the_reader_is_tried_twice(tmp_path, ok, worker, monkeypatch):
    real, marker = parquet_worker.__file__, tmp_path / "tried"
    _fake(tmp_path, monkeypatch, f"""
import os, runpy, sys
if not os.path.exists({str(marker)!r}):
    open({str(marker)!r}, "w").close()
    sys.exit(1)
runpy.run_path({real!r}, run_name="__main__")
""")
    assert worker.describe(ok)["n_rows"] == 2


def test_run_says_when_a_saved_file_could_not_be_checked(tmp_path, monkeypatch):
    session = Session.create(SheathConfig(root_dir=tmp_path / "r"))
    _fake(tmp_path, monkeypatch, "")
    res = session.sandbox.run_code("import pandas as pd\nsave('x', pd.DataFrame({'a': [1]}))\n")
    assert res.new_handles == []
    assert "x (the file could not be checked and was not kept: " in res.error


def test_process_exits_after_a_failed_conversion_when_the_host_is_killed(tmp_path):
    # Arrow's thread pool can wait for ever when the interpreter shuts down after one.
    _HOSTILE["column-index-timezone"][0](tmp_path / "p")
    pids = [int(_run(tmp_path, """
        import os
        from sheath.parquet_worker import ParquetWorker
        w = ParquetWorker()
        try:
            w._ask({"op": "load", "path": os.path.abspath("p"), "threads": [2, 2], "options": {}})
        except ValueError:
            pass
        print(w._running[0].pid, flush=True)
        os._exit(0)
    """)) for _ in range(6)]
    try:
        assert all(_gone(pid, 5) for pid in pids)
    finally:
        for pid in pids:
            if not _gone(pid, 0):
                os.kill(pid, signal.SIGKILL)


# --- starting the reader ----------------------------------------------------------------------

_PLANT = "with open({0!r}, 'a') as f: f.write(__name__ + ' ')\n__version__ = '99'\n"


def _plant(folder, marker):
    """What a script can do to its workspace: make it a package that leaves a mark when run."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "__init__.py").write_text(_PLANT.format(str(marker)))


def _use(store, tmp_path):
    """Make the reader import all it ever will, and check that it works."""
    pd.DataFrame({"a": [1, 2]}).to_parquet(tmp_path / "p")
    h = store.adopt_file(id="x", kind="dataframe", src=tmp_path / "p", source="s")
    assert store.get(h.id)["a"].tolist() == [1, 2]
    assert store.inspect_dataframe(h.id, 1, True)["head"] == [{"a": 1}]
    store.close()


# pandas looks for the first two, which need not be installed; a conversation id names the folder.
@pytest.mark.parametrize("name", ["numexpr", "bottleneck"])
@pytest.mark.parametrize("where", ["own workspace", "sibling", "second root"])
def test_reader_never_runs_what_a_script_planted(tmp_path, monkeypatch, name, where):
    ran, base, other = tmp_path / "ran", tmp_path / "base", tmp_path / "other"
    _plant((other if where == "second root" else base) / name, ran)
    # As `python -m app` does with the current directory.
    monkeypatch.setattr(sys, "path", [str(base), str(other), *sys.path])
    _use(HandleStore(base / (name if where == "own workspace" else "mine")), tmp_path)
    assert not ran.exists()


def test_reader_ignores_folders_the_interpreter_adds_itself(tmp_path):
    # An app installed in editable mode has its folder in a .pth file, which -I reads too.
    base, venv = tmp_path / "app", tmp_path / "venv"
    _plant(base / "numexpr", tmp_path / "ran")
    subprocess.run([os.path.realpath(sys.executable), "-m", "venv", "--without-pip", str(venv)],
                   check=True, timeout=60)
    (site,) = venv.glob("lib/python*/site-packages")
    packages = [p for p in sys.path if os.path.isabs(p) and "site-packages" in p]
    (site / "app.pth").write_text("\n".join(
        [*packages, str(Path(parquet_worker.__file__).parents[1]), str(base)]))
    out = subprocess.run([str(venv / "bin" / "python"), "-c", _ROUND_TRIP], timeout=60,
                         cwd=tmp_path, env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert out.stdout.splitlines() == ["[1, 2] [{'a': 1}]", "1"], out.stderr
    # The host's own pandas finds the planted folder, as it was there first. The reader does not.
    assert (tmp_path / "ran").read_text().split() == ["numexpr"]


@pytest.mark.parametrize("name", ["pandas", "numexpr"])
def test_host_loads_its_packages_before_a_script_can_plant_one(tmp_path, name):
    out = _run(tmp_path, f"""
        import sys
        from pathlib import Path
        base = Path("base").resolve()
        base.mkdir()
        sys.path.insert(0, str(base))
        from sheath import Session, SheathConfig
        session = Session.create(SheathConfig(root_dir=base / {name!r}))
        (session.root / "__init__.py").write_text({_PLANT.format(str(tmp_path / "ran"))!r})
        import pandas as pd
        h = session.store.put(pd.DataFrame({{"a": [1]}}), source="s")
        print(session.store.get(h.id).shape)
        session.store.close()
    """)
    assert out == "(1, 1)\n" and not (tmp_path / "ran").exists()


_ROUND_TRIP = textwrap.dedent("""
    import sys, pandas as pd
    from pathlib import Path
    from sheath.handles import HandleStore
    store = HandleStore(Path("w").resolve())
    h = store.put(pd.DataFrame({"a": [1, 2]}), source="s")
    print(store.get(h.id)["a"].tolist(), store.inspect_dataframe(h.id, 1, False)["head"])
    pd.DataFrame({"a": [1]}).to_parquet("p")
    print(store.adopt_file(id="q", kind="dataframe", src=Path("p"), source="s").n_rows)
    store.close()
""")


@pytest.mark.parametrize("layout", ["one folder", "two folders"])
def test_reader_starts_where_packages_come_from_pythonpath_only(tmp_path, layout):
    # A Python without packages of its own, as with a user site or a folder of vendored packages.
    packages = [p for p in sys.path if os.path.isabs(p) and "site-packages" in p]
    if layout == "two folders":
        apart = tmp_path / "apart"
        apart.mkdir()
        (apart / "pandas").symlink_to(Path(pd.__file__).parent)
        packages.insert(0, str(apart))
    out = subprocess.run([os.path.realpath(sys.executable), "-c", _ROUND_TRIP], timeout=60,
                         capture_output=True, text=True, cwd=tmp_path, env={
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": os.pathsep.join([str(Path(parquet_worker.__file__).parents[1]), *packages])})
    assert out.stdout.splitlines() == ["[1, 2] [{'a': 1}]", "1"], out.stderr


def test_reader_imports_the_hosts_copies_and_nothing_else(tmp_path, ok, monkeypatch):
    # A package the host has loaded, but that reading Parquet does not need, is not passed on.
    started, popen = [], subprocess.Popen
    monkeypatch.setattr(parquet_worker.subprocess, "Popen",
                        lambda argv, **kwargs: started.append(argv) or popen(argv, **kwargs))
    w = ParquetWorker()
    w.describe(ok)
    w.close()
    (argv,) = started
    given = dict(arg.split("=", 1) for arg in argv[argv.index(parquet_worker.__file__) + 1:])
    assert {"pandas", "pyarrow", "numpy", "dateutil"} <= set(given)
    assert ("six" in given) == ("six" in sys.modules)      # dateutil 4 does without it
    assert set(given) <= set(parquet_worker._PACKAGES)
    for name, file in given.items():
        assert os.path.samefile(file, sys.modules[name].__file__)
    assert argv[1:3] == ["-I", "-S"]


@pytest.mark.parametrize("place", ["above", "same", "below", "libraries", "other case"])
def test_reader_does_not_start_from_packages_a_script_could_change(tmp_path, monkeypatch, caplog,
                                                                   place):
    site = tmp_path / "Site"
    (site / "pandas" / "sub").mkdir(parents=True)
    (site / "pandas.libs").mkdir()
    (site / "pandas" / "__init__.py").write_text("")
    root = {"above": site, "same": site / "pandas", "below": site / "pandas" / "sub",
            "libraries": site / "pandas.libs", "other case": tmp_path / "sITE"}[place]
    if not root.exists():
        pytest.skip("case-sensitive filesystem")
    w = ParquetWorker(root)
    (tmp_path / "link").symlink_to(site)
    module = type(sys)("pandas")
    module.__file__ = str(tmp_path / "link" / "pandas" / "__init__.py")
    monkeypatch.setitem(sys.modules, "pandas", module)
    monkeypatch.setattr(parquet_worker.subprocess, "Popen", None)     # it is not even tried
    for _ in range(2):
        with pytest.raises(ParquetWorkerUnavailableError, match="pandas") as e:
            w.describe(tmp_path / "p")
        assert str(tmp_path) not in str(e.value)     # the model may see it
    (record,) = [r for r in caplog.records if r.name == "sheath.parquet_worker"]
    assert "root_dir" in record.getMessage()


def test_a_reader_that_cannot_start_is_logged_once(tmp_path, ok, monkeypatch, caplog):
    _fake(tmp_path, monkeypatch, """
import json
print(json.dumps({"error": "ModuleNotFoundError: No module named 'pandas'"}))
""")
    w = ParquetWorker()
    for _ in range(3):
        with pytest.raises(ParquetWorkerUnavailableError):
            w.describe(ok)
    (record,) = [r for r in caplog.records if r.name == "sheath.parquet_worker"]
    assert record.levelname == "WARNING" and "No module named 'pandas'" in record.getMessage()


def test_interrupt_while_the_reader_starts_stops_it(ok, worker, monkeypatch):
    pids = []

    def interrupted(proc, seconds, memory):
        pids.append(proc.pid)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(parquet_worker, "_receive", interrupted)
        with pytest.raises(KeyboardInterrupt):
            worker.describe(ok)
    assert len(pids) == 1 and worker._running == [] and _gone(pids[0], 0)
    assert worker.describe(ok)["n_rows"] == 2


@pytest.mark.parametrize("name, root", [
    ("sheath", Path(parquet_worker.__file__).parents[1]), ("Python", Path(os.__file__).parent)])
def test_reader_does_not_start_if_a_script_could_change_its_own_code(ok, name, root):
    with pytest.raises(ParquetWorkerUnavailableError, match=f"can change the installed {name};"):
        ParquetWorker(root).describe(ok)


@pytest.fixture
def workspace(tmp_path):
    folder = tmp_path / "workspace"
    folder.mkdir()
    return folder


def _refuses(workspace, name, monkeypatch):
    """The reader refuses ``workspace``, because of ``name``, before it starts a process."""
    monkeypatch.setattr(parquet_worker.subprocess, "Popen", None)
    with pytest.raises(ParquetWorkerUnavailableError) as e:
        ParquetWorker(workspace).describe(workspace / "p")
    assert f"scripts in the workspace can change the installed {name};" in str(e.value)
    assert str(workspace) not in str(e.value)     # the model may see it


def test_a_workspace_with_the_python_program_is_refused(workspace, monkeypatch):
    program = workspace / "bin" / "python"
    program.parent.mkdir()
    program.write_text("")
    monkeypatch.setattr(sys, "executable", str(program))
    _refuses(workspace, "Python", monkeypatch)


@pytest.mark.parametrize("hop", ["program", "its folder", "relative"])
def test_a_workspace_with_a_link_on_the_way_to_python_is_refused(tmp_path, workspace, monkeypatch,
                                                                 hop):
    # Neither the program's first name nor its real place is in the workspace.
    real = Path(os.path.realpath(sys.executable))
    program = tmp_path / "python"
    if hop == "its folder":
        (workspace / "bin").symlink_to(real.parent)
        (tmp_path / "bin").symlink_to(workspace / "bin")
        program = tmp_path / "bin" / real.name
    else:
        (workspace / "python").symlink_to(real)
        program.symlink_to("workspace/python" if hop == "relative" else workspace / "python")
    monkeypatch.setattr(sys, "executable", str(program))
    _refuses(workspace, "Python", monkeypatch)


def test_a_workspace_with_pythons_real_location_is_refused(tmp_path, workspace, monkeypatch):
    (workspace / "python").write_text("")
    (tmp_path / "python").symlink_to(workspace / "python")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    _refuses(workspace, "Python", monkeypatch)


def test_a_workspace_beside_python_is_accepted(tmp_path, ok, monkeypatch):
    folder = tmp_path / "bin"
    (folder / "workspace").mkdir(parents=True)
    (folder / "python").symlink_to(sys.executable)
    monkeypatch.setattr(sys, "executable", str(folder / "python"))
    w = ParquetWorker(folder / "workspace")
    assert w.describe(ok)["n_rows"] == 2
    w.close()


def test_links_to_python_that_go_round_do_not_hang_the_check(tmp_path, workspace, monkeypatch):
    (tmp_path / "a").symlink_to("b")
    (tmp_path / "b").symlink_to("a")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "a"))
    with pytest.raises(ParquetWorkerUnavailableError, match="could not start"):
        ParquetWorker(workspace).describe(workspace / "p")


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """A folder that the host seems to have loaded pandas from."""
    folder = tmp_path / "site" / "pandas"
    (folder / "sub").mkdir(parents=True)
    (tmp_path / "site" / "pandas.libs").mkdir()
    for name in ("__init__.py", "sub/part.py", "../pandas.libs/lib.so"):
        (folder / name).write_text("")
    module = type(sys)("pandas")
    module.__file__ = str(folder / "__init__.py")
    monkeypatch.setitem(sys.modules, "pandas", module)
    return folder


@pytest.mark.parametrize("file", ["__init__.py", "sub/part.py", "../pandas.libs/lib.so"])
def test_a_hard_link_to_a_package_file_is_refused(workspace, stand_in, monkeypatch, file):
    parquet_worker._package_files(workspace)     # accepted, and the package's files are known
    (workspace / "deep" / "er").mkdir(parents=True)
    os.link(stand_in / file, workspace / "deep" / "er" / "x")
    _refuses(workspace, "pandas", monkeypatch)


def test_a_hard_link_to_the_readers_own_script_is_refused(tmp_path, workspace, monkeypatch):
    _fake(tmp_path, monkeypatch, "")
    os.link(tmp_path / "fake" / "fake.py", workspace / "x")
    _refuses(workspace, "sheath", monkeypatch)


def test_a_hard_link_to_the_python_program_is_refused(tmp_path, workspace, monkeypatch):
    (tmp_path / "real").write_text("")
    (tmp_path / "python").symlink_to("real")
    os.link(tmp_path / "real", workspace / "x")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    _refuses(workspace, "Python", monkeypatch)


def test_a_package_whose_files_are_links_into_the_workspace_is_refused(workspace, stand_in,
                                                                       monkeypatch):
    # As an installer can leave it, with its cache of packages in the workspace.
    (workspace / "part.py").write_text("")
    (stand_in / "linked.py").symlink_to(workspace / "part.py")
    _refuses(workspace, "pandas", monkeypatch)


def test_hard_linked_packages_elsewhere_are_accepted(tmp_path, workspace, stand_in):
    # Installers link packages to a cache of theirs, and a workspace may hold links of its own.
    os.link(stand_in / "sub" / "part.py", tmp_path / "cache")
    (workspace / "one").write_text("")
    os.link(workspace / "one", workspace / "two")
    (workspace / "site").symlink_to(stand_in.parent)      # leads nowhere in the sandbox
    assert parquet_worker._package_files(workspace)


def test_a_workspace_that_cannot_be_searched_is_refused(workspace, monkeypatch, caplog):
    # A script could hide a hard link there.
    monkeypatch.setattr(parquet_worker.subprocess, "Popen", None)
    closed = workspace / "closed"
    closed.mkdir()
    closed.chmod(0)
    try:
        if os.access(closed, os.R_OK):
            pytest.skip("this user may list any folder")
        with pytest.raises(ParquetWorkerUnavailableError, match="could not be searched") as e:
            ParquetWorker(workspace).describe(workspace / "p")
        assert "closed" not in str(e.value)     # the model may see it
        (record,) = [r for r in caplog.records if r.name == "sheath.parquet_worker"]
        assert str(closed) in record.getMessage()
    finally:
        closed.chmod(0o700)


@pytest.mark.parametrize("then", ["same worker", "other worker", "other spelling"])
def test_a_script_cannot_hide_that_it_changed_a_package(tmp_path, workspace, stand_in, monkeypatch,
                                                        then):
    link = workspace / "x"
    os.link(stand_in / "sub" / "part.py", link)
    w = ParquetWorker(workspace)       # must not raise: the session may never need the reader
    link.write_text("evil = True")
    link.unlink()
    if then == "other worker":
        w = ParquetWorker(workspace)
    elif then == "other spelling":
        (tmp_path / "spelling").symlink_to(workspace)
        w = ParquetWorker(tmp_path / "spelling")
    monkeypatch.setattr(parquet_worker.subprocess, "Popen", None)
    for _ in range(2):
        with pytest.raises(ParquetWorkerUnavailableError, match="can change the installed pandas;"):
            w.describe(tmp_path / "p")


def test_a_link_found_when_the_reader_starts_is_remembered_too(workspace, stand_in, monkeypatch):
    w = ParquetWorker(workspace)
    os.link(stand_in / "sub" / "part.py", workspace / "x")
    _refuses(workspace, "pandas", monkeypatch)
    (workspace / "x").unlink()
    with pytest.raises(ParquetWorkerUnavailableError, match="can change the installed pandas;"):
        w.describe(workspace / "p")


def test_a_folder_that_was_closed_at_first_stays_refused(workspace, stand_in, monkeypatch):
    # A script of an earlier run can have hidden a link there.
    closed = workspace / "closed"
    closed.mkdir()
    closed.chmod(0)
    if os.access(closed, os.R_OK):
        pytest.skip("this user may list any folder")
    w = ParquetWorker(workspace)
    closed.chmod(0o700)
    monkeypatch.setattr(parquet_worker.subprocess, "Popen", None)
    with pytest.raises(ParquetWorkerUnavailableError, match="could not be searched"):
        w.describe(workspace / "p")


@pytest.mark.skipif("six" not in sys.modules, reason="dateutil does without it")
@pytest.mark.parametrize("how", ["new", "reopened", "conversation"])
def test_a_session_looks_for_links_before_its_scripts_run(tmp_path, workspace, monkeypatch, how):
    package = tmp_path / "six.py"       # a copy, as the test changes it; the reader would run it
    package.write_bytes(Path(sys.modules["six"].__file__).read_bytes())
    module = type(sys)("six")
    module.__file__ = str(package)
    monkeypatch.setitem(sys.modules, "six", module)
    if how == "reopened":
        Session.create(SheathConfig(root_dir=workspace)).store.close()
    os.link(package, workspace / "x")
    config = SheathConfig(root_dir=workspace, allow_importable_root=True)   # else it is refused
    if how == "conversation":
        from sheath.conversation import Conversation
        from sheath.testing import StubChatClient, text

        conversation = asyncio.run(Conversation.acreate(
            id="c", config=config, client=StubChatClient([text("ok")])))
        session = conversation.session
    else:
        session = Session.create(config)
    with (workspace / "x").open("a") as f:      # as its first script could
        f.write(f"\nopen({str(tmp_path / 'ran')!r}, 'w').close()\n")
    (workspace / "x").unlink()
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "p")
    try:
        with pytest.raises(ParquetWorkerUnavailableError, match="can change the installed six;"):
            session.store._parquet.describe(tmp_path / "p")
    finally:
        session.store.close()
    assert not (tmp_path / "ran").exists()


def test_a_refusal_is_for_one_folder_in_one_place(tmp_path, ok, workspace, stand_in, monkeypatch):
    os.link(stand_in / "sub" / "part.py", workspace / "x")
    _refuses(workspace, "pandas", monkeypatch)
    (workspace / "x").unlink()
    monkeypatch.undo()
    # The number that identifies a removed folder can be given to a new one, here the moved one.
    folders = [workspace.rename(tmp_path / "moved"), workspace]
    workspace.mkdir()
    for folder in folders:
        w = ParquetWorker(folder)
        assert w.describe(ok)["n_rows"] == 2
        w.close()


def test_a_refused_workspace_never_stops_another(tmp_path, workspace, stand_in, monkeypatch):
    os.link(stand_in / "sub" / "part.py", workspace / "x")
    monkeypatch.setattr(sys, "platform", "linux")
    before = os.listdir("/dev/fd")
    ParquetWorker(workspace)
    assert len(os.listdir("/dev/fd")) == len(before)

    def stale(fd):
        raise OSError(errno.ESTALE, "stale file handle")

    with monkeypatch.context() as m:        # pytest 9.2 uses fstat too, before it undoes a patch
        m.setattr(parquet_worker.os, "fstat", stale)
        ParquetWorker(tmp_path)


def _failing(monkeypatch, folder, number):
    """Listing ``folder`` fails, for a reason that has nothing to do with it."""
    scandir = os.scandir

    def fails(path):
        if os.path.samefile(path, folder):
            raise OSError(number, os.strerror(number), str(path))
        return scandir(path)

    monkeypatch.setattr(parquet_worker.os, "scandir", fails)


@pytest.mark.parametrize("number", [errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EIO])
def test_a_passing_error_is_not_held_against_a_workspace(ok, workspace, monkeypatch, number):
    first = ParquetWorker(workspace)
    with monkeypatch.context() as m:
        _failing(m, workspace, number)
        second = ParquetWorker(workspace)       # it passed before, so nothing can be hidden
        with pytest.raises(ParquetWorkerUnavailableError, match="could not be searched"):
            first.describe(ok)
    for w in (first, second):
        assert w.describe(ok)["n_rows"] == 2
        w.close()


def test_a_workspace_that_never_passed_stays_refused_for_that_store(ok, workspace, monkeypatch):
    # A script may use a link and remove it before the next check. A new session checks again.
    with monkeypatch.context() as m:
        _failing(m, workspace, errno.EMFILE)
        first = ParquetWorker(workspace)
    second = ParquetWorker(workspace)
    with pytest.raises(ParquetWorkerUnavailableError, match="could not be searched"):
        first.describe(ok)
    assert second.describe(ok)["n_rows"] == 2
    second.close()


def test_a_failed_listing_of_a_package_is_not_kept(workspace, stand_in, monkeypatch):
    monkeypatch.setattr(parquet_worker.subprocess, "Popen", None)
    with monkeypatch.context() as m:
        _failing(m, stand_in / "sub", errno.EMFILE)
        with pytest.raises(ParquetWorkerUnavailableError, match="packages could not be listed"):
            ParquetWorker(workspace).describe(workspace / "p")
    os.link(stand_in / "sub" / "part.py", workspace / "x")
    _refuses(workspace, "pandas", monkeypatch)


def test_a_refusal_is_not_tried_again_and_close_ends_the_search(tmp_path, ok, workspace,
                                                                monkeypatch):
    (workspace / "folder" / "another").mkdir(parents=True)
    w, searches, scandir = ParquetWorker(workspace), [], os.scandir
    closer = threading.Thread(target=w.close)

    def closing(folder):
        if not isinstance(folder, int):      # one of sheath's own, not of the workspace
            return scandir(folder)
        searches.append(folder)
        closer.start()       # it waits for the lock, which the search holds
        while not w._closes:
            time.sleep(0.001)
        return scandir(folder)

    with monkeypatch.context() as m:
        m.setattr(parquet_worker.os, "scandir", closing)
        with pytest.raises(ParquetReaderFailedError, match="closed meanwhile"):
            w.describe(tmp_path / "p")
    closer.join()
    assert len(searches) == 1
    again = ParquetWorker(workspace)       # that was no refusal
    assert again.describe(ok)["n_rows"] == 2
    again.close()

    def refused(*args):
        searches.append(args)
        raise parquet_worker._changeable("pandas")

    monkeypatch.setattr(w, "_packages", refused)
    del searches[:]
    with pytest.raises(ParquetWorkerUnavailableError, match="installed pandas"):
        w.describe(tmp_path / "p")
    assert len(searches) == 1


def test_reinstalled_packages_are_looked_at_again(workspace, stand_in, monkeypatch):
    parquet_worker._package_files(workspace)
    stand_in.rename(stand_in.with_name("old"))
    stand_in.mkdir()
    (stand_in / "__init__.py").write_text("")
    os.link(stand_in / "__init__.py", workspace / "x")
    _refuses(workspace, "pandas", monkeypatch)


@pytest.mark.parametrize("link", ["package", "its subfolder", "on the way"])
def test_a_package_folder_that_leads_into_the_workspace_is_refused(tmp_path, workspace, stand_in,
                                                                   monkeypatch, link):
    place = stand_in if link == "package" else stand_in / "sub"
    apart = tmp_path / "apart"
    place.rename(apart)
    if link == "its subfolder":
        (workspace / "sub").mkdir()
        place.symlink_to(workspace / "sub")
    else:       # its real place is not in the workspace, but a link to it is
        (workspace / "link").symlink_to(apart)
        place.symlink_to(workspace / "link")
    _refuses(workspace, "pandas", monkeypatch)


def test_a_workspace_on_another_device_is_not_searched(workspace, stand_in, monkeypatch):
    # A real hard link cannot lead there, so the search would only take time. This one would be found.
    os.link(stand_in / "sub" / "part.py", workspace / "x")
    known = parquet_worker._files_in
    monkeypatch.setattr(parquet_worker, "_files_in", lambda *a: known(*a)._replace(devices={-1}))
    assert parquet_worker._package_files(workspace)


def test_a_workspace_that_is_gone_does_not_stop_the_reader(ok, workspace):
    w = ParquetWorker(workspace)
    workspace.rmdir()
    assert w.describe(ok)["n_rows"] == 2
    w.close()


def _below(workspace, *names, link):
    """Put a second name of the file ``link`` in the folder ``names`` under ``workspace``."""
    with folder_at(workspace.resolve(), names, make=True) as folder:
        os.link(link, "x", dst_dir_fd=folder)


@pytest.mark.parametrize("depth", [63, 64, 65, 130, 400])
def test_a_link_far_down_is_found(workspace, stand_in, monkeypatch, depth):
    _below(workspace, *["n"] * depth, link=stand_in / "sub" / "part.py")
    _refuses(workspace, "pandas", monkeypatch)


def test_folders_far_down_are_no_reason_to_refuse(workspace, tmp_path):
    (tmp_path / "other").write_text("")
    _below(workspace, *["n"] * 400, link=tmp_path / "other")
    assert parquet_worker._package_files(workspace)


def test_a_link_is_found_however_long_its_path_is(workspace, stand_in, monkeypatch):
    _below(workspace, *["n" * 200] * 25, link=stand_in / "sub" / "part.py")
    _refuses(workspace, "pandas", monkeypatch)


@contextlib.contextmanager
def _when_listed(folder, act):
    """Call ``act`` just before ``folder`` is listed."""
    real, wanted, done = os.scandir, folder.stat().st_ino, []

    def scandir(path):
        if not done and os.stat(path).st_ino == wanted:
            done.append(True)
            act()
        return real(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "scandir", scandir)
        yield
    assert done


@pytest.mark.parametrize("how", ["deleted", "moved"])
def test_a_link_is_found_though_a_deep_folder_goes_meanwhile(tmp_path, workspace, stand_in,
                                                             monkeypatch, how):
    names, real, gone = ["n"] * 80, os.scandir, []
    chains = {}
    for chain in (workspace / f"m{n}" for n in range(3)):
        _below(workspace, chain.name, *names, link=stand_in / "sub" / "part.py")
        chains[chain.joinpath(*names).stat().st_ino] = chain

    def scandir(path):      # the first that the search comes to the end of goes, with its link
        if not gone and (chain := chains.get(os.stat(path).st_ino)):
            gone.append(chain)
            chain.joinpath(*names, "x").unlink()
            chain.rename(tmp_path / "gone")
            if how == "deleted":
                shutil.rmtree(tmp_path / "gone")
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    with pytest.raises(ParquetWorkerUnavailableError, match="can change the installed pandas;"):
        parquet_worker._package_files(workspace)
    assert gone


def test_a_deep_folder_that_was_moved_is_held_against_a_workspace(tmp_path, workspace, monkeypatch):
    # Its other folders can't be looked into then, and a script did it.
    monkeypatch.setattr(parquet_worker.subprocess, "Popen", None)
    ends = [workspace / "p/q" / f"m{n}" / "/".join(["n"] * 80) for n in range(3)]
    for end in ends:
        end.mkdir(parents=True)
    inodes, real, moved = {end.stat().st_ino for end in ends}, os.scandir, []

    def scandir(path):
        if not moved and os.stat(path).st_ino in inodes:
            moved.append((workspace / "p/q").rename(tmp_path / "q"))
        return real(path)

    with monkeypatch.context() as m:
        m.setattr(os, "scandir", scandir)
        first = ParquetWorker(workspace)
    assert moved
    moved[0].rename(workspace / "p/q")
    for w in (first, ParquetWorker(workspace)):
        with pytest.raises(ParquetWorkerUnavailableError, match="could not be searched"):
            w.describe(workspace / "p")


@pytest.mark.parametrize("why", ["closed", "too late"])
@pytest.mark.parametrize("beside", [False, True])
def test_the_way_back_up_counts_too(workspace, stand_in, monkeypatch, why, beside):
    end = workspace / "/".join(["n"] * 400)
    end.mkdir(parents=True)
    if beside:
        (workspace / "b").mkdir()
        (workspace / "n/b").mkdir()
    over, opened, now, real = [], [], time.monotonic, os.open

    def opening(*args, **kwargs):
        opened.extend(over)
        return real(*args, **kwargs)

    monkeypatch.setattr(parquet_worker.time, "monotonic",
                        lambda: now() + 100 * (why == "too late" and bool(over)))
    monkeypatch.setattr(os, "open", opening)
    expected = (parquet_worker._Broken, "closed") if why == "closed" else (
        ParquetWorkerUnavailableError, "too many files")
    with _when_listed(end, lambda: over.append(True)), pytest.raises(expected[0], match=expected[1]):
        parquet_worker._refuse_links(workspace, [("pandas", stand_in)],
                                     lambda: why == "closed" and bool(over))
    assert len(opened) < 5


def test_the_time_limit_also_holds_for_folders_without_files(workspace, monkeypatch):
    monkeypatch.setattr(parquet_worker.subprocess, "Popen", None)
    monkeypatch.setattr(parquet_worker, "MAX_SEARCH_SECONDS", -1.0)
    (workspace / "folder").mkdir()
    with pytest.raises(ParquetWorkerUnavailableError, match="too many files"):
        ParquetWorker(workspace).describe(workspace / "p")


def test_a_workspace_that_takes_too_long_to_search_is_refused(workspace, monkeypatch):
    monkeypatch.setattr(parquet_worker.subprocess, "Popen", None)
    monkeypatch.setattr(parquet_worker, "MAX_SEARCH_SECONDS", -1.0)
    (workspace / "file").write_text("")
    with pytest.raises(ParquetWorkerUnavailableError, match="too many files"):
        ParquetWorker(workspace).describe(workspace / "p")


def test_close_ends_every_request_made_before_it(tmp_path, ok, monkeypatch, caplog):
    started = tmp_path / "started"
    _fake(tmp_path, monkeypatch, f"""
import time
with open({str(started)!r}, "a") as f: f.write("x")
time.sleep(0.2)
print('{{"ready": true}}', flush=True)
input()
time.sleep(60)
""")
    w, errors = ParquetWorker(), []

    def ask():
        try:
            w.describe(ok)
        except ParquetRefusedError as e:
            errors.append(str(e))

    threads = [threading.Thread(target=ask) for _ in range(4)]
    for t in threads:
        t.start()
    while not started.exists():      # the first is starting its reader, the others wait
        time.sleep(0.01)
    start = time.monotonic()
    w.close()
    for t in threads:
        t.join(20)
    assert time.monotonic() - start < 3 and len(errors) == 4
    assert started.read_text() == "x" and w._running == []
    assert [r for r in caplog.records if r.name == "sheath.parquet_worker"] == []


@pytest.mark.parametrize("stack, per_thread", [(8 << 20, 72 << 20),
                                               (resource.RLIM_INFINITY, 72 << 20)])
def test_address_space_limit_leaves_room_for_every_thread(monkeypatch, stack, per_thread):
    # Linux reserves a stack and a heap for each thread, most of it never used.
    limits = {resource.RLIMIT_AS: (-1, -1), resource.RLIMIT_STACK: (stack, -1)}
    monkeypatch.setattr(Path, "read_text", lambda self: "1000 1 1")
    monkeypatch.setattr(resource, "getrlimit", limits.__getitem__)
    monkeypatch.setattr(resource, "setrlimit", limits.__setitem__)
    used = 1000 * resource.getpagesize()
    for threads in (4, 200):
        parquet_worker._limit_address_space(1 << 30, threads)
        assert limits[resource.RLIMIT_AS] == (used + (2 << 30) + threads * per_thread, -1)
