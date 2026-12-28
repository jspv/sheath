"""Parquet files that sandboxed code wrote are opened only by a helper process.

Each hostile file here has killed the process that opened it, or used gigabytes. The tests that
open one therefore run in a process of their own, with a timeout.
"""

import asyncio
import gc
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sheath import Session, SheathConfig, parquet_worker
from sheath.handles import HandleStore
from sheath.parquet_worker import (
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
    "expanding": (lambda p: _expanding(p, 10_000_000), {"get"}),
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
        {"left": 1, "right": 2}), {"get"}),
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
    "attributes-depth": (lambda p: pq.write_table(pa.table({"a": [1]}).replace_schema_metadata(
        {"PANDAS_ATTRS": "[" * 300_000}), p), {"get"}),
    "endless-structs": (lambda p: p.write_bytes(_parquet(b"\x1c" * 100_000)), _ALL),
    "missing-items": (lambda p: p.write_bytes(_parquet(b"\x19\xfc" + _varint(2**40))), _ALL),
    "empty": (lambda p: p.write_bytes(b""), _ALL),
}

# Refused after 10 s by any other use, so these are only tried with two.
_SLOW = {"period-digits", "dtype-digits", "dtype-period", "dtype-interval",
         "column-index-dtype"}

_USE = """
import json, os, resource, shutil, sys, time
from pathlib import Path
from sheath import Session, SheathConfig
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
    session = Session.create(SheathConfig(root_dir="."))
    store = session.store
    if use == "reopen":
        refused = "x" not in store.manifest()
    else:
        store._handles["x"] = Handle(**record, bytes=1, preview="")
        if use == "get":
            start = time.monotonic()
            try:
                store.get("x")
                refused = False
            except ParquetRefusedError as e:
                refused = str(e)
            assert time.monotonic() - start < 8, time.monotonic() - start
        else:
            out = inspect_handle(session, "x", rows=100, stats=use == "stats")
            json.dumps(out)
            refused = out.get("error", False)
# Whatever happened, the next file works.
ok = store.adopt_file(id="ok", kind="dataframe", src=Path("ok"), source="s")
assert ok.n_rows == 2 and len(store.get("ok")) == 2
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps({"refused": refused, "mb": peak >> (20 if sys.platform == "darwin" else 10)}))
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
    assert out["mb"] < 600, out


def test_hostile_file_from_a_script_does_not_stop_the_run(tmp_path):
    out = _run(tmp_path, """
        import os
        from sheath import Session, SheathConfig
        session = Session.create(SheathConfig(root_dir=os.getcwd()))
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
    value = 1
    for _ in range(95):
        value = wrap(value)
    path = tmp_path / "p"
    pd.DataFrame({"a": [value]}).to_parquet(path)
    assert worker.describe(path)["n_rows"] == 1
    assert worker.inspect(path, 5, True)["head"]
    worker.check(path)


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
    worker.check(path)


def test_two_hundred_handles_take_only_seconds(tmp_path):
    session = Session.create(SheathConfig(root_dir=tmp_path))
    start = time.monotonic()
    res = session.sandbox.run_code("import pandas as pd\nfor i in range(200):\n"
                                   "    save(f'x{i}', pd.DataFrame({'a': [i]}))\n")
    assert len(res.new_handles) == 200 and res.error is None
    assert time.monotonic() - start < 10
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


@pytest.mark.parametrize("frame", [
    pd.DataFrame({f"c{i}": range(5000) for i in range(400)}),                       # wide
    pd.DataFrame({"a": [1, None] * 5000, "b": [True, None] * 5000, "c": [b"x"] * 10_000}),
    pd.DataFrame({"l": [[1, 2]] * 3000, "d": [{"k": [1], "m": {"n": "x"}}] * 3000}),
    pd.DataFrame({"a.b": [1], "a": [{"b": 2}]}),                          # the same path twice
    pd.DataFrame({"a": [1, 2]}, index=pd.MultiIndex.from_tuples([(1, "x"), (2, "y")])),
    pd.DataFrame(index=range(3)), pd.DataFrame({"a": []}), pd.DataFrame(),
    pd.DataFrame({"c": pd.Categorical(["x", "y"] * 50_000)}),
], ids=["wide", "nulls", "nested", "paths", "index", "no-columns", "no-rows", "nothing",
        "categories"])
def test_ordinary_frames_pass_the_check(tmp_path, worker, frame):
    frame.to_parquet(tmp_path / "p")
    worker.check(tmp_path / "p")


@pytest.mark.parametrize("column, size", [
    (range(100_000), 800_000),
    (pa.array([1] * 100_000, pa.int8()), 100_000),
    (pa.array([1] * 99_999 + [None], pa.int8()), 800_000),                    # as float64
    (pd.array([1] * 99_999 + [None], "Int8"), 200_000),                       # with a mask
    ([True] * 100_000, 100_000),
    ([None] * 100_000, 800_000),
    (pd.Categorical(["x" * 1000, "y"] * 50_000), 100_000),
])
def test_loaded_size_is_what_pandas_needs(tmp_path, monkeypatch, column, size):
    # Within a factor of two, for a file read in several batches.
    if isinstance(column, pa.Array):
        table = pa.table({"a": column})
    else:
        table = pa.Table.from_pandas(pd.DataFrame({"a": column}))
    pq.write_table(table, tmp_path / "p", row_group_size=30_000)
    monkeypatch.setattr(parquet_worker, "MAX_LOADED_BYTES", size * 2)
    parquet_worker._check_load(tmp_path / "p")
    monkeypatch.setattr(parquet_worker, "MAX_LOADED_BYTES", size // 2)
    with pytest.raises(ValueError, match="more than .* MiB"):
        parquet_worker._check_load(tmp_path / "p")


@pytest.mark.parametrize("cell", [{"k": 1}, ["some text"], [{"k": [1, 2]}], [1, 2, 3]],
                         ids=["dict", "texts", "dicts", "numbers"])
def test_nested_values_count_as_python_objects(tmp_path, monkeypatch, cell):
    pd.DataFrame({"a": [cell] * 50_000}).to_parquet(tmp_path / "p")
    parquet_worker._check_load(tmp_path / "p")
    monkeypatch.setattr(parquet_worker, "MAX_OBJECT_BYTES", 50_000 * 100)
    with pytest.raises(ValueError, match="Python objects"):
        parquet_worker._check_load(tmp_path / "p")


def test_only_a_whole_read_may_take_a_minute(tmp_path, ok, worker, monkeypatch):
    seconds = []
    receive = parquet_worker._receive

    def spy(proc, limit):
        seconds.append(limit)
        return receive(proc, limit)

    monkeypatch.setattr(parquet_worker, "_receive", spy)
    worker.describe(ok)
    worker.inspect(ok, 1, True)
    worker.check(ok)
    assert seconds[1:] == [10, 10, 60]                               # the first is the start


def test_get_of_a_frame_that_is_too_large_suggests_run_python(tmp_path):
    _expanding(tmp_path / "p", 10_000_000)
    store = HandleStore(tmp_path / "r")
    store.adopt_file(id="x", kind="dataframe", src=tmp_path / "p", source="s")
    with pytest.raises(ParquetRefusedError, match="'x'.*Python objects.*run_python"):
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
    assert "2 dataframe handle(s)" in record.message and "30 s" in record.message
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
    worker.check(ok)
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

    def kill_first(proc, seconds):
        if pids:
            os.kill(proc.pid, signal.SIGKILL)  # the request has just been sent
        reply = receive(proc, seconds)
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
    assert time.monotonic() - start < 3 and _gone(pid)
    monkeypatch.undo()
    assert worker.describe(ok)["n_rows"] == 2


def test_close_ends_a_request_in_progress(ok, worker):
    worker.describe(ok)
    os.kill(_pid(worker), signal.SIGSTOP)
    threading.Timer(0.3, worker.close).start()
    start = time.monotonic()
    with pytest.raises(ParquetRefusedError):
        worker.describe(ok)
    assert time.monotonic() - start < 3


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
        session.store.get(h.id)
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
    (tmp_path / "fake.py").write_text(body)
    monkeypatch.setattr(parquet_worker, "__file__", str(tmp_path / "fake.py"))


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
    for use in (worker.describe, worker.check):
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


def _extension_field(size, name="someone.elses"):
    return pa.field("e", pa.int64(), metadata={
        "ARROW:extension:name": name,
        "ARROW:extension:metadata": '{"freq":"D","x":"' + "x" * (size - 19) + '"}'})


@pytest.mark.parametrize("name, wrap", [
    ("pandas.period", lambda f: (f, 1)),                       # pandas can't read a nested one
    *(("someone.elses", wrap) for wrap in (
        lambda f: (f, 1), lambda f: (pa.field("a", pa.struct([f])), {"e": 1}),
        lambda f: (pa.field("a", pa.list_(f)), [1]),
        lambda f: (pa.field("a", pa.map_(pa.string(), pa.struct([f]))), [("k", {"e": 1})])))
], ids=["period", "column", "struct", "list", "map"])
def test_extension_metadata_is_limited_wherever_it_is(tmp_path, wrap, name):
    for size, refused in ((1000, False), (1100, True)):
        field, value = wrap(_extension_field(size, name))
        storage = field.type
        table = pa.table([pa.array([value], storage)], schema=pa.schema([field]))
        pq.write_table(table, tmp_path / "p")
        if refused:
            with pytest.raises(ValueError, match="extension type.*1 KB"):
                parquet_worker._check_load(tmp_path / "p")
        else:
            parquet_worker._check_load(tmp_path / "p")


def test_long_strings_in_pandas_metadata_are_refused_unless_names(tmp_path):
    long = "n" * 20_000
    for df in (pd.DataFrame({long: [1]}), pd.DataFrame({"a": [1]}, index=pd.Index([5], name=long)),
               pd.DataFrame({"a": [1]}, index=pd.RangeIndex(1, name=long)),
               pd.DataFrame([[1]], columns=pd.Index(["a"], name=long))):
        df.to_parquet(tmp_path / "p")
        parquet_worker._check_load(tmp_path / "p")
    for change in (_column(numpy_type=long), _column(metadata={"timezone": long}),
                   _column(metadata={"other": [{"deep": long}]}), _column_index(long),
                   lambda m: m.update(other=long)):
        _pandas_metadata(tmp_path / "p", change)
        with pytest.raises(ValueError, match="pandas metadata.*10 KB"):
            parquet_worker._check_load(tmp_path / "p")


def test_conversion_that_takes_long_is_refused(tmp_path, worker, monkeypatch):
    # Whatever takes the time. Here an ordinary wide frame, with less time than there is.
    pd.DataFrame({f"c{i}": [1] for i in range(5000)}).to_parquet(tmp_path / "wide")
    worker.check(tmp_path / "wide")
    worker.close()
    _fake(tmp_path, monkeypatch, f"""
import importlib.util
spec = importlib.util.spec_from_file_location("reader", {parquet_worker.__file__!r})
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
reader.MAX_CONVERT_SECONDS = 0.02
reader._serve()
""")
    with pytest.raises(ParquetRefusedError, match="converting it .* takes too long"):
        worker.check(tmp_path / "wide")


def test_attributes_that_pandas_cannot_set_are_refused(tmp_path):
    table = pa.table({"a": [1]})
    pq.write_table(table.replace_schema_metadata({"PANDAS_ATTRS": '{"k": 1}'}), tmp_path / "p")
    parquet_worker._check_load(tmp_path / "p")
    pq.write_table(table.replace_schema_metadata({"PANDAS_ATTRS": "[1]"}), tmp_path / "p")
    with pytest.raises(TypeError):
        parquet_worker._check_load(tmp_path / "p")


def test_get_raises_a_readable_error_whatever_the_host_hits(tmp_path, monkeypatch):
    store = HandleStore(tmp_path)
    h = store.put(pd.DataFrame({"a": [1]}), source="s")

    def boom(path):
        raise RecursionError("too deep")

    monkeypatch.setattr(parquet_worker, "load", boom)
    with pytest.raises(ParquetRefusedError, match="'h1'.*too deep.*run_python"):
        store.get(h.id)
    store.close()


def _arrow(values, kind):
    return pd.array(values, pd.ArrowDtype(kind))


@pytest.mark.parametrize("column", [
    pd.arrays.IntervalArray.from_breaks(range(100_001)),
    pd.period_range("2026", periods=100_000, freq="s"),
    pd.date_range("2026", periods=100_000, freq="s", tz="UTC"),
    pd.array([1, None] * 50_000, "Int64"), pd.array([1.5, None] * 50_000, "Float32"),
    pd.array([True, None] * 50_000, "boolean"), pd.array(["some text"] * 100_000, "string"),
    _arrow([1] * 100_000, pa.date32()), _arrow([b"abc"] * 100_000, pa.binary()),
], ids=["interval", "period", "timezone", "Int64", "Float32", "boolean", "string",
        "arrow-date", "arrow-binary"])
@pytest.mark.parametrize("place", ["column", "index", "odd-name"])
def test_pandas_own_types_are_not_counted_as_python_objects(tmp_path, monkeypatch, column, place):
    df = pd.DataFrame({"x": column, "n": 1})
    if place == "index":
        df = df.set_index("x")
    elif place == "odd-name":
        df.columns = pd.MultiIndex.from_tuples([("x", 1), ("n", 2)])
    df.to_parquet(tmp_path / "p")
    loaded = pd.read_parquet(tmp_path / "p")
    monkeypatch.setattr(parquet_worker, "MAX_OBJECT_BYTES", 0)
    # In an index, pandas makes Python objects of some. True and None exist only once, though.
    if loaded.index.dtype == object and not isinstance(loaded.index[0], bool):
        with pytest.raises(ValueError, match="Python objects"):
            parquet_worker._check_load(tmp_path / "p")
        return
    size = loaded.memory_usage(index=True).sum()
    monkeypatch.setattr(parquet_worker, "MAX_LOADED_BYTES", int(size * 1.7))
    parquet_worker._check_load(tmp_path / "p")
    monkeypatch.setattr(parquet_worker, "MAX_LOADED_BYTES", int(size * 0.5))
    with pytest.raises(ValueError, match="of data"):
        parquet_worker._check_load(tmp_path / "p")


# --- nothing that save() reported is lost without a word --------------------------------------

@pytest.mark.parametrize("failure", ["_TooSlow", "_Broken"])
def test_reopening_keeps_a_handle_the_reader_failed_on(tmp_path, monkeypatch, caplog, failure):
    store = HandleStore(tmp_path)
    for i in range(4):
        store.put(pd.DataFrame({"a": [i]}), source="s")
    (tmp_path / "handles" / "h3.parquet").write_bytes(b"not a table")
    exchange = parquet_worker._exchange

    def fail(proc, request, seconds):
        if "h2" in request["path"]:
            raise getattr(parquet_worker, failure)("no luck")
        return exchange(proc, request, seconds)

    with monkeypatch.context() as m:
        m.setattr(parquet_worker, "_exchange", fail)
        again = HandleStore(tmp_path)
    assert list(again.manifest()) == ["h1", "h4"]
    (record,) = caplog.records
    assert "1 dataframe handle(s)" in record.message and "no luck" in record.message
    again.put("more", source="s")
    # h2 is back, and h3, whose content was refused, is gone.
    assert sorted(HandleStore(tmp_path).manifest()) == ["h1", "h2", "h4", "h5"]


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
            w.check(os.path.abspath("p"))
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
