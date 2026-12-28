"""Reads Parquet files that sandboxed code wrote, in a process of their own.

pyarrow is not safe on hostile input: a few kilobytes can overflow the C stack, abort the
process, or expand to gigabytes. So the host never opens such a file itself. ``ParquetWorker``
starts this file as a script, sends it one JSON request per line, and gets one JSON line back.
A file that crashes the reader, or takes it too long or too much memory, is refused with a
reason, and the next request gets a new process.

The process is there to contain crashes and runaway memory. It runs as the host user, so it is
not a sandbox for an attacker who can run code through a pyarrow bug.

Nothing here may import ``sheath``: the script runs in Python's isolated mode, where only the
standard library and installed packages can be imported.
"""

from __future__ import annotations

import ctypes
import json
import os
import resource
import secrets
import selectors
import signal
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Any

MAX_SECONDS = 10.0
MAX_LOAD_SECONDS = 60.0     # to read a whole file before the host loads it
MAX_MEMORY_BYTES = 1024 * 1024 * 1024
# What a frame may take in the host's memory, and how much of that may be Python objects (lists,
# dicts, dates, ...), of which a tiny file can hold very many.
MAX_LOADED_BYTES = 4 * 1024 * 1024 * 1024
MAX_OBJECT_BYTES = 1024 * 1024 * 1024
# pandas parses the metadata in a file with code that some inputs keep busy for minutes, while
# every other thread waits. So its texts are limited, and so is the processor time for opening
# a file and converting a few rows with all its metadata, which is no less for few rows.
MAX_CONVERT_SECONDS = 2.0
MAX_TYPE_METADATA_BYTES = 1024
MAX_PANDAS_TEXT_CHARS = 10 * 1024
MAX_ROWS = 100
PREVIEW_ROWS = 5
PREVIEW_CHARS = 800
MAX_INSPECT_CHARS = 20_000
MAX_SCHEMA_COLS = 200
MAX_NAME_CHARS = 128
MAX_SCALAR_CHARS = 200
# Arrow decodes a whole column chunk of the first row group to yield even one small batch, so
# nothing is decoded when the footer says that group is larger than this.
MAX_GROUP_BYTES = 16 * 1024 * 1024
# A few bytes can stand for millions of equal list items. This many may be decoded, and this
# many turned into Python objects, which take far more memory.
MAX_DECODED_ITEMS = 16_000_000
MAX_SHOWN_ITEMS = 1_000_000

# While a whole file is read: columns are read together up to this many of them and this many
# bytes of their pages, and rows up to this many bytes at a time, as far as the footer tells.
_SCAN_COLUMNS = 4000  # an open column takes about 70 KB
_PAGE_BYTES = 64 * 1024 * 1024
_BATCH_BYTES = 32 * 1024 * 1024
_BATCH_ROWS = 65536

_START_SECONDS = 30.0       # importing pandas and pyarrow, on a slow disk
_IDLE_SECONDS = 30.0        # an unused process is stopped after this
_RECYCLE_BYTES = 384 * 1024 * 1024  # a process that still holds this much is replaced
_MAX_REPLY_BYTES = 4 * 1024 * 1024
_MAX_REASON_CHARS = 200
_POLL_SECONDS = 0.02
# No more than any thread the host may run on (the smallest default is 512 KiB, macOS's for a
# thread that Python did not start), so what fits in this process's stack fits in the host's.
_STACK_BYTES = 512 * 1024


# --- reading a file: in the worker, or in the host for a file it has just written itself ------

def _first_rows(pf: Any, rows: int) -> tuple[Any, str | None]:
    """The first rows as a DataFrame (None if there are none), or the reason they are left out."""
    if not pf.num_row_groups:
        return None, None
    group = pf.metadata.row_group(0)
    if group.total_byte_size > MAX_GROUP_BYTES:
        return None, f"first row group is {group.total_byte_size} bytes"
    nested = sum(group.column(j).num_values for j in range(group.num_columns)
                 if pf.schema.column(j).max_repetition_level)
    if nested > MAX_DECODED_ITEMS:
        return None, f"first row group holds {nested} list items"
    batch = next(pf.iter_batches(batch_size=rows), None)
    if batch is None:
        return None, None
    shown = sum(map(_items, batch.columns))
    if shown > MAX_SHOWN_ITEMS:
        return None, f"first {len(batch)} rows hold {shown} list items"
    return batch.to_pandas(), None


def _items(array: Any) -> int:
    """How many values ``array`` holds, those inside lists and structs included."""
    import pyarrow as pa

    if isinstance(array, pa.ExtensionArray):
        return _items(array.storage)
    if isinstance(array, pa.MapArray):
        return len(array) + _items(array.keys) + _items(array.items)
    if pa.types.is_struct(array.type):
        return len(array) + sum(map(_items, array.flatten()))
    if pa.types.is_nested(array.type) and hasattr(array, "flatten"):
        return len(array) + _items(array.flatten())
    return len(array)


def describe(path: Path | str) -> dict[str, Any]:
    """A Parquet file's schema, row count and first rows as text, without loading it all."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    n_rows = int(pf.metadata.num_rows)
    dtypes = list(pf.schema_arrow.empty_table().to_pandas().dtypes.items())
    head, omitted = _first_rows(pf, PREVIEW_ROWS)
    shown = 0 if head is None else len(head)
    preview = "" if head is None else head.to_csv(index=False)
    if omitted:
        preview = f"<preview omitted: {omitted}; inspect it in run_python>"
    if len(preview) > PREVIEW_CHARS:
        preview = preview[:PREVIEW_CHARS] + "\n"
    if n_rows > shown:
        preview += f"... ({shown} of {n_rows} rows)"
    return {"preview": preview, "n_rows": n_rows, "n_cols": len(dtypes),
            "schema": {str(c)[:MAX_NAME_CHARS]: str(t)[:MAX_NAME_CHARS]
                       for c, t in dtypes[:MAX_SCHEMA_COLS]}}


def _inspect(path: str, rows: int, stats: bool) -> dict[str, Any]:
    """The first rows as data and, on request, each column's statistics from the footer."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    out: dict[str, Any] = {}
    frame, omitted = _first_rows(pf, rows)
    if omitted:
        out["head_omitted"] = f"{omitted}; inspect it in run_python"
    head = []
    if frame is not None:
        frame.columns = [str(c) for c in frame.columns]  # JSON has no other keys
        head = frame.to_dict(orient="records")
    kept = len(head)
    while kept > 1 and len(json.dumps(head[:kept], default=_plain)) > MAX_INSPECT_CHARS:
        kept //= 2
    if kept < len(head):
        out["head_truncated"] = True
    head = head[:kept]
    text = json.dumps(head, default=_plain)
    if len(text) > MAX_INSPECT_CHARS:
        # A single row is still too large: show it as clipped text, not as data.
        text = json.dumps(head[0], default=_plain)
        head = [{"row_text": text[:MAX_INSPECT_CHARS - 100]}]
        while len(json.dumps(head)) > MAX_INSPECT_CHARS:  # quotes in it are escaped again
            head = [{"row_text": head[0]["row_text"][:-1000]}]
        text = json.dumps(head)
        out["head_truncated"] = True
    out["head"] = json.loads(text)
    if stats:
        out["stats"] = _footer_stats(pf)
    return out


def _plain(value: Any) -> Any:
    """A value JSON has no type for: an array as a list, anything else as text."""
    return value.tolist() if hasattr(value, "tolist") else str(value)


def _scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:MAX_SCALAR_CHARS]


def _footer_stats(pf: Any) -> dict[str, dict[str, Any]]:
    """Per-column min / max / null_count aggregated over row groups, from footer metadata.

    No data page is read. ``min``/``max`` are reported only when every non-empty row group
    carries them (an all-null group contributes nothing) and they are readable and comparable;
    otherwise they are ``None`` rather than a partial answer. ``null_count`` is ``None`` when
    any non-empty row group lacks it.
    """
    md = pf.metadata
    out: dict[str, dict[str, Any]] = {}
    for j in range(min(md.num_columns, MAX_SCHEMA_COLS)):
        name = str(md.schema.column(j).path)[:MAX_NAME_CHARS]
        lo = hi = None
        known = True                       # min/max still trustworthy (sticky once False)
        nulls: int | None = 0
        for i in range(md.num_row_groups):
            rg = md.row_group(i)
            if rg.num_rows == 0:
                continue
            st = rg.column(j).statistics
            if st is None:
                known = False
                nulls = None
                continue
            if st.null_count is None:
                nulls = None
            elif nulls is not None:
                nulls += st.null_count
            if not known:
                continue
            if st.has_min_max:
                try:
                    low, high = st.min, st.max
                    lo = low if lo is None or low < lo else lo
                    hi = high if hi is None or high > hi else hi
                except Exception:  # noqa: BLE001 - unreadable, or incomparable across groups
                    known = False
            elif st.null_count != rg.num_rows:   # not merely all-null: stats are missing
                known = False
        if not known:
            lo = hi = None
        out[name] = {"min": _scalar(lo), "max": _scalar(hi), "null_count": nulls}
    return out


class _LoadedSize:
    """Adds up what a frame will take in memory, from batches of its columns. ``dtypes`` has the
    pandas type of each column, or None where that isn't known."""

    def __init__(self, dtypes: list[Any]) -> None:
        self.dtypes = dtypes
        self.data = self.objects = 0
        self.columns: dict[int, list] = {}  # [rows, has nulls, bytes, counted, last dictionary]

    def add(self, index: int, array: Any) -> None:
        import numpy as np
        import pyarrow as pa

        while isinstance(array, pa.ExtensionArray):
            array = array.storage
        kind, dtype = array.type, self.dtypes[index]
        column = self.columns.setdefault(index, [0, False, 0, 0, None])
        column[0] += len(array)
        column[1] |= array.null_count > 0
        if isinstance(array, pa.DictionaryArray):
            column[2] += array.indices.nbytes
            places = [b and b.address for b in array.dictionary.buffers()]
            if column[4] is None or places != column[4][0]:  # not the last batch's again
                column[2] += array.dictionary.nbytes
                column[4] = (places, array.dictionary)       # kept, so no other can move there
        elif not pa.types.is_null(kind) and _held_as_objects(dtype, kind):
            self.objects += _object_bytes(array)
        else:
            column[2] += array.nbytes
        rows, nulls, size, counted, _ = column
        if pa.types.is_null(kind):
            size = 8 * rows
        elif pa.types.is_integer(kind) or pa.types.is_floating(kind) or pa.types.is_boolean(kind):
            width = 1 if pa.types.is_boolean(kind) else kind.bit_width // 8
            if hasattr(dtype, "numpy_dtype") and not hasattr(dtype, "pyarrow_dtype"):
                width += 1         # pandas' own nullable types have a mask
            elif nulls and not pa.types.is_floating(kind) and (
                    dtype is None or isinstance(dtype, np.dtype)):
                width = 8          # floats or objects, to have a value for "missing"
            if width != 1 or not hasattr(dtype, "pyarrow_dtype"):
                size = width * rows
        self.data += size - counted
        column[3] = size
        if self.objects > MAX_OBJECT_BYTES:
            raise ValueError(f"it holds more than {MAX_OBJECT_BYTES >> 20} MiB of lists, dicts "
                             "or other Python objects")
        if self.data + self.objects > MAX_LOADED_BYTES:
            raise ValueError(f"it holds more than {MAX_LOADED_BYTES >> 20} MiB of data")


def _dtypes(schema: Any, frame: Any) -> list[Any]:
    """The pandas type of each field of ``schema``, given an empty frame made from it. Goes by
    position, as pandas does not always give a column the name it has in the file."""
    wanted = (schema.pandas_metadata or {}).get("index_columns", [])
    index = [name for name in wanted if isinstance(name, str)]
    levels = [frame.index.get_level_values(i) for i in range(frame.index.nlevels)]
    found: dict[int, Any] = {}
    if len(index) == len(levels) == len(wanted):
        found = {schema.get_field_index(name): level.dtype
                 for name, level in zip(index, levels)}
    columns = [i for i in range(len(schema)) if schema.field(i).name not in index]
    if len(columns) == len(frame.columns):
        found |= zip(columns, frame.dtypes)
    return [found.get(i) for i in range(len(schema))]


def _held_as_objects(dtype: Any, kind: Any) -> bool:
    import numpy as np

    if dtype is None:
        return _becomes_objects(kind)
    # Only plain columns and one kind of string column hold Python objects. The others (periods,
    # intervals, Arrow's own types, ...) are arrays.
    return dtype == np.dtype(object) or getattr(dtype, "storage", None) == "python"


def _becomes_objects(kind: Any) -> bool:
    """Whether pandas keeps a column of this Arrow type as Python objects."""
    import pyarrow as pa

    t = pa.types
    if t.is_string(kind) or t.is_large_string(kind):
        return pa.table({"s": pa.array([], kind)}).to_pandas()["s"].dtype == object
    return (t.is_nested(kind) or t.is_date(kind) or t.is_time(kind) or t.is_decimal(kind)
            or t.is_binary(kind) or t.is_large_binary(kind) or t.is_fixed_size_binary(kind))


def _object_bytes(array: Any) -> int:
    """About how much memory the values take as Python objects."""
    import pyarrow as pa

    if isinstance(array, pa.ExtensionArray):
        return _object_bytes(array.storage)
    if isinstance(array, pa.DictionaryArray):
        return 8 * len(array) + _object_bytes(array.dictionary)
    if isinstance(array, pa.MapArray):   # a list of tuples
        return 200 * len(array) + _object_bytes(array.keys) + _object_bytes(array.items)
    if pa.types.is_struct(array.type):   # a dict
        return 200 * len(array) + sum(map(_object_bytes, array.flatten()))
    if pa.types.is_nested(array.type) and hasattr(array, "flatten"):   # a NumPy array
        items = array.flatten()
        plain = pa.types.is_primitive(items.type) and not items.null_count
        return 120 * len(array) + (items.nbytes if plain else _object_bytes(items))
    return 64 * len(array) + array.nbytes


def _leaves(kind: Any) -> int:
    """How many Parquet columns hold an Arrow column of this type."""
    import pyarrow as pa

    if isinstance(kind, pa.BaseExtensionType):
        return _leaves(kind.storage_type)
    if not pa.types.is_nested(kind):
        return 1
    return sum(_leaves(kind.field(i).type) for i in range(kind.num_fields))


def _read_plan(pf: Any) -> list[tuple[list[int], int]]:
    """Which columns to read together, and how many rows at a time, so that a wide or long
    ordinary file needs little memory at once. Goes by the largest row group."""
    fields = list(pf.schema_arrow)
    md = pf.metadata
    groups = [md.row_group(i) for i in range(md.num_row_groups)]
    if not groups or not fields:
        return []
    group = max(groups, key=lambda g: g.total_byte_size)
    leaves = [_leaves(f.type) for f in fields]
    names = {f.name for f in fields}
    # A column is asked for by its path, in which "." separates a struct from its fields.
    separable = (sum(leaves) == group.num_columns and len(names) == len(fields)
                 and not any("." in name for name in names))
    plan: list[tuple[list[int], int]] = []
    together: list[int] = []
    pages = values = first = 0

    def finish() -> None:
        per_row = max(1, (pages + 8 * values) // max(1, group.num_rows))
        plan.append((together, max(1, min(_BATCH_ROWS, _BATCH_BYTES // per_row))))

    for i, count in enumerate(leaves):
        chunks = [group.column(j) for j in range(first, min(first + count, group.num_columns))]
        first += count
        size = sum(max(0, c.total_uncompressed_size) for c in chunks)
        if separable and together and (pages + size > _PAGE_BYTES
                                       or len(together) == _SCAN_COLUMNS):
            finish()
            together, pages, values = [], 0, 0
        together.append(i)
        pages += size
        values += sum(max(0, c.num_values) for c in chunks)
    finish()
    return plan


def _first(array: Any) -> Any:
    """The first few values, without keeping the rest of them in memory."""
    import pyarrow as pa

    return pa.concat_arrays([array.slice(0, PREVIEW_ROWS), array.slice(0, 0)])


def _check_metadata(path: Path | str) -> None:
    """Raise ``ValueError`` if a text in the metadata, which pandas would parse, is very long."""
    import base64

    import pyarrow as pa
    import pyarrow.parquet as pq

    metadata = pq.read_metadata(path).metadata or {}
    stored = base64.b64decode(metadata.get(b"ARROW:schema", b""))
    if stored:
        # Under another name of the same length the types stay unparsed, metadata and all.
        key, other = b"ARROW:extension:name", b"ARROW:extension:nam_"
        schema = pa.ipc.read_schema(pa.py_buffer(stored.replace(key, other)))
        found = 0
        waiting = list(schema)
        while waiting:
            field = waiting.pop()
            own = field.metadata or {}
            found += b"ARROW:extension:metadata" in own
            if other in own and sum(map(len, own.values())) > MAX_TYPE_METADATA_BYTES:
                raise ValueError("the metadata of an extension type is longer than 1 KB")
            kind = field.type
            if pa.types.is_dictionary(kind):
                kind = kind.value_type
            waiting += [kind.field(i) for i in range(kind.num_fields)]
        if stored.count(b"ARROW:extension:metadata") > found:   # some are given twice
            raise ValueError("the metadata of an extension type is malformed")

    def check(value: Any, where: str = "") -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                check(key)
                if key not in ("name", "field_name") or not isinstance(item, str):
                    check(item, key)
        elif isinstance(value, list):
            for item in value:
                if where != "index_columns" or not isinstance(item, str):   # else a name
                    check(item, "columns" if where == "columns" else "")
        elif isinstance(value, str) and len(value) > MAX_PANDAS_TEXT_CHARS:
            raise ValueError("a text in the pandas metadata is longer than 10 KB")

    check(json.loads(metadata.get(b"pandas", b"{}")))


class _ProcessorTime:
    """Ends this process when the blocks under it have together used too much processor time.
    Not the elapsed time, or an ordinary file would be refused on a busy machine."""

    def __init__(self, seconds: float) -> None:
        self.left = seconds

    def __enter__(self) -> None:
        signal.setitimer(signal.ITIMER_PROF, max(self.left, 0.001))

    def __exit__(self, *exc: object) -> None:
        self.left, _ = signal.setitimer(signal.ITIMER_PROF, 0)


def _check_load(path: Path | str) -> None:
    """Do what ``load()`` does, but with little memory: decode every value, a batch at a time,
    and turn only the first rows into a DataFrame. Raises ``ValueError`` if the whole frame
    would take too much, and ends the process if converting it takes too long."""
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    limit = _ProcessorTime(MAX_CONVERT_SECONDS)
    with limit:
        _check_metadata(path)
        pf = pq.ParquetFile(path)
        schema = pf.schema_arrow
        empty = schema.empty_table()
        size = _LoadedSize(_dtypes(schema, empty.to_pandas()))
        plan = _read_plan(pf)
        del pf  # its copy of the footer is large for a wide file
        # pandas reads through a dataset, which looks at parts of a file that ParquetFile
        # doesn't. The options change how much is read ahead, not what is decoded.
        dataset = ds.dataset(path, format=ds.ParquetFileFormat())
    options = ds.ParquetFragmentScanOptions(use_buffered_stream=True, buffer_size=1024 * 1024,
                                            pre_buffer=False)
    head: dict[int, Any] = {}
    for columns, rows in plan:
        names = [schema.field(i).name for i in columns] if len(plan) > 1 else None
        scanner = dataset.scanner(columns=names, batch_size=rows, batch_readahead=0,
                                  fragment_readahead=0, fragment_scan_options=options)
        for batch in scanner.to_batches():
            if batch.num_columns != len(columns):
                raise ValueError("its columns do not match its schema")
            for i, array in zip(columns, batch.columns):
                size.add(i, array)
            if columns[0] not in head:
                head |= zip(columns, map(_first, batch.columns))
    scanner = batch = None
    table = pa.table([head[i] for i in range(len(schema))], schema=schema) if head else empty
    with limit:
        frame = table.to_pandas()
        frame.attrs = json.loads((schema.metadata or {}).get(b"PANDAS_ATTRS", b"{}"))  # as pandas


def load(path: Any) -> Any:
    """The whole file as a DataFrame. The host does this only once a worker has read it."""
    import pandas as pd

    return pd.read_parquet(path)


# --- the worker process -----------------------------------------------------------------------

def _answer(request: dict[str, Any]) -> dict[str, Any]:
    path = request["path"]
    if request["op"] == "describe":
        return describe(path)
    if request["op"] == "inspect":
        return _inspect(path, request["rows"], request["stats"])
    _check_load(path)
    return {}


def _prepare() -> None:
    """Import all that ``load()`` uses. pandas registers types with pyarrow when it first reads a
    file, and without them this process would not run the code that the host will."""
    import io

    import pandas as pd
    import pyarrow
    import pyarrow.dataset  # noqa: F401

    sample = io.BytesIO()
    pd.DataFrame({"a": [1]}).to_parquet(sample)
    load(sample)
    pyarrow.set_cpu_count(2)
    pyarrow.set_io_thread_count(2)


def _limit_resources() -> None:
    """Limits the kernel enforces: no core files and, on Linux, address space."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        used = int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
        # Twice the real limit, which the parent watches: this one also counts memory that is
        # reserved but not used, and pyarrow aborts when it runs out.
        limit = used + 2 * MAX_MEMORY_BYTES
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (OSError, ValueError):
        pass  # macOS: the parent watches the memory instead


def _serve() -> None:
    # Replies go to a private descriptor, so nothing a library prints can end up among them.
    replies = os.fdopen(os.dup(1), "w", encoding="ascii")
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)

    def reply(message: str) -> None:
        replies.write(message + "\n")
        replies.flush()

    try:
        _prepare()
    except Exception as e:  # noqa: BLE001 - a broken install can raise anything
        reply(json.dumps({"error": f"{type(e).__name__}: {e}"[:_MAX_REASON_CHARS]}))
        return

    def loop() -> None:
        for line in sys.stdin:
            request = json.loads(line)
            # If the parent is gone it can't stop this process, so the kernel does.
            signal.alarm(int(request["seconds"]) + 5)
            try:
                message = json.dumps(_answer(request) | {"id": request["id"]})
            except MemoryError:
                message = json.dumps({"error": "memory", "id": request["id"]})
            except Exception as e:  # noqa: BLE001 - any bytes may be in the file
                reason = f"{type(e).__name__}: {e}".replace(request["path"], "the file")
                message = json.dumps({"error": reason[:_MAX_REASON_CHARS], "id": request["id"]})
            reply(message)
            signal.alarm(0)

    threading.stack_size(_STACK_BYTES)
    thread = threading.Thread(target=loop)
    thread.start()
    _limit_resources()
    reply(json.dumps({"ready": True}))
    thread.join()
    os._exit(0)  # an ordinary exit can wait for ever for Arrow's threads after an error


# --- the host's side --------------------------------------------------------------------------

class ParquetRefusedError(ValueError):
    """The file could not be read safely, or at all. The message is fit to show."""


class ParquetReaderFailedError(ParquetRefusedError):
    """Reading the file crashed the reader or took too much, which need not be the file's doing."""


class ParquetWorkerUnavailableError(ParquetReaderFailedError):
    """The process that reads Parquet files could not be started; says nothing of the file."""


class _Broken(Exception):
    """The worker did not answer; the message says why."""


class _TooSlow(_Broken):
    pass


def _reap(running: list[subprocess.Popen], owner: int) -> None:
    """Stop every process in ``running`` and collect its exit status."""
    while running:
        proc = running.pop()
        if owner != os.getpid():  # a forked copy of the host: the process is not its child
            continue
        proc.kill()
        proc.wait()
        for stream in (proc.stdin, proc.stdout):
            try:
                stream.close()
            except OSError:  # a request it never read
                pass


class ParquetWorker:
    """One reader process, started on first use and replaced after it dies. Thread-safe:
    requests take turns.

    The process is stopped by ``close()``, after ``_IDLE_SECONDS`` without a request, when this
    object is garbage collected, and when the interpreter exits. A request after that starts a
    new one, so ``close()`` may be called at any time. Every path must already have been
    checked by the host. Raises ``ParquetRefusedError`` for a file that cannot be read.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: list[subprocess.Popen] = []  # one at most; shared with the finalizer
        self._owner = os.getpid()
        self._idle: threading.Timer | None = None
        self._closes = 0
        weakref.finalize(self, _reap, self._running, self._owner)

    def describe(self, path: Path) -> dict[str, Any]:
        """As ``describe()`` above. The reply is checked as strictly as sandbox metadata."""
        reply = self._ask({"op": "describe", "path": str(path)})
        return {"preview": _text(reply.get("preview"), PREVIEW_CHARS + 100),
                "schema": {_text(c, MAX_NAME_CHARS): _text(t, MAX_NAME_CHARS)
                           for c, t in _table(reply.get("schema")).items()},
                "n_rows": _count(reply.get("n_rows")), "n_cols": _count(reply.get("n_cols"))}

    def inspect(self, path: Path, rows: int, stats: bool) -> dict[str, Any]:
        """``head`` (a list of rows), maybe ``head_omitted`` and ``head_truncated``, and
        ``stats`` if asked for."""
        reply = self._ask({"op": "inspect", "path": str(path), "rows": rows, "stats": stats})
        out: dict[str, Any] = {}
        if "head_omitted" in reply:
            out["head_omitted"] = _text(reply["head_omitted"], _MAX_REASON_CHARS)
        if reply.get("head_truncated") is True:
            out["head_truncated"] = True
        head = reply.get("head")
        if (not isinstance(head, list) or len(head) > rows
                or not all(isinstance(row, dict) for row in head)
                or len(json.dumps(head)) > MAX_INSPECT_CHARS):
            raise _malformed()
        out["head"] = _cleaned(head)
        if stats:
            out["stats"] = {}
            for name, column in _table(reply.get("stats")).items():
                if not isinstance(column, dict):
                    raise _malformed()
                low, high, nulls = (column.get(k) for k in ("min", "max", "null_count"))
                out["stats"][_text(name, MAX_NAME_CHARS)] = {
                    "min": _checked_scalar(low), "max": _checked_scalar(high),
                    "null_count": None if nulls is None else _count(nulls)}
        return out

    def check(self, path: Path) -> None:
        """Read the whole file, as ``load()`` is about to, and see that it is not too large."""
        self._ask({"op": "load", "path": str(path)}, MAX_LOAD_SECONDS)

    def close(self) -> None:
        self._closes += 1  # so that the request is not tried again
        for proc in list(self._running):
            proc.kill()  # first, so that a request in progress ends now
        with self._lock:
            self._stop()

    def _stop(self) -> None:
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None
        _reap(self._running, self._owner)

    def _ask(self, request: dict[str, Any], seconds: float | None = None) -> dict[str, Any]:
        seconds = MAX_SECONDS if seconds is None else seconds
        with self._lock:
            if self._idle is not None:
                self._idle.cancel()
                self._idle = None
            if self._owner != os.getpid():
                self._owner = os.getpid()
                self._running = []
                weakref.finalize(self, _reap, self._running, self._owner)
            closes = self._closes
            while True:
                reused = bool(self._running)
                proc = self._process()
                try:
                    reply = _exchange(proc, request, seconds)
                    break
                except (_Broken, OSError) as e:
                    self._stop()
                    # A process that has read other files may have been dying, damaged or short
                    # of memory already, so this file gets one try in a new one.
                    if not reused or isinstance(e, _TooSlow) or closes != self._closes:
                        raise ParquetReaderFailedError(str(e)) from None
                except BaseException:  # interrupted: the answer may still be on its way
                    self._stop()
                    raise
            if (_resident(proc.pid) or 0) > _RECYCLE_BYTES:
                self._stop()
            else:
                self._idle = threading.Timer(_IDLE_SECONDS, _stop_idle,
                                             (weakref.ref(self), proc))
                self._idle.daemon = True
                self._idle.start()
        if "error" in reply:
            raise ParquetRefusedError(_line(reply["error"]))
        return reply

    def _process(self) -> subprocess.Popen:
        """The running process, or a new one. Call with the lock held."""
        if self._running:
            if self._running[0].poll() is None:
                return self._running[0]
            self._stop()
        try:
            return self._start()
        except ParquetWorkerUnavailableError:
            return self._start()

    def _start(self) -> subprocess.Popen:
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-X", "utf8", "-W", "ignore", str(Path(__file__).resolve())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=0, cwd="/", start_new_session=True,
                # Nothing of the host's environment, which may hold keys.
                env={"PATH": "/usr/bin:/bin", "ARROW_DEFAULT_MEMORY_POOL": "system",
                     "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        except (OSError, ValueError, TypeError) as e:
            raise ParquetWorkerUnavailableError(
                f"the Parquet reader could not start: {type(e).__name__}") from None
        self._running.append(proc)
        try:
            hello = _receive(proc, _START_SECONDS)
            problem = None if hello.get("ready") is True else _line(hello.get("error"))
        except _Broken as e:
            problem = str(e)
        if problem is not None:
            self._stop()
            raise ParquetWorkerUnavailableError(f"the Parquet reader could not start: {problem}")
        return proc


def _stop_idle(ref: weakref.ref, proc: subprocess.Popen) -> None:
    worker = ref()
    if worker is not None and worker._lock.acquire(blocking=False):  # else it is in use
        try:
            if worker._running == [proc] and worker._idle is threading.current_thread():
                worker._stop()
        finally:
            worker._lock.release()


def _exchange(proc: subprocess.Popen, request: dict[str, Any],
              seconds: float) -> dict[str, Any]:
    token = secrets.token_hex(8)  # so that no reply can be prepared for a later request
    line = json.dumps(request | {"id": token, "seconds": seconds}) + "\n"
    proc.stdin.write(line.encode())
    reply = _receive(proc, seconds)
    if reply.get("id") != token:
        raise _Broken("the Parquet reader gave a malformed answer")
    if reply.get("error") == "memory":
        raise _Broken(_TOO_MUCH_MEMORY)
    return reply


_TOO_MUCH_MEMORY = f"reading it takes more than {MAX_MEMORY_BYTES >> 20} MiB of memory"


def _receive(proc: subprocess.Popen, seconds: float) -> dict[str, Any]:
    """One reply, while watching the process's time and memory."""
    deadline = time.monotonic() + seconds
    data = b""
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        while not data.endswith(b"\n"):
            if selector.select(_POLL_SECONDS):
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    if _exit_code(proc) in (-signal.SIGPROF, -signal.SIGALRM):
                        raise _TooSlow("converting it to a DataFrame takes too long")
                    raise _Broken("it crashed the Parquet reader")
                data += chunk
                if len(data) > _MAX_REPLY_BYTES:
                    raise _Broken("the Parquet reader's answer is too large")
            if time.monotonic() > deadline:
                raise _TooSlow(f"reading it took more than {seconds:g} s")
            if not data and (_resident(proc.pid) or 0) > MAX_MEMORY_BYTES:
                raise _Broken(_TOO_MUCH_MEMORY)
    try:
        reply = json.loads(data)
    except (ValueError, RecursionError):
        reply = None
    if not isinstance(reply, dict):
        raise _Broken("the Parquet reader gave a malformed answer")
    return reply


def _exit_code(proc: subprocess.Popen) -> int | None:
    try:
        return proc.wait(1)
    except subprocess.TimeoutExpired:
        return None


def _resident(pid: int) -> int | None:
    """Bytes of memory a process uses, or None where that can't be told."""
    if sys.platform == "darwin":
        usage = (ctypes.c_uint64 * 12)()  # struct rusage_info_v0: a UUID, then counters
        if _libproc().proc_pid_rusage(pid, 0, ctypes.byref(usage)):
            return None
        return max(usage[8], usage[9])  # resident size, and with compressed memory
    try:
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * resource.getpagesize()
    except (OSError, ValueError, IndexError):
        return None


def _libproc() -> Any:
    return ctypes.CDLL("/usr/lib/libproc.dylib")


def _malformed() -> ParquetRefusedError:
    return ParquetReaderFailedError("the Parquet reader gave a malformed answer")


def _clean(text: str) -> str:
    return text.encode("utf-8", "replace").decode()  # a lone surrogate can't be written out


def _text(value: Any, limit: int) -> str:
    if not isinstance(value, str) or len(value) > limit:
        raise _malformed()
    return _clean(value)


def _line(value: Any) -> str:
    """An error message from the worker: one printable line."""
    text = value if isinstance(value, str) else "no reason given"
    return "".join(c if c.isprintable() else "?" for c in text[:_MAX_REASON_CHARS])


def _count(value: Any) -> int:
    if type(value) is not int or not 0 <= value < 1 << 63:
        raise _malformed()
    return value


def _table(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or len(value) > MAX_SCHEMA_COLS:
        raise _malformed()
    return value


def _checked_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, float)):
        return value
    if isinstance(value, int) and -1 << 64 < value < 1 << 64:
        return value
    return _text(value, MAX_SCALAR_CHARS)


def _cleaned(value: Any) -> Any:
    """JSON data whose size is already bounded, with every string cleaned."""
    return json.loads(_clean(json.dumps(value, ensure_ascii=False)))


if __name__ == "__main__":
    _serve()
