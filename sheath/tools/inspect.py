"""inspect_handle: on-demand deeper look at a stored handle (more preview / stats).

Everything here is bounded and none of it materializes a handle: text and JSON are read
with a capped read, a dataframe contributes only its first record batch and its footer
statistics. Handle bytes may have been written by sandboxed code.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..handles import ColumnStatistics, first_group_too_large, parquet_statistics
from ..session import Session

_MAX_ROWS = 100
_MAX_INSPECT_CHARS = 20_000
_MAX_STATS_COLS = 200
_MAX_SCALAR_CHARS = 200


def inspect_handle(session: Session, handle_id: str, rows: int = 20,
                   stats: bool = False) -> dict:
    """Return a deeper view of a handle than its summary: up to ``rows`` (1..100) preview
    lines for text/json, or head rows for a dataframe. ``stats=True`` adds per-column
    min/max/null_count for a dataframe, taken from the file's footer statistics."""
    handle = session.store.manifest_handles()[handle_id]  # raises KeyError if unknown
    path = session.store.verify(handle_id)                # digest check, no load
    rows = max(1, min(int(rows), _MAX_ROWS))
    out = handle.summary(_MAX_INSPECT_CHARS)
    if handle.kind == "dataframe":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        too_large = first_group_too_large(pf)
        if too_large is not None:
            # Arrow decodes the whole first row group regardless of batch size.
            head = []
            out["head_omitted"] = f"first row group is {too_large} bytes; inspect it in run_python"
            batch = None
        else:
            batch = next(pf.iter_batches(batch_size=rows), None)
            head = batch.to_pandas().to_dict(orient="records") if batch is not None else []
        kept = len(head)
        while kept > 1 and len(json.dumps(head[:kept], default=str)) > _MAX_INSPECT_CHARS:
            kept //= 2
        if kept < len(head):
            out["head_truncated"] = True
        head = head[:kept]
        if len(json.dumps(head, default=str)) > _MAX_INSPECT_CHARS:
            # A single row is still too large: show it as clipped text, not as data.
            head = [{"row_text": json.dumps(head[0], default=str)[:_MAX_INSPECT_CHARS - 100]}]
            out["head_truncated"] = True
        out["head"] = head
        if stats:
            out["stats"] = _footer_stats(path, pf.schema)
    elif handle.kind == "binary":
        pass                                              # the summary preview is all there is
    else:
        with path.open(encoding="utf-8", errors="replace") as f:
            text = f.read(_MAX_INSPECT_CHARS)
        out["preview"] = "\n".join(text.splitlines()[:rows])
    return out


def _scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:_MAX_SCALAR_CHARS]


def _footer_stats(path: Path, schema: Any) -> dict[str, dict[str, Any]]:
    """Per-column min / max / null_count aggregated over row groups, from the footer.

    No data page is read. The figures come from sheath's own reading of the footer: pyarrow
    aborts the process on some malformed statistics, and sandboxed code may have written them.
    ``schema`` is the file's ``ParquetSchema``.
    """
    groups = parquet_statistics(path, _MAX_STATS_COLS)
    out: dict[str, dict[str, Any]] = {}
    for j in range(min(len(schema), _MAX_STATS_COLS)):
        column = schema.column(j)
        found = [(rows, statistics[j]) for rows, statistics in groups]
        out[str(column.path)[:128]] = _combine(found, *_decoder(column))
    return out


def _combine(groups: list[tuple[int, ColumnStatistics | None]],
             decode: Callable[[Any], Any], signed: bool = True) -> dict[str, Any]:
    """One column's figures, from (rows, statistics) for each row group. ``min``/``max`` are reported only when every non-empty row group
    carries them (an all-null group contributes nothing) and they are readable and comparable;
    otherwise they are ``None`` rather than a partial answer. ``null_count`` is ``None`` when any
    non-empty row group lacks it.
    """
    lo = hi = None
    known = True                       # min/max still trustworthy (sticky once False)
    nulls: int | None = 0
    for rows, st in groups:
        if rows == 0:
            continue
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
        if st.min is not None and st.max is not None:
            try:
                if st.legacy and not signed:
                    raise ValueError("written in an order that may be wrong for this type")
                low, high = decode(st.min), decode(st.max)
                lo = low if lo is None or low < lo else lo
                hi = high if hi is None or high > hi else hi
            except Exception:  # noqa: BLE001 - unreadable, out of range or incomparable
                known = False
        elif st.null_count != rows:    # not merely all-null: stats are missing
            known = False
    if not known:
        lo = hi = None
    return {"min": _scalar(lo), "max": _scalar(hi), "null_count": nulls}


_NUMBERS = {"BOOLEAN": "<?", "INT32": "<i", "INT64": "<q", "FLOAT": "<f", "DOUBLE": "<d"}
_UNITS = {"milliseconds": "ms", "microseconds": "us", "nanoseconds": "ns"}


def _decoder(column: Any) -> tuple[Callable[[bytes], Any], bool]:
    """How to read a min or max of a Parquet column, and whether its values are signed numbers."""
    import pyarrow as pa

    physical = column.physical_type
    logical = json.loads(column.logical_type.to_json())
    kind, unit = logical.get("Type"), _UNITS.get(logical.get("timeUnit"))
    if kind == "Decimal":
        order = "little" if physical in _NUMBERS else "big"

        def decimal(raw: bytes) -> Decimal:
            number = int.from_bytes(raw, order, signed=True)
            return Decimal((int(number < 0), tuple(map(int, str(abs(number)))), -column.scale))

        return decimal, True
    if physical not in _NUMBERS:
        return (bytes.decode if kind in ("String", "Enum", "JSON") else bytes), False
    code, signed = _NUMBERS[physical], logical.get("isSigned", True)
    if not signed:
        code = code.upper()

    def number(raw: bytes) -> Any:
        return struct.unpack(code, raw)[0]

    target = {"Date": lambda: pa.date32(),
              "Time": lambda: pa.time32(unit) if physical == "INT32" else pa.time64(unit),
              "Timestamp": lambda: pa.timestamp(unit, "UTC" if logical["isAdjustedToUTC"] else None),
              }.get(kind)
    if target is None:
        return number, signed
    stored = pa.int32() if physical == "INT32" else pa.int64()
    return (lambda raw: pa.scalar(number(raw), stored).cast(target()).as_py()), True
