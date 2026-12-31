"""inspect_handle: on-demand deeper look at a stored handle (more preview / stats).

Everything here is bounded and none of it materializes a handle: text and JSON are read
with a capped read, a dataframe contributes only its first record batch and its footer
statistics. Handle bytes may have been written by sandboxed code, so a dataframe is read by
a separate process (``parquet_worker``).
"""

from __future__ import annotations

from ..parquet_worker import MAX_INSPECT_CHARS, MAX_ROWS, ParquetRefusedError
from ..session import Session
from ..trust import note_label


def inspect_handle(session: Session, handle_id: str, rows: int = 20,
                   stats: bool = False) -> dict:
    """Return a deeper view of a handle than its summary: up to ``rows`` (1..100) preview
    lines for text/json, or head rows for a dataframe. ``stats=True`` adds per-column
    min/max/null_count for a dataframe, taken from the file's footer statistics."""
    handle = session.store.manifest_handles()[handle_id]  # raises KeyError if unknown
    note_label(session.store.trust_of(handle_id))
    path = session.store.verify(handle_id)                # digest check, no load
    rows = max(1, min(int(rows), MAX_ROWS))
    out = handle.as_result(MAX_INSPECT_CHARS)
    if handle.kind == "dataframe":
        try:
            out |= session.store.inspect_dataframe(handle_id, rows, stats)
        except ParquetRefusedError as e:
            out |= {"head": [], "error": f"the data could not be read: {e}"}
    elif handle.kind == "binary":
        pass                                              # the summary preview is all there is
    else:
        with path.open(encoding="utf-8", errors="replace") as f:
            text = f.read(MAX_INSPECT_CHARS)
        out["preview"] = "\n".join(text.splitlines()[:rows])
    return out
