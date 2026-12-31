"""inspect_handle: on-demand deeper look at a stored handle (more preview / stats).

Everything here is bounded and none of it materializes a handle: text and JSON are read
with a capped read, a dataframe contributes only its first record batch and its footer
statistics. Handle bytes may have been written by sandboxed code, so a dataframe is read by
a separate process (``parquet_worker``).

With the content screen on, one ``file_io`` section covers the label, the check and the read, so
no script of this session comes between them. Text and JSON are checked again on the open file. A
dataframe is not: the reader opens it by its path, so a script of another session on the same root
could swap the file in between, and the label would be that of the bytes checked. Without the screen
no lock is taken: a handle can be inspected while a script runs, or while the sandbox is
quarantined.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TextIO

from ..nofollow import open_file
from ..parquet_worker import MAX_INSPECT_CHARS, MAX_ROWS, ParquetRefusedError
from ..session import Session
from ..trust import claim_only_handles, current_call, note_label


def inspect_handle(session: Session, handle_id: str, rows: int = 20,
                   stats: bool = False) -> dict:
    """Return a deeper view of a handle than its summary: up to ``rows`` (1..100) preview
    lines for text/json, or head rows for a dataframe. ``stats=True`` adds per-column
    min/max/null_count for a dataframe, taken from the file's footer statistics."""
    if current_call() is None:
        return _inspect(session, handle_id, rows, stats)
    with session.file_io():
        return _inspect(session, handle_id, rows, stats)


def _inspect(session: Session, handle_id: str, rows: int, stats: bool) -> dict:
    handle = session.store.manifest_handles()[handle_id]  # raises KeyError if unknown
    note_label(session.store.trust_of(handle_id))
    path = session.store.verify(handle_id)                # digest check, no load
    rows = max(1, min(int(rows), MAX_ROWS))
    out = handle.summary(MAX_INSPECT_CHARS)
    if handle.kind == "dataframe":
        try:
            out |= session.store.inspect_dataframe(handle_id, rows, stats)
        except ParquetRefusedError as e:
            out |= {"head": [], "error": f"the data could not be read: {e}"}
    elif handle.kind == "binary":
        pass                                              # the summary preview is all there is
    else:
        with _open_text(session, path) as f:
            text = f.read(MAX_INSPECT_CHARS)
        out["preview"] = "\n".join(text.splitlines()[:rows])
    claim_only_handles(handle.shows_only_itself)   # the model has given the id itself
    return out


def _open_text(session: Session, path: Path) -> TextIO:
    """Open a handle's file. During a call that has a ``CallTrust``, what is opened is checked
    again: a script of another session on the root may have replaced it since."""
    if current_call() is None:
        return path.open(encoding="utf-8", errors="replace")
    rel = path.relative_to(session.root).as_posix()
    fd = open_file(session.root, path, os.O_RDONLY, rel)
    try:
        session.store.verify_file(rel, fd=fd)
        return open(fd, encoding="utf-8", errors="replace")
    except BaseException:
        os.close(fd)
        raise
