"""Injected into the sandbox subprocess as the top-level module ``sheath_sandbox``.

Communicates with the parent sheath only via env vars and a per-run exchange directory:
  SHEATH_ROOT             session root directory (handles/ and inputs/ are read-only here)
  SHEATH_RUN_DIR          this run's exchange directory; the only place to hand data back
  SHEATH_PUBLISH_ENABLED  "1" when the host accepts publish() requests

Files in SHEATH_RUN_DIR:
  registry.json      { handle_id: {kind, path} } for existing handles (read)
  new_handles.jsonl  one record per save() (appended)
  emit.json          the emit() payload (written)
  publish.jsonl      one record per publish() (appended)
  save_<n><ext>      save() payloads; the parent moves them into handles/
"""

from __future__ import annotations

import base64
import collections
import contextlib
import enum
import itertools
import json
import os
import re
import secrets
import sys
from collections.abc import Callable, Iterator
from itertools import chain, compress
from pathlib import Path
from typing import Any

import _normalize  # beside this file, which is on the sandbox's path

_ROOT = Path(os.environ["SHEATH_ROOT"])
_RUN = Path(os.environ["SHEATH_RUN_DIR"])
_REGISTRY = json.loads((_RUN / "registry.json").read_text(encoding="utf-8"))
_NEW = _RUN / "new_handles.jsonl"
_EMIT = _RUN / "emit.json"
_PUBLISH = _RUN / "publish.jsonl"
_SAVED_THIS_RUN: set[str] = set()  # ids written by save() in this process
_FILE_NUMBERS = itertools.count(1)
_EMIT_FRAME_BYTES = 8192        # a larger frame is saved instead of emitted
_EMIT_BYTES = 512 * 1024        # so is any other larger payload
_MAX_FIELD_CHARS = 200          # the parent cuts note and source to this
# Mirrors sheath.handles.HANDLE_ID_RE. Ergonomics only: the parent enforces it for real.
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def load(handle_id: str) -> Any:
    meta = _REGISTRY[handle_id]
    path = _ROOT / meta["path"]
    kind = meta["kind"]
    if kind == "dataframe":
        import pandas as pd
        return pd.read_parquet(path)
    if kind == "json":
        return json.loads(path.read_text(encoding="utf-8"))
    if kind == "binary":
        return str(path)  # binary file: hand back the path to open with pandas/Docling/etc.
    return path.read_text(encoding="utf-8")


def save(handle_id: str, obj: Any, source: str = "run_python") -> str:
    """Write ``obj`` into the run directory and tell the parent it exists.

    A frame is stored as Parquet, or as JSON if Parquet rejects it; text as text; anything
    else as JSON or, failing that, as its text. ``load(id)`` gives the data back, and the
    handle's note says what changed. Raises ValueError if the value can't be written.

    Only id/kind/file/source/note are reported: the parent moves the file into handles/ and
    derives every other field that reaches model context from its bytes, so there is nothing
    to keep in sync here and nothing this side can misreport.
    """
    # Ergonomics for honest code only, NOT a security control: a hostile child can skip
    # save() and write the control file directly. The parent's checks are the boundary.
    if not isinstance(handle_id, str) or not _ID_RE.match(handle_id):
        raise ValueError(
            f"invalid handle id {handle_id!r}: use letters, digits, '_', '-', '.', "
            f"starting with a letter or digit, at most 64 characters")
    if handle_id in _REGISTRY or handle_id in _SAVED_THIS_RUN:
        raise ValueError(
            f"handle id {handle_id!r} already exists and handles are immutable; "
            f"save under a new id"
        )
    with _readable_errors(f"save({handle_id!r})"):
        kind, data, note = _convert(obj)
        _store(handle_id, kind, data, note, str(source))
    return handle_id


def emit(obj: Any) -> None:
    """Return ``obj`` as the run's result.

    A small frame becomes a list of row records. A larger frame, or any other value over
    512 KiB, is saved instead, and the result is ``{"handle": id}``, plus ``n_rows`` and
    ``n_cols`` for a frame. Raises ValueError if the value can't be written.
    """
    with _readable_errors("emit()"):
        text = _result_text(obj)
        _write(_EMIT, lambda path: path.write_text(text, encoding="utf-8"))


@contextlib.contextmanager
def _readable_errors(what: str) -> Iterator[None]:
    """One line the model can act on, in place of a traceback through this file."""
    try:
        yield
    except OSError:  # e.g. a full disk; it already says so
        raise
    except UnicodeError:
        raise ValueError(f"{what}: the text is not valid Unicode") from None
    except (_normalize.TooLarge, _normalize.Unconvertible) as e:
        raise ValueError(f"{what}: {e}") from None
    except (Exception, SystemExit) as e:  # SystemExit: the value's own code may raise it
        raise ValueError(f"{what}: could not write the value ({type(e).__name__})") from None


def _convert(obj: Any) -> tuple[str, Any, str | None]:
    """(kind, data, note). ``data`` is a frame, JSON text, or text (as str or bytes)."""
    if type(obj) is str:
        return "text", obj, None
    if isinstance(obj, (bytes, bytearray, memoryview)):  # the parent accepts no binary files
        return "text", base64.b64encode(bytes(obj)), (
            "bytes stored as base64 text; decode with base64.b64decode(load(id))")
    quick = _quick_json(obj)
    if quick is not None:
        plain = type(obj) in (dict, list)
        return "json", quick, None if plain else f"stored as JSON from {type(obj).__name__}"
    n = _normalize.normalize(obj)
    return n.kind, json.dumps(n.value) if n.kind == "json" else n.value, n.note


def _quick_json(obj: Any) -> str | None:
    """What ``normalize()`` would give as JSON, several times faster, for ordinary nested data;
    ``None`` for anything else."""
    walk = _normalize._Walk(None)
    try:
        if _is_ordinary(obj):
            return json.dumps(obj, default=lambda value: walk.scalar(value, 0))
    except Exception:  # e.g. a huge int; normalize() deals with it
        pass
    return None


_MAPS = {dict, collections.defaultdict, collections.OrderedDict, collections.Counter}
_CONTAINERS = _MAPS | {list, tuple}
_ATOMS = {str, int, float, bool, type(None)}


def _is_ordinary(obj: Any) -> bool:
    """Whether ``obj`` is only builtin containers of scalars, with keys JSON keeps apart, no
    deeper than the converter allows, and with no container met twice on a level (so shared
    references can't multiply). Reads types only, a level at a time and in C, to stay cheap."""
    if type(obj) not in _CONTAINERS:
        return False
    level = [obj]
    for _ in range(_normalize.MAX_DEPTH):
        maps = [c for c in level if type(c) in _MAPS]
        if set(map(type, chain.from_iterable(maps))) - {str} and not all(
                set(map(type, m)) in ({str}, {int}) for m in maps if m):
            return False
        values = [*map(dict.values, maps), *(c for c in level if type(c) not in _MAPS)]
        others = set(map(type, chain.from_iterable(values))) - _ATOMS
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
    return (issubclass(cls, _normalize._SCALARS)
            or (np is not None and issubclass(cls, np.generic))
            or (pd is not None and cls is type(pd.NA)))


def _arrow_can_follow(frame: Any) -> bool:
    """Whether no cell is nested too deeply, or without end. pyarrow follows nested cells with
    no limit of its own, and the stack overflow kills the process."""
    np = sys.modules["numpy"]
    nested = (list, tuple, dict, set, frozenset, collections.deque, np.ndarray)
    kinds = {}  # whether each type met is one of those

    def inside(values: Any) -> Iterator[Any]:
        for cls in set(map(type, values)) - kinds.keys():
            kinds[cls] = issubclass(cls, nested)
        return compress(values, map(kinds.__getitem__, map(type, values)))

    level: list = []
    for i, dtype in enumerate(frame.dtypes):
        if isinstance(dtype, np.dtype) and dtype.kind == "O":
            level.extend(inside(frame.iloc[:, i].to_numpy()))
    for _ in range(_normalize.MAX_DEPTH):
        if not level:
            return True
        below: dict[int, Any] = {}
        for value in level:
            if isinstance(value, np.ndarray) and value.dtype != object:
                continue
            items = (list(dict.values(value)) if isinstance(value, dict)
                     else value.ravel().tolist() if isinstance(value, np.ndarray) else value)
            below.update((id(v), v) for v in inside(items))
        level = list(below.values())
    return not level


def _write(path: Path, write: Callable[[Path], Any]) -> None:
    """``write(path)``, leaving no partial file behind if it fails."""
    try:
        write(path)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _store(handle_id: str, kind: str, data: Any, note: str | None, source: str = "run_python",
           as_json: Any = None) -> None:
    """Write the payload and its record. ``as_json`` is what ``frame_as_json()`` already gave
    for the frame, or the exception it raised: an iterator in a cell can't be read twice."""
    stem = f"save_{next(_FILE_NUMBERS)}"
    if kind == "dataframe":
        path = _RUN / f"{stem}.parquet"
        try:
            if not _arrow_can_follow(data):
                raise ValueError("nested too deeply for Parquet")
            _write(path, data.to_parquet)
        except (OSError, MemoryError):
            raise
        except Exception:  # pandas and pyarrow raise many types
            if isinstance(as_json, Exception):
                raise as_json
            as_json = as_json or _normalize.frame_as_json(data)
            # The recipe goes first, so that cutting the note never cuts it.
            note = "; ".join(n for n in (as_json.note, note) if n)
            kind, data = "json", json.dumps(as_json.value)
    if kind != "dataframe":
        path = _RUN / (stem + (".json" if kind == "json" else ".txt"))
        _write(path, lambda p: p.write_bytes(data) if isinstance(data, bytes)
               else p.write_text(data, encoding="utf-8"))
    record = {"id": handle_id, "kind": kind, "file": path.name,
              "source": source[:_MAX_FIELD_CHARS]}
    if note:
        record["note"] = note[:_MAX_FIELD_CHARS]
    with _NEW.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    _SAVED_THIS_RUN.add(handle_id)


def _result_text(obj: Any) -> str:
    """The JSON to emit for ``obj``: the value itself, or the handle it was saved under."""
    if isinstance(obj, (bytes, bytearray, memoryview)):
        size = obj.nbytes if isinstance(obj, memoryview) else len(obj)
        text = json.dumps(str(bytes(obj))) if size <= _EMIT_BYTES else None
        if text is not None and len(text) <= _EMIT_BYTES:
            return text
    kind, data, note = _convert(obj)
    result: dict[str, Any] = {}
    as_json = None
    if kind == "dataframe":
        text, as_json = _small_frame(obj, data)
        if text is not None:
            return text
        result = {"n_rows": int(data.shape[0]), "n_cols": int(data.shape[1])}
    elif len(data) <= _EMIT_BYTES:
        text = data if kind == "json" else json.dumps(
            data.decode("ascii") if isinstance(data, bytes) else data)
        if len(text) <= _EMIT_BYTES:
            return text
    handle_id = f"result-{secrets.token_hex(4)}"
    while handle_id in _REGISTRY or handle_id in _SAVED_THIS_RUN:
        handle_id = f"result-{secrets.token_hex(4)}"
    _store(handle_id, kind, data, note, as_json=as_json)
    return json.dumps({"handle": handle_id, **result})


def _small_frame(obj: Any, frame: Any) -> tuple[str | None, Any]:
    """(JSON to emit for a small frame, or ``None`` to save it; ``as_json`` for _store()).

    ``obj`` is what the frame was made from. An array's column names were made up, so it is
    shown as a list; anything else as row records, with any real index as columns.
    """
    if max(frame.size, len(frame)) > _EMIT_FRAME_BYTES:  # each value takes at least a byte
        return None, None
    pd, np = sys.modules["pandas"], sys.modules["numpy"]
    index = frame.index
    try:
        # A bool or float index can equal 0, 1, ... without being the default one.
        default = (index.name is None and index.dtype.kind in "iu"
                   and index.equals(pd.RangeIndex(len(index))))
        flat = frame if default else frame.reset_index()
        if not flat.columns.is_unique:
            return None, None
    except Exception:  # e.g. an index level named like a column
        return None, None
    try:
        as_json = _normalize.frame_as_json(flat)
    except ValueError as e:
        return None, e
    rows = as_json.value["data"]
    if not isinstance(obj, (pd.DataFrame, pd.Series)) and list(frame.columns) == ["value"]:
        shown: list = [row[0] for row in rows]
    elif isinstance(obj, np.ndarray) and not obj.dtype.names:
        shown = rows
    else:
        try:
            names = list(_normalize.normalize(dict.fromkeys(flat.columns)).value)
        except ValueError:
            return None, as_json
        if len(names) < flat.shape[1]:  # names that JSON would write alike
            return None, as_json
        if len(rows) * sum(map(len, names)) > _EMIT_FRAME_BYTES:  # before writing them out
            return None, as_json
        shown = [dict(zip(names, row)) for row in rows]
    text = json.dumps(shown)
    return (text if len(text) <= _EMIT_FRAME_BYTES else None), as_json


def publish(path: str, name: str | None = None, description: str | None = None) -> None:
    """Ask the host to deliver a finished workspace file to the user.

    The request is recorded here and processed by the parent after this script exits cleanly
    (the parent re-validates it; this side is not trusted). Raises if the host has not enabled
    publishing for this session.
    """
    if os.environ.get("SHEATH_PUBLISH_ENABLED") != "1":
        raise RuntimeError("publishing is not enabled for this session "
                           "(the host has not configured a publish callback)")
    p = os.path.abspath(os.fspath(path))
    root = os.path.abspath(str(_ROOT))
    if os.path.commonpath([p, root]) == root:
        p = os.path.relpath(p, root)   # convenience: /workspace/x -> x (not a trust step)
    with _PUBLISH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"path": p, "name": name, "description": description}) + "\n")
