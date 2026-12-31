"""Typed handles: large data lives on disk; only a lightweight summary enters context."""

from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from . import parquet_worker, workspace
from .parquet_worker import (
    ParquetReaderFailedError,
    ParquetRefusedError,
    ParquetWorker,
    ParquetWorkerUnavailableError,
)
from .nofollow import open_file
from .paths import PathEscapesRootError, safe_path
from .runtime._normalize import (
    Normalized,
    TooLarge,
    Unconvertible,
    frame_as_json,
    parquet_can_hold,
    parquet_fits,
)
from .trust import (TRUSTED, UNTRUSTED, TrustMark, claim_only_handles, current_call,
                    note_handle)

_PREVIEW_CHARS = 800  # uploaded-input previews
# json and text previews: whole up to this many characters, else the head and the tail.
_TEXT_WHOLE_CHARS = 2000
_TEXT_END_CHARS = 1000
_TAIL_READ_BYTES = 4 * _TEXT_END_CHARS  # a UTF-8 character is at most 4 bytes
_SUMMARY_CHARS = 4000
_MAX_NOTE_CHARS = 200
_SUMMARY_STRING_CHARS = 500  # serialized; source and note are cut first in a long summary
# Summary fields that may be cut short once the schema and preview have been. ``id``, ``kind``
# and the counts are never touched.
_TRIMMABLE = ("source", "note", "description", "content_type", "path", "input_id")
_MAX_SOURCE_CHARS = 200
_DIGEST_BYTES = 64 * 1024
_MAX_RELOAD_S = 30.0  # describing the dataframes of a reopened store, plus the last of them
_MAX_LEGACY_MANIFEST_BYTES = 8 * 1024 * 1024   # migration reads the old, sandbox-writable file
# Uploaded-input previews: raw first lines, for text-like extensions only. Never parsed.
_TEXT_PREVIEW_EXTS = {".csv", ".tsv", ".txt", ".json", ".md"}
_PREVIEW_LINES = 5
_PREVIEW_READ_BYTES = 4096

# Ids that sandboxed code may name a handle with. One path segment, no leading dot, so the
# id can be used directly as a filename stem under handles/.
# Use fullmatch(): "$" would also match before a final newline.
HANDLE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_KIND_EXT = {"dataframe": ".parquet", "json": ".json", "text": ".txt"}
_AUTO_ID_RE = re.compile(r"h[0-9]+")   # as ``_new_id`` makes them, and fullmatch() here too


_DIGEST_TAG = "v2:"
_log = logging.getLogger(__name__)


def _digest_file(path: Path) -> str:
    """Integrity digest for a handle's bytes: ``"v2:"`` + sha256 over the file's length, its
    first ``_DIGEST_BYTES`` (64 KiB) and its last ``_DIGEST_BYTES``.

    **Coverage, exactly.** A file of 128 KiB or less is hashed *in its entirety*: an edit at
    any offset is detected. A larger file is covered by its length, its first 64 KiB and its
    last 64 KiB. A length-preserving edit to the **middle** of a file larger than 128 KiB
    (the bytes between offset 64 KiB and ``size - 64 KiB``) is **not detected**. This is not
    a whole-file integrity check.

    The tail is covered because a parquet footer -- the schema and row count the summary
    reports -- lives there, and the head alone left it unprotected.

    **Why not a whole-file hash.** The describers read only a bounded window so a
    multi-gigabyte handle can be described cheaply; hashing the whole file on every ``get()``
    would throw that away. The residual above is the stated price.

    **Boundary handling.** For ``size <= 2 * _DIGEST_BYTES`` the two windows would overlap
    or touch, so the file is read once, whole, and hashed once (no byte is hashed twice). For
    larger files the head and tail windows are disjoint, read with one seek on one open
    handle. The size is taken from that open handle, so the length hashed is the length read.

    **Format tag.** The ``v2:`` prefix distinguishes this from the earlier untagged
    (length + first 64 KiB) digests. A digest recorded in the old format therefore never
    equals a current one: it fails verification (a false failure) rather than passing
    (a false pass). Handle digests are re-derived on rehydrate, so this only affects a
    digest held across a code upgrade within one process.
    """
    with path.open("rb") as f:
        return _digest_fd(f.fileno())


def _digest_fd(fd: int) -> str:
    """``_digest_file`` of an already open file. Its read position is not moved."""
    h = hashlib.sha256()
    size = os.fstat(fd).st_size
    h.update(f"{size}:".encode())     # as in _digest_bytes
    if size <= 2 * _DIGEST_BYTES:
        h.update(_pread(fd, 2 * _DIGEST_BYTES + 1, 0))   # + 1: a file that grew differs
    else:
        h.update(_pread(fd, _DIGEST_BYTES, 0))
        h.update(_pread(fd, _DIGEST_BYTES, size - _DIGEST_BYTES))
    return _DIGEST_TAG + h.hexdigest()


def _digest_bytes(data: bytes) -> str:
    """The digest of a file of at most ``2 * _DIGEST_BYTES`` that holds ``data``."""
    return _DIGEST_TAG + hashlib.sha256(f"{len(data)}:".encode() + data).hexdigest()


def _pread(fd: int, length: int, offset: int) -> bytes:
    """Up to ``length`` bytes at ``offset``, fewer only at the end of the file."""
    data = bytearray()
    while len(data) < length:
        chunk = os.pread(fd, length - len(data), offset + len(data))
        if not chunk:
            break
        data += chunk
    return bytes(data)


def file_signature(st: os.stat_result) -> tuple[int, int, int, int, int]:
    """Which file this is and when it last changed. Unlike the modification time, the change
    time cannot be set back by the process that changed the file."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _joined(*notes: str | None) -> str | None:
    """One note from several, the most important first: a long note is cut at the end."""
    return "; ".join(note for note in notes if note) or None


def _stored_label(record: Any) -> str:
    """The trust label in a manifest record that only sheath can have written. One that is
    missing (an older version's) or is anything else is untrusted. It is only a claim until the
    digest beside it is compared with the file's: another session on the root may have replaced
    the file, and the record be saved again by one that does not know."""
    known = isinstance(record, dict) and record.get("trust") == TRUSTED
    return TRUSTED if known else UNTRUSTED


class HandleTamperedError(RuntimeError):
    """Raised when a handle's bytes changed after its metadata was derived.

    Not a recoverable condition: the summary the model is holding describes data that is no
    longer on disk, so continuing would feed it content nothing has vouched for.
    """

    def __init__(self, handle_id: str, path: str) -> None:
        super().__init__(
            f"handle {handle_id!r} ({path}) changed on disk after it was created: its "
            f"content digest no longer matches the one recorded when its metadata was "
            f"derived. The summary already in context describes different bytes. This is a "
            f"tamper signal, not a recoverable condition -- save a new handle instead of "
            f"overwriting an existing one."
        )
        self.handle_id = handle_id


class HandleUncheckedError(RuntimeError):
    """Raised when a file named by path cannot be opened to see whether it is a handle's."""


class HandleIdReuseError(ValueError):
    """Raised when adopting an id that already exists. Handles are immutable.

    Subclasses ValueError so every existing `except ValueError` caller keeps working;
    ingestion catches it by type to report it rather than silently skipping.
    """

    def __init__(self, handle_id: str) -> None:
        super().__init__(f"handle id {handle_id!r} already exists; handles are immutable")
        self.handle_id = handle_id


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8", errors="surrogatepass"))


def _head_tail(handle_id: str, head: str, tail: str, size: int) -> str:
    """The two ends of a ``size``-byte file around a count of the bytes not shown."""
    omitted = max(0, size - _utf8_len(head) - _utf8_len(tail))
    return f"{head}\n… {omitted} bytes omitted; full content in {handle_id} …\n{tail}"


def _clip(text: str, length: int) -> str:
    """``text`` if it has at most ``length`` characters, else cut to that with a final "…"."""
    return text if len(text) <= length else text[:length - 1] + "…"


def _fit(out: dict[str, Any], n: int, max_chars: int,
         build: Callable[[int], dict[str, Any]]) -> None:
    """Update ``out`` with ``build(k)`` for the largest ``k`` in ``0..n`` that keeps its JSON
    within ``max_chars`` (``build(0)`` if none does). The size must not shrink as ``k`` grows."""
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(json.dumps(out | build(mid))) <= max_chars:
            lo = mid
        else:
            hi = mid - 1
    out.update(build(lo))


@dataclass
class Handle:
    id: str
    kind: str  # "json" | "text" | "dataframe" | "binary"
    path: str  # POSIX path relative to the session root
    source: str
    bytes: int
    preview: str
    schema: dict[str, str] | None = None
    n_rows: int | None = None
    n_cols: int | None = None
    input_id: str | None = None       # host-supplied id of an uploaded input
    content_type: str | None = None   # advisory type of an uploaded input
    description: str | None = None    # host-supplied description of an uploaded input
    # Integrity only, never shown to the model. ``None`` means nothing was recorded (a
    # Handle built by hand, or a record predating digests) -- get() then has nothing to
    # compare against and reads anyway.
    digest: str | None = None
    note: str | None = None           # how the stored data differs from what was returned
    # The two ends of a json/text file too long to preview whole, kept so that a shorter
    # preview can still count the omitted bytes exactly. Never shown as a field.
    ends: tuple[str, str] | None = None
    # ``trusted`` or ``untrusted`` (see ``sheath.trust``), set by the store when the handle is
    # made. ``None``, on a Handle built by hand, counts as untrusted.
    trust: str | None = None

    def record(self) -> dict[str, Any]:
        """Every field worth persisting, untrimmed. None fields are dropped, except that the
        trust label is always there.

        The digest is dropped too: it is an internal integrity field, 64 hex characters of
        pure noise in model context, and it is re-derived from the file on rehydration. The
        manifest has it, only to tell which bytes the trust label was given for.
        """
        return {k: v for k, v in asdict(self).items()
                if v is not None and k not in ("digest", "ends")} | {
                    "trust": self.trust or UNTRUSTED}

    def summary(self, max_chars: int = _SUMMARY_CHARS) -> dict[str, Any]:
        """Context-facing view, at most ``max_chars`` long as serialized by ``json.dumps``.

        A view over the limit is cut in this order, only as far as it needs: ``source`` and
        ``note`` to 500 characters of JSON each; schema columns from the end, sparing those that fit in
        half the limit; the preview; then the remaining columns and any other long string.
        ``id``, ``kind``, ``n_rows`` and ``n_cols`` are always kept, so a limit smaller than
        those need cannot be met.

        During a tool call that has a ``CallTrust`` (the content screen is on), the handle is
        noted as text in its result, and the view has two more fields that are always kept:
        ``trust`` and, once the handle has been screened, ``screen``.
        """
        call = current_call()
        if call is None:
            return self.view(max_chars)
        label = TRUSTED if self.trust == TRUSTED else UNTRUSTED
        note_handle(self.id, label)
        verdict = call.verdict_of(self.id)
        return self.view(max_chars, {"trust": label}
                         | ({} if verdict is None else {"screen": verdict}))

    def as_result(self, max_chars: int = _SUMMARY_CHARS) -> dict[str, Any]:
        """``summary()``, for a tool whose whole result it is. The handle's id must be one that
        sheath chose."""
        claim_only_handles(self.shows_only_itself)
        return self.summary(max_chars)

    @property
    def shows_only_itself(self) -> bool:
        """Whether all text in the summary, apart from the id, is screened with the content, as
        ``source``, ``note`` and ``description`` are. Not so for the column names of a dataframe,
        the file name of an upload and the extension of a binary file."""
        return (self.kind in ("json", "text")
                and self.path == f"handles/{self.id}{_KIND_EXT[self.kind]}")

    @property
    def has_auto_id(self) -> bool:
        """Whether sheath may have chosen the id. One that a script chose can say something."""
        return _AUTO_ID_RE.fullmatch(self.id) is not None

    def view(self, max_chars: int = _SUMMARY_CHARS,
             labels: dict[str, str] | None = None) -> dict[str, Any]:
        """What ``summary()`` returns, for a caller that does not put it in a tool's result:
        nothing is noted. ``labels`` are the fields that a call adds; without them it is the
        same whether one is bound or not."""
        out = self.record()
        del out["trust"]
        out |= labels or {}
        columns = list((self.schema or {}).items())
        total = len(columns) if self.n_cols is None else self.n_cols
        if self.schema is not None and total > len(columns):
            out["schema_omitted"] = total - len(columns)

        def fits() -> bool:
            return len(json.dumps(out)) <= max_chars

        def drop_columns(floor: int) -> None:
            """Drop columns from the end, as needed, but keep at least the first ``floor``."""
            shown = len(out.get("schema") or {})
            if not fits() and shown > floor:
                _fit(out, shown - floor, max_chars,
                     lambda k: {"schema": dict(columns[:floor + k]),
                                "schema_omitted": total - floor - k})

        if fits():
            return out
        for key in ("source", "note"):
            if isinstance(out.get(key), str):
                text, part = out[key], {key: out[key]}
                limit = len(json.dumps({key: ""})) - len('""') + _SUMMARY_STRING_CHARS
                if len(json.dumps(part)) > limit:
                    _fit(part, len(text) - 1, limit, lambda k: {key: _clip(text, k + 1)})
                    out.update(part)
        spared = 0
        while (spared < len(columns)
               and len(json.dumps(dict(columns[:spared + 1]))) <= max_chars // 2):
            spared += 1
        drop_columns(spared)
        if not fits():
            self._trim_preview(out, max_chars)
        drop_columns(0)
        for key in sorted((k for k in _TRIMMABLE if isinstance(out.get(k), str)),
                          key=lambda k: len(json.dumps(out[k])), reverse=True):
            if fits():
                break
            text = out[key]
            _fit(out, max(0, len(text) - 1), max_chars,
                 lambda k: {key: _clip(text, k + 1)})
        return out

    def _trim_preview(self, out: dict[str, Any], max_chars: int) -> None:
        """Shorten ``out["preview"]``. A json or text preview keeps both ends of the file and
        states the bytes left out; any other keeps its start and ends with "…"."""
        preview = self.preview
        if self.kind not in ("json", "text") or self.input_id is not None:
            _fit(out, max(0, len(preview) - 1), max_chars,
                 lambda k: {"preview": _clip(preview, k + 1)})
            return
        head, tail = self.ends or (preview, preview)
        longest = len(head) if self.ends else len(preview) // 2
        stem = Path(self.path).stem

        def build(k: int) -> dict[str, Any]:
            return {"preview": _head_tail(stem, head[:k], tail[-k:] if k else "", self.bytes)}

        _fit(out, longest, max_chars, build)
        if len(json.dumps(out)) > max_chars:  # no room even for the marker
            out["preview"] = ""


class HandleFileCheck:
    """Refuses altered handle files to tools that read files by path rather than by id.

    A file is a handle's if it has the handle's path, or is the same file on disk as what is
    at that path now: another spelling, letter case, symlinked directory or hard link. Every
    handle is looked at once, when this is made, so checking many files stays cheap. Make it
    before a scan: a handle file that changed since is refused even if its bytes are back.
    """

    def __init__(self, root: Path, handles: list[Handle]) -> None:
        self._root = root
        self._by_path: dict[str, list[Handle]] = {}
        self._by_file: dict[tuple[int, int], list[Handle]] = {}
        self._before: dict[str, tuple[int, int, int, int, int]] = {}
        for handle in handles:
            if handle.digest is None:   # nothing to compare against, as in get()
                continue
            self._by_path.setdefault(handle.path, []).append(handle)
            try:
                st = os.stat(root / handle.path)
            except OSError:
                continue
            self._before[handle.id] = file_signature(st)
            self._by_file.setdefault((st.st_dev, st.st_ino), []).append(handle)

    def check(self, rel: str, fd: int | None = None) -> tuple[int, int, int, int, int] | None:
        """Raise ``HandleTamperedError`` if the file at ``rel`` (relative to the root) is a
        handle's and no longer holds its bytes. Pass the descriptor the file will be read
        from as ``fd``, so that the file checked is the file read.

        Returns the signature of a handle file that passed, to compare if it is opened
        again, and ``None`` for any other file. Without ``fd``, raises
        ``HandleUncheckedError`` if there is no regular file at ``rel`` that can be read: a
        caller that has already read it must not use what it read.
        """
        if fd is None:
            try:   # joined first: safe_path takes a blank name on its own for no name
                own = open_file(self._root, safe_path(self._root, self._root / rel),
                                os.O_RDONLY, rel)
                try:
                    return self.check(rel, own)
                finally:
                    os.close(own)
            except (OSError, ValueError) as e:
                if isinstance(e, FileNotFoundError):
                    for handle in self._by_path.get(rel, ()):
                        if handle.id in self._before:   # it was there when this was made
                            raise HandleTamperedError(handle.id, handle.path) from None
                raise HandleUncheckedError(f"{rel!r} could not be opened: {e}") from e
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        matches = self._by_path.get(rel, []) + self._by_file.get((st.st_dev, st.st_ino), [])
        if not matches:
            return None
        digest = _digest_fd(fd)
        for handle in matches:
            if digest != handle.digest or self._changed(handle):
                raise HandleTamperedError(handle.id, handle.path)
        return file_signature(st)

    def _changed(self, handle: Handle) -> bool:
        before = self._before.get(handle.id)
        if before is None:
            return False
        try:
            return file_signature(os.stat(self._root / handle.path)) != before
        except OSError:
            return True


class HandleStore:
    """Persists objects under ``<root>/handles`` and tracks them by id."""

    # json and text describe identically, so both kinds dispatch to the one shared body.
    _DESCRIBERS = {"dataframe": "_describe_dataframe", "json": "_describe_textual",
                   "text": "_describe_textual", "binary": "_describe_binary"}

    def __init__(self, root: Path | str, *, allow_links: bool | None = None,
                 believe_trust: bool = False) -> None:
        """``allow_links`` is for a session that is opening, which then calls ``opened()``: with
        ``False``, ``UnsafeRootError`` if ``root`` holds a hard link to a file that the host runs.
        Otherwise dataframes of scripts can't be read then.

        ``believe_trust`` says that scripts can't write in ``.sheath/``, so the trust labels
        stored there are sheath's own. Otherwise all that was stored before is untrusted."""
        parquet_worker.load_packages()  # before there is a folder that scripts can write to
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        # Opens every Parquet file this process did not write. Before anything is made in the root,
        # as it may refuse it.
        self._parquet = ParquetWorker(self.root, allow_links=allow_links)
        # Creates handles/ and .sheath/ as real directories, or refuses the root if either
        # exists as a link: every write below lands inside one of them.
        workspace.ensure_layout(self.root)
        self.dir = self.root / "handles"
        self._state = workspace.state_dir(self.root)
        self.believe_trust = believe_trust
        self.mark = TrustMark(self.root)   # set when an untrusted handle is stored or restored
        self._handles: dict[str, Handle] = {}
        self._counter = 0
        self._unread: dict[str, Any] = {}  # manifest records that could not be looked at yet
        self._unsaved = False                # the last save of the manifest failed
        # Tool calls in one turn run on worker threads in parallel; every mutation of the
        # id counter, the handle map and the manifest happens under this lock. Large results are
        # stored under it on the host's event loop, so it is never held while the reader process
        # works: that can take seconds. (Restoring the manifest is no exception: nobody else has
        # the store yet.)
        self._lock = threading.RLock()
        # Ids whose file is being described without the lock, by casefold(), as two ids that
        # differ only in case can name one file. An id is free, then here, then either in
        # ``_handles`` or free again; each step is one hold of the lock, and it is never in both.
        # While it is here no other creation can use it, and nobody is shown the handle. The
        # value is the claim of the call that put it here, which alone may take it out.
        self._checking: dict[str, object] = {}
        # Called with every handle created, new or replacing an id, but not with the ones
        # restored from the manifest. It runs once the creation is saved and the lock released,
        # in the thread that made the handle, and an exception it raises is only logged.
        self.on_create: Callable[[Handle], None] | None = None
        self._creations = 0                  # nested _creating() blocks; under the lock
        self._created: list[Handle] = []     # saved in them, not announced yet
        self._load_manifest()

    def opened(self) -> None:
        """To be called by a session that gave ``allow_links``, before any script can run."""
        self._parquet.opened()

    def close(self) -> None:
        """Stop the process that reads Parquet files. The store stays usable: the next such
        file starts a new one."""
        self._parquet.close()

    @contextmanager
    def _creating(self) -> Iterator[None]:
        """Hold the lock while a handle is created, then tell ``on_create`` of each one saved.
        Blocks may nest (one creation path uses another): only the outermost tells."""
        done: list[Handle] = []
        with self._lock:
            self._creations += 1
            try:
                yield
            finally:
                self._creations -= 1
                if not self._creations:
                    done, self._created = self._created, []
        for handle in done:
            if self.on_create is not None:
                try:
                    self.on_create(handle)
                except Exception:  # noqa: BLE001 - an observer must not fail the creation
                    _log.warning("on_create raised for handle %r", handle.id, exc_info=True)

    def _label(self, trust: str | None = None) -> str:
        """The label for a handle about to be stored: ``trust``, else that of the tool call that
        is running, else untrusted. Call before its file is in place, since an untrusted one
        marks the workspace here."""
        if trust is None:
            call = current_call()
            trust = UNTRUSTED if call is None else call.effective()
        label = self.mark.resolve(trust)
        if label == UNTRUSTED:
            self.mark.set()
        return label

    def _new_id(self) -> str:
        self._counter += 1
        while f"h{self._counter}" in self._checking:
            self._counter += 1
        return f"h{self._counter}"

    def _atomic(self, dst: Path, write: Callable[[Path], None]) -> None:
        """Write ``dst`` via a unique temp file in the same directory, then rename.

        ``os.replace`` swaps the directory entry, so a link planted at ``dst`` is replaced,
        never written through, and a reader never sees a half-written file.
        """
        fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=".tmp_")
        os.close(fd)
        try:
            write(Path(tmp))
            os.chmod(tmp, 0o644)
            os.replace(tmp, dst)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @staticmethod
    def _detect_kind(obj: Any) -> str:
        import pandas as pd

        if isinstance(obj, pd.DataFrame):
            return "dataframe"
        if isinstance(obj, (dict, list)):
            return "json"
        if isinstance(obj, str):
            return "text"
        if isinstance(obj, (bytes, bytearray)):
            return "binary"
        raise TypeError(f"unsupported handle object type: {type(obj)!r}")

    def put(self, obj: Any, source: str, *, id: str | None = None,
            kind: str | None = None, ext: str | None = None,
            note: str | None = None, trust: str | None = None) -> Handle:
        """Store ``obj``. A frame that cannot be kept as Parquet is stored as JSON instead, with
        a note saying how to rebuild it. Raises ``HandleIdReuseError`` if ``id`` belongs to a
        file that another thread is adopting. ``trust`` is its label (``sheath.trust``), by
        default that of the running tool call; outside one it is untrusted."""
        import pandas as pd

        label = self._label(trust)
        if isinstance(obj, pd.DataFrame) and kind in (None, "dataframe"):
            return self._put_frame(obj, source, label, id=id, note=note)
        return self._put(obj, source, label, id=id, kind=kind, ext=ext, note=note)

    def _put_frame(self, df: Any, source: str, trust: str, *, id: str | None = None,
                   note: str | None = None, max_bytes: int | None = None) -> Handle:
        with self._creating():
            counter = self._counter
            try:
                return self._put(df, source, trust, id=id, kind="dataframe", note=note,
                                 max_bytes=max_bytes)
            except (TooLarge, OSError, MemoryError, HandleIdReuseError):
                raise
            except Exception:  # noqa: BLE001 - pandas and pyarrow raise many types
                self._counter = counter  # nothing was stored under that id
            n = frame_as_json(df, max_bytes=max_bytes)
            return self._put(n.value, source, trust, id=id, kind=n.kind,
                             note=_joined(n.note, note), max_bytes=max_bytes)

    def _put(self, obj: Any, source: str, trust: str, *, id: str | None = None,
             kind: str | None = None, ext: str | None = None, note: str | None = None,
             max_bytes: int | None = None) -> Handle:
        kind = kind or self._detect_kind(obj)
        with self._creating():
            if id and (id.casefold() in self._checking or (
                    id not in self._handles and self._used_in_other_case(id))):
                raise HandleIdReuseError(id)
            hid = id or self._new_id()
            if id is not None:
                self._advance_counter(hid)  # keep auto-ids from colliding with an explicit id
            before = set(os.listdir(self.dir))
            previous = self._handles.get(hid)
            others = {Path(h.path).name for h in self._handles.values() if h.id != hid}
            with self._restoring(name for name in before - others
                                 if name.casefold().startswith(f"{hid}.".casefold())):
                if kind == "dataframe":
                    handle = self._write_dataframe(hid, obj, source, max_bytes)
                elif kind == "json":
                    handle = self._write_json(hid, obj, source, max_bytes)
                elif kind == "text":
                    handle = self._write_text(hid, obj, source, max_bytes)
                elif kind == "binary":
                    handle = self._write_binary(hid, obj, source, ext, max_bytes)
                else:
                    raise ValueError(f"unknown handle kind: {kind!r}")
                handle.note, handle.trust = note, trust
                self._commit(handle, previous=previous,
                             created=Path(handle.path).name not in before)
            return handle

    def _used_in_other_case(self, hid: str) -> bool:
        """Whether a handle's id differs from ``hid`` only in letter case: where the filesystem
        ignores case, both would be one file."""
        return any(other != hid and other.casefold() == hid.casefold()
                   for other in (*self._handles, *self._unread))

    @contextmanager
    def _restoring(self, names: Iterable[str]) -> Iterator[None]:
        """Put the files ``names`` in ``handles/`` back if the block, which may replace them,
        raises. Call with the lock held. The spares are second links to the files, or copies
        where there are no links. One that cannot be put back is kept, and logged."""
        spares: list[tuple[Path, Path]] = []
        try:
            for name in names:
                path = self.dir / name
                if path.is_symlink() or not path.is_file():
                    continue
                spare = workspace.scratch_dir(self.root) / f"replaced-{secrets.token_hex(8)}"
                spares.append((spare, path))
                try:
                    os.link(path, spare)
                except OSError:
                    shutil.copy2(path, spare)
            try:
                yield
            except BaseException:
                kept = []
                for spare, path in spares:
                    try:
                        os.replace(spare, path)
                    except OSError as e:
                        kept.append((spare, path))
                        _log.error("%s could not be put back (%s); its data is in %s",
                                   path, e, spare)
                spares = [pair for pair in spares if pair not in kept]
                raise
        finally:
            for spare, _ in spares:
                spare.unlink(missing_ok=True)

    def _commit(self, handle: Handle, *, previous: Handle | None,
                created: bool = False) -> None:
        """Record ``handle`` and save the manifest. If the save fails, undo both: the
        record ``handle`` replaced comes back, and its file is removed only if ``created``
        says this call made it. Call with the lock held."""
        self._handles[handle.id] = handle
        try:
            self._save_manifest()
        except BaseException:
            if previous is None:
                del self._handles[handle.id]
            else:
                self._handles[handle.id] = previous
            if created:
                (self.root / handle.path).unlink(missing_ok=True)
            raise
        if self._creations:
            self._created.append(handle)

    def put_normalized(self, n: Normalized, source: str, *, ext: str | None = None,
                       max_bytes: int | None = None, trust: str | None = None) -> Handle:
        """Store ``normalize()`` output. A frame that cannot be written as Parquet is stored
        as JSON instead, with a note saying how to rebuild it. ``trust`` as for ``put``.

        Raises ``TooLarge`` if the stored file would exceed ``max_bytes``, and
        ``Unconvertible`` if the value cannot be written at all; neither leaves anything
        behind.
        """
        label = self._label(trust)
        with self._creating():
            if n.kind == "dataframe":
                return self._put_frame(n.value, source, label, note=n.note, max_bytes=max_bytes)
            try:
                return self._put(n.value, source, label, kind=n.kind, note=n.note, ext=ext,
                                 max_bytes=max_bytes)
            except UnicodeError:
                raise Unconvertible("the text is not valid Unicode") from None

    def _store(self, kind: str, rel: str, write: Callable[[Path], Any],
               max_bytes: int | None) -> dict[str, Any]:
        """Write a payload to ``rel`` and describe it. No new file is left behind if it is
        larger than ``max_bytes`` or cannot be written or described."""
        path = self.root / rel
        existed = os.path.lexists(path)
        if existed:   # an older version may have kept ids that differ only in case
            for other in self._handles.values():
                if (other.path != rel and other.path.casefold() == rel.casefold()
                        and (self.root / other.path).exists()
                        and path.samefile(self.root / other.path)):
                    raise HandleIdReuseError(other.id)

        def checked(tmp: Path) -> None:
            write(tmp)
            if max_bytes is not None and tmp.stat().st_size > max_bytes:
                raise TooLarge(max_bytes)

        self._atomic(path, checked)
        try:
            return self._describe(kind, path, written_here=True)
        except BaseException:
            if not existed:
                path.unlink(missing_ok=True)
            raise

    def _write_binary(self, hid: str, data: bytes, source: str, ext: str | None,
                      max_bytes: int | None) -> Handle:
        # Store raw bytes intact so the file (xls/pdf/image/...) stays readable by pandas,
        # Docling, etc. The extension is preserved so libraries can infer the format.
        rel = f"handles/{hid}{ext or '.bin'}"
        described = self._store("binary", rel, lambda tmp: tmp.write_bytes(bytes(data)),
                                max_bytes)
        return Handle(id=hid, kind="binary", path=rel, source=source, **described)

    def _write_dataframe(self, hid: str, df: Any, source: str,
                         max_bytes: int | None) -> Handle:
        if not parquet_can_hold(df):
            raise ValueError("the frame is nested too deeply for Parquet")
        rel = f"handles/{hid}.parquet"

        def write(tmp: Path) -> None:
            df.to_parquet(tmp)
            if not parquet_fits(tmp):
                raise ValueError("the frame is too wide for a Parquet handle")

        described = self._store("dataframe", rel, write, max_bytes)
        return Handle(id=hid, kind="dataframe", path=rel, source=source, **described)

    def _write_json(self, hid: str, obj: Any, source: str, max_bytes: int | None) -> Handle:
        # ``default=str`` keeps non-JSON-native types (datetime, Decimal, ...) from
        # crashing serialization, but they round-trip back as strings via get().
        rel = f"handles/{hid}.json"
        described = self._store(
            "json", rel,
            lambda tmp: tmp.write_text(json.dumps(obj, default=str), encoding="utf-8"),
            max_bytes)
        return Handle(id=hid, kind="json", path=rel, source=source, **described)

    def _write_text(self, hid: str, obj: str, source: str, max_bytes: int | None) -> Handle:
        rel = f"handles/{hid}.txt"
        described = self._store(
            "text", rel, lambda tmp: tmp.write_text(obj, encoding="utf-8"), max_bytes)
        return Handle(id=hid, kind="text", path=rel, source=source, **described)

    def _describe(self, kind: str, path: Path, *,
                  written_here: bool = False) -> dict[str, Any]:
        """Derive every described field for ``kind`` from the bytes at ``path``.

        The single place metadata is produced: ``put``, ``adopt`` and manifest rehydration
        all route through here, so a handle's summary always describes the file, whoever
        wrote it. The integrity digest is taken here too, just before the metadata it
        protects is derived, so a change in between makes later reads fail. ``written_here``
        says that this process has just produced the bytes, so it can parse them itself.
        """
        describer = self._DESCRIBERS.get(kind)
        if describer is None:
            raise ValueError(f"unknown handle kind: {kind!r}")
        digest = _digest_file(path)  # first, so that a file which can't be opened raises OSError
        if kind == "dataframe" and written_here:
            described = parquet_worker.describe(path) | {"bytes": path.stat().st_size}
        else:
            described = getattr(self, describer)(path)
        return described | {"digest": digest}

    def _describe_dataframe(self, path: Path) -> dict[str, Any]:
        """Describe a Parquet file without opening it here: sandboxed code may have written it,
        and pyarrow can crash on such a file (see ``parquet_worker``). Raises ``ValueError``
        if it cannot be read safely."""
        return self._parquet.describe(path) | {"bytes": path.stat().st_size}

    def _describe_textual(self, path: Path) -> dict[str, Any]:
        """Describe a json or text handle. One body serves both kinds: their summaries are
        identical, and two copies of this would drift the first time one format needed
        different preview handling.

        Reads only the two ends of the file, never the whole of it: ``adopt`` routes
        sandbox-authored files through here, and the container tier does not cap how large
        a file the child may write. ``f.read(n)`` on a text stream returns n *characters*
        with multibyte sequences handled; ``newline=""`` stops newline translation, so the
        characters shown account exactly for their bytes in the file.
        """
        with path.open(encoding="utf-8", newline="") as f:
            start = f.read(_TEXT_WHOLE_CHARS + 1)
        size = path.stat().st_size
        if len(start) <= _TEXT_WHOLE_CHARS:
            return {"bytes": size, "preview": start}
        head = start[:_TEXT_END_CHARS]
        with path.open("rb") as f:
            f.seek(max(0, size - _TAIL_READ_BYTES))
            # "ignore" drops the partial character the window may start in.
            tail = f.read(_TAIL_READ_BYTES).decode("utf-8", errors="ignore")[-_TEXT_END_CHARS:]
        return {"bytes": size, "preview": _head_tail(path.stem, head, tail, size),
                "ends": (head, tail)}

    def _describe_binary(self, path: Path) -> dict[str, Any]:
        size = path.stat().st_size
        ext = path.suffix or ".bin"
        return {"bytes": size, "preview": f"<binary file, {size} bytes, {ext}>"}

    def _advance_counter(self, hid: str) -> None:
        """Keep the auto-id counter ahead of an externally-supplied ``h<N>`` id. ``H<N>`` counts
        too: where the filesystem ignores letter case, its file is ``h<N>``'s."""
        if hid[:1] in ("h", "H") and hid[1:].isdigit():
            self._counter = max(self._counter, int(hid[1:]))

    def _refuse_elsewhere(self, path: str) -> None:
        """Raise unless ``path`` is in one of the two folders for the files of handles, which
        scripts can't change, and leads there through no link or ``..``. A script may have written
        the record of another file in an older version's manifest. It could swap that one for a
        link or a FIFO at any moment, so it is not even looked at."""
        folder = Path(path).parent
        if (Path(path).parts[:1] not in (("handles",), ("inputs",))
                or safe_path(self.root, str(folder)) != self.root / folder):
            raise ValueError(f"a handle's file must be in handles/ or inputs/: {path!r}")

    def _from_record(self, record: dict[str, Any]) -> Handle:
        """The handle for a file that already exists (manifest rehydration, or ``register``).

        **The record is untrusted.** The manifest lives at ``<root>/.sheath/manifest.json``,
        which the container tier mounts read-only, but the local tier gives sandboxed code
        no such barrier, and a manifest migrated from the pre-trust-zone location
        (``handles/_manifest.json``) was sandbox-writable. Only ``id``, ``kind``, ``path`` and ``source`` are taken from the record -- the
        things the writer alone knows. Every described field (``preview``, ``bytes``,
        ``schema``, ``n_rows``, ``n_cols``) is re-derived from the file by the same
        ``_describe`` that ``put`` and ``adopt`` use, so a forged manifest cannot make the
        model believe a false summary. The digest is re-derived too: the stored one offers
        nothing, since whoever could forge the metadata could forge the digest beside it. The
        trust label is not read here either: setting it is up to the caller.

        ``path`` goes through ``safe_path``, and the target must be a regular file -- a
        record pointing outside the root, at a missing file, or at a directory/FIFO/device
        is rejected here rather than hung on or read later. ``OSError`` means the file could
        not be opened, which says nothing of its content.
        """
        try:
            hid, kind, path, source = (record["id"], record["kind"], record["path"],
                                       record.get("source", "unknown"))
        except (KeyError, TypeError) as e:  # contract boundary — give a useful message
            raise ValueError(f"invalid handle record {record!r}: {e}") from e
        if not (isinstance(hid, str) and isinstance(path, str)):
            raise ValueError(f"invalid handle record {record!r}: id and path must be strings")
        try:
            resolved = safe_path(self.root, path)
        except PathEscapesRootError as e:
            raise ValueError(f"handle record path escapes root: {record!r}") from e
        self._refuse_elsewhere(path)
        # safe_path already resolved symlinks, so compare the unresolved path to catch them.
        if not resolved.is_file() or (self.root / path).is_symlink():
            raise ValueError(f"handle record path is not a regular file: {record!r}")
        if not isinstance(source, str):
            source = "unknown"
        # ``input_id`` is the one record field that cannot be derived from the bytes: it
        # names *which* host upload this file is, and losing it on rehydration would break
        # add_input's idempotency across restarts. It is carried, not believed -- Session
        # re-checks a recorded input against the filesystem and against the host's bytes
        # before reusing it. ``content_type`` is re-derived from the filename and
        # ``description`` is dropped: both reach model context, and neither is recoverable
        # from a manifest sandboxed code can rewrite.
        input_id = record.get("input_id") if isinstance(record, dict) else None
        if not (isinstance(input_id, str) and input_id):
            input_id = None
        try:
            if input_id is not None:
                handle = Handle(id=hid, kind="binary", path=path, source=source,
                                input_id=input_id, **self._describe_input(resolved, None))
            else:
                handle = Handle(id=hid, kind=kind, path=path, source=source,
                                **self._describe(kind, resolved))
        except TypeError as e:  # an unusable id/kind type
            raise ValueError(f"invalid handle record {record!r}: {e}") from e
        return handle

    def register(self, record: dict[str, Any]) -> Handle:
        """Register a handle whose file already exists; persists the manifest."""
        try:
            handle = self._from_record(record)
        except OSError as e:
            raise ValueError(f"invalid handle record {record!r}: {e}") from e
        handle.trust = self._label()   # not the record's
        with self._lock:
            if handle.id.casefold() in self._checking:
                raise HandleIdReuseError(handle.id)
            self._advance_counter(handle.id)
            self._commit(handle, previous=self._handles.get(handle.id))
        return handle

    def _commit_checked(self, handle: Handle, *, created: bool) -> Handle:
        """Turn the claim on ``handle.id`` into the handle, in one step."""
        with self._creating():
            self._advance_counter(handle.id)
            self._commit(handle, previous=None, created=created)
            del self._checking[handle.id.casefold()]
        return handle

    def _drop_claim(self, hid: str, claim: object, created: Path | None = None) -> None:
        """After a failure: free ``hid`` and remove the file ``created`` for it, in one step. Does
        nothing if the call that made ``claim`` never got the id."""
        with self._lock:
            if self._checking.get(hid.casefold()) is not claim:
                return
            del self._checking[hid.casefold()]
            if created is not None and hid not in self._handles:
                created.unlink(missing_ok=True)

    def adopt(self, *, id: str, kind: str, path: str, source: str) -> Handle:
        """Register a file written by sandboxed code, deriving its metadata here.

        The child reports only what it alone knows -- which file it wrote, and why. Every
        field that reaches model context (preview, bytes, schema, n_rows, n_cols) is
        computed from the bytes on disk, so a hostile child cannot describe its output
        falsely. Handles are immutable: adopting an id that already exists is refused, so
        the record for a handle the child did not create cannot be repointed.
        """
        claim = object()
        try:
            with self._lock:
                if (id in self._handles or id.casefold() in self._checking
                        or self._used_in_other_case(id)):
                    raise HandleIdReuseError(id)
                if kind not in self._DESCRIBERS:
                    raise ValueError(f"unknown handle kind: {kind!r}")
                resolved = safe_path(self.root, path)  # PathEscapesRootError is a ValueError
                self._refuse_elsewhere(path)
                # A directory, symlink, FIFO or device would hang or mislead the describer.
                # safe_path already resolved symlinks, so compare against the unresolved path to
                # catch them.
                if not resolved.is_file() or (self.root / path).is_symlink():
                    raise ValueError(f"handle record path is not a regular file: {path!r}")
                trust = self._label()
                self._checking[id.casefold()] = claim
            described = self._describe(kind, resolved)
            return self._commit_checked(
                Handle(id=id, kind=kind, path=path, source=source, trust=trust, **described),
                created=False)
        except BaseException:
            self._drop_claim(id, claim)
            raise

    def adopt_file(self, *, id: str, kind: str, src: Path, source: str,
                   note: str | None = None) -> Handle:
        """Move a payload sandboxed code wrote in its run directory into ``handles/`` and
        register it, deriving every described field here.

        The sandbox names only the id, the kind and which file it wrote. The parent picks
        the destination (``handles/<id><ext>``), so no sandbox-supplied path is ever joined
        to the root. ``src`` is ``lstat``-ed and must be a regular file; it is renamed, not
        copied, so a multi-gigabyte save costs nothing. Call only when no sandboxed code is
        running. A payload that cannot be described is deleted and the call raises.
        """
        if not isinstance(id, str) or not HANDLE_ID_RE.fullmatch(id):
            raise ValueError(f"invalid handle id {id!r}: use letters, digits, '_', '-', "
                             f"'.', starting with a letter or digit, at most 64 chars")
        ext = _KIND_EXT.get(kind) if isinstance(kind, str) else None
        if ext is None:
            raise ValueError(f"unknown handle kind: {kind!r}")
        rel = f"handles/{id}{ext}"
        dst = self.root / rel
        claim = object()
        try:
            with self._lock:
                if (id in self._handles or id.casefold() in self._checking
                        or self._used_in_other_case(id) or os.path.lexists(dst)):
                    raise HandleIdReuseError(id)
                try:
                    st = os.lstat(src)
                except OSError as e:
                    raise ValueError("handle payload is missing") from e
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError("handle payload is not a regular file")
                trust = self._label()
                self._checking[id.casefold()] = claim  # from here on, what is at dst is ours
                os.rename(src, dst)
            try:
                os.chmod(dst, 0o644)
                described = self._describe(kind, dst)
            except ParquetWorkerUnavailableError as e:
                raise ValueError(f"the file could not be checked and was not kept: {e}") from e
            except Exception as e:  # noqa: BLE001 - a describer may raise anything on hostile bytes
                raise ValueError(f"unreadable {kind} handle payload: {e}") from e
            handle = Handle(id=id, kind=kind, path=rel,
                            source=str(source)[:_MAX_SOURCE_CHARS], trust=trust, **described)
            if isinstance(note, str) and note:  # sandbox-authored: a capped string or nothing
                handle.note = note[:_MAX_NOTE_CHARS]
            return self._commit_checked(handle, created=True)
        except BaseException:
            self._drop_claim(id, claim, created=dst)
            raise

    def adopt_output(self, src: Path, source: str, *, cut: bool = False) -> Handle:
        """Move a text file this process wrote (a script's full output) into ``handles/`` and
        register it under the next automatic id. ``cut`` says it holds only the start of the
        output. If this raises, the file may be gone, but no handle or id was used."""
        with self._creating():
            if not stat.S_ISREG(os.lstat(src).st_mode):
                raise ValueError("the output is not a regular file")
            counter = self._counter
            try:
                hid = self._new_id()
                while os.path.lexists(self.dir / f"{hid}.txt"):   # a file without a record
                    hid = self._new_id()
                rel = f"handles/{hid}.txt"
                dst = self.root / rel
                trust = self._label()
                os.rename(src, dst)
                try:
                    os.chmod(dst, 0o644)
                    handle = Handle(id=hid, kind="text", path=rel, source=source, trust=trust,
                                    **self._describe("text", dst))
                    if cut:
                        handle.note = f"only the first {handle.bytes} bytes of the output"
                    self._commit(handle, previous=None)
                except BaseException:
                    dst.unlink(missing_ok=True)
                    raise
            except BaseException:
                self._counter = counter
                raise
            return handle

    def put_input(self, *, path: str, source: str, input_id: str,
                  size: int | None = None, preview: str | None = None,
                  content_type: str | None = None, description: str | None = None,
                  replace: bool = False, trust: str | None = None) -> Handle:
        """Register a host-ingested upload whose file already exists under ``inputs/``.

        Parent-authored (the host wrote the bytes), so it does not go through the sandbox
        adoption path. Idempotent by ``input_id``: an existing input is returned unchanged,
        unless ``replace`` is set, which overwrites its record and keeps its handle id.
        ``trust`` as for ``put``; the caller, who puts the file there, marks the workspace first.

        ``size`` and ``preview`` are accepted for call compatibility but **ignored**: like
        every other handle, an input's described fields are derived here from the bytes on
        disk, by the one describer that ``_from_record`` also uses on rehydration. That
        parity is what lets a reopened store reproduce the record exactly instead of
        believing the manifest, which scripts can write in the local tier.
        """
        with self._creating():
            existing = self.inputs().get(input_id)
            if existing is not None and not replace:
                return existing
            try:
                resolved = safe_path(self.root, path)
            except PathEscapesRootError as e:
                raise ValueError(f"input path escapes root: {path!r}") from e
            self._refuse_elsewhere(path)
            hid = existing.id if existing is not None else self._new_id()
            handle = Handle(id=hid, kind="binary", path=path, source=source, input_id=input_id,
                            description=description, trust=self._label(trust),
                            **self._describe_input(resolved, content_type))
            self._commit(handle, previous=self._handles.get(hid))
            return handle

    def _describe_input(self, path: Path, content_type: str | None) -> dict[str, Any]:
        """Derive an uploaded input's described fields from its bytes.

        Uploads are untrusted and are **never parsed**: the preview is the name/size/type
        line plus, for text-like extensions, the first few raw lines. ``content_type`` falls
        back to what the filename implies, so the value is reproducible from the file alone
        and a rehydrated record matches the one ``put_input`` wrote.
        """
        size = path.stat().st_size
        filename = path.name
        ctype = content_type or mimetypes.guess_type(filename)[0]
        head = f"<uploaded file {filename}, {size} bytes, {ctype or 'unknown type'}>"
        if Path(filename).suffix.lower() not in _TEXT_PREVIEW_EXTS:
            preview = head
        else:
            with path.open("rb") as f:
                raw = f.read(_PREVIEW_READ_BYTES)
            lines = raw.decode("utf-8", errors="replace").splitlines()[:_PREVIEW_LINES]
            preview = (head + "\n" + "\n".join(lines))[:_PREVIEW_CHARS]
        return {"bytes": size, "preview": preview, "content_type": ctype,
                "digest": _digest_file(path)}

    def inputs(self) -> dict[str, Handle]:
        """Uploaded inputs, keyed by host-supplied ``input_id``."""
        with self._lock:
            return {h.input_id: h for h in self._handles.values() if h.input_id is not None}

    @property
    def _manifest_file(self) -> Path:
        return self._state / "manifest.json"

    @property
    def _legacy_manifest_file(self) -> Path:
        return self.dir / "_manifest.json"

    def _save_manifest(self) -> None:
        """Persist {id: record} atomically so a new HandleStore on this root can rehydrate.

        Lives under ``.sheath/``, which sandboxed code cannot write in the container tier.
        Rewrites the whole manifest on every mutation -- fine at handle frequency.
        """
        with self._lock:
            self._unsaved = True
            payload = json.dumps(self._unread | {
                hid: h.record() | {"digest": h.digest} for hid, h in self._handles.items()})
            self._atomic(self._manifest_file,
                         lambda tmp: tmp.write_text(payload, encoding="utf-8"))
            self._unsaved = False

    def _read_manifest_records(self, path: Path, max_bytes: int | None = None) -> dict | None:
        """Parse a manifest file. ``None`` if absent, a link, unreadable, malformed or (with
        ``max_bytes``) larger than that."""
        try:
            if max_bytes is not None:
                # No-follow, regular-file-only and size-capped: the legacy location was
                # writable by sandboxed code.
                raw = workspace.read_control_file(path.parent, path.name, max_bytes)
                if raw is None:
                    return None
                records = json.loads(raw.decode("utf-8"))
            else:
                if not stat.S_ISREG(os.lstat(path).st_mode):
                    return None
                records = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):   # incl. JSON/Unicode/ControlFileError
            return None
        return records if isinstance(records, dict) else None

    def _load_manifest(self) -> None:
        """Restore handles + the id counter from a prior session on this root.

        Nothing in a manifest is believed: each record is re-derived from its file. The one
        exception is the trust label, which no file can show (``_stored_label``), and that only
        for a file which still has the digest stored with it.
        Tolerant by design -- a corrupt, forged, or orphaned record is skipped, never fatal.
        A manifest left at the pre-trust-zone location (``handles/_manifest.json``) is read
        once, rewritten at the new location and removed.
        """
        records = self._read_manifest_records(self._manifest_file)
        migrating = False
        if records is None:
            records = self._read_manifest_records(self._legacy_manifest_file,
                                                  max_bytes=_MAX_LEGACY_MANIFEST_BYTES)
            migrating = records is not None
        if records is None:
            return
        believed = self.believe_trust and not migrating   # scripts could write the old one
        labels = {hid: _stored_label(record) if believed else UNTRUSTED
                  for hid, record in records.items()}
        # The files of these may be fine, so their records are kept for the next time.
        later: dict[str, Any] = {}
        problem = None   # why no more dataframes are read
        reason = None    # of the first one left out
        spent = 0.0
        for hid, record in records.items():
            is_frame = isinstance(record, dict) and record.get("kind") == "dataframe"
            if is_frame and problem is None and spent > _MAX_RELOAD_S:
                problem = f"reading the others took more than {_MAX_RELOAD_S:g} s"
            if is_frame and problem is not None:
                later[hid] = record
                reason = reason or problem
                continue
            started = time.monotonic()
            try:
                handle = self._from_record(record)
                if record.get("digest") != handle.digest:
                    labels[hid] = UNTRUSTED
                handle.trust = labels[hid]
                self._handles[handle.id] = handle
                self._advance_counter(handle.id)
            except ParquetWorkerUnavailableError as e:
                problem = str(e)
                later[hid] = record
                reason = reason or problem
            except (ParquetReaderFailedError, OSError) as e:
                later[hid] = record
                reason = reason or str(e)
            except Exception:  # noqa: BLE001 - a describer may raise anything on a corrupt file
                labels[hid] = UNTRUSTED   # whatever the file is now, nobody vouched for it
            finally:
                spent += time.monotonic() - started if is_frame else 0
        if UNTRUSTED in labels.values():
            self.mark.set()
        if later:   # with the label they have now: they are saved again
            self._unread = {hid: record | {"trust": labels[hid]} for hid, record in later.items()}
            for hid in later:
                self._advance_counter(hid)
            _log.warning("%d handle(s) are not available in this session (%s); they "
                         "stay in the manifest", len(later), reason)
        if migrating:
            self._save_manifest()
            self._legacy_manifest_file.unlink(missing_ok=True)

    def inspect_dataframe(self, handle_id: str, rows: int, stats: bool) -> dict[str, Any]:
        """The first rows and column statistics of a dataframe handle; see
        ``ParquetWorker.inspect``."""
        return self._parquet.inspect(self.verify(handle_id), rows, stats)

    def verify(self, handle_id: str) -> Path:
        """Digest-check a handle and return its absolute path, without loading it."""
        try:
            handle = self._handles[handle_id]
        except KeyError:
            raise KeyError(f"no handle with id {handle_id!r}") from None
        path = safe_path(self.root, handle.path)  # defense-in-depth before any read
        self._verify_digest(handle, path)
        return path

    def file_check(self) -> HandleFileCheck:
        """A check of the files of the handles held now; see ``HandleFileCheck``."""
        with self._lock:
            handles = list(self._handles.values())
        return HandleFileCheck(self.root, handles)

    def verify_file(self, rel: str, *, fd: int | None = None) -> None:
        """Digest-check the file at ``rel``, a path relative to the root, if it belongs to a
        handle; do nothing for any other file. Raises ``HandleTamperedError``. With ``fd``,
        the open file is checked, so the caller reads what was checked. A file that is missing
        or cannot be read passes: whoever reads it next reports why."""
        try:
            self.file_check().check(rel, fd)
        except HandleUncheckedError:
            pass

    def get(self, handle_id: str) -> Any:
        """The stored value. A dataframe is first loaded by a separate process, since sandboxed
        code may have written the file. ``ParquetRefusedError`` (a ``ValueError``) is raised if
        that fails, needs more than 4 GiB of memory, or takes more than a few seconds."""
        path = self.verify(handle_id)
        handle = self._handles[handle_id]
        if handle.kind == "dataframe":
            try:
                with path.open("rb") as file:
                    self._parquet.check(path, file)
                    self.verify(handle_id)
                    return parquet_worker.load(file)
            except (MemoryError, HandleTamperedError):
                raise
            except Exception as e:  # noqa: BLE001 - pandas and pyarrow raise many types
                error = type(e) if isinstance(e, ParquetRefusedError) else ParquetRefusedError
                raise error(f"cannot read handle {handle_id!r}: {str(e)[:_MAX_NOTE_CHARS]}; "
                            "use run_python to work with it") from None
        if handle.kind == "json":
            return json.loads(path.read_text(encoding="utf-8"))
        if handle.kind == "binary":
            return str(path)  # binary content is opened by a library; hand back the path
        with path.open(encoding="utf-8", newline="") as f:  # keep line endings as they are
            return f.read()

    def screen_text(self, handle_id: str, max_bytes: int) -> str | None:
        """What the content screen scans for a whole handle: its content, and with it what the
        summary says beside that, which a script can choose. ``None`` if there is no such json or
        text handle, or its file is larger than ``max_bytes`` or than the digest covers whole.
        The bytes checked are those returned; ``HandleTamperedError`` if they were altered."""
        handle = self.find(handle_id)
        limit = min(max_bytes, 2 * _DIGEST_BYTES)
        if (handle is None or handle.kind not in ("json", "text") or handle.digest is None
                or handle.bytes > limit):
            return None
        fd = open_file(self.root, safe_path(self.root, handle.path), os.O_RDONLY, handle.path)
        try:
            data = _pread(fd, limit + 1, 0)     # + 1: a file that grew differs
        finally:
            os.close(fd)
        if _digest_bytes(data) != handle.digest:
            raise HandleTamperedError(handle.id, handle.path)
        beside = (handle.source, handle.note, handle.description)
        return "\n".join([*filter(None, beside), data.decode("utf-8", errors="replace")])

    def _verify_digest(self, handle: Handle, path: Path) -> None:
        """Fail closed if a handle's bytes changed since its metadata was derived.

        Metadata is derived once, at creation. Nothing stopped a later ``run_python`` from
        overwriting the bytes under an existing handle without touching the control channel,
        leaving the model holding a summary of data no longer on disk. Checked on the parent
        side of every read, including ``binary`` handles -- those hand a path to a library
        that is about to read it, which is the same exposure.

        ``digest is None`` means nothing was recorded, so there is nothing to compare
        against and the read proceeds. See ``_digest_file`` for what the digest does and
        does not cover.
        """
        if handle.digest is None:
            return
        if _digest_file(path) != handle.digest:
            raise HandleTamperedError(handle.id, handle.path)

    def find(self, handle_id: str) -> Handle | None:
        """The handle with this id, or ``None``. Unlike ``manifest_handles``, it never waits for
        another thread that is storing something."""
        return self._handles.get(handle_id)

    def handle_at(self, rel: str) -> Handle | None:
        """The handle whose file is at ``rel``, a path relative to the root, or ``None``. Of two
        with the same file, an untrusted one."""
        path = str(PurePosixPath(rel))
        with self._lock:
            found = [h for h in self._handles.values() if h.path == path]
        return next((h for h in found if h.trust != TRUSTED), found[0] if found else None)

    def trust_of(self, handle_id: str) -> str:
        """The handle's trust label. Without one, or without such a handle, untrusted."""
        handle = self.find(handle_id)
        return TRUSTED if handle is not None and handle.trust == TRUSTED else UNTRUSTED

    def distrust(self, handle_id: str) -> None:
        """Make a handle untrusted. To be called before the bytes under it are replaced: if that
        then fails halfway, the old label must not stand beside the new bytes. The caller marks
        the workspace if it does fail."""
        with self._lock:
            handle = self._handles[handle_id]
            if handle.trust != UNTRUSTED or self._unsaved:
                handle.trust = UNTRUSTED   # stays so even if it can't be saved
                self._save_manifest()

    def summary(self, handle_id: str) -> dict[str, Any]:
        """A handle's summary for the host: it has no trust label, and a running tool call does
        not take it for part of its result."""
        with self._lock:
            return self._handles[handle_id].view()

    def manifest(self) -> dict[str, Any]:
        """``summary()`` of every handle, by id."""
        with self._lock:
            return {hid: h.view() for hid, h in self._handles.items()}

    def manifest_handles(self) -> dict[str, Handle]:
        with self._lock:
            return dict(self._handles)
