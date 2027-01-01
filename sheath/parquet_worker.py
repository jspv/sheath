"""Reads Parquet files that sandboxed code wrote, in a process of their own.

pyarrow is not safe on hostile input: a few kilobytes can overflow the C stack, abort the
process, or expand to gigabytes. So the host never opens such a file before this process has.
``ParquetWorker`` starts this file as a script, sends it one JSON request per line, and gets one
JSON line back. A file that crashes the reader, or takes it too long or too much memory, is
refused with a reason, and the next request gets a new process.

To load a whole file, a new process first makes the very call the host will make, ``load()``, and
throws the frame away. The host then does the same only if that stayed within the limits.

The process is there to contain crashes and runaway memory. It runs as the host user, so it is
not a sandbox for an attacker who can run code through a pyarrow bug.

Nothing here may import ``sheath``: the script can import the standard library and the packages
in ``_PACKAGES``, and nothing else. Each of its arguments names the file from which the host itself
loaded one of those, wherever it came from. No folder is searched: a workspace may stand in one that
the host imports from, under a name that pandas looks for (``numexpr``), and a script could make it
a package. ``-S`` keeps the interpreter from adding such folders itself, from ``.pth`` files.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import functools
import importlib.util
import json
import logging
import os
import resource
import secrets
import selectors
import signal
import stat
import subprocess
import sys
import threading
import time
import warnings
import weakref
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

MAX_SECONDS = 10.0
MAX_MEMORY_BYTES = 1024 * 1024 * 1024
# To load a whole file, which the host then repeats: 5 s, and 1 s more per 50 MB it takes on disk.
LOAD_SECONDS = 5.0
LOAD_BYTES_PER_SECOND = 50_000_000
MAX_LOAD_SECONDS = 60.0
MAX_LOAD_BYTES = 4 * 1024 * 1024 * 1024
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
MAX_SEARCH_SECONDS = 10.0   # to look through the workspace for hard links to the reader's code

_START_SECONDS = 30.0       # importing pandas and pyarrow, on a slow disk
_IDLE_SECONDS = 30.0        # an unused process is stopped after this
_RECYCLE_BYTES = 384 * 1024 * 1024  # a process that still holds this much is replaced
_MAX_REPLY_BYTES = 4 * 1024 * 1024
_MAX_REASON_CHARS = 200
_MAX_PATH_CHARS = 500       # of a path in the workspace, in an error message
_POLL_SECONDS = 0.02
# Less than any thread the host is likely to run on (the smallest default is 512 KiB, macOS's for
# a thread that Python did not start), so what fits in this process's stack fits in the host's.
_STACK_BYTES = 256 * 1024
# pandas settings that decide how much memory a text column takes.
_PANDAS_OPTIONS = ("future.infer_string", "mode.string_storage")
_THREADS = (2, 2)  # Arrow's processor and file threads, unless the request says otherwise
# pandas and pyarrow with all they need to read a file. Others they would use are left out.
_PACKAGES = ("numpy", "pandas", "pyarrow", "dateutil", "six", "pytz")
_THREAD_HEAP_BYTES = 64 * 1024 * 1024  # address space glibc reserves for a thread's allocations
_log = logging.getLogger(__name__)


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


def load(file: Any) -> Any:
    """The whole open file as a DataFrame. The host calls this only once a worker has."""
    import pandas as pd
    import pyarrow as pa

    # Arrow must open the file itself. Its threads can let go of a Python file after the frame is
    # returned, and if Python is shutting down by then, the process never exits (pyarrow 24 with
    # Python 3.12). This path is the file already open, whatever its name leads to by now.
    return pd.read_parquet(pa.OSFile(f"/dev/fd/{file.fileno()}"), engine="pyarrow")


def _identity(file: Any) -> list[int]:
    """Changes when the file does. Nobody can set the last of these, the time of the change."""
    st = os.fstat(file.fileno())
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


# --- the worker process -----------------------------------------------------------------------

def _answer(request: dict[str, Any]) -> dict[str, Any]:
    path = request["path"]
    if request["op"] == "describe":
        return describe(path)
    if request["op"] == "inspect":
        return _inspect(path, request["rows"], request["stats"])
    return _rehearse(path, request["threads"], request["options"])


def _rehearse(path: str, threads: list[int], options: dict[str, Any]) -> dict[str, Any]:
    """Load the file as the host is about to, with its settings."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(threads[0])
    pa.set_io_thread_count(threads[1])
    for name, value in options.items():
        pd.set_option(name, value)
    with open(path, "rb") as file:
        identity = _identity(file)
        types = _unknown_types(pq.read_schema(file))
        load(file)
        if _identity(file) != identity:
            raise ValueError("it changed while it was being read")
    return {"file": identity, "types": types}


def _unknown_types(schema: Any) -> list[str]:
    """The extension types in the file that are not registered in this process."""
    import pyarrow as pa

    found = set()
    waiting = list(schema)
    while waiting:
        field = waiting.pop()
        kind = field.type
        if isinstance(kind, pa.BaseExtensionType):
            kind = kind.storage_type
        else:
            found.add((field.metadata or {}).get(b"ARROW:extension:name", b""))
        if pa.types.is_dictionary(kind):
            kind = kind.value_type
        waiting += [kind.field(i) for i in range(kind.num_fields)]
    return [name.decode("utf-8", "replace") for name in found if name]


class _HostPackages:
    """Finds the packages given as ``name=file``, by exactly that file, and no others."""

    def __init__(self, given: list[str]) -> None:
        self.files = dict(item.split("=", 1) for item in given)

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        file = self.files.get(name)
        return file and importlib.util.spec_from_file_location(name, file)


def _use_packages(given: list[str]) -> None:
    import zoneinfo

    finder = _HostPackages(given)
    sys.meta_path.append(finder)
    if "pandas" in finder.files:   # time zones, for a system that has none: data, not code
        beside = os.path.dirname(os.path.dirname(finder.files["pandas"]))
        zoneinfo.reset_tzpath([*zoneinfo.TZPATH, os.path.join(beside, "tzdata", "zoneinfo")])


def _prepare() -> None:
    """Import all that ``load()`` uses. pandas registers types with pyarrow when it first reads a
    file, and without them this process would not run the code that the host will."""
    import io

    import pandas as pd
    import pyarrow

    sample = io.BytesIO()
    pd.DataFrame({"a": [1]}).to_parquet(sample)
    pd.read_parquet(sample, engine="pyarrow")  # not load(), which needs a file on disk
    pyarrow.set_cpu_count(_THREADS[0])
    pyarrow.set_io_thread_count(_THREADS[1])


def _limit_address_space(memory: int, threads: int) -> None:
    """On Linux the kernel enforces a limit too; on macOS only the parent watches the memory."""
    try:
        used = int(Path("/proc/self/statm").read_text().split()[0]) * resource.getpagesize()
        # Twice the real limit, as this one also counts memory that is reserved but not used,
        # and pyarrow aborts when it runs out. Each thread reserves a stack and a heap besides,
        # which on a machine with many processors is more than all the rest.
        stack = resource.getrlimit(resource.RLIMIT_STACK)[0]
        if stack == resource.RLIM_INFINITY:
            stack = 8 * 1024 * 1024  # more than the C library then takes
        room = 2 * memory + threads * (stack + _THREAD_HEAP_BYTES)
        hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        resource.setrlimit(resource.RLIMIT_AS, (used + room, hard))
    except (OSError, ValueError):
        pass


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
            _limit_address_space(request["memory"], sum(request.get("threads", _THREADS)))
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
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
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


class _Refusal(NamedTuple):
    reason: str
    detail: str = ""        # for the log only
    lasting: bool = True    # the workspace is to blame, and stays refused
    link: str = ""          # why a session must not open: a hard link was found, and which


class _WorkspaceRefusedError(ParquetWorkerUnavailableError):
    """Scripts can, or may be able to, change what the process runs."""

    def __init__(self, given: _Refusal) -> None:
        super().__init__(f"the Parquet reader could not start: {given.reason}")
        self.given = given


_CLOSED = "the store was closed meanwhile"


class _Broken(Exception):
    """The worker did not answer; the message says why."""


class _TooSlow(_Broken):
    pass


def load_packages() -> None:
    """Load the packages that the reader will use into the host. To be called before a workspace is
    made: it may stand in a folder the host imports from, and then an import, here as well, could
    find a workspace of that name, with what a script put there, instead of the package."""
    import dateutil.parser  # noqa: F401  (with six; pandas may wait with these until it needs them)
    import dateutil.tz  # noqa: F401
    import pandas  # noqa: F401
    import pyarrow.parquet  # noqa: F401

    with contextlib.suppress(ImportError):
        import pytz  # noqa: F401  (pyarrow uses it if it is there)


# A script may have changed a package and then deleted the hard link it did that through, so a refusal
# holds while this process lives. A workspace is known by its real path, device and inode, so a new
# folder is taken for it only at the same path and if the system gives it the same inode; it then
# stays refused too. (If the host opens it under another letter case, it is checked anew.)
_refused: dict[tuple, _Refusal] = {}
# Where a search found nothing. May forget: an error that will pass then counts for more.
_passed: set[tuple] = set()
# Where a session was open, so that a script may have used a link that is found later. Must not
# forget: when it is full, every workspace counts as one of these.
_opened: set[tuple] = set()
_opening: weakref.WeakSet[ParquetWorker] = weakref.WeakSet()    # their sessions are not open yet
_memory = threading.Lock()      # over a change to these that depends on another
_MAX_ROOTS = 10_000             # in each of the two sets
# Errors that a script can cause by what it does to its folders. Others say nothing of them.
_CAUSED = (errno.EACCES, errno.EPERM, errno.ENAMETOOLONG)


def _status(path: Path) -> os.stat_result | None:
    try:
        return os.stat(path)
    except OSError:
        return None


def _package_files(workspace: Path | None, stopped: Callable[[], bool] = lambda: False,
                   any_hard_link: bool = False) -> list[str]:
    """``name=file`` for each of ``_PACKAGES`` that the host has loaded, from the module itself.
    Raises if a script could change one, sheath, the standard library or the Python program: if it,
    or a link on the way to it, is in ``workspace``, or ``workspace`` is in it. For all but the
    standard library, a hard link in ``workspace`` counts too. ``stopped`` ends the search for those.
    With ``any_hard_link`` it is made even if there is another reason, and one found is raised."""
    out = []
    places = []
    problem = None
    code = [("Python", os.__file__), ("sheath", __file__)]
    code += [(name, getattr(sys.modules.get(name), "__file__", None)) for name in _PACKAGES]
    for name, file in code:
        if not file:
            continue
        plain = Path(os.path.abspath(file))
        real = plain.parent.resolve() / plain.name
        if workspace is not None:
            alone = name in _PACKAGES and plain.stem != "__init__"   # a module, such as six.py
            homes = [p if alone else p.parent for p in (plain, real)]
            parts = [*homes, *(home.with_name(f"{name}.libs") for home in homes)]
            if (_leads_through(plain, workspace)
                    or any(_within(workspace, part) for part in parts)):
                problem = problem or _changeable(name)
            if alone or name == "sheath":
                places.append((name, real if alone else real.parent))
            elif name != "Python":
                places += [(name, real.parent), (name, real.parent.with_name(f"{name}.libs"))]
        if name in _PACKAGES:
            out.append(f"{name}={real}")
    if workspace is not None:
        if sys.executable:
            if _leads_through(Path(sys.executable), workspace):
                problem = problem or _changeable("Python")
            places.append(("Python", Path(os.path.realpath(sys.executable))))
        if problem is not None and not any_hard_link:
            raise problem
        _refuse_links(workspace, places, stopped, problem)
    return out


def _changeable(name: str, link: str = "") -> _WorkspaceRefusedError:
    return _WorkspaceRefusedError(_Refusal(
        f"scripts in the workspace can change the installed {name}; "
        "set root_dir to a folder apart from it", link=link))


def _hard_link(name: str, below: list[str], file: str) -> _WorkspaceRefusedError:
    shown = ascii(os.path.join(*below, file))       # a script may have chosen the name
    if len(shown) > _MAX_PATH_CHARS:
        shown = shown[:_MAX_PATH_CHARS] + "... (cut)"
    what = "the Python program" if name == "Python" else f"a file of the installed {name}"
    return _changeable(name, f"holds {shown}, a hard link to {what}")


def _leads_through(path: Path, workspace: Path) -> bool:
    """Whether ``path``, or a link on the way to it, is in ``workspace``."""
    return _among(_folders_on_the_way(path), workspace)


def _folders_on_the_way(file: Path) -> Iterator[Path]:
    """Every folder in which a name is looked up to open ``file``, those of links included."""
    folder, *names = Path(os.path.abspath(file)).parts
    folder, names = Path(folder), names[::-1]
    links = 0
    while names:
        name = names.pop()
        if name == "..":     # of a link's target; ``folder`` itself never leads through a link
            folder = folder.parent
            continue
        yield folder
        try:
            target = Path(os.readlink(folder / name))
        except OSError:      # not a link
            folder = folder / name
            continue
        links += 1
        if links > 40:       # as many as Linux follows (macOS: 32)
            return
        if target.is_absolute():
            folder = Path(target.anchor)
            target = target.relative_to(folder)
        names += target.parts[::-1]


def _refuse_links(workspace: Path, places: list[tuple[str, Path]],
                  stopped: Callable[[], bool],
                  problem: _WorkspaceRefusedError | None = None) -> None:
    """Raise if a file in ``workspace`` is one of those in ``places``, under whatever name, or if a
    folder of theirs is a link that leads there; else raise ``problem``. A hard link counts most, as
    a session does not open then: a script could make a folder that can't be searched, so the search
    goes on after one."""
    without = workspace if problem else None      # which it may be: it is in one of the places
    try:
        known = _files_in(tuple((name, place, _version(name, place, without))
                                for name, place in places), without)
    except _WorkspaceRefusedError as e:
        raise problem or e
    for name, link in known.links:
        target = Path(os.path.realpath(link))
        if (_leads_through(link, workspace) or _within(target, workspace)
                or _within(workspace, target)):
            problem = problem or _changeable(name)
    # Hard links don't lead to other devices. (One mounted inside the workspace is searched with it,
    # but is not a reason to search.)
    there = _status(workspace)
    if there and there.st_dev not in known.devices:
        if problem is not None:
            raise problem
        return
    from .nofollow import (  # not in the process, which has no package
        LinkedPathError,
        LostFolderError,
        walk_everything,
    )

    def note(found: _WorkspaceRefusedError) -> None:
        nonlocal problem
        if problem is None or (found.given.lasting and not problem.given.lasting):
            problem = found

    def missed(below: list[str], error: Exception) -> None:
        if isinstance(error, (FileNotFoundError, NotADirectoryError, LinkedPathError)):
            return      # removed or replaced meanwhile
        folder = os.path.join(workspace, *below)
        note(_WorkspaceRefusedError(_Refusal(
            "a folder in the workspace could not be searched",
            f" ({ascii(folder[:1000])}: {error.strerror}; it may hide a hard link to code that this "
            "program runs)",
            isinstance(error, LostFolderError) or error.errno in _CAUSED)))

    def go_on() -> None:
        if stopped():
            raise _Broken(_CLOSED)
        if time.monotonic() > deadline:
            note(_WorkspaceRefusedError(
                _Refusal("the workspace holds too many files to search")))
            raise problem

    deadline = time.monotonic() + MAX_SEARCH_SECONDS
    for below, name, folder, is_folder in walk_everything(
            Path(os.path.realpath(workspace)), missed, before_open=go_on):
        go_on()
        if is_folder:
            continue
        try:
            st = os.stat(name, dir_fd=folder, follow_symlinks=False)
        except FileNotFoundError:     # removed meanwhile
            continue
        except OSError as e:
            missed(below, e)
            continue
        if owner := known.ids.get((st.st_dev, st.st_ino)):
            if st.st_nlink > 1:
                raise _hard_link(owner, below, name)
            note(_changeable(owner))    # the package has a symbolic link to it
    go_on()
    if problem is not None:
        raise problem


class _Files(NamedTuple):
    ids: dict[tuple[int, int], str]     # the name each belongs to, by the file's identity
    devices: set[int]
    links: list[tuple[str, Path]]       # subfolders that are links; what they hold is not in ids


def _unlisted(e: OSError) -> None:
    raise _WorkspaceRefusedError(_Refusal(
        "the installed packages could not be listed", f" ({e.filename!r}: {e.strerror})",
        lasting=False)) from None


def _folders(place: Path, without: Path | None) -> Iterator[tuple[str, list[str], list[str]]]:
    """``os.walk(place)`` less the folder ``without`` and sheath's own workspaces: a host started in
    a package's folder makes them there, and scripts write in them."""
    for folder, folders, files in os.walk(place, onerror=_unlisted):
        folders[:] = [sub for sub in folders if sub != ".sheath" and not (
            without and _among([Path(folder, sub)], without))]
        yield folder, folders, files


def _version(name: str, place: Path, without: Path | None) -> Any:
    """What changes when ``place`` is installed again, or, as sheath may run from a source tree that
    is being edited, when any file of sheath's is replaced."""
    folders = [f for f, _, _ in _folders(place, without)] if name == "sheath" else []
    return tuple(st and (st.st_dev, st.st_ino, st.st_mtime_ns)
                 for st in map(_status, map(Path, folders or [place])))


@functools.lru_cache(maxsize=4)
def _files_in(places: tuple[tuple[str, Path, Any], ...], without: Path | None) -> _Files:
    """The files that ``places`` (a name, a file or folder, and its ``_version``) hold, but not those
    in ``without``. Kept, as it takes a while; a file with one name now can get another later. A file
    of a package that is replaced on its own, deep in it, is not noticed."""
    out = _Files({}, set(), [])

    for name, place, _ in places:
        files = [place]
        if os.path.isdir(place):
            files = []
            for folder, folders, found in _folders(place, without):
                files += [Path(folder, file) for file in found]
                out.links.extend((name, Path(folder, sub)) for sub in folders
                                 if os.path.islink(os.path.join(folder, sub)))
        for file in files:
            try:
                st = os.stat(file)       # of the file itself, where an installer left a link
                if stat.S_ISREG(st.st_mode):
                    out.ids[st.st_dev, st.st_ino] = name
                    # The folder's too: an overlay filesystem gives its files other devices.
                    out.devices.update((st.st_dev, os.stat(file.parent).st_dev))
            except FileNotFoundError:    # no such folder, or a link to nothing
                continue
            except OSError as e:
                _unlisted(e)
    return out


def _within(path: Path, folder: Path) -> bool:
    """Whether ``path`` is ``folder`` or in it, whatever the spelling or letter case."""
    return _among((path, *path.parents), folder)


def _among(paths: Iterable[Path], folder: Path) -> bool:
    there = _status(folder)
    return there is not None and any(st is not None and os.path.samestat(st, there)
                                     for st in map(_status, paths))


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

    ``workspace`` is the folder that scripts write to. Make this before any of them runs: it looks
    now for ways to change what the process will run, as a script could use one and then remove it.
    What it finds is raised when the process is first needed.

    A session that is opening says with ``allow_links`` whether it accepts a hard link, which is
    raised at once as ``UnsafeRootError`` if not, and calls ``opened()`` before any script can run.
    """

    def __init__(self, workspace: Path | None = None, *, allow_links: bool | None = None) -> None:
        load_packages()
        self._workspace = workspace
        self._warned = False
        self._lock = threading.Lock()
        self._running: list[subprocess.Popen] = []  # one at most; shared with the finalizer
        self._owner = os.getpid()
        self._idle: threading.Timer | None = None
        self._closes = 0
        weakref.finalize(self, _reap, self._running, self._owner)
        there = _status(workspace) if workspace is not None else None
        self._root = there and (os.path.realpath(workspace), there.st_dev, there.st_ino)
        self._refused: _Refusal | None = None
        with _memory:
            _opening.add(self)       # before the search: see _tell_others()
        self._look_first(allow_links)
        if allow_links is None:
            self.opened()

    def _look_first(self, allow_links: bool | None) -> None:
        if allow_links is not False and self._root in _refused:
            return
        try:
            self._search(lambda: False, any_hard_link=allow_links is False)
        except _WorkspaceRefusedError as e:
            if e.given.link and allow_links is False:
                self._tell_others(e.given)
                from .workspace import UnsafeRootError   # not in the process, as above

                raise UnsafeRootError(
                    f"the workspace {str(self._workspace)!r} {e.given.link}. A script in the "
                    "sandbox could change that file, which this Python program runs outside it. "
                    "Use another root_dir, or reinstall that environment with copies (for uv: set "
                    "link-mode = \"copy\" or UV_LINK_MODE=copy, then uv sync --reinstall, or uv pip "
                    "install --reinstall with its packages). To accept the risk, set "
                    "SheathConfig(allow_importable_root=True). See \"Hard links to the host's "
                    "code\" in https://github.com/jspv/sheath/blob/main/docs/security.md") from None
            with _memory:
                # Whatever the reason: a script may use a link and remove it before the next check.
                # Not if the error will pass and there was no link to begin with.
                if self._refused is None and (e.given.lasting or self._root not in _passed):
                    self._refused = e.given

    def _tell_others(self, found: _Refusal) -> None:
        """This session won't open, so none of its scripts will use the hard link it found. But one
        of another session may have, or will if that session is opening and has already searched."""
        with _memory:
            if self._root in _opened or len(_opened) >= _MAX_ROOTS:
                _refused.setdefault(self._root, found)
            for other in _opening:
                if other is not self and other._root == self._root:
                    other._refused = found

    def opened(self) -> None:
        """Scripts may run from now on, so what was found stays true of the workspace."""
        with _memory:
            _opening.discard(self)
            if self._root is None:
                return
            if len(_opened) < _MAX_ROOTS:
                _opened.add(self._root)
            if self._refused and self._refused.lasting:
                _refused.setdefault(self._root, self._refused)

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

    def check(self, path: Path, file: Any) -> None:
        """Raise unless ``load(file)`` is safe, where ``file`` is ``path`` opened for reading.
        A process that has read nothing else does it first: what an earlier request left in its
        caches could make this file seem quicker than it will be here."""
        import pandas as pd
        import pyarrow as pa

        st = os.fstat(file.fileno())
        on_disk = min(st.st_size, st.st_blocks * 512)  # a hole costs nothing to make
        seconds = min(MAX_LOAD_SECONDS, LOAD_SECONDS + on_disk // LOAD_BYTES_PER_SECOND)
        options = {}
        for name in _PANDAS_OPTIONS:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # pandas 3 deprecates one
                    options[name] = pd.get_option(name)
            except KeyError:  # not in this version of pandas
                pass
        reply = self._ask({"op": "load", "path": str(path), "options": options,
                           "threads": [pa.cpu_count(), pa.io_thread_count()]},
                          seconds, MAX_LOAD_BYTES, alone=True)
        types = reply.get("types")
        if not isinstance(types, list) or not all(isinstance(name, str) for name in types):
            raise _malformed()
        if len(types) > MAX_SCHEMA_COLS:
            raise ParquetRefusedError("it uses too many extension types")
        for name in types:
            if _is_registered(name):
                raise ParquetRefusedError(f"it uses the Arrow type {_line(name)!r}, which this "
                                          "program has registered but the reader does not know")
        if reply.get("file") != _identity(file):
            raise ParquetRefusedError("it changed while it was being read")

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

    def _ask(self, request: dict[str, Any], seconds: float | None = None,
             memory: int | None = None, *, alone: bool = False) -> dict[str, Any]:
        """The answer to ``request``. ``alone`` gives it a process that serves no other."""
        request = request | {"seconds": seconds or MAX_SECONDS,
                             "memory": memory or MAX_MEMORY_BYTES}
        closes = self._closes  # before waiting for a turn, so that close() ends all who wait
        with self._lock:
            if closes != self._closes:
                raise ParquetReaderFailedError(_CLOSED)
            if self._idle is not None:
                self._idle.cancel()
                self._idle = None
            if self._owner != os.getpid():
                self._owner = os.getpid()
                self._running = []
                weakref.finalize(self, _reap, self._running, self._owner)
            if alone:
                self._stop()
            while True:
                reused = bool(self._running)
                try:
                    proc = self._process(closes)
                    reply = _exchange(proc, request)
                    break
                except (_Broken, OSError) as e:
                    self._stop()
                    # A process that has read other files may have been dying, damaged or short
                    # of memory already, so this file gets one try in a new one.
                    if not reused or isinstance(e, _TooSlow) or closes != self._closes:
                        raise ParquetReaderFailedError(str(e)) from None
                except BaseException:  # it can't start, or was interrupted and may answer yet
                    self._stop()
                    raise
            if alone or (_resident(proc.pid) or 0) > _RECYCLE_BYTES:
                self._stop()
            else:
                self._idle = threading.Timer(_IDLE_SECONDS, _stop_idle,
                                             (weakref.ref(self), proc))
                self._idle.daemon = True
                self._idle.start()
        if "error" in reply:
            raise ParquetRefusedError(_line(reply["error"]))
        return reply

    def _process(self, closes: int) -> subprocess.Popen:
        """The running process, or a new one unless ``close()`` was called since ``closes`` was
        read. Call with the lock held."""
        if self._running:
            if self._running[0].poll() is None:
                return self._running[0]
            self._stop()
        problem = None
        for _ in range(2):
            try:
                proc = self._start(self._packages(lambda: closes != self._closes))
            except ParquetWorkerUnavailableError as e:
                problem, proc = e, None
            if closes != self._closes:   # close() may have looked for the process too early
                raise _Broken(_CLOSED)
            if proc is not None:
                return proc
            if isinstance(problem, _WorkspaceRefusedError):
                break
        if not self._warned:
            self._warned = True
            given = getattr(problem, "given", _Refusal("", lasting=False))
            _log.warning("%s%s. Until that is fixed%s, dataframes that scripts save are not kept "
                         "and dataframe handles cannot be read", problem, given.detail,
                         " and the program started again" if given.lasting else "")
        raise problem

    def _packages(self, stopped: Callable[[], bool]) -> list[str]:
        """``_package_files()``, which also raises for a workspace that stays refused."""
        known = self._refused or _refused.get(self._root)
        if known:
            raise _WorkspaceRefusedError(known)
        try:
            return self._search(stopped)
        except _WorkspaceRefusedError as e:
            if e.given.lasting and self._root:
                _refused[self._root] = e.given
            raise

    def _search(self, stopped: Callable[[], bool], any_hard_link: bool = False) -> list[str]:
        files = _package_files(self._workspace, stopped, any_hard_link)
        if self._root:
            if len(_passed) >= _MAX_ROOTS:
                _passed.clear()
            _passed.add(self._root)
        return files

    def _start(self, packages: list[str]) -> subprocess.Popen:
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-S", "-X", "utf8", "-W", "ignore",
                 str(Path(__file__).resolve()), *packages],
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
            hello = _receive(proc, _START_SECONDS, MAX_MEMORY_BYTES)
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


def _is_registered(name: str) -> bool:
    """Whether this process has an Arrow extension type of that name. There is no function for
    that, so this reads an empty schema which uses it."""
    import pyarrow as pa

    field = pa.field("a", pa.null(), metadata={"ARROW:extension:name": name,
                                               "ARROW:extension:metadata": ""})
    try:
        return pa.ipc.read_schema(pa.schema([field]).serialize()).field(0).type != pa.null()
    except Exception:  # noqa: BLE001 - the type's own code, which wants another field
        return True


def _exchange(proc: subprocess.Popen, request: dict[str, Any]) -> dict[str, Any]:
    token = secrets.token_hex(8)  # so that no reply can be prepared for a later request
    proc.stdin.write((json.dumps(request | {"id": token}) + "\n").encode())
    reply = _receive(proc, request["seconds"], request["memory"])
    if reply.get("id") != token:
        raise _Broken("the Parquet reader gave a malformed answer")
    if reply.get("error") == "memory":
        raise _Broken(_too_much(request["memory"]))
    return reply


def _too_much(memory: int) -> str:
    return f"reading it takes more than {memory >> 20} MiB of memory"


def _receive(proc: subprocess.Popen, seconds: float, memory: int) -> dict[str, Any]:
    """One reply, while watching the process's time and memory."""
    deadline = time.monotonic() + seconds
    data = b""
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        while not data.endswith(b"\n"):
            if selector.select(_POLL_SECONDS):
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    raise _Broken("it crashed the Parquet reader")
                data += chunk
                if len(data) > _MAX_REPLY_BYTES:
                    raise _Broken("the Parquet reader's answer is too large")
            if time.monotonic() > deadline:
                raise _TooSlow(f"reading it took more than {seconds:g} s")
            if not data and (_resident(proc.pid) or 0) > memory:
                raise _Broken(_too_much(memory))
    try:
        reply = json.loads(data)
    except (ValueError, RecursionError):
        reply = None
    if not isinstance(reply, dict):
        raise _Broken("the Parquet reader gave a malformed answer")
    return reply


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
    _use_packages(sys.argv[1:])
    _serve()
