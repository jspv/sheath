"""Workspace trust zones: which parts of a session root the parent owns, and the only way
the parent reads what sandboxed code wrote.

The root is bind-mounted read-write into the sandbox, so anything directly under it may be
a link sandboxed code planted. Four *protected* directories are created by the parent
before any sandboxed code runs and are mounted read-only into the container, so sandboxed
code can neither write inside them nor replace them. Sandbox-to-parent data travels only
through a per-run directory under ``.sheath/runs/``, and is read here with no-follow,
regular-file-only, size-capped opens.
"""

from __future__ import annotations

import os
import secrets
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath

from .paths import validate_segment

PROTECTED_DIRS: tuple[str, ...] = ("handles", "inputs", ".scripts", ".sheath")
STATE_DIR = ".sheath"   # sheath's own state, never shown to the model
LOCKS_DIR = f"{STATE_DIR}/locks"   # what sessions share (``root_lock``); hidden from sandboxed code
EMPTY_DIR = f"{STATE_DIR}/empty"   # mounted over it
_STATE_SUBDIRS: tuple[str, ...] = ("tmp", "runs", "locks", "empty")


class WorkspaceTamperedError(RuntimeError):
    """A protected directory is missing or is not a real directory. Not recoverable: the
    parent would otherwise write trusted state wherever a link points."""


class UnsafeRootError(ValueError):
    """The workspace would hold code that this Python program loads. The message says which."""


class ControlFileError(ValueError):
    """A sandbox-written control file was rejected (not a regular file, or too large)."""


def _host_code() -> Iterator[str]:
    """The files and folders this process loads code from: its import path, the modules it has
    loaded and the Python program."""
    for entry in list(sys.path):
        if isinstance(entry, str):
            yield entry or os.getcwd()
    for module in list(sys.modules.values()):
        try:   # not getattr: reading an attribute of a lazy module would load it
            file = object.__getattribute__(module, "__dict__").get("__file__")
        except AttributeError:
            continue
        if isinstance(file, str):
            yield file
    if sys.executable:
        yield sys.executable


def refuse_host_code(root: Path) -> None:
    """Raise ``UnsafeRootError`` if ``root``, which must exist, holds code of the host's, where
    what the model writes in it could run outside the sandbox. Compares by file identity,
    whatever the spelling or letter case. A folder beside the host's code is not refused."""
    there = os.stat(root)
    seen: set[str] = set()
    for code in _host_code():
        for spelling in (os.path.abspath(code), os.path.realpath(code)):
            path = spelling
            while path not in seen:
                seen.add(path)
                try:
                    found = os.path.samestat(os.stat(path), there)
                except (OSError, ValueError):
                    found = False
                if found:
                    raise UnsafeRootError(
                        f"root_dir {str(root)!r} holds code that this Python program loads "
                        f"({spelling!r}), so what the model writes there could run outside the "
                        f"sandbox. Use a folder of its own, such as "
                        f"{str(root / 'sheath-work')!r}. To accept the risk, set "
                        f"SheathConfig(allow_importable_root=True).")
                path = os.path.dirname(path)


def _is_real_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def _require_real_dir(path: Path, shown: str, root: Path) -> None:
    if not _is_real_dir(path):
        raise WorkspaceTamperedError(
            f"workspace directory {shown!r} under {root} is missing or is not a real "
            f"directory; refusing to use this workspace")


def verify_layout(root: Path | str) -> None:
    """Raise unless every protected directory, and each of the parent's own under ``.sheath/``,
    is a real directory (never follows a link)."""
    root = Path(root)
    for name in PROTECTED_DIRS:
        _require_real_dir(root / name, name, root)
    for sub in _STATE_SUBDIRS:
        _require_real_dir(root / STATE_DIR / sub, f"{STATE_DIR}/{sub}", root)


def ensure_layout(root: Path | str) -> None:
    """Create the protected directories (and the parent's own under ``.sheath/``); refuse a
    root where one exists as anything else."""
    root = Path(root)
    for name in PROTECTED_DIRS:
        path = root / name
        if not os.path.lexists(path):
            path.mkdir()
    if _is_real_dir(root / STATE_DIR):
        for sub in _STATE_SUBDIRS:
            path = root / STATE_DIR / sub
            if not os.path.lexists(path):
                path.mkdir(exist_ok=True)   # no parents: .sheath was just proven a real directory
    verify_layout(root)


class ProtectedFiles:
    """Tells which protected directory of ``root``, if any, holds a file.

    Decides by filesystem identity (st_dev, st_ino) rather than spelling: a path in another
    letter case names the same directory on a case-insensitive filesystem, and a hard link is
    the same file under another name. The directories are looked at once, when this is made, and
    their files at most once, so make it for one operation and use it for many files.
    """

    def __init__(self, root: Path | str, among: tuple[str, ...] = PROTECTED_DIRS) -> None:
        self._root = Path(root).resolve()
        self._ids: dict[tuple[int, int], str] = {}
        for name in among:
            try:
                st = os.lstat(self._root / name)
            except OSError:
                continue
            self._ids[(st.st_dev, st.st_ino)] = name
        self._tops: dict[str, str | None] = {name: name for name in among}
        self._linked: dict[tuple[int, int], str] | None = None
        self._unlisted: str | None = None   # a directory that could not be listed

    def holding(self, path: Path, st: os.stat_result | None = None) -> str | None:
        """The protected directory that ``path`` lies in, or is; else ``None``. ``path`` must be
        absolute with its symlinks resolved. With ``st``, the file's own status (best taken from
        the open descriptor), a hard link to a file in one counts too."""
        try:
            parts = Path(path).relative_to(self._root).parts
        except ValueError:
            parts = ()
        if parts:
            top = parts[0]
            if top not in self._tops:
                try:
                    own = os.lstat(self._root / top)
                    self._tops[top] = self._ids.get((own.st_dev, own.st_ino))
                except OSError:
                    return None
            if self._tops[top] is not None:
                return self._tops[top]
        if st is None or st.st_nlink < 2 or stat.S_ISDIR(st.st_mode):
            return None
        return self._links().get((st.st_dev, st.st_ino), self._unlisted)

    def names_suffice(self) -> bool:
        """Whether leaving out the directories by their own names leaves out all they hold: no
        file in them has a second name, and none was renamed to another letter case."""
        return (not self._links() and self._unlisted is None
                and set(self._ids.values()) <= set(os.listdir(self._root)))

    def _links(self) -> dict[tuple[int, int], str]:
        """The files in the directories that have a second name somewhere, by identity. If a
        directory cannot be listed, any file with a second name counts as being in it."""
        if self._linked is None:
            self._linked = {}
            for name in self._ids.values():
                pending = [self._root / name]
                while pending:
                    folder = pending.pop()
                    try:
                        entries = os.listdir(folder)
                    except FileNotFoundError:   # removed meanwhile
                        continue
                    except OSError:
                        self._unlisted = name
                        continue
                    for entry in entries:
                        try:
                            st = os.lstat(folder / entry)
                        except FileNotFoundError:
                            continue
                        except OSError:
                            self._unlisted = name
                            continue
                        if stat.S_ISDIR(st.st_mode):
                            pending.append(folder / entry)
                        elif st.st_nlink > 1:
                            self._linked[(st.st_dev, st.st_ino)] = name
        return self._linked


def is_protected(root: Path | str, resolved: Path) -> bool:
    """Whether an already-resolved path lies in (or is) a protected directory of ``root``,
    however it is spelled. A hard link needs ``ProtectedFiles.holding`` with its status."""
    return ProtectedFiles(root).holding(resolved) is not None


def state_dir(root: Path | str) -> Path:
    return Path(root).resolve() / STATE_DIR


def _state_subdir(root: Path | str, sub: str) -> Path:
    """``.sheath/<sub>``, created if missing, refused if it is a link or not a directory.

    Never ``mkdir(parents=True, exist_ok=True)``: that would follow a planted link at either
    level and put parent-owned files wherever it points.
    """
    root = Path(root).resolve()
    state = root / STATE_DIR
    _require_real_dir(state, STATE_DIR, root)
    path = state / sub
    if not os.path.lexists(path):
        path.mkdir(exist_ok=True)   # another session may make it just now
    _require_real_dir(path, f"{STATE_DIR}/{sub}", root)
    return path


def scratch_dir(root: Path | str) -> Path:
    """Parent-only scratch space (downloads, snapshots). Created on demand."""
    return _state_subdir(root, "tmp")


def locks_dir(root: Path | str) -> Path:
    """The locks and container records of ``root_lock``. Created on demand."""
    return _state_subdir(root, "locks")


def new_run_dir(root: Path | str) -> Path:
    """Create and return a fresh per-run exchange directory under ``.sheath/runs/``."""
    path = _state_subdir(root, "runs") / secrets.token_hex(8)
    path.mkdir()
    return path


def read_control_file(run_dir: Path, name: str, max_bytes: int) -> bytes | None:
    """Read a sandbox-written file from a run directory. ``None`` if absent.

    Never follows a link, never blocks on a FIFO, never reads more than ``max_bytes``. The
    size is taken from the open descriptor, so it describes the bytes actually read.
    """
    validate_segment(name, what="control file name")
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(Path(run_dir) / name, flags)
    except FileNotFoundError:
        return None
    except OSError as e:          # ELOOP for a symlink, ENXIO for some special files
        raise ControlFileError("not a regular file") from e

    # Check if it's a regular file immediately, before fdopen
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise ControlFileError("not a regular file")
    if st.st_size > max_bytes:
        os.close(fd)
        raise ControlFileError(f"too large ({st.st_size} bytes > {max_bytes})")

    with os.fdopen(fd, "rb") as f:
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ControlFileError(f"too large (more than {max_bytes} bytes)")
    return data


def require_regular(path: Path) -> Path:
    """Return ``path`` if it is a regular file; raise ``ValueError`` for anything else that
    exists (directory, FIFO, device). A missing path raises ``FileNotFoundError``."""
    if not stat.S_ISREG(os.stat(path).st_mode):
        raise ValueError(f"not a regular file: {path.name}")
    return path


def iter_bounded_lines(f, max_line_chars: int, chunk: int = 65536) -> Iterator[str]:
    """Yield the lines of text stream ``f``, each cut to ``max_line_chars``.

    A line longer than the bound is consumed in ``chunk``-sized reads and discarded past
    the bound, so one enormous line costs bounded memory and still counts as one line.
    ``f`` is expected to be opened with ``newline=""``: a line ends at "\n", "\r\n" or a
    bare "\r", and a "\r\n" split across two reads still ends exactly one line.
    """
    pending = ""                      # a piece read ahead that starts the next line
    while True:
        piece, pending = (pending, "") if pending else (f.readline(chunk), "")
        if not piece:
            return
        kept = piece[:max_line_chars]
        while piece[-1] != "\n":
            if piece[-1] == "\r":
                # Either a bare "\r" ending, or a "\r\n" whose "\n" fell into the next
                # read (the "\r" landed on a chunk boundary). Peek to tell them apart.
                nxt = f.readline(chunk)
                if nxt.startswith("\n"):
                    if len(kept) < max_line_chars:
                        kept += "\n"
                    nxt = nxt[1:]     # readline stops at "\n", so this is always empty
                pending = nxt
                break
            piece = f.readline(chunk)
            if not piece:
                break
            room = max_line_chars - len(kept)
            if room > 0:
                kept += piece[:room]
        yield kept


# ``-v host:container:mode`` has no way to quote these in every runtime.
_UNMOUNTABLE = frozenset(":,'\"\\")


def _mount_parts(rel: str) -> tuple[str, ...]:
    """The parts of a workspace-relative path that can be mounted by name; else ``ValueError``."""
    if any(c in _UNMOUNTABLE or c < " " or "\x7f" <= c < "\xa0" or "\ud800" <= c < "\ue000"
           for c in rel):   # the last: half a character, which no file name can hold
        raise ValueError(f"run_python cannot run: {rel!r}, where you may write, has a colon, "
                         "comma, quote, backslash or control character in its name")
    parts = tuple(rel.split("/"))
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"run_python cannot run: {rel!r} is not a path inside the workspace")
    return parts


def _open_folder(name: str | Path, parent: int | None = None) -> int:
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)


@contextmanager
def _folder_at(root: Path, parts: tuple[str, ...]) -> Iterator[int]:
    """A descriptor of the folder ``parts`` under ``root``, reached without following a link."""
    fd = _open_folder(root)
    try:
        for part in parts:
            inner = _open_folder(part, fd)
            os.close(fd)
            fd = inner
        yield fd
    finally:
        os.close(fd)


def _make_writable(root: Path, parts: tuple[str, ...], *, folder: bool,
                   made: list[tuple[str, ...]]) -> os.stat_result:
    """Check every part of a path under ``root`` without following a link, and make those that
    are missing, noting them in ``made``. Returns the status of the last."""
    for depth, name in enumerate(parts, start=1):
        shown = "/".join(parts[:depth])
        last = depth == len(parts)
        with _folder_at(root, parts[:depth - 1]) as parent:
            try:
                st = os.stat(name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                if last and not folder and PurePosixPath(name).suffix:
                    os.close(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666,
                                     dir_fd=parent))
                else:
                    os.mkdir(name, dir_fd=parent)
                made.append(parts[:depth])
                st = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"run_python cannot run: {shown!r}, where you may write, is or "
                             "goes through a symbolic link")
        if not stat.S_ISDIR(st.st_mode) and not (last and stat.S_ISREG(st.st_mode)):
            raise ValueError(f"run_python cannot run: {shown!r} is "
                             + ("neither a file nor a folder" if last else "not a folder"))
    return st


@contextmanager
def prepare_writable(root: Path, scope: tuple[str, ...], *,
                     own: str | None = None) -> Iterator[tuple[str, ...]]:
    """Make the paths of ``scope`` ready to be mounted read-write one by one, for the length of
    a run, and yield those to mount. Call with the sandbox lock held.

    A mount follows links, so a path that a script replaced with one would open a folder of the
    host's: every part is checked, and ``ValueError`` raised for a link or anything else that
    can't be mounted safely. What is in a protected directory is left out. What is missing is
    made, as a file if its name has a suffix, and removed afterwards if still empty. ``own``,
    the agent's own folder, is always a folder and stays.
    """
    paths = {rel: _mount_parts(rel) for rel in scope}   # all of them before making any
    protected = ProtectedFiles(root)
    made: list[tuple[str, ...]] = []
    ready: list[str] = []
    try:
        for rel, parts in paths.items():
            if protected.holding(root / rel) is not None:
                continue
            try:
                st = _make_writable(root, parts, folder=rel == own, made=made)
            except OSError as e:
                raise ValueError(f"run_python cannot run: {rel!r}, where you may write, cannot "
                                 f"be used ({e.strerror})") from e
            if protected.holding(root / rel, st) is None:   # not a second name of a file in one
                ready.append(rel)
        yield tuple(ready)
    finally:
        for parts in reversed(made):
            if "/".join(parts) != own:
                _remove_empty(root, parts)


def _remove_empty(root: Path, parts: tuple[str, ...]) -> None:
    """Remove a file or folder under ``root`` if it is empty, without following a link."""
    with suppress(OSError), _folder_at(root, parts[:-1]) as parent:
        st = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
        if stat.S_ISDIR(st.st_mode):
            os.rmdir(parts[-1], dir_fd=parent)   # refuses one that holds anything
        elif stat.S_ISREG(st.st_mode) and st.st_size == 0:
            os.unlink(parts[-1], dir_fd=parent)
