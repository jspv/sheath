"""Reach a path in the workspace without following a link.

Scripts write in the workspace, and one of another session on the same root can run at any
moment. So a path that ``safe_path`` has checked can go through a link by the time it is used.
Here every part of it is opened relative to the folder before it, and a link is refused: what
is opened, listed, made or replaced is always inside the root.

``root`` is the resolved root of a session, and ``target`` a result of ``safe_path``.
"""

from __future__ import annotations

import errno
import os
import secrets
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

# With O_DIRECTORY, a FIFO in a folder's place is refused instead of waited for.
_FOLDER = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def folder_at(root: Path, parts: tuple[str, ...], *, make: bool = False) -> Iterator[int]:
    """A descriptor of the folder ``parts`` under ``root``. With ``make``, missing folders are
    created. ``ValueError`` if a part is a link."""
    top = os.open(root, _FOLDER)
    try:
        with _folder_below(top, root, parts, make=make) as fd:
            yield fd
    finally:
        os.close(top)


@contextmanager
def _folder_below(top: int, path: Path, parts: tuple[str, ...], *,
                  make: bool = False) -> Iterator[int]:
    """``folder_at``, from the open folder ``top``. ``path`` names it in errors only."""
    fd = os.dup(top)
    try:
        for depth, part in enumerate(parts, start=1):
            if part == ".." or "/" in part:   # either would leave the folder
                raise ValueError(f"invalid folder name: {part!r}")
            try:
                inner = _open_folder(part, fd, make)
            except OSError as e:
                if e.errno == errno.ELOOP or (e.errno == errno.ENOTDIR and _is_link(part, fd)):
                    raise ValueError(f"{'/'.join(parts[:depth])!r} changed, or is a symbolic "
                                     "link; refusing to follow it") from e
                e.filename = str(path.joinpath(*parts[:depth]))
                if make and depth == len(parts) and e.errno == errno.ENOTDIR:   # as mkdir says it
                    raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST),
                                          e.filename) from e
                raise
            os.close(fd)
            fd = inner
        yield fd
    finally:
        os.close(fd)


def _open_folder(name: str, parent: int, make: bool) -> int:
    try:
        return os.open(name, _FOLDER, dir_fd=parent)
    except FileNotFoundError:
        if not make:
            raise
    with suppress(FileExistsError):   # another session may make it just now
        os.mkdir(name, dir_fd=parent)
    return os.open(name, _FOLDER, dir_fd=parent)


def _is_link(name: str, parent: int) -> bool:
    try:
        return stat.S_ISLNK(os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode)
    except OSError:
        return False


def open_file(root: Path, target: Path, flags: int, shown: str) -> int:
    """Open the regular file ``target`` and return its descriptor, never blocking on a FIFO.
    ``ValueError`` if it is anything else or reached through a link. ``shown`` is its name in
    errors."""
    parts = target.relative_to(root).parts
    if not parts:
        raise ValueError(f"not a regular file: {shown!r}")
    try:
        with folder_at(root, parts[:-1]) as folder:
            fd = os.open(parts[-1], flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644, dir_fd=folder)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise ValueError(f"{shown!r} is a symlink; refusing to follow it") from e
        if e.errno in (errno.EISDIR, errno.ENXIO, errno.ENODEV):
            raise ValueError(f"not a regular file: {shown!r}") from e
        e.filename = str(target)
        raise
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError(f"not a regular file: {shown!r}")
    return fd


def replace_file(root: Path, target: Path, data: bytes, mode: int | None) -> None:
    """Write ``data`` beside ``target`` and rename it into place, keeping the permission bits
    of ``mode`` (never setuid, setgid or sticky: sandboxed code may have set them on the old
    file). ``mode`` None: a new file, created 0o666 less the umask by the kernel. The process
    umask is never read or set here: it is process-wide, and this runs in a worker thread.
    The folder must exist. A link at ``target`` itself is replaced, not followed."""
    *above, name = target.relative_to(root).parts
    with folder_at(root, tuple(above)) as folder:
        fd, tmp = _create_temp(folder, target, 0o666 if mode is None else 0o600)
        try:
            if mode is not None:
                os.fchmod(fd, mode & 0o777)
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
            os.close(fd)
            fd = -1
            os.replace(tmp, name, src_dir_fd=folder, dst_dir_fd=folder)
        except BaseException:
            if fd != -1:
                os.close(fd)
            with suppress(OSError):   # keep the original error
                os.unlink(tmp, dir_fd=folder)
            raise


def _create_temp(folder: int, target: Path, perms: int) -> tuple[int, str]:
    """Create a fresh temp file for ``target`` in the open ``folder`` with ``perms`` (less the
    umask), like ``tempfile.mkstemp`` but without its fixed 0o600."""
    for _ in range(100):
        tmp = f".{target.name}.{secrets.token_hex(8)}.tmp"
        try:
            return os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                           perms, dir_fd=folder), tmp
        except FileExistsError:
            continue
        except OSError as e:
            e.filename = str(target.parent / tmp)
            raise
    raise FileExistsError(errno.EEXIST, "no usable temporary name", str(target.parent))


def walk_files(root: Path, base: Path) -> Iterator[Path]:
    """The regular files below the folder ``base``, at any depth, in the order of their paths;
    or ``base`` itself if it is one. Links are skipped, as is a folder that vanished or can't
    be read; a missing ``base`` yields nothing. ``ValueError`` if ``base`` is or goes through a
    link. A path may have changed since: open it with ``open_file``."""
    unreadable = (FileNotFoundError, NotADirectoryError, PermissionError)
    parts = base.relative_to(root).parts
    try:
        if parts:
            with folder_at(root, parts[:-1]) as parent:
                st = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
            if stat.S_ISREG(st.st_mode):
                yield base
                return
        with folder_at(root, parts) as top:
            pending: list[tuple[tuple[str, ...], bool]] = [((), True)]
            while pending:
                below, is_folder = pending.pop()
                if not is_folder:
                    yield base.joinpath(*below)
                    continue
                try:
                    with _folder_below(top, base, below) as folder:
                        found = _entries(folder)
                except (*unreadable, ValueError):
                    continue
                pending += [((*below, name), kind) for name, kind in reversed(found)]
    except unreadable:
        return


def _entries(folder: int) -> list[tuple[str, bool]]:
    """The regular files and folders in an open folder, by name, and whether each is a folder."""
    with os.scandir(folder) as entries:
        return sorted((e.name, e.is_dir(follow_symlinks=False)) for e in entries
                      if e.is_dir(follow_symlinks=False) or e.is_file(follow_symlinks=False))
