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
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO

# With O_DIRECTORY, a FIFO in a folder's place is refused instead of waited for.
_LISTED = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
# To pass through a folder, the right to search it is enough: O_PATH on Linux, O_SEARCH on macOS.
_FOLDER = (getattr(os, "O_PATH", 0) or getattr(os, "O_SEARCH", 0)) | _LISTED
_CHMOD_KNOWS_LINKS = os.chmod in os.supports_follow_symlinks   # not on Linux

_MAX_LEVELS = 64          # of folders in a walk, each held open
_MAX_PATH_BYTES = 1024    # of a path below the root in a walk: macOS's PATH_MAX, Linux has 4096


class LinkedPathError(ValueError):
    """A part of the path is a symbolic link."""


class LostFolderError(OSError):
    """A folder that a walk was to come back to is no longer where it was."""


@contextmanager
def folder_at(root: Path, parts: tuple[str, ...], *, make: bool = False) -> Iterator[int]:
    """A descriptor of the folder ``parts`` under ``root``, to use as ``dir_fd``: it can't be
    listed (see ``walk``). With ``make``, missing folders are created. ``LinkedPathError`` if a
    part is a link."""
    fd = os.open(root, _FOLDER)
    try:
        for depth, part in enumerate(parts, start=1):
            if part == ".." or "/" in part:   # either would leave the folder
                raise ValueError(f"invalid folder name: {part!r}")
            try:
                inner = _open_folder(part, fd, make)
            except OSError as e:
                if _met_link(e, part, fd):
                    raise LinkedPathError(f"{'/'.join(parts[:depth])!r} changed, or is a "
                                          "symbolic link; refusing to follow it") from e
                e.filename = str(root.joinpath(*parts[:depth]))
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


def _met_link(error: OSError, name: str, parent: int) -> bool:
    """Whether opening the folder ``name`` failed because it is a link."""
    if error.errno != errno.ENOTDIR:   # what Linux says, also of a file
        return error.errno == errno.ELOOP
    try:
        return stat.S_ISLNK(os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode)
    except OSError:
        return False


def make_folder(root: Path, target: Path) -> None:
    """Make the folder ``target``, and those above it that are missing."""
    with folder_at(root, target.relative_to(root).parts, make=True):
        pass


def make_real_folder(root: Path, name: str) -> None:
    """Make ``name``, directly in the root, a folder that this user can write in. Anything else
    there is removed; a link is not followed."""
    with folder_at(root, ()) as top:
        for tries_left in range(9, -1, -1):
            try:
                st = os.stat(name, dir_fd=top, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if stat.S_ISDIR(st.st_mode):
                    _chmod_folder(name, top, 0o755)
                    return
                os.unlink(name, dir_fd=top)
            try:
                os.mkdir(name, dir_fd=top)
                return
            except FileExistsError:     # someone else made it just now: see what it is
                if not tries_left:
                    raise


def _chmod_folder(name: str, parent: int, mode: int) -> None:
    """Change the mode of a folder that may be closed to its owner, never that of a link's target."""
    if _CHMOD_KNOWS_LINKS:
        os.chmod(name, mode, dir_fd=parent, follow_symlinks=False)
        return
    fd = os.open(name, _FOLDER, dir_fd=parent)   # Linux: with O_PATH this needs no rights to it
    try:
        os.chmod(f"/proc/self/fd/{fd}", mode)    # fchmod does not take such a descriptor
    finally:
        os.close(fd)


def stat_at(root: Path, target: Path) -> os.stat_result:
    """The status of ``target``, which is a link's own if it became one. ``LinkedPathError`` if a
    folder on the way did."""
    parts = target.relative_to(root).parts
    with folder_at(root, parts[:-1]) as folder:
        try:
            return os.stat(parts[-1] if parts else ".", dir_fd=folder, follow_symlinks=False)
        except OSError as e:
            e.filename = str(target)
            raise


def open_file(root: Path, target: Path, flags: int, shown: str) -> int:
    """Open the regular file ``target`` and return its descriptor, never blocking on a FIFO.
    ``ValueError`` if it is anything else, ``LinkedPathError`` if it is or is reached through a
    link. ``shown`` is its name in errors."""
    parts = target.relative_to(root).parts
    if not parts:
        raise ValueError(f"not a regular file: {shown!r}")
    try:
        with folder_at(root, parts[:-1]) as folder:
            fd = os.open(parts[-1], flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644, dir_fd=folder)
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise LinkedPathError(f"{shown!r} is a symlink; refusing to follow it") from e
        if e.errno in (errno.EISDIR, errno.ENXIO, errno.ENODEV, errno.EOPNOTSUPP):
            raise ValueError(f"not a regular file: {shown!r}") from e
        e.filename = str(target)
        raise
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError(f"not a regular file: {shown!r}")
    return fd


def replace_file(root: Path, target: Path, data: bytes | BinaryIO, mode: int | None) -> None:
    """Write ``data``, or what is left to read of that file, beside ``target`` and rename it into
    place, keeping the permission bits of ``mode`` (never setuid, setgid or sticky: sandboxed
    code may have set them on the old
    file). ``mode`` None: a new file, created 0o666 less the umask by the kernel. The process
    umask is never read or set here: it is process-wide, and this runs in a worker thread.
    The folder must exist. A link at ``target`` itself is replaced, not followed."""
    *above, name = target.relative_to(root).parts
    with folder_at(root, tuple(above)) as folder:
        fd, tmp = _create_temp(folder, target, 0o666 if mode is None else 0o600)
        try:
            if mode is not None:
                os.fchmod(fd, mode & 0o777)
            chunks = [data] if isinstance(data, bytes) else iter(lambda: data.read(1 << 20), b"")
            for chunk in chunks:
                view = memoryview(chunk)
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
        tmp = f".sheath-{secrets.token_hex(8)}.tmp"   # not from the name, which may be long
        try:
            return os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                           perms, dir_fd=folder), tmp
        except FileExistsError:
            continue
        except OSError as e:
            e.filename = str(target.parent / tmp)
            raise
    raise FileExistsError(errno.EEXIST, "no usable temporary name", str(target.parent))


def walk(root: Path, parts: tuple[str, ...],
         missed: Callable[[tuple[str, ...], Exception | None], None],
         ) -> Iterator[tuple[tuple[str, ...], int, bool]]:
    """All that is not a folder below the folder ``parts``, in the order of the paths: its path
    from there, the open folder that holds it (until the next one is asked for) and whether it
    is a regular file.

    ``missed`` is told each path that was not looked into, ``()`` being the start, and why: the
    error, ``LinkedPathError`` for a link, or ``None`` if it lies deeper than ``_MAX_LEVELS`` or
    its path is longer than ``_MAX_PATH_BYTES``. A script may have made the tree, so each folder
    is opened once, however deep, and no more than ``_MAX_LEVELS`` are open at a time.
    ``walk_everything`` has no such limits.
    """
    levels: list[tuple[int, Iterator[tuple[str, bool, bool]]]] = []   # open, and what is left
    below: tuple[str, ...] = ()
    try:
        try:
            with folder_at(root, parts) as start:
                levels.append(_list_folder(".", start))
        except (OSError, LinkedPathError) as e:
            missed((), e)
        while levels:
            folder, left = levels[-1]
            name, is_folder, is_file = next(left, ("", False, False))
            if not name:
                os.close(levels.pop()[0])
                below = below[:-1]
                continue
            path = (*below, name)
            too_long = len(os.fsencode("/".join((*parts, *path)))) > _MAX_PATH_BYTES
            if too_long or (is_folder and len(levels) == _MAX_LEVELS):
                missed(path, None)
            elif is_folder:
                try:
                    levels.append(_list_folder(name, folder))
                    below = path
                except (OSError, LinkedPathError) as e:
                    missed(path, e)
            else:
                yield path, folder, is_file
    finally:
        for folder, _ in levels:
            os.close(folder)


def _open_listed(name: str, parent: int) -> int:
    try:
        return os.open(name, _LISTED, dir_fd=parent)
    except OSError as e:
        if _met_link(e, name, parent):
            raise LinkedPathError(f"{name!r} is a symbolic link") from e
        raise


def _list_folder(name: str, parent: int) -> tuple[int, Iterator[tuple[str, bool, bool]]]:
    """Open a folder and list it by name: each name, if it is a folder and if a regular file."""
    fd = _open_listed(name, parent)
    try:
        with os.scandir(fd) as entries:
            return fd, iter(sorted((e.name, e.is_dir(follow_symlinks=False),
                                    e.is_file(follow_symlinks=False)) for e in entries))
    except BaseException:
        os.close(fd)
        raise


class _Level:
    """A folder on the way from the root to where ``walk_everything`` is."""

    def __init__(self, fd: int) -> None:
        self.fd: int | None = fd        # None while it is closed
        self.left: list[str] = []       # the folders in it that are still to be looked into
        st = os.fstat(fd)
        self.identity = (st.st_dev, st.st_ino)

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def walk_everything(root: Path, missed: Callable[[list[str], Exception], None], *,
                    unlock: bool = False, before_open: Callable[[], None] = lambda: None,
                    ) -> Iterator[tuple[list[str], str, int, bool]]:
    """All below ``root``, however deep, in no order: the path of the folder that holds it, its
    name, that folder open, and whether it is a folder itself. The first and the third are good
    until the next one is asked for.

    ``missed`` is told the path of each folder that was not looked into, ``[]`` being the root,
    and why: ``LinkedPathError`` for one that became a link. The walk then goes on with the rest.
    Each folder is listed once, and no more than ``_MAX_LEVELS`` stay open. Those further up are
    opened again from the root down when the walk comes back to them, if they have more to look
    into: ``LostFolderError`` if one is not the same any more.

    With ``unlock``, this user first gets all rights to each folder below the root, if possible.
    ``before_open`` is called before a folder is opened, and may raise to end the walk.
    """
    levels: list[_Level] = []
    below: list[str] = []       # the names of all levels but the first

    def look_into(name: str, parent: int) -> Iterator[tuple[list[str], str, int, bool]]:
        before_open()
        fd = _open_listed(name, parent)
        try:
            level = _Level(fd)
        except BaseException:
            os.close(fd)
            raise
        if levels:
            below.append(name)
        levels.append(level)
        if len(levels) > _MAX_LEVELS:
            levels[-1 - _MAX_LEVELS].close()
        with os.scandir(fd) as entries:
            for entry in entries:
                is_folder = entry.is_dir(follow_symlinks=False)
                if is_folder:
                    level.left.append(entry.name)
                yield below, entry.name, fd, is_folder

    def come_back() -> None:
        """Open the last levels again, all being closed. What can't be reached is dropped."""
        number = 0
        try:
            with folder_at(root, ()) as start:
                parent = start
                for number, level in enumerate(levels):
                    before_open()
                    parent = level.fd = _open_listed(below[number - 1] if number else ".", parent)
                    st = os.fstat(parent)
                    if (st.st_dev, st.st_ino) != level.identity:
                        raise LostFolderError(errno.ESTALE, "replaced meanwhile")
                    if number >= _MAX_LEVELS:
                        levels[number - _MAX_LEVELS].close()
        except (OSError, LinkedPathError) as e:
            if isinstance(e, (FileNotFoundError, NotADirectoryError, LinkedPathError)):
                e = LostFolderError(errno.ESTALE, "moved or removed meanwhile")
            lost = below[:number]
            levels[number].close()
            del levels[number:], below[max(number - 1, 0):]
            missed(lost, e)

    try:
        try:
            with folder_at(root, ()) as start:
                yield from look_into(".", start)
        except (OSError, LinkedPathError) as e:
            missed([], e)
        while levels:
            level = levels[-1]
            if not level.left:
                level.close()
                levels.pop()
                below[-1:] = []
            elif level.fd is None:
                come_back()
            else:
                name = level.left.pop()
                path = [*below, name]
                if unlock:
                    with suppress(OSError):
                        mode = os.stat(name, dir_fd=level.fd, follow_symlinks=False).st_mode
                        if mode & 0o700 != 0o700:     # on macOS a chmod takes longer further down
                            _chmod_folder(name, level.fd, 0o700)
                try:
                    yield from look_into(name, level.fd)
                except (OSError, LinkedPathError) as e:
                    missed(path, e)
    finally:
        for level in levels:
            level.close()


def walk_files(root: Path, base: Path, beyond: Callable[[Path], None]) -> Iterator[Path]:
    """The regular files below the folder ``base``, in the order of their paths; or ``base``
    itself if it is one. Links are skipped, as is a folder that vanished or can't be read; a
    missing ``base`` yields nothing. ``LinkedPathError`` if ``base`` is or goes through a link.
    ``beyond`` is told each folder or file left out because it is too deep or its path too long
    (see ``walk``). A path may have changed since: open it with ``open_file``."""
    unreadable = (FileNotFoundError, NotADirectoryError, PermissionError)
    parts = base.relative_to(root).parts
    if parts:
        try:
            st = stat_at(root, base)
        except unreadable:
            return
        if stat.S_ISREG(st.st_mode):
            yield base
            return

    def missed(below: tuple[str, ...], error: Exception | None) -> None:
        if error is None:
            beyond(base.joinpath(*below))
        elif not isinstance(error, unreadable) and not (below and
                                                        isinstance(error, LinkedPathError)):
            raise error

    for below, _, is_file in walk(root, parts, missed):
        if is_file:
            yield base.joinpath(*below)
