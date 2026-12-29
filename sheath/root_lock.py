"""What sessions that share a root tell each other, in files under ``.sheath/locks/``.

Two sessions, in one process or several, can be pinned to the same root, and a sandboxed script
can write in all of it. The mounts of a sub-agent's run are made by name, so a script of another
session could meanwhile swap one of those paths for a link, on either side of the mount.
``RootLock`` prevents that: every container run holds it shared while its script may run, and a
sub-agent's run holds it alone while its mounts are made. A search with ripgrep, which opens
files by name, holds it alone too.

A process that dies loses its lock, but its container may go on. So each run also records its
container, for the next sub-agent's run to remove.

Sandboxed code must not be able to open these files: on Linux a file opened for reading is
enough to take a lock, and a script could then keep it after its own session died. So every
container has an empty folder mounted over them.
"""

from __future__ import annotations

import errno
import fcntl
import os
import re
import stat
import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from . import workspace

_RUNS = "scripts.lock"      # shared by scripts that run; held alone while mounts are made
_MOUNTS = "mounts.lock"     # held by the one that is, or waits to be, alone; taken before the other
_POLL_S = 0.05
_NO_LOCKS = {errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.ENOLCK}
_CONTAINER_NAME = re.compile(r"sheath-[0-9a-f]{16}")
_MAX_RECORD_BYTES = 4096


class WorkspaceBusyError(ValueError):
    """A run could not start because of another session in the same workspace."""


class _NoLocksError(Exception):
    pass


def _release(held: dict[str, int], owner: int) -> None:
    while held:
        _, fd = held.popitem()
        try:
            # Explicitly, since a forked child may still have the file open. In that child
            # itself only close it: to unlock it there would unlock it for the owner too.
            if os.getpid() == owner:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            os.close(fd)


class RootLock:
    """The lock on one root, for one session. Not thread-safe: use it under the sandbox lock."""

    def __init__(self, root: Path | str) -> None:
        self._folder = workspace.state_dir(root).parent / workspace.LOCKS_DIR
        self._start()

    def _start(self) -> None:
        self._owner = os.getpid()
        self._held: dict[str, int] = {}
        self._finalizer = weakref.finalize(self, _release, self._held, self._owner)

    def hold(self, *, alone: bool, wait_s: float) -> None:
        """Take the lock, waiting up to ``wait_s`` seconds, or raise ``WorkspaceBusyError``.

        On a filesystem without locks, only a run that must be ``alone`` is refused.

        Everyone takes the two locks in the same order. One that shares lets go of the first when
        it has the second. So it queues behind one that waits to be alone, which scripts that
        always overlap could otherwise keep waiting.
        """
        self.release()
        if self._owner != os.getpid():   # a forked child: what it takes from here on is its own
            self._finalizer.detach()
            self._start()
        deadline = time.monotonic() + wait_s
        try:
            how = fcntl.LOCK_EX if alone else fcntl.LOCK_SH
            self._take(_MOUNTS, how, deadline)
            self._take(_RUNS, how, deadline)
            if not alone:
                self._let_go(_MOUNTS)
        except _NoLocksError:
            self.release()
            if alone:
                raise WorkspaceBusyError(
                    "run_python cannot run for a sub-agent here: the workspace's filesystem does "
                    "not support file locks, which keep other sessions out meanwhile") from None
        except BaseException:
            self.release()
            raise

    def share(self) -> None:
        """Let others run scripts beside this one. Changing a lock may drop it for a moment, but
        nobody can take it alone then: that needs the second lock, which is released last."""
        fd = self._held.get(_RUNS)
        if fd is None:
            return
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        self._let_go(_MOUNTS)

    def release(self) -> None:
        _release(self._held, self._owner)

    def _let_go(self, name: str) -> None:
        if name in self._held:
            _release({name: self._held.pop(name)}, self._owner)

    def _take(self, name: str, how: int, deadline: float) -> None:
        while True:
            fd = self._open(name)
            self._held[name] = fd
            try:
                fcntl.flock(fd, how | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            except OSError as e:
                if e.errno in _NO_LOCKS:
                    raise _NoLocksError from e
                raise
            else:
                if self._in_place(name, fd):
                    return
            os.close(self._held.pop(name))
            if time.monotonic() >= deadline:
                raise WorkspaceBusyError("run_python did not run: another session is running in "
                                         "this workspace; try again later")
            time.sleep(_POLL_S)

    def _open(self, name: str) -> int:
        folder = os.open(self._folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
            for _ in range(20):
                try:
                    fd = os.open(name, flags, 0o600, dir_fd=folder)
                    break
                except FileNotFoundError:   # macOS, when another process creates it just now
                    time.sleep(0.001)
            else:
                raise FileNotFoundError(errno.ENOENT, "could not create the lock file", name)
        finally:
            os.close(folder)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise OSError(f"{workspace.LOCKS_DIR}/{name} is not a regular file")
        return fd

    def _in_place(self, name: str, fd: int) -> bool:
        """Whether the file is still the one others would lock: a session may have removed the
        workspace and another made it again."""
        try:
            return os.path.samestat(os.lstat(self._folder / name), os.fstat(fd))
        except (FileNotFoundError, NotADirectoryError):
            return False


def join(root: Path | str) -> None:
    """Leave a file in a root that was there already, so that the session that made it does not
    take it for unused and remove it. Best effort: a root that can't be written has no such file.
    ``FileNotFoundError`` if the root was removed meanwhile."""
    lock = RootLock(root)
    try:
        os.close(lock._open(_RUNS))
    except FileNotFoundError:
        raise
    except OSError:
        pass


@contextmanager
def scripts_kept_out(root: Path) -> Iterator[bool]:
    """Yield whether no container of any session runs a script in ``root`` for the length of the
    block; one that is to start waits. This itself never waits: it yields ``False`` if a script
    may be running, if another session is making mounts or searching, or if locks don't work
    here. Call with the session's own sandbox lock held. Only sessions with the container
    sandbox take part."""
    lock = RootLock(root)
    try:
        try:
            lock.hold(alone=True, wait_s=0)
            # One of a process that died may go on without a lock.
            alone = not recorded_containers(root)
        except (OSError, ValueError, workspace.WorkspaceTamperedError):
            alone = False
        yield alone
    finally:
        lock.release()


# --- containers that may be running ----------------------------------------------------------------

def record_container(root: Path, name: str, runtime: str) -> None:
    """Note that container ``name`` of ``runtime`` may run from now on."""
    fd = os.open(workspace.locks_dir(root) / name,
                 os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(runtime)


def forget_container(root: Path, name: str) -> None:
    """Container ``name`` is gone. One that stays recorded does no harm: it is looked for again."""
    try:
        os.unlink(workspace.locks_dir(root) / name)
    except (OSError, workspace.WorkspaceTamperedError):
        pass


def recorded_containers(root: Path) -> list[tuple[str, str]]:
    """The recorded containers, as (name, runtime). Names sheath does not give are left out."""
    folder = workspace.locks_dir(root)
    found = []
    for name in sorted(os.listdir(folder)):
        if _CONTAINER_NAME.fullmatch(name):
            raw = workspace.read_control_file(folder, name, _MAX_RECORD_BYTES)
            if raw is not None:
                found.append((name, raw.decode("utf-8", errors="replace")))
    return found
