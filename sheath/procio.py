"""Run a child process with bounded output capture.

``subprocess.run(capture_output=True)`` buffers everything the child prints. The child here
is model-authored code, so each stream is drained through a buffer that keeps only the
first and last halves of a byte cap and counts what it dropped. A caller that wants the whole
stream can have it copied to a file as well (``spool_dir``).
"""

from __future__ import annotations

import codecs
import contextlib
import logging
import os
import secrets
import signal
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_CHUNK = 65536
_JOIN_TIMEOUT_S = 5.0
_write = os.write
_log = logging.getLogger(__name__)


class _Spool:
    """Copies one stream to a new private file in ``directory``, as valid UTF-8 (other bytes
    become U+FFFD) and at most ``cap`` bytes long. The file is created by the first ``write``.

    ``write`` never raises: after an error the file is removed, ``failed`` is set and the rest
    of the stream is ignored, so the reader goes on draining the pipe.

    Local-tier code can reach the directory while it runs. So the directory is opened before
    the child starts, the file is created relative to that descriptor, and ``finish`` checks
    that the path still leads to the file written here.
    """

    def __init__(self, directory: Path, cap: int) -> None:
        self.path = Path(directory) / f"{secrets.token_hex(8)}.txt"
        self.cut = False       # the file holds only the start of the stream
        self.failed = False
        self._cap = cap
        self._size = 0
        self._fd: int | None = None
        self._closed = False
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._lock = threading.Lock()   # a reader may outlive the run; see run_bounded
        self._dir_fd: int | None = None
        with contextlib.suppress(OSError):  # reported by the first write, if there is one
            self._dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)

    def write(self, data: bytes) -> None:
        with self._lock:
            if self._closed or self.failed or self.cut:
                return
            try:
                if self._fd is None:
                    self._create()
                self._append(self._decoder.decode(data))
            except Exception as e:  # noqa: BLE001 - e.g. a full disk; the run must go on
                self._drop(e)

    def finish(self, *, ended: bool) -> Path | None:
        """Close the file and return its path, or ``None`` if there is none. ``ended`` says
        whether the whole stream was read. Later writes are ignored."""
        with self._lock:
            try:
                if self._fd is not None:
                    if ended and not self.cut:
                        self._append(self._decoder.decode(b"", final=True))
                    self.cut = self.cut or not ended
                    self._check()
                    fd, self._fd = self._fd, None
                    os.close(fd)   # some filesystems report a full disk only here
                    return self.path
            except Exception as e:  # noqa: BLE001 - as in write()
                self._drop(e)
            finally:
                self._close()
        return None

    def discard(self) -> None:
        with self._lock:
            if self._fd is not None:
                self._drop()
            self._close()

    def _create(self) -> None:
        if self._dir_fd is None:
            raise OSError("the spool directory could not be opened")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        self._fd = os.open(self.path.name, flags, 0o600, dir_fd=self._dir_fd)

    def _append(self, text: str) -> None:
        data = text.encode("utf-8")
        room = self._cap - self._size
        if len(data) > room:
            self.cut = True
            while room > 0 and data[room] & 0xC0 == 0x80:   # don't split a character
                room -= 1
            data = data[:room]
        view = memoryview(data)
        while view:
            n = _write(self._fd, view)
            self._size += n
            view = view[n:]

    def _check(self) -> None:
        os.fchmod(self._dir_fd, 0o700)   # so that the file can be moved or removed
        ours, there = os.fstat(self._fd), os.lstat(self.path)
        if (ours.st_dev, ours.st_ino) != (there.st_dev, there.st_ino) or ours.st_size != self._size:
            raise OSError("the spool file was changed")

    def _drop(self, reason: Exception | None = None) -> None:
        self.failed = True
        if reason is not None:
            _log.warning("the full output of a script could not be saved: %s: %s",
                         type(reason).__name__, reason)
        if self._fd is not None:
            fd, self._fd = self._fd, None
            with contextlib.suppress(OSError):
                os.close(fd)
        if self._dir_fd is not None:
            with contextlib.suppress(OSError):
                os.fchmod(self._dir_fd, 0o700)
                os.unlink(self.path.name, dir_fd=self._dir_fd)

    def _close(self) -> None:
        self._closed = True
        if self._dir_fd is not None:
            fd, self._dir_fd = self._dir_fd, None
            os.close(fd)


class _HeadTail:
    """Keeps the first ``cap // 2`` and last ``cap - cap // 2`` bytes fed to it. Once it has to
    drop some, everything fed to it, from the first byte, also goes to ``spool``."""

    def __init__(self, cap: int, spool: _Spool | None = None) -> None:
        self._cap = cap
        self._spool = spool
        self._head_cap = cap // 2
        self._tail_cap = cap - self._head_cap
        self._head = bytearray()
        self._tail = bytearray()
        self._total = 0

    def feed(self, chunk: bytes) -> None:
        if self._spool is not None and self._total + len(chunk) > self._cap:
            if self._total <= self._cap:   # nothing was dropped yet
                self._spool.write(bytes(self._head + self._tail))
            self._spool.write(chunk)
        self._total += len(chunk)
        room = self._head_cap - len(self._head)
        if room > 0:
            self._head += chunk[:room]
            chunk = chunk[room:]
        if chunk:
            self._tail += chunk
            excess = len(self._tail) - self._tail_cap
            if excess > 0:
                del self._tail[:excess]

    def text(self) -> str:
        dropped = self._total - len(self._head) - len(self._tail)
        if dropped <= 0:
            return bytes(self._head + self._tail).decode("utf-8", errors="replace")
        return (self._head.decode("utf-8", errors="replace")
                + f"\n... [sheath: {dropped} bytes of output omitted] ...\n"
                + self._tail.decode("utf-8", errors="replace"))


@dataclass
class BoundedRun:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool
    # The whole stream, if it was longer than the cap and a spool was asked for. The caller
    # owns the file.
    stdout_spool: Path | None = None
    stderr_spool: Path | None = None
    spool_cut: tuple[str, ...] = ()      # streams whose file holds only their start
    spool_failed: tuple[str, ...] = ()   # streams over the cap that could not be written
    unread: tuple[str, ...] = ()         # streams still open when the wait for them ended


def _drain(stream, buf: _HeadTail) -> None:
    try:
        while chunk := stream.read1(_CHUNK):
            buf.feed(chunk)
    finally:
        stream.close()


def run_bounded(argv: list[str], *, timeout: float, cap: int,
                cwd: Path | str | None = None, env: dict[str, str] | None = None,
                preexec_fn: Callable[[], None] | None = None,
                spool_dir: Path | None = None, spool_cap: int = 0) -> BoundedRun:
    """Run ``argv``; return its exit code and at most ``cap`` bytes of each output stream.

    On timeout the process is killed and whatever was captured is returned with
    ``timed_out=True``. The process is started in its own session so that any child
    processes spawned by the model code are killed when the run ends. The drain threads
    are daemons and are joined with a bound so that even if a grandchild holds the pipes
    open, the caller is not hung.

    With ``spool_dir``, a stream longer than ``cap`` is also copied from its first byte to a
    new file there, up to ``spool_cap`` bytes of UTF-8. A copy that fails changes nothing else
    about the run. No file is left behind if this raises.
    """
    spools: list[_Spool | None] = [None, None]
    try:
        if spool_dir is not None and spool_cap > 0:
            spools = [_Spool(spool_dir, spool_cap), _Spool(spool_dir, spool_cap)]
        return _run(argv, timeout=timeout, cap=cap, cwd=cwd, env=env, preexec_fn=preexec_fn,
                    spools=spools)
    finally:
        for spool in spools:
            if spool is not None:
                spool.discard()   # does nothing to a finished one


def _run(argv: list[str], *, timeout: float, cap: int, cwd: Path | str | None,
         env: dict[str, str] | None, preexec_fn: Callable[[], None] | None,
         spools: list[_Spool | None]) -> BoundedRun:
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            preexec_fn=preexec_fn, start_new_session=True)
    out, err = _HeadTail(cap, spools[0]), _HeadTail(cap, spools[1])
    threads = [threading.Thread(target=_drain, args=(proc.stdout, out), daemon=True),
               threading.Thread(target=_drain, args=(proc.stderr, err), daemon=True)]
    for t in threads:
        t.start()
    timed_out = False
    try:
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            proc.wait()
    finally:
        # Kill the entire process group (catches grandchildren spawned by model code).
        # The child is in its own session, so killpg(proc.pid, ...) kills it and all
        # descendants. This must happen even if wait() raises (e.g., KeyboardInterrupt).
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        # Ensure the child is reaped if not already.
        if proc.poll() is None:
            proc.wait()
    for t in threads:
        t.join(timeout=_JOIN_TIMEOUT_S)
    # Before the texts: a reader that ends in between has only added to its text.
    unread = tuple(n for n, t in zip(("stdout", "stderr"), threads) if t.is_alive())
    texts = out.text(), err.text()
    # A reader still running (a background process holds the pipe) must not write to the file
    # any more once the caller has it.
    paths = [s and s.finish(ended=not t.is_alive()) for s, t in zip(spools, threads)]
    named = [(n, s) for n, s in zip(("stdout", "stderr"), spools) if s is not None]
    return BoundedRun(*texts, proc.returncode, timed_out,
                      stdout_spool=paths[0], stderr_spool=paths[1],
                      spool_cut=tuple(n for n, s in named if s.cut),
                      spool_failed=tuple(n for n, s in named if s.failed), unread=unread)
