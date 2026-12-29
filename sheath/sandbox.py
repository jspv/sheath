"""Sandbox backends for running agent scripts, root-confined.

``_OrchestratedSandbox`` owns the shared, backend-agnostic control-file orchestration; each
backend implements only ``_launch`` (how the child process is run). ``LocalSubprocessSandbox``
runs a scrubbed-env child with rlimits; the container backend lives in ``sandbox_container``.
See ``_OrchestratedSandbox`` for the (sequential, non-reentrant-per-root) run contract.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import resource
import secrets
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from . import workspace
from .config import SandboxConfig
from .handles import HandleIdReuseError, HandleStore
from .paths import safe_path, validate_segment
from .procio import BoundedRun, run_bounded
from .workspace import ControlFileError

_RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"
_RUNNER = _RUNTIME_DIR / "_runner.py"
_log = logging.getLogger(__name__)
_SCRIPTS_DIR = ".scripts"
_MAX_REPORTED_IDS = 5   # distinct rejected ids named in an error message
_MAX_REPORTED_ID_LEN = 64
_MAX_REASON_LEN = 90
_MAX_INGEST_S = 30.0    # checking one run's records may take this long, plus the last of them
# Bounds on the child -> parent publish channel; requests are untrusted input.
_MAX_PUBLISH_CONTROL_BYTES = 1024 * 1024
_MAX_PUBLISH_REQUESTS = 64

# publisher(path, *, name, description, source) -> result record (see Session.publish)
Publisher = Callable[..., dict]


def _printable(text: str, limit: int) -> str:
    """Sandbox-authored text for an error message: one line, cut to ``limit``."""
    shown = "".join(c if c.isprintable() else "?" for c in text[:limit])
    return shown if len(text) <= limit else shown[:-1] + "…"


class NoSandboxIsolationWarning(UserWarning):
    """Raised when the local tier is selected: sandboxed code runs as the host user."""


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    result: Any | None
    error: str | None
    exit_code: int
    new_handles: list[str] = field(default_factory=list)
    killed_by: str | None = None
    published: list[dict] = field(default_factory=list)


class SandboxRuntimeUnavailable(RuntimeError):
    """Raised when the container backend is selected but no container runtime exists, or when
    isolation is required and the selected backend cannot provide it."""


class SandboxQuarantinedError(RuntimeError):
    """A sandbox run could not be confirmed stopped (an orphaned container may still be
    running in the workspace). Until the runtime confirms it is gone, no run starts and no
    parent-side file work touches the root."""


@dataclass
class ControlPlaneLimits:
    """Bounds on the parent<->child control channel. Defaults mirror SheathConfig."""
    max_emit_bytes: int = 1024 * 1024
    max_control_bytes: int = 8 * 1024 * 1024
    max_new_handles: int = 256
    max_spool_bytes: int = 100 * 1024 * 1024   # of each output stream, kept as a handle


class SandboxExecutor(Protocol):
    """Swappable execution backend. Local now; container/remote later.

    A backend must itself keep a sub-agent's code to where that sub-agent may write: ask
    ``delegation.write_scope()`` at each run. ``writable``, if given, takes its place: sheath
    passes it with a script of its own that must write one file (``publish_handle``), and only
    when the current agent may not write everywhere.
    """

    def run_script(self, path: str, args: list[str] | None = None) -> ExecResult: ...
    def run_code(self, code: str, args: list[str] | None = None, *,
                 writable: tuple[str, ...] | None = None) -> ExecResult: ...


@dataclass
class _LaunchResult:
    """What a backend's _launch returns: raw process outcome, pre-parse."""
    stdout: str
    stderr: str
    exit_code: int
    killed_by: str | None = None
    # True when the backend could not confirm the sandbox stopped (a timed-out container it
    # failed to remove). The child may still be writing, so nothing it produced is ingested.
    orphaned: bool = False
    # As in BoundedRun: files in ctx.spool_dir holding the streams too long to return whole.
    stdout_spool: Path | None = None
    stderr_spool: Path | None = None
    spool_cut: tuple[str, ...] = ()
    spool_failed: tuple[str, ...] = ()
    unread: tuple[str, ...] = ()


def _spooled(run: BoundedRun) -> dict[str, Any]:
    return {"stdout_spool": run.stdout_spool, "stderr_spool": run.stderr_spool,
            "spool_cut": run.spool_cut, "spool_failed": run.spool_failed, "unread": run.unread}


@dataclass
class _RunContext:
    """Everything a backend needs to launch one run. Paths are HOST paths; a backend
    translates them to its own namespace."""
    script_rel: str          # user script path relative to root
    argv: list[str]          # user args (already str-coerced)
    root: Path
    run_dir: Path            # per-run exchange directory (.sheath/runs/<token>)
    config: SandboxConfig
    publish_enabled: bool = False
    spool_dir: Path | None = None   # parent-owned, for this run's long output
    # What it may write, relative to root and prepared (``workspace.prepare_writable``), when
    # that is not the whole workspace.
    writable: tuple[str, ...] | None = None


class _OrchestratedSandbox:
    """Shared run orchestration. Subclasses implement ``_launch``.

    Runs are serialized by ``self.lock`` (an ``RLock`` the Session also takes for its own file
    work in the root), so no sandboxed code is running while the parent validates or writes
    paths under the root. Each run gets a fresh exchange directory under ``.sheath/runs/``;
    it is the only place the parent reads sandbox-written data from, and every such read is
    no-follow, regular-file-only and size-capped (``workspace.read_control_file``).
    """

    confines_writes = True   # ``_launch`` keeps a sub-agent's script to ``ctx.writable``

    def __init__(self, root: Path | str, store: HandleStore,
                 config: SandboxConfig | None = None,
                 limits: ControlPlaneLimits | None = None) -> None:
        self.root = Path(root).resolve()
        self.store = store
        self.config = config or SandboxConfig()
        self.limits = limits or ControlPlaneLimits()
        self.publisher: Publisher | None = None   # set by Session when the host can receive files
        self.lock = threading.RLock()             # shared with the Session; see class docstring

    def check_quarantine(self) -> None:
        """Raise ``SandboxQuarantinedError`` while an earlier run may still be running.

        A no-op here: the local tier's child is always killed with its process group. The
        container backend overrides it. Call with ``self.lock`` held.
        """

    def run_code(self, code: str, args: list[str] | None = None, *,
                 writable: tuple[str, ...] | None = None) -> ExecResult:
        """Run ``code``. ``writable`` replaces where a sub-agent's run may write, for a script
        of sheath's own; it changes nothing for an agent that may write anywhere."""
        with self.lock:
            self.check_quarantine()
            workspace.verify_layout(self.root)   # .scripts/ must be a real directory
            scripts = self.root / _SCRIPTS_DIR
            # Collision-free across instances/processes; scripts persist as debuggable artifacts.
            fd, abspath = tempfile.mkstemp(prefix="inline_", suffix=".py", dir=scripts)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(code)
            os.chmod(abspath, 0o644)
            rel = str(Path(abspath).relative_to(self.root))
            return self._run_script(rel, args, writable)

    def run_script(self, path: str, args: list[str] | None = None) -> ExecResult:
        with self.lock:
            self.check_quarantine()
            return self._run_script(path, args)

    def _run_script(self, path: str, args: list[str] | None,
                    writable: tuple[str, ...] | None = None) -> ExecResult:
        from . import delegation   # not at the top: it loads the agent framework

        script = safe_path(self.root, path)  # raises PathEscapesRootError if outside
        argv = [str(a) for a in (args or [])]  # coerce so non-str args fail clearly, not opaquely

        workspace.verify_layout(self.root)
        scope = delegation.write_scope() if self.confines_writes else None
        node = delegation.current_node()
        with self._root_held(alone=scope is not None):
            if scope is None:                      # the whole workspace
                return self._run_prepared(script, argv, None)
            with workspace.prepare_writable(self.root, scope if writable is None else writable,
                                            own=node.folder if node else None) as paths:
                return self._run_prepared(script, argv, paths)

    @contextlib.contextmanager
    def _root_held(self, *, alone: bool) -> Iterator[None]:
        """Entered before a run touches the root: a backend can keep out other sessions that
        share it, all of them if ``alone``. This one does nothing."""
        yield

    def _run_prepared(self, script: Path, argv: list[str],
                      writable: tuple[str, ...] | None) -> ExecResult:
        run_dir = workspace.new_run_dir(self.root)
        # Under .sheath/tmp/, which is read-only in the container. A directory per run, so that
        # whatever happens nothing of it is left. If it can't be made, spooling fails and the
        # run reports that.
        spool_dir = workspace.scratch_dir(self.root) / f"output-{secrets.token_hex(8)}"
        with contextlib.suppress(OSError):
            spool_dir.mkdir(mode=0o700)
        try:
            registry = {hid: {"kind": h.kind, "path": h.path}
                        for hid, h in self.store.manifest_handles().items()}
            (run_dir / "registry.json").write_text(json.dumps(registry), encoding="utf-8")

            ctx = _RunContext(
                script_rel=str(script.relative_to(self.root)), argv=argv, root=self.root,
                run_dir=run_dir, config=self.config,
                publish_enabled=self.publisher is not None, spool_dir=spool_dir,
                writable=writable,
            )
            launched = self._launch(ctx)

            if launched.orphaned:
                return ExecResult(
                    stdout=launched.stdout, stderr=launched.stderr, result=None,
                    error=((launched.stderr.strip() + "\n") if launched.stderr.strip() else "")
                          + "sheath: the sandbox could not be stopped; nothing it produced "
                            "was ingested",
                    exit_code=launched.exit_code, killed_by=launched.killed_by)

            # The local tier cannot stop a script replacing a protected directory; refuse to
            # ingest anything if one did. (In the container tier they are read-only mounts.)
            workspace.verify_layout(self.root)

            result, emit_error = self._read_emit(run_dir, launched.exit_code)
            new_handles, ingest_error = self._ingest_new_handles(run_dir)
            # After the script's own handles: it may have picked the id that comes next.
            new_handles += self._save_output(launched)

            # Ergonomic fallback: if the script neither emitted nor ended in an expression but
            # printed something, surface that so a model that just print()s an answer still gets one.
            if (result is None and emit_error is None and launched.exit_code == 0
                    and launched.stdout.strip()):
                result = launched.stdout.strip()

            published, publish_error = self._process_publications(run_dir, launched.exit_code)
            code = launched.exit_code
            base_error = (launched.stderr.strip() or None) if code != 0 else None
            if base_error is None and (code < 0 or code > 128):   # by a signal, e.g. no memory
                base_error = f"sheath: the script crashed or was killed (exit code {code})"
            elif base_error is None and code != 0:   # e.g. sys.exit(1)
                base_error = f"sheath: the script failed with exit code {code} and no error message"
                if launched.unread:
                    base_error += f"; its {' and '.join(launched.unread)} could not be read in full"
            error = "\n".join(p for p in (base_error, emit_error, ingest_error, publish_error)
                               if p) or None

            return ExecResult(stdout=launched.stdout, stderr=launched.stderr, result=result,
                              error=error, exit_code=launched.exit_code,
                              new_handles=new_handles, killed_by=launched.killed_by,
                              published=published)
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)   # rmtree never follows a link
            shutil.rmtree(spool_dir, ignore_errors=True)

    def _save_output(self, launched: _LaunchResult) -> list[str]:
        """Turn each stream too long to return whole into a handle, and end its text with a line
        that says so. Returns the new ids. Never raises: the text stands without the handle.

        The line is not counted in ``max_output_bytes``, like the omitted-bytes marker: that
        limit is on what the script printed, and both are short. A script can print such a line
        itself. That gains it nothing: the real one always comes last, ``new_handles`` lists
        only real ids, and a false id at most names a handle the model can open anyway.
        """
        ids: list[str] = []
        for name in ("stdout", "stderr"):
            spool: Path | None = getattr(launched, f"{name}_spool")
            if spool is None and name not in launched.spool_failed:
                continue
            line = f"[sheath: the full {name} could not be saved]"
            if spool is not None:
                cut = name in launched.spool_cut
                try:
                    handle = self.store.adopt_output(spool, f"run_python:{name}", cut=cut)
                except Exception as e:  # noqa: BLE001 - e.g. a full disk; the run still counts
                    _log.warning("the full %s of a script could not be saved: %s", name, e)
                else:
                    ids.append(handle.id)
                    what = f"first {handle.bytes} bytes of {name}" if cut else f"full {name}"
                    line = f"[sheath: {what} saved as {handle.id}]"
            text = getattr(launched, name)
            setattr(launched, name, text + ("" if text.endswith("\n") else "\n") + line)
        return ids

    def _read_emit(self, run_dir: Path, exit_code: int) -> tuple[Any | None, str | None]:
        """Parse the child's emit payload; return (result, error). Everything about the file
        is child-controlled, so every failure becomes an error string, never an exception."""
        if exit_code != 0:
            return None, None
        try:
            raw = workspace.read_control_file(run_dir, "emit.json", self.limits.max_emit_bytes)
        except ControlFileError as e:
            return None, f"sheath: emit payload {e}; save a handle instead"
        if raw is None:
            return None, None
        try:
            return json.loads(raw.decode("utf-8", errors="replace")), None
        except (ValueError, RecursionError) as e:   # JSONDecodeError is a ValueError
            return None, f"sheath: malformed emit payload: {type(e).__name__}: {e}"

    def _ingest_new_handles(self, run_dir: Path) -> tuple[list[str], str | None]:
        """Adopt handles the child saved; return (ids, error).

        Records are untrusted: the parent validates the id, picks the destination, moves the
        payload out of the run directory and derives all metadata itself
        (``HandleStore.adopt_file``). Tolerant by design -- a rejected record is counted and
        reported, not fatal. The control file is read only up to ``max_control_bytes``, at most
        ``max_new_handles`` records are tried (a refused one costs work too), and no record is
        started after ``_MAX_INGEST_S`` seconds.
        """
        ids: list[str] = []
        try:
            raw = workspace.read_control_file(run_dir, "new_handles.jsonl",
                                              self.limits.max_control_bytes)
        except ControlFileError as e:
            return ids, f"sheath: control file {e}; no handles ingested"
        if raw is None:
            return ids, None
        reused: dict[str, None] = {}   # distinct rejected ids, insertion-ordered
        reused_count = 0
        rejected = 0
        reasons: list[str] = []        # for the first few rejected records that have an id
        unnamed = 0                    # rejected records without one
        attempts = 0
        started = time.monotonic()
        cap_error: str | None = None
        for line in raw.decode("utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            if attempts >= self.limits.max_new_handles:
                cap_error = (f"sheath: too many new handles (cap "
                             f"{self.limits.max_new_handles}); later records dropped")
                break
            if time.monotonic() - started > _MAX_INGEST_S:
                cap_error = (f"sheath: checking new handles took more than {_MAX_INGEST_S:g} s; "
                             "later records dropped")
                break
            attempts += 1
            rec: Any = None
            try:
                rec = json.loads(line)
                name = validate_segment(rec["file"], what="handle payload name")
                handle = self.store.adopt_file(id=rec["id"], kind=rec["kind"],
                                               src=run_dir / name,
                                               source=rec.get("source", "run_python"),
                                               note=rec.get("note"))
                ids.append(handle.id)
            except HandleIdReuseError as e:
                reused_count += 1
                if len(reused) <= _MAX_REPORTED_IDS:  # stop tracking once past the display cap
                    reused[str(e.handle_id)[:_MAX_REPORTED_ID_LEN]] = None
            except (ValueError, KeyError, TypeError, AttributeError, OSError,
                    RecursionError) as e:   # JSONDecodeError is a ValueError
                rejected += 1
                hid = rec.get("id") if isinstance(rec, dict) else None
                if not isinstance(hid, str):
                    unnamed += 1
                elif len(reasons) < _MAX_REPORTED_IDS:
                    reasons.append(f"{_printable(hid, _MAX_REPORTED_ID_LEN)} "
                                   f"({_printable(self._reason(e), _MAX_REASON_LEN)})")
        parts = []
        if reused_count:
            shown = list(reused)[:_MAX_REPORTED_IDS]
            more = ", ..." if len(reused) > _MAX_REPORTED_IDS else ""
            # Bounded by construction: the length cannot grow with the number of records.
            parts.append(f"sheath: save rejected for {reused_count} record(s): handle id "
                         f"already exists and handles are immutable; ids: "
                         f"{', '.join(shown)}{more}")
        if rejected:
            more = ", ..." if rejected - unnamed > len(reasons) else ""
            detail = f": {', '.join(reasons)}{more}" if reasons else ""
            parts.append(f"sheath: {rejected} handle record(s) rejected (invalid id or kind, "
                         f"or the saved file was missing or unreadable){detail}")
        if cap_error:
            parts.append(cap_error)
        return ids, "\n".join(parts) or None

    def _reason(self, error: Exception) -> str:
        """Why a record was rejected, without paths on the host."""
        if isinstance(error, KeyError):
            return f"the record has no {error}"
        if isinstance(error, ValueError):
            return str(error).replace(str(self.root), "")
        return "the file could not be stored" if isinstance(error, OSError) else "malformed record"

    def _process_publications(self, run_dir: Path,
                              exit_code: int) -> tuple[list[dict], str | None]:
        """Hand the child's publish requests to the publisher; return (records, error).

        Runs only after the child has exited, and only on a clean exit, so published files are
        complete. Every request is untrusted: the publisher re-validates the path from scratch.
        """
        if self.publisher is None:
            return [], None
        try:
            raw = workspace.read_control_file(run_dir, "publish.jsonl",
                                              _MAX_PUBLISH_CONTROL_BYTES)
        except ControlFileError as e:
            return [], f"sheath: publish control file {e}; publication requests ignored"
        if raw is None:
            return [], None
        lines = [ln for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.strip()]
        if not lines:
            return [], None
        if exit_code != 0:
            return [], (f"sheath: {len(lines)} publication request(s) ignored because the "
                        "script did not exit cleanly")
        notes: list[str] = []
        if len(lines) > _MAX_PUBLISH_REQUESTS:
            notes.append(f"sheath: too many publication requests (cap {_MAX_PUBLISH_REQUESTS}); "
                         "later requests dropped")
        records: list[dict] = []
        for line in lines[:_MAX_PUBLISH_REQUESTS]:
            try:
                req = json.loads(line)
            except (ValueError, RecursionError):   # JSONDecodeError is a ValueError
                continue
            if not isinstance(req, dict):
                continue
            path, name, desc = req.get("path"), req.get("name"), req.get("description")
            if not isinstance(path, str):
                records.append({"error": "invalid publication request (path must be a string)"})
                continue
            try:
                records.append(self.publisher(
                    path, name=name if isinstance(name, str) else None,
                    description=desc if isinstance(desc, str) else None, source="run_python"))
            except Exception as e:  # noqa: BLE001 - one bad request must not lose the run
                records.append({"error": f"publication failed: {type(e).__name__}: {e}"})
        return records, "\n".join(notes) or None

    def _launch(self, ctx: _RunContext) -> _LaunchResult:
        raise NotImplementedError


class LocalSubprocessSandbox(_OrchestratedSandbox):
    """Runs the script in a scrubbed-env child process with rlimits + a wall-clock timeout.

    **This tier is not a security boundary** and provides no isolation: the code runs as the
    host user, sharing the kernel, the filesystem beyond the root, and the network. The
    rlimits and timeout bound resource use, not privilege. Use the container backend for a
    real boundary.
    """

    confines_writes = False

    def _launch(self, ctx: _RunContext) -> _LaunchResult:
        script_abs = ctx.root / ctx.script_rel
        env = {
            "PATH": _minimal_path(),
            "HOME": str(ctx.root),
            "TMPDIR": str(ctx.root),
            "SHEATH_ROOT": str(ctx.root),
            "SHEATH_RUN_DIR": str(ctx.run_dir),
            "PYTHONPATH": str(_RUNTIME_DIR),
        }
        if ctx.publish_enabled:
            env["SHEATH_PUBLISH_ENABLED"] = "1"
        run = run_bounded([sys.executable, str(_RUNNER), str(script_abs), *ctx.argv],
                          cwd=ctx.root, env=env, timeout=ctx.config.timeout_s,
                          cap=ctx.config.max_output_bytes, preexec_fn=self._limits(),
                          spool_dir=ctx.spool_dir, spool_cap=self.limits.max_spool_bytes)
        if run.timed_out:
            return _LaunchResult(run.stdout, run.stderr + "\nsheath: killed (timeout)",
                                 -1, killed_by="timeout", **_spooled(run))
        return _LaunchResult(run.stdout, run.stderr, run.returncode, **_spooled(run))

    def _limits(self):
        cfg = self.config

        def set_limits() -> None:
            mem = cfg.max_memory_mb * 1024 * 1024
            fsize = cfg.max_file_size_mb * 1024 * 1024
            for res_id, limit in (
                (resource.RLIMIT_AS, mem),      # may be rejected on macOS — best-effort
                (resource.RLIMIT_FSIZE, fsize),
                (resource.RLIMIT_CORE, 0),
            ):
                try:
                    resource.setrlimit(res_id, (limit, limit))
                except (ValueError, OSError):
                    pass

        return set_limits


def _minimal_path() -> str:
    return "/usr/bin:/bin:/usr/local/bin"
