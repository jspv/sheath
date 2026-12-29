"""ContainerSandbox: run agent code in a hardened OCI container (podman/docker).

Reuses the shared orchestration in ``_OrchestratedSandbox`` (run directory, ExecResult parsing)
and only differs in ``_launch``. Mounts:

- the session root at /workspace (read-write; for a sub-agent read-only, with the paths it may
  write mounted read-write on top);
- the parent-owned trees ``handles/``, ``inputs/``, ``.scripts/`` and ``.sheath/`` overlaid on it
  read-only, so sandboxed code can neither write into them nor replace them;
- an empty folder over ``.sheath/locks/``, which sandboxed code must not even read;
- this run's exchange directory (``.sheath/runs/<token>``) at /sheath-run (read-write) -- the
  only place the parent reads sandbox-written data from;
- the sheath runtime/ at /runtime (read-only).

It runs ``python /runtime/_runner.py <script-rel> <args>`` with network off (by default), a
read-only root filesystem, dropped capabilities, and memory/cpu/pid limits.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

from . import workspace
from .config import SandboxConfig
from .procio import run_bounded
from .root_lock import (
    RootLock,
    WorkspaceBusyError,
    forget_container,
    record_container,
    recorded_containers,
)
from .sandbox import (
    _RUNTIME_DIR,
    ControlPlaneLimits,
    _LaunchResult,
    _OrchestratedSandbox,
    _RunContext,
    _spooled,
    SandboxQuarantinedError,
)

_PIDS_LIMIT = 256
_RM_TIMEOUT_S = 30.0
# Podman's virtual machine on a Mac goes on seeing the old file or folder for about 5 s after the
# host replaces it or makes it again, and reports it missing. Wait up to this long.
_STALE_PATH_S = 10.0
_LOCK_GRACE_S = 30.0         # wait for other sessions in the root this much longer than timeout_s
_RECHECK_TIMEOUT_S = 10.0    # per runtime call when re-checking a quarantined container


def _says_no_such_container(output: str) -> bool:
    """True only for the runtime's own missing-container message (podman: ``no such
    container``; docker: ``No such container:``). Never the bare "no such", which also
    matches a socket error ("connect: no such file or directory") from an unreachable
    runtime that says nothing about whether the container is still running."""
    return "no such container" in output.lower()


class ContainerSandbox(_OrchestratedSandbox):
    def __init__(self, root: Path | str, store, config: SandboxConfig | None = None,
                 runtime: str | None = None,
                 limits: ControlPlaneLimits | None = None) -> None:
        super().__init__(root, store, config, limits)
        if runtime is not None:
            self._runtime = runtime
        else:
            from .container_runtime import detect_runtime
            self._runtime = detect_runtime(self.config.container_runtime)
        # Exact names of containers from timed-out runs that the runtime has not confirmed
        # gone. While any is listed the session is quarantined (see check_quarantine).
        self._orphans: list[str] = []
        self._root_lock = RootLock(self.root)
        self._image: tuple[str, Path | None] | None = None   # of the run being started

    def _build_run_argv(self, ctx: _RunContext, tag: str, layer: Path | None,
                        name: str | None = None) -> list[str]:
        cfg = self.config
        argv = [self._runtime, "run", "--rm"]
        if name is not None:
            argv += ["--name", name]
        argv += [
            "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", str(_PIDS_LIMIT),
            "--memory", f"{cfg.max_memory_mb}m", "--cpus", str(cfg.max_cpus),
            # By default the runtime keeps a copy of all output, docker with no size limit. The host
            # reads the output itself.
            "--log-driver", "none",
        ]
        # Rootless podman maps the host user to container-root by default, so a bind-mounted
        # session root (owned by the host uid, 0600 scripts) is unreadable/unwritable to the
        # hardening --user below. keep-id maps the host uid straight through, so ownership of the
        # mounted workspace lines up with the --user we run as. (podman-only flag; docker rootless
        # uses a different model and rejects it.)
        # Podman's "rm -f" otherwise gives a script 10 s more to stop; docker's kills at once.
        if self._runtime == "podman":
            argv += ["--userns=keep-id", "--stop-timeout", "0"]
        scoped = ctx.writable is not None   # a sub-agent: only these paths, not the workspace
        argv += [
            "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{ctx.root}:/workspace:{'ro' if scoped else 'rw'}",
            "-v", f"{_RUNTIME_DIR}:/runtime:ro",
            "-w", "/workspace",
        ]
        # Parent-owned trees are overlaid read-only on the rw workspace. Sandboxed code can
        # then neither write inside them nor replace them (a mount point cannot be renamed
        # or removed from inside the container). The orchestrator has already verified that
        # each is a real directory, so none of these mounts a link's target.
        for name in workspace.PROTECTED_DIRS:
            argv += ["-v", f"{ctx.root / name}:/workspace/{name}:ro"]
        # A script that could open the locks could take them, and keep them if this process died.
        argv += ["-v", f"{ctx.root / workspace.EMPTY_DIR}:/workspace/{workspace.LOCKS_DIR}:ro"]
        # Each is a mount of its own, so nothing can be renamed or hard-linked across its edge.
        # ``prepare_writable`` has checked that none is, or goes through, a link.
        for rel in ctx.writable or ():
            argv += ["-v", f"{ctx.root / rel}:/workspace/{rel}:rw"]
        # The one writable channel back to the parent: this run's exchange directory.
        argv += ["-v", f"{ctx.run_dir}:/sheath-run:rw"]
        if not cfg.network:
            argv += ["--network", "none"]
        pythonpath = "/runtime"
        if layer is not None:
            argv += ["-v", f"{layer}:/pkgs:ro"]
            pythonpath = "/runtime:/pkgs"
        env = {
            "SHEATH_ROOT": "/workspace",
            "SHEATH_RUN_DIR": "/sheath-run",
            "PYTHONPATH": pythonpath,
            "HOME": "/tmp" if scoped else "/workspace",
            "TMPDIR": "/tmp",
            "PATH": "/usr/local/bin:/usr/bin:/bin",
        }
        if ctx.publish_enabled:
            env["SHEATH_PUBLISH_ENABLED"] = "1"
        for key, value in env.items():
            argv += ["-e", f"{key}={value}"]
        argv += [tag, "python", "/runtime/_runner.py", ctx.script_rel, *ctx.argv]
        return argv

    @staticmethod
    def _missed_a_path(ctx: _RunContext, error: str) -> bool:
        """Whether podman failed because it does not see a path of ``ctx.writable``, which is
        there: ``prepare_writable`` has just checked it or made it."""
        return "no such file or directory" in error.lower() and any(
            str(ctx.root / rel) in error for rel in ctx.writable or ())

    @contextlib.contextmanager
    def _root_held(self, *, alone: bool) -> Iterator[None]:
        """Hold the root's lock from here to the end of ``_launch``: shared, or first ``alone``
        until the mounts are made. The image comes first, since building it can take minutes."""
        self._image = self._ready_image()
        try:
            self._root_lock.hold(alone=alone, wait_s=self.config.timeout_s + _LOCK_GRACE_S)
            if alone:
                self._remove_left_containers()
            yield
        finally:
            self._image = None
            self._let_go()

    def _let_go(self) -> None:
        """Release the root's lock, or only share it while a container may still be running."""
        if self._orphans:
            self._root_lock.share()
        else:
            self._root_lock.release()

    def _remove_left_containers(self) -> None:
        """Remove the containers of processes that died. Call with the lock held alone: no
        session is left that runs one of those recorded."""
        for name, runtime in recorded_containers(self.root):
            gone, detail = not runtime, ""          # recorded in part: it was never started
            if runtime in (self._runtime, "podman", "docker"):
                gone, detail = self._confirm_gone(name, _RM_TIMEOUT_S, runtime)
            if not gone:
                raise WorkspaceBusyError(
                    f"run_python did not run: {runtime[:100]!r} container {name} of an earlier "
                    f"session may still be writing in this workspace and could not be removed"
                    f"{f' ({detail})' if detail else ''}. Once it is known to be gone, delete "
                    f"{workspace.LOCKS_DIR}/{name} in the workspace")
            forget_container(self.root, name)

    def _ready_image(self) -> tuple[str, Path | None]:
        from .container_runtime import ensure_image, ensure_layer, image_tag

        tag = image_tag(self.config.preinstalled)
        ensure_image(self._runtime, tag, self.config)
        return tag, ensure_layer(self._runtime, self.config) if self.config.pip_packages else None

    def _launch(self, ctx: _RunContext) -> _LaunchResult:
        try:
            return self._run_container(ctx)
        finally:
            self._let_go()   # not later: publishing calls the host, which may start a run

    def _run_container(self, ctx: _RunContext) -> _LaunchResult:
        from .container_runtime import prepare_container

        tag, layer = self._image or self._ready_image()

        def argv(name: str) -> list[str]:
            return self._build_run_argv(ctx, tag, layer, name=name)

        if self._runtime == "podman":
            give_up = time.monotonic() + _STALE_PATH_S
            while True:
                name, failed = prepare_container(argv, prefix="sheath-", run=subprocess.run)
                if (failed is None or time.monotonic() > give_up
                        or not self._missed_a_path(ctx, failed.stderr)):
                    break
            if failed is not None:
                return _LaunchResult(failed.stdout, failed.stderr, failed.returncode)
            command = [self._runtime, "start", "--attach", name]
        else:
            name = f"sheath-{secrets.token_hex(8)}"
            command = argv(name)
        self._orphans.append(name)       # until it is known to be gone
        try:
            record_container(self.root, name, self._runtime)
            if self._runtime == "podman":
                self._root_lock.share()  # its mounts are made and follow no names any more
            run = run_bounded(command, timeout=ctx.config.timeout_s,
                              cap=ctx.config.max_output_bytes, spool_dir=ctx.spool_dir,
                              spool_cap=self.limits.max_spool_bytes)
        except BaseException:            # e.g. an interrupt, which stops only the command
            self._stop(name)
            raise
        if run.timed_out:
            # Killing the runtime CLI does not stop the container: remove it by name. If that
            # fails the container may still be running in the bind-mounted root, so the run
            # is reported as orphaned and the orchestrator ingests nothing from it.
            note = self._stop(name)
            return _LaunchResult(run.stdout, run.stderr + "\nsheath: killed (timeout)" + note,
                                 -1, killed_by="timeout", orphaned=bool(note), **_spooled(run))
        if run.returncode in (125, 126) or run.returncode < 0:
            # Perhaps the command's own failure: the container may be left, or still running.
            note = self._stop(name)
            if note:
                return _LaunchResult(run.stdout, run.stderr + note, run.returncode, orphaned=True,
                                     **_spooled(run))
        else:
            self._gone(name)
        # 137 == 128 + SIGKILL: the runtime killed the container, typically the memory cap.
        killed_by = "killed" if run.returncode == 137 else None
        return _LaunchResult(run.stdout, run.stderr, run.returncode, killed_by=killed_by,
                             **_spooled(run))

    def _stop(self, name: str) -> str:
        """Remove a container that may be running. If that fails it stays among the orphans, and
        a warning is returned."""
        note = self._remove_container(name)
        if not note:
            self._gone(name)
        return note

    def _gone(self, name: str) -> None:
        self._orphans.remove(name)
        forget_container(self.root, name)

    def check_quarantine(self) -> None:
        """Refuse while a container from a timed-out run may still be running.

        Each recorded container is re-removed by its exact name (never anything else); one
        the runtime confirms gone is dropped from the list. If any remains, raise
        ``SandboxQuarantinedError``: that container may still be writing in the
        bind-mounted root, so neither a new run nor parent-side file work may proceed.
        """
        with self.lock:
            if not self._orphans:
                return
            still: list[str] = []
            details: list[str] = []
            for name in self._orphans:
                gone, detail = self._confirm_gone(name, _RECHECK_TIMEOUT_S)
                if gone:
                    forget_container(self.root, name)
                else:
                    still.append(name)
                    details.append(f"{name}: {detail}" if detail else name)
            self._orphans = still
            self._let_go()
            if still:
                raise SandboxQuarantinedError(
                    "sandbox quarantined: a timed-out run's container could not be confirmed "
                    f"stopped and may still be writing in the workspace ({'; '.join(details)}). "
                    "Nothing will run in or touch the workspace until the container runtime "
                    f"removes it (e.g. `{self._runtime} rm -f {still[0]}`); every call retries.")

    def _confirm_gone(self, name: str, timeout: float,
                      runtime: str | None = None) -> tuple[bool, str]:
        """Force-remove container ``name``; return (confirmed gone, failure detail).

        Gone means ``rm -f`` exited 0, or the runtime reports there is no such *container*
        (``rm -f`` of an already-removed container fails on some runtimes). Any other failure
        -- including an unreachable runtime, whose socket error reads "no such file or
        directory" -- is not gone: the container may still be running.
        """
        runtime = runtime or self._runtime
        detail = ""
        try:
            proc = subprocess.run([runtime, "rm", "-f", name], capture_output=True,
                                  text=True, timeout=timeout)
            if proc.returncode == 0:
                return True, ""
            detail = proc.stderr.strip()
            if _says_no_such_container(proc.stderr + proc.stdout):
                return True, ""
        except (subprocess.TimeoutExpired, OSError) as e:
            detail = str(e)
        try:
            proc = subprocess.run([runtime, "container", "inspect", name],
                                  capture_output=True, text=True, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError):
            return False, detail
        if proc.returncode != 0 and _says_no_such_container(proc.stderr + proc.stdout):
            return True, ""
        return False, detail

    def _remove_container(self, name: str) -> str:
        """Force-remove a container by name; returns a warning suffix if that failed."""
        gone, detail = self._confirm_gone(name, _RM_TIMEOUT_S)
        if gone:
            return ""
        return f"\nsheath: WARNING: could not remove container {name}: {detail}"
