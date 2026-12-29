"""Sessions that share a root: while one makes the mounts of a sub-agent's run, no script of
another may run, since it could swap a mounted path for a link. Fake runtime only."""

import errno
import fcntl
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import pytest

from sheath import root_lock, workspace
from sheath.config import SandboxConfig
from sheath.handles import HandleStore
from sheath.procio import BoundedRun
from sheath.root_lock import RootLock, WorkspaceBusyError
from sheath.sandbox import SandboxQuarantinedError
from sheath.sandbox_container import ContainerSandbox

from tests.test_write_scope import _node, as_agent


@pytest.fixture
def root(tmp_path):
    root = tmp_path.resolve() / "r"
    root.mkdir()
    workspace.ensure_layout(root)
    return root


def _free(root, *, alone):
    """Whether another session could take the lock now."""
    lock = RootLock(root)
    try:
        lock.hold(alone=alone, wait_s=0)
    except WorkspaceBusyError:
        return False
    lock.release()
    return True


# --- the lock ----------------------------------------------------------------------------------

def test_shared_holders_overlap_and_keep_out_one_alone(root):
    a, b = RootLock(root), RootLock(root)
    a.hold(alone=False, wait_s=0)
    b.hold(alone=False, wait_s=0)
    a.release()
    assert not _free(root, alone=True)
    b.release()
    assert _free(root, alone=True)


def test_one_alone_keeps_out_everyone_until_it_shares(root):
    a = RootLock(root)
    a.hold(alone=True, wait_s=0)
    assert not _free(root, alone=False) and not _free(root, alone=True)
    a.share()
    assert _free(root, alone=False) and not _free(root, alone=True)
    a.release()
    assert _free(root, alone=True)


def test_sharing_never_lets_in_one_that_waits_to_be_alone(root):
    """flock may drop the lock for a moment while it changes; the second lock covers that."""
    for _ in range(20):
        a, b, got = RootLock(root), RootLock(root), threading.Event()
        a.hold(alone=True, wait_s=0)
        waiter = threading.Thread(target=lambda: (b.hold(alone=True, wait_s=10), got.set()))
        waiter.start()
        a.share()
        assert not got.wait(0.02)
        a.release()
        waiter.join()
        assert got.is_set()
        b.release()


@pytest.mark.parametrize("first, second", [(False, True), (True, False), (True, True)])
def test_the_wait_has_a_limit(root, first, second):
    a = RootLock(root)
    a.hold(alone=first, wait_s=0)
    start = time.monotonic()
    with pytest.raises(WorkspaceBusyError, match="another session"):
        RootLock(root).hold(alone=second, wait_s=0.2)
    assert 0.2 <= time.monotonic() - start < 2
    a.release()
    assert _free(root, alone=True)                       # the one that gave up left nothing


def test_one_that_waits_to_be_alone_goes_before_later_ones(root):
    a, b, order = RootLock(root), RootLock(root), []
    a.hold(alone=False, wait_s=0)

    def alone():
        b.hold(alone=True, wait_s=10)
        order.append("alone")
        b.release()

    def shared():
        c = RootLock(root)
        c.hold(alone=False, wait_s=10)
        order.append("shared")
        c.release()

    threads = [threading.Thread(target=alone)]
    threads[0].start()
    time.sleep(0.2)                                      # it waits now
    threads += [threading.Thread(target=shared) for _ in range(3)]
    for t in threads[1:]:
        t.start()
    time.sleep(0.2)
    before = list(order)
    a.release()
    for t in threads:
        t.join()
    assert before == [] and order == ["alone", "shared", "shared", "shared"]


def test_overlapping_scripts_do_not_starve_a_confined_run(root):
    """Two sessions whose scripts always overlap: there is never a moment without one."""
    done = threading.Event()

    def scripts(delay):
        time.sleep(delay)
        lock = RootLock(root)
        while not done.is_set():
            lock.hold(alone=False, wait_s=10)
            time.sleep(0.2)
            lock.release()

    threads = [threading.Thread(target=scripts, args=(d,)) for d in (0, 0.1)]
    for t in threads:
        t.start()
    time.sleep(0.15)
    try:
        for _ in range(3):
            lock = RootLock(root)
            lock.hold(alone=True, wait_s=5)
            lock.share()
            lock.release()
    finally:
        done.set()
        for t in threads:
            t.join()


def test_a_dead_process_holds_nothing(root):
    code = ("import sys, time\nfrom sheath.root_lock import RootLock\n"
            "lock = RootLock(sys.argv[1]); lock.hold(alone=True, wait_s=0)\n"
            "print('held', flush=True); time.sleep(60)")
    other = subprocess.Popen([sys.executable, "-c", code, str(root)], stdout=subprocess.PIPE)
    try:
        assert other.stdout.readline() == b"held\n"
        assert not _free(root, alone=False)
    finally:
        other.send_signal(signal.SIGKILL)
        other.wait()
        other.stdout.close()
    assert _free(root, alone=True)


def test_a_forked_child_does_not_drop_the_lock(root):
    """It has the same open file, and unlocking that would unlock it for the parent."""
    lock = RootLock(root)
    lock.hold(alone=True, wait_s=0)
    for way in ("release", "exit", "hold"):
        child = os.fork()
        if child == 0:
            try:
                if way == "hold":
                    try:
                        lock.hold(alone=False, wait_s=0)
                    except WorkspaceBusyError:
                        os._exit(0)
                    os._exit(1)
                lock.release() if way == "release" else lock._finalizer()
                os._exit(0)
            finally:
                os._exit(2)
        assert os.waitpid(child, 0)[1] == 0, way
        assert not _free(root, alone=False), way
    lock.release()
    assert _free(root, alone=True)


def test_a_dropped_lock_is_released(root):
    lock = RootLock(root)
    lock.hold(alone=True, wait_s=0)
    del lock
    assert _free(root, alone=True)


def test_a_filesystem_without_locks(root, monkeypatch):
    def flock(fd, op):
        raise OSError(errno.ENOTSUP, "not supported")

    monkeypatch.setattr(root_lock.fcntl, "flock", flock)
    RootLock(root).hold(alone=False, wait_s=0)           # as before there was a lock
    with pytest.raises(WorkspaceBusyError, match="does not support"):
        RootLock(root).hold(alone=True, wait_s=0)


def test_a_link_in_place_of_the_lock_is_refused(root, tmp_path):
    (root / ".sheath/locks/scripts.lock").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(OSError):
        RootLock(root).hold(alone=False, wait_s=0)
    assert not (tmp_path / "elsewhere").exists()


@pytest.mark.parametrize("name", ["scripts.lock", "mounts.lock"])
@pytest.mark.parametrize("alone", [False, True])
def test_a_lock_file_replaced_meanwhile_does_not_count(root, monkeypatch, name, alone):
    path, real, replaced = root / ".sheath/locks" / name, fcntl.flock, []

    def flock(fd, op):
        if not path.exists() or not os.path.samestat(path.stat(), os.fstat(fd)):
            return real(fd, op)                          # the other lock file
        replaced.append(name)
        monkeypatch.setattr(root_lock.fcntl, "flock", real)
        path.unlink()                                    # the workspace was made again
        path.touch()
        return real(fd, op)

    monkeypatch.setattr(root_lock.fcntl, "flock", flock)
    lock = RootLock(root)
    lock.hold(alone=alone, wait_s=5)
    assert replaced == [name]
    assert not _free(root, alone=True) and _free(root, alone=False) is not alone
    lock.release()
    assert _free(root, alone=True)


# --- runs --------------------------------------------------------------------------------------

class _Runtime:
    """Stands in for podman or docker; ``on[step]`` is called at each step."""

    def __init__(self, monkeypatch):
        self.calls, self.on, self.rm_ok = [], {}, True
        monkeypatch.setattr("sheath.container_runtime.ensure_image",
                            lambda *a, **k: self.step(["", "image"]))
        monkeypatch.setattr("sheath.sandbox_container.run_bounded",
                            lambda argv, **k: self.step(argv) or BoundedRun("ok", "", 0, False))
        monkeypatch.setattr("sheath.sandbox_container.subprocess.run", self.run)

    def step(self, argv):
        self.calls.append(argv)
        return self.on.get(argv[1], lambda argv: None)(argv)

    def run(self, argv, **kwargs):
        self.step(argv)
        bad = argv[1] in ("rm", "container") and not self.rm_ok
        return subprocess.CompletedProcess(argv, 125 if bad else 0, "", "stuck" if bad else "")

    def steps(self):
        return [c[1] for c in self.calls if c[1] != "image"]


@pytest.fixture
def runtime(monkeypatch):
    return _Runtime(monkeypatch)


def _box(root, runtime="podman", timeout_s=20):
    return ContainerSandbox(root, HandleStore(root), runtime=runtime,
                            config=SandboxConfig(backend="container", timeout_s=timeout_s))


def _confined(box, write_to=()):
    with as_agent(_node("a", write_to)):
        return box.run_code("1")


def _records(root):
    return sorted(p.name for p in (root / ".sheath/locks").iterdir() if p.suffix != ".lock")


def test_no_script_can_run_while_the_mounts_are_made(root, runtime):
    seen = {}
    for step in ("image", "create", "init", "start"):
        runtime.on[step] = lambda argv, step=step: seen.update({step: _free(root, alone=False)})
    assert _confined(_box(root)).stdout == "ok"
    assert seen == {"image": True, "create": False, "init": False, "start": True}
    runtime.on["start"] = lambda argv: seen.update(start=_free(root, alone=True))
    _confined(_box(root))
    assert seen["start"] is False                        # still shared while its script runs
    assert _free(root, alone=True)


def test_docker_makes_mounts_and_runs_in_one_step_so_it_stays_alone(root, runtime):
    seen = []
    runtime.on["run"] = lambda argv: seen.append(_free(root, alone=False))
    _confined(_box(root, "docker"))
    _box(root, "docker").run_code("1")
    assert seen == [False, True]


@pytest.mark.parametrize("left", ["folder", "link"])
def test_a_script_that_swaps_paths_ends_before_anything_is_mounted(root, runtime, left):
    """The other session's script swaps the folder for a link, out of the workspace (where the
    mount comes from) or to the trusted runner (where it goes in the container)."""
    folder, outside = root / "agents/a", root.parent / "outside"
    folder.mkdir(parents=True)
    outside.mkdir()
    started, order, mounted = threading.Event(), [], []

    def script(argv):
        if order:                                        # the confined run's own start
            return
        for target in (outside, "/runtime"):
            os.rename(folder, root / "kept")
            folder.symlink_to(target)
            started.set()
            time.sleep(0.2)
            if left == "folder" or target is outside:
                folder.unlink()
                os.rename(root / "kept", folder)
        order.append("script ended")

    runtime.on["start"] = script
    runtime.on["create"] = lambda argv: started.is_set() and mounted.append(
        (list(order), folder.is_symlink()))
    other = threading.Thread(target=lambda: _box(root).run_code("1"))
    other.start()
    assert started.wait(5)
    if left == "folder":
        assert _confined(_box(root)).stdout == "ok"
        assert mounted == [(["script ended"], False)]
    else:
        with pytest.raises(ValueError, match="symbolic link"):
            _confined(_box(root))
        assert mounted == []
    other.join()


def test_a_confined_run_is_refused_when_the_wait_is_over(root, runtime, monkeypatch):
    monkeypatch.setattr("sheath.sandbox_container._LOCK_GRACE_S", 0.1)
    other = RootLock(root)
    other.hold(alone=False, wait_s=0)
    with pytest.raises(WorkspaceBusyError, match="another session"):
        _confined(_box(root, timeout_s=0.1), {"out/r.csv"})
    assert runtime.steps() == [] and not (root / "agents").exists() and not (root / "out").exists()
    assert list((root / ".sheath/runs").iterdir()) == []
    other.release()
    assert _confined(_box(root)).stdout == "ok"


def test_runs_of_top_agents_still_overlap(root, runtime):
    both = threading.Barrier(2, timeout=5)
    runtime.on["start"] = lambda argv: both.wait() and None
    out = []
    runs = [threading.Thread(target=lambda: out.append(_box(root).run_code("1").stdout))
            for _ in range(2)]
    for t in runs:
        t.start()
    for t in runs:
        t.join()
    assert out == ["ok", "ok"]


def test_the_local_sandbox_takes_no_lock(root):
    from sheath.sandbox import LocalSubprocessSandbox

    other = RootLock(root)
    other.hold(alone=True, wait_s=0)
    assert LocalSubprocessSandbox(root, HandleStore(root)).run_code("7").result == 7
    other.release()


@pytest.mark.parametrize("confined", [True, False])
@pytest.mark.parametrize("kind", ["podman", "docker"])
def test_each_container_is_recorded_while_it_may_run(root, runtime, kind, confined):
    seen, step = [], "start" if kind == "podman" else "run"
    runtime.on[step] = lambda argv: seen.append((_records(root), argv))
    box = _box(root, kind)
    _confined(box) if confined else box.run_code("1")
    (((name,), argv),) = seen
    assert name in argv and _records(root) == []


def test_scripts_are_kept_out_only_while_none_runs(root, runtime):
    with root_lock.scripts_kept_out(root) as alone:
        assert alone and not _free(root, alone=False)
        with root_lock.scripts_kept_out(root) as another:
            assert not another
    assert _free(root, alone=True)

    def running(argv):
        started = time.monotonic()
        with root_lock.scripts_kept_out(root) as alone:
            seen.append((alone, time.monotonic() - started < 0.5))

    seen = []
    runtime.on["start"] = running
    _box(root).run_code("1")
    assert seen == [(False, True)]
    with pytest.raises(ValueError, match="as it is"), root_lock.scripts_kept_out(root):
        raise ValueError("as it is")
    assert _free(root, alone=True)


def test_scripts_may_run_if_a_container_was_left_or_locks_do_not_work(root, monkeypatch):
    name = "sheath-" + "ab" * 8
    root_lock.record_container(root, name, "podman")
    with root_lock.scripts_kept_out(root) as alone:
        assert not alone
    root_lock.forget_container(root, name)
    with root_lock.scripts_kept_out(root) as alone:
        assert alone
    with monkeypatch.context() as patch:
        patch.setattr(root_lock.fcntl, "flock",
                      lambda fd, op: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "no")))
        with root_lock.scripts_kept_out(root) as alone:
            assert not alone
    shutil.rmtree(root / ".sheath/locks")
    with root_lock.scripts_kept_out(root) as alone:
        assert not alone


def test_a_container_left_by_a_dead_process_is_removed_first(root, runtime):
    name = "sheath-" + "ab" * 8
    root_lock.record_container(root, name, "docker")
    root_lock.record_container(root, "someone-elses", "podman")
    _box(root).run_code("1")
    assert "rm" not in runtime.steps()                   # a top agent's run doesn't mind it
    runtime.calls.clear()
    _confined(_box(root))
    assert ["docker", "rm", "-f", name] == [c for c in runtime.calls if c[1] != "image"][0]
    assert [c[-1] for c in runtime.calls if c[1] == "rm"] == [name]
    assert _records(root) == ["someone-elses"]


@pytest.mark.parametrize("recorded", ["podman", "/tmp/evil"])
def test_a_left_container_that_may_still_run_stops_a_confined_run(root, runtime, recorded):
    runtime.rm_ok = False
    name = "sheath-" + "ab" * 8
    root_lock.record_container(root, name, recorded)
    with pytest.raises(WorkspaceBusyError) as e:
        _confined(_box(root))
    assert f"{recorded!r} container {name}" in str(e.value)
    assert f"delete .sheath/locks/{name}" in str(e.value)
    assert "create" not in runtime.steps() and _records(root) == [name]
    assert all(c[0] in ("podman", "") for c in runtime.calls)      # never the recorded program
    assert not (root / "agents").exists() and _free(root, alone=True)


def test_a_quarantined_session_blocks_only_confined_runs_of_others(root, runtime, monkeypatch):
    monkeypatch.setattr("sheath.sandbox_container._LOCK_GRACE_S", 0.1)
    timed_out = BoundedRun("", "", -9, True)
    monkeypatch.setattr("sheath.sandbox_container.run_bounded", lambda *a, **k: timed_out)
    runtime.rm_ok = False
    stuck = {kind: _box(root, kind) for kind in ("podman", "docker")}
    for box in stuck.values():
        assert "could not be stopped" in _confined(box).error
        monkeypatch.setattr("sheath.sandbox_container.run_bounded",
                            lambda *a, **k: BoundedRun("ok", "", 0, False))
        assert _box(root).run_code("1").stdout == "ok"
        with pytest.raises(WorkspaceBusyError, match="another session"):
            _confined(_box(root, timeout_s=0.1))
        monkeypatch.setattr("sheath.sandbox_container.run_bounded", lambda *a, **k: timed_out)
        with pytest.raises(SandboxQuarantinedError):
            box.check_quarantine()
        runtime.rm_ok = True
        box.check_quarantine()
        assert _free(root, alone=True) and _records(root) == []
        runtime.rm_ok = False


@pytest.mark.parametrize("confined", [True, False])
@pytest.mark.parametrize("step", ["create", "init", "start"])
@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_the_lock_is_released_when_a_step_raises(root, runtime, step, error, confined):
    def fail(argv):
        raise error

    runtime.on[step] = fail
    box = _box(root)
    with pytest.raises(error):
        _confined(box) if confined else box.run_code("1")
    assert _free(root, alone=True) and _records(root) == []
    assert runtime.steps()[-1] == "rm"                   # killing podman would not stop it
    del runtime.on[step]
    assert _confined(box).stdout == "ok"


def test_an_interrupted_run_that_cannot_be_stopped_is_quarantined(root, runtime):
    def fail(argv):
        raise KeyboardInterrupt

    runtime.on["start"], runtime.rm_ok = fail, False
    box = _box(root)
    with pytest.raises(KeyboardInterrupt):
        box.run_code("1")
    with pytest.raises(SandboxQuarantinedError):
        box.run_code("1")
    assert _free(root, alone=False) and not _free(root, alone=True)
    assert len(_records(root)) == 1


@pytest.mark.parametrize("code, checked", [(0, False), (1, False), (125, True), (-9, True)])
@pytest.mark.parametrize("kind", ["podman", "docker"])
def test_a_container_is_checked_when_its_program_may_have_failed(root, runtime, monkeypatch,
                                                                 kind, code, checked):
    monkeypatch.setattr("sheath.sandbox_container.run_bounded",
                        lambda *a, **k: BoundedRun("", "", code, False))
    _box(root, kind).run_code("1")
    assert ("rm" in runtime.steps()) is checked and _records(root) == []


def test_joining_a_root_that_was_removed_meanwhile_is_an_error(root):
    """Otherwise the session opens, and fails at its first write."""
    shutil.rmtree(root)
    with pytest.raises(FileNotFoundError):
        root_lock.join(root)
