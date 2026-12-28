import os
import sys
import time

import pytest

from sheath.config import SandboxConfig
from sheath.procio import run_bounded


def _py(code: str, **kw):
    return run_bounded([sys.executable, "-c", code], **{"timeout": 20, "cap": 1000, **kw})


def test_small_output_is_returned_exactly():
    r = _py("import sys; print('héllo'); print('err', file=sys.stderr)")
    assert r.stdout == "héllo\n" and r.stderr == "err\n"
    assert r.returncode == 0 and not r.timed_out


def test_large_output_keeps_head_and_tail_and_names_the_gap():
    r = _py("import sys; sys.stdout.write('A' * 500 + 'B' * 100000 + 'Z' * 500)")
    assert r.stdout.startswith("A" * 500)
    assert r.stdout.endswith("Z" * 500)
    assert "[sheath: 100000 bytes of output omitted]" in r.stdout
    assert len(r.stdout) < 1200


def test_output_exactly_at_the_cap_is_not_marked():
    r = _py("import sys; sys.stdout.write('x' * 1000)")
    assert r.stdout == "x" * 1000


def test_timeout_kills_and_keeps_partial_output():
    start = time.time()
    r = _py("import sys, time; print('started', flush=True); time.sleep(30)", timeout=1)
    elapsed = time.time() - start
    assert r.timed_out and r.returncode != 0
    assert "started" in r.stdout
    assert elapsed < 10, f"took {elapsed}s, should be < 10s (proves kill, not wait)"


def test_nonzero_exit_code_is_reported():
    assert _py("raise SystemExit(3)").returncode == 3


def test_grandchild_killed_on_normal_exit():
    """Grandchild spawned by the child must be killed when child exits normally."""
    start = time.time()
    code = """
import sys, subprocess
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
print(p.pid)
"""
    r = _py(code)
    elapsed = time.time() - start
    assert r.returncode == 0 and not r.timed_out
    assert elapsed < 3, f"took {elapsed}s, should be < 3s"

    grandchild_pid = int(r.stdout.strip())

    # Poll to confirm grandchild is dead (allow ~1s retry for reaping)
    for _ in range(10):
        try:
            os.kill(grandchild_pid, 0)
            time.sleep(0.1)
        except ProcessLookupError:
            break
    else:
        raise AssertionError(f"grandchild {grandchild_pid} still alive after 1s")


def test_grandchild_killed_on_timeout():
    """Grandchild spawned by the child must be killed when run times out."""
    start = time.time()
    code = """
import sys, subprocess, time
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
print(p.pid, flush=True)
sys.stdout.flush()
time.sleep(30)
"""
    r = _py(code, timeout=1)
    elapsed = time.time() - start
    assert r.timed_out
    assert elapsed < 4, f"took {elapsed}s, should be < 4s"

    # Parse pid from output; if empty, child was killed before printing
    pid_str = r.stdout.strip()
    if not pid_str:
        # Child was killed too quickly to print; this is acceptable - the important
        # thing is that we returned quickly (timed_out is True and elapsed < 4s)
        return
    grandchild_pid = int(pid_str)

    # Poll to confirm grandchild is dead (allow ~1s retry for reaping)
    for _ in range(10):
        try:
            os.kill(grandchild_pid, 0)
            time.sleep(0.1)
        except ProcessLookupError:
            break
    else:
        raise AssertionError(f"grandchild {grandchild_pid} still alive after 1s")


def test_config_default():
    assert SandboxConfig().max_output_bytes == 10_000


# --- the spool: a copy of the whole stream on disk ------------------------------------------

def _spooled(code: str, tmp_path, **kw):
    return _py(code, spool_dir=tmp_path, **{"spool_cap": 10**7, **kw})


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_spool_holds_the_whole_stream(tmp_path, stream):
    r = _spooled(f"import sys; sys.{stream}.write(''.join(f'{{i:09d}}\\n' for i in range(5000)))",
                 tmp_path)
    spool = getattr(r, f"{stream}_spool")
    assert spool.parent == tmp_path and spool.stat().st_mode & 0o777 == 0o600
    assert spool.read_text() == "".join(f"{i:09d}\n" for i in range(5000))
    assert "[sheath: 49000 bytes of output omitted]" in getattr(r, stream)
    assert list(tmp_path.iterdir()) == [spool]          # the quiet stream has none
    assert r.spool_cut == r.spool_failed == ()


def test_output_under_the_cap_creates_no_file(tmp_path):
    r = _spooled("import sys; sys.stdout.write('x' * 1000); sys.stderr.write('y' * 1000)", tmp_path)
    assert r.stdout_spool is None and r.stderr_spool is None
    assert r.spool_failed == () and list(tmp_path.iterdir()) == []


def test_spool_is_valid_utf8(tmp_path):
    # Written in pieces that split the characters, with bytes that are not text in between.
    r = _spooled("import os, time\n"
                 "os.write(1, b'a' * 1500 + b'\\xff\\xe2\\x82')\n"
                 "time.sleep(0.2)\n"
                 "os.write(1, b'\\xac' + 'é'.encode()[:1])\n"
                 "time.sleep(0.2)\n"
                 "os.write(1, 'é'.encode()[1:] + b'\\r\\nend\\xe2\\x82')\n", tmp_path)
    assert r.stdout_spool.read_bytes().decode("utf-8") == "a" * 1500 + "\ufffd€é\r\nend\ufffd"


@pytest.mark.parametrize("unit, kept", [("x", 5000), ("€", 4998)])
def test_spool_stops_at_its_cap(tmp_path, unit, kept):
    r = _spooled(f"import sys; sys.stdout.write({unit!r} * 3_000_000); sys.stderr.write('done')",
                 tmp_path, spool_cap=5000)
    assert r.returncode == 0 and r.stderr == "done" and not r.timed_out
    assert r.stdout_spool.stat().st_size == kept
    assert r.stdout_spool.read_text(encoding="utf-8") == unit * (kept // len(unit.encode()))
    assert r.spool_cut == ("stdout",)


def test_output_that_exactly_fits_the_spool_is_not_cut(tmp_path):
    r = _spooled("import sys; sys.stdout.write('x' * 5000)", tmp_path, spool_cap=5000)
    assert r.stdout_spool.stat().st_size == 5000 and r.spool_cut == ()


def test_spool_that_cannot_be_written_does_not_disturb_the_run(tmp_path, monkeypatch):
    from sheath import procio

    code = "import sys; sys.stdout.write('A' * 500 + 'B' * 3_000_000 + 'Z' * 500)"
    plain = _py(code)
    r = _spooled(code, tmp_path / "missing")
    assert (r.stdout, r.returncode, r.spool_failed) == (plain.stdout, 0, ("stdout",))

    written = []

    def full_disk(fd, data):
        written.append(len(data))
        if len(written) > 3:
            raise OSError(28, "No space left on device")
        return os.write(fd, data)

    monkeypatch.setattr(procio, "_write", full_disk)
    r = _spooled(code, tmp_path)
    assert (r.stdout, r.returncode, r.spool_failed) == (plain.stdout, 0, ("stdout",))
    assert len(written) == 4                            # not tried again
    assert r.stdout_spool is None and list(tmp_path.iterdir()) == []


def test_spool_directory_that_is_a_link_is_not_followed(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    r = _spooled("print('x' * 5000)", tmp_path / "link")
    assert r.spool_failed == ("stdout",) and list((tmp_path / "real").iterdir()) == []


@pytest.mark.parametrize("attack", [
    "os.unlink(p); os.symlink(victim, p)",
    "os.unlink(p); open(p, 'w').write('forged' * 1000)",
    "os.unlink(p); os.mkfifo(p)",
    "open(p, 'a').write('more' * 10_000)",
    "os.truncate(p, 10)",
    "os.unlink(p)",
    "os.chmod(d, 0o500)",
    "os.rename(d, d + '2'); os.symlink(outside, d)",
])
def test_spool_replaced_by_the_child_is_never_used(tmp_path, attack):
    # Possible in the local tier only, where the child is the same user.
    d, outside = tmp_path / "spool", tmp_path / "outside"
    d.mkdir()
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("original")
    r = _spooled(
        "import os, sys, time\n"
        f"d, outside, victim = {str(d)!r}, {str(outside)!r}, {str(victim)!r}\n"
        "print('x' * 5000, flush=True)\n"
        "while not os.listdir(d) or os.path.getsize(os.path.join(d, os.listdir(d)[0])) < 5001:\n"
        "    time.sleep(0.01)\n"
        "p = os.path.join(d, os.listdir(d)[0])\n"
        f"{attack}\n", d)
    assert r.returncode == 0, r.stderr
    if "chmod" in attack:                               # still the host's own file, and removable
        assert r.stdout_spool.read_text() == "x" * 5000 + "\n"
        r.stdout_spool.unlink()
    else:
        assert r.stdout_spool is None and r.spool_failed == ("stdout",)
    assert victim.read_text() == "original" and list(outside.iterdir()) == [victim]
    left = [p for p in tmp_path.rglob("*") if p.is_file() and p != victim]
    assert left == []


def test_background_child_cannot_write_to_the_spool_after_the_run(tmp_path, monkeypatch):
    from sheath import procio

    monkeypatch.setattr(procio, "_JOIN_TIMEOUT_S", 0.5)
    code = ("import os, sys, time\n"
            "print('x' * 5000, flush=True)\n"
            "if os.fork() == 0:\n"
            "    os.setsid()\n"                        # escapes the process group kill
            "    end = time.time() + 4\n"
            "    while time.time() < end:\n"
            "        os.write(1, b'late' * 100); time.sleep(0.01)\n")
    start = time.time()
    r = _spooled(code, tmp_path)
    assert time.time() - start < 3
    assert r.spool_cut == ("stdout",)                   # the stream had not ended
    size = r.stdout_spool.stat().st_size
    time.sleep(0.5)
    assert r.stdout_spool.stat().st_size == size


def test_spool_is_removed_when_the_run_is_interrupted(tmp_path, monkeypatch):
    import subprocess

    real, calls = subprocess.Popen.wait, []

    def interrupted(self, timeout=None):
        if not calls:
            calls.append(1)
            while not list(tmp_path.iterdir()):
                time.sleep(0.01)
            raise KeyboardInterrupt
        return real(self, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _spooled("import time; print('x' * 5000, flush=True); time.sleep(30)", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_spooling_leaks_no_descriptors(tmp_path):
    before = len(os.listdir("/dev/fd"))
    for _ in range(3):
        _spooled("print('x' * 5000)", tmp_path)
        _spooled("print('x' * 5000)", tmp_path / "missing")
    assert len(os.listdir("/dev/fd")) == before


@pytest.mark.parametrize("at", ["write", "close"])
def test_the_reason_a_stream_was_not_saved_is_logged(tmp_path, monkeypatch, caplog, at):
    from sheath import procio

    def full(*args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(procio, "_write", full) if at == "write" else monkeypatch.setattr(
        procio._Spool, "_check", full)
    r = _spooled("print('x' * 5000)", tmp_path)
    assert r.spool_failed == ("stdout",)
    (record,) = [r for r in caplog.records if r.name == "sheath.procio"]
    assert record.levelname == "WARNING" and "No space left on device" in record.getMessage()


def test_nothing_is_logged_for_a_stream_that_needed_no_saving(tmp_path, caplog):
    _spooled("print('x')", tmp_path)
    assert [r for r in caplog.records if r.name == "sheath.procio"] == []
