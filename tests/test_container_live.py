import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from sheath import Session, SheathConfig
from sheath.config import SandboxConfig
from sheath.container_runtime import require_usable_runtime
from sheath.handles import HandleStore
from sheath.sandbox import ControlPlaneLimits, LocalSubprocessSandbox
from sheath.sandbox_container import ContainerSandbox
from sheath.tools.code import run_python
from sheath.tools.deliver import publish_file, publish_handle
from sheath.tools.files import edit_file, list_files, read_file, write_file
from sheath.tools.search import search
from tests.test_sandbox import (
    _HOSTILE_VALUES,
    HOSTILE_OUTPUT,
    check_hostile_output,
    check_hostile_save,
    check_long_output,
    check_save_round_trips,
)
from tests.test_write_scope import _node, as_agent



def _probe_runtime() -> tuple[str | None, str]:
    # Liveness, not presence: podman can be on PATH with its VM stopped, in which case these
    # tests would run and fail rather than skip.
    try:
        return require_usable_runtime(None), ""
    except RuntimeError as e:
        return None, str(e)


_RUNTIME, _SKIP_REASON = _probe_runtime()
pytestmark = pytest.mark.skipif(
    _RUNTIME is None, reason=f"no usable container runtime: {_SKIP_REASON}")


@pytest.fixture
def croot():
    # The container runtime (on macOS) shares $HOME but not the system temp, so the bind-mounted
    # session root must live under $HOME. Fresh dir per test; cleaned up after.
    d = Path.home() / ".sheath" / "_ctest" / uuid.uuid4().hex
    d.mkdir(parents=True)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _container(root, **cfg):
    store = HandleStore(root)
    return ContainerSandbox(root=root, store=store,
                            config=SandboxConfig(backend="container", **cfg)), store


def test_runs_code_and_captures_result(croot):
    sb, _ = _container(croot)
    res = sb.run_code("from sheath_sandbox import emit\nemit(6 * 7)\n")
    assert res.error is None, res.error
    assert res.result == 42


@pytest.mark.parametrize("ends", ["sys.exit(1)", "os._exit(1)"])
def test_a_failure_without_a_message_is_reported(croot, ends):
    sb, _ = _container(croot)
    res = sb.run_code(f"import os, sys\n{ends}\n")
    assert res.error == "sheath: the script failed with exit code 1 and no error message"
    assert (res.exit_code, res.killed_by) == (1, None)


def test_network_is_blocked_by_default(croot):
    sb, _ = _container(croot)
    res = sb.run_code(
        "import socket\n"
        "socket.create_connection(('1.1.1.1', 53), timeout=3)\n"
        "from sheath_sandbox import emit\nemit('reached')\n"
    )
    assert res.result != "reached"          # the connection must fail
    assert res.exit_code != 0


def test_network_can_be_enabled(croot):
    sb, _ = _container(croot, network=True)
    res = sb.run_code("from sheath_sandbox import emit\nemit('ok')\n")
    assert res.result == "ok"


def test_saved_handle_is_ingested(croot):
    sb, _ = _container(croot)
    res = sb.run_code("from sheath_sandbox import save\nsave('h1', {'x': 1})\n")
    assert "h1" in res.new_handles


def test_pip_packages_are_importable(croot):
    sb, _ = _container(croot, pip_packages=("six",))   # tiny, pure-python
    res = sb.run_code("import six\nfrom sheath_sandbox import emit\nemit(six.__name__)\n")
    assert res.error is None, res.error
    assert res.result == "six"


def test_local_and_container_parity(croot):
    code = "x = sum(range(10))\nfrom sheath_sandbox import emit\nemit(x)\n"
    (croot / "c").mkdir()
    (croot / "l").mkdir()
    cont = ContainerSandbox(root=croot / "c", store=HandleStore(croot / "c"),
                            config=SandboxConfig(backend="container"))
    loc = LocalSubprocessSandbox(root=croot / "l", store=HandleStore(croot / "l"),
                                 config=SandboxConfig())
    assert cont.run_code(code).result == loc.run_code(code).result == 45


# --- TETHER-1 isolation guarantees (acceptance) -------------------------------------------

def test_host_file_outside_root_is_not_readable(croot):
    secret = croot.parent / f"{croot.name}_outside.txt"     # a real host file beside the root
    secret.write_text("host-secret", encoding="utf-8")
    try:
        sb, _ = _container(croot)
        res = sb.run_code(
            "from sheath_sandbox import emit\n"
            f"try:\n    emit(open({str(secret)!r}).read())\n"
            "except OSError as e:\n    emit('denied:' + type(e).__name__)\n")
        assert res.error is None, res.error
        assert res.result.startswith("denied:")
    finally:
        secret.unlink(missing_ok=True)


def test_parent_process_environ_is_not_the_host(croot, monkeypatch):
    monkeypatch.setenv("SHEATH_LIVE_HOST_SENTINEL", "host-sentinel-value")
    sb, _ = _container(croot)
    res = sb.run_code(
        "import os\nfrom sheath_sandbox import emit\n"
        "try:\n    data = open(f'/proc/{os.getppid()}/environ', 'rb').read()\n"
        "except OSError as e:\n    data = b''\n"
        "emit(b'host-sentinel-value' in data)\n")
    assert res.error is None, res.error
    assert res.result is False


def test_host_env_var_is_not_visible(croot, monkeypatch):
    monkeypatch.setenv("SHEATH_LIVE_HOST_SENTINEL", "host-sentinel-value")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-secret")
    sb, _ = _container(croot)
    res = sb.run_code(
        "import os\nfrom sheath_sandbox import emit\n"
        "emit([os.environ.get('SHEATH_LIVE_HOST_SENTINEL'), os.environ.get('OPENAI_API_KEY')])\n")
    assert res.error is None, res.error
    assert res.result == [None, None]


def test_outbound_connection_fails(croot):
    sb, _ = _container(croot)
    res = sb.run_code(
        "import socket\nfrom sheath_sandbox import emit\n"
        "try:\n    socket.create_connection(('1.1.1.1', 443), timeout=3)\n    emit('connected')\n"
        "except OSError:\n    emit('blocked')\n")
    assert res.result == "blocked"


def test_workspace_write_appears_in_host_root(croot):
    sb, _ = _container(croot)
    res = sb.run_code(
        "import os\nos.makedirs('/workspace/outputs', exist_ok=True)\n"
        "open('/workspace/outputs/a.csv', 'w').write('x,y\\n1,2\\n')\n")
    assert res.error is None, res.error
    assert (croot / "outputs" / "a.csv").read_text() == "x,y\n1,2\n"


def test_inputs_are_read_only_in_container(croot):
    from sheath import Session, SheathConfig
    sess = Session.create(SheathConfig(root_dir=croot,
                                       sandbox=SandboxConfig(backend="container")))
    h = sess.add_input(b"a,b\n1,2\n", input_id="f1", name="data.csv")
    res = sess.sandbox.run_code(
        "import os\nfrom sheath_sandbox import load, emit\n"
        f"p = load({h.id!r})\ndata = open(p).read()\n"
        "def attempt(fn):\n"
        "    try:\n        fn()\n        return 'allowed'\n"
        "    except OSError:\n        return 'denied'\n"
        "emit([data, attempt(lambda: os.chmod(p, 0o644)),\n"
        "      attempt(lambda: open(p, 'a').write('x')), attempt(lambda: os.remove(p))])\n")
    assert res.error is None, res.error
    assert res.result == ["a,b\n1,2\n", "denied", "denied", "denied"]
    assert (croot / h.path).read_bytes() == b"a,b\n1,2\n"


def test_publish_from_container(croot):
    from sheath import Session, SheathConfig
    calls = []
    sess = Session.create(SheathConfig(root_dir=croot,
                                       sandbox=SandboxConfig(backend="container")),
                          on_publish=lambda pf: calls.append(pf) or {"id": 1})
    res = sess.sandbox.run_code(
        "import os\nfrom sheath_sandbox import publish\n"
        "os.makedirs('/workspace/outputs', exist_ok=True)\n"
        "open('/workspace/outputs/a.csv', 'w').write('a\\n1\\n')\n"
        "publish('/workspace/outputs/a.csv', name='a.csv')\n")
    assert res.error is None, res.error
    assert [p.rel_path for p in calls] == ["outputs/a.csv"]
    assert res.published[0]["host"] == {"id": 1}


def test_timed_out_container_is_not_left_running(croot, monkeypatch):
    import subprocess
    import time

    sb, _ = _container(croot, timeout_s=4)
    assert sb.run_code("1 + 1\n").result == 2       # so that the image is there
    names, remove = [], sb._remove_container
    monkeypatch.setattr(sb, "_remove_container", lambda name: names.append(name) or remove(name))
    start = time.monotonic()
    res = sb.run_code("import time\ntime.sleep(60)\n")
    assert res.killed_by == "timeout"
    assert time.monotonic() - start < 4 + 8         # killed at once, not asked to stop first
    (name,) = names                                 # others may be running containers too
    left = subprocess.run([_RUNTIME, "ps", "-a", "--format", "{{.Names}}"], check=True,
                          capture_output=True, text=True).stdout.split()
    assert name not in left, "a timed-out sandbox container is still there"


# --- trust zones: the reproduced escapes, against a real container ---

def _sentinels(croot):
    outside = croot.parent / (croot.name + "-outside")
    outside.mkdir()
    secret = outside / "secret.json"
    secret.write_text('{"key": "HOST-SECRET"}')
    victim = outside / "victim.txt"
    victim.write_text("original")
    return outside, secret, victim


def test_protected_dirs_are_read_only_and_cannot_be_replaced(croot):
    sb, _ = _container(croot)
    res = sb.run_code(
        "import os\n"
        "out = {}\n"
        "for d in ('handles', 'inputs', '.scripts', '.sheath'):\n"
        "    for label, fn in (\n"
        "        ('write', lambda d=d: open(os.path.join(d, 'x'), 'w')),\n"
        "        ('symlink', lambda d=d: os.symlink('/etc/passwd', os.path.join(d, 'l'))),\n"
        "        ('rename', lambda d=d: os.rename(d, d + '_moved')),\n"
        "        ('rmdir', lambda d=d: os.rmdir(d)),\n"
        "    ):\n"
        "        try:\n"
        "            fn(); out[d + ':' + label] = 'ALLOWED'\n"
        "        except OSError as e:\n"
        "            out[d + ':' + label] = 'denied'\n"
        "from sheath_sandbox import emit\nemit(out)\n")
    assert res.error is None, res.error
    assert res.result and set(res.result.values()) == {"denied"}, res.result


def test_emit_symlink_escape_is_closed(croot):
    outside, secret, _ = _sentinels(croot)
    try:
        sb, _ = _container(croot)
        res = sb.run_code(
            "import os\n"
            f"os.symlink({str(secret)!r}, os.path.join(os.environ['SHEATH_RUN_DIR'], 'emit.json'))\n")
        assert res.result is None
        assert "HOST-SECRET" not in repr((res.result, res.error, res.stdout))
    finally:
        shutil.rmtree(outside, ignore_errors=True)


def test_handle_write_escape_is_closed(croot):
    outside, _, victim = _sentinels(croot)
    try:
        sb, store = _container(croot)
        res = sb.run_code(
            "import os\n"
            "errs = []\n"
            "for name in ('handles/h1.txt', '.sheath/manifest.json', '.sheath/.tmp_x'):\n"
            "    try:\n"
            f"        os.symlink({str(victim)!r}, name)\n"
            "    except OSError as e:\n"
            "        errs.append(name)\n"
            "from sheath_sandbox import emit\nemit(errs)\n")
        assert res.result == ["handles/h1.txt", ".sheath/manifest.json", ".sheath/.tmp_x"]
        handle = store.put("ATTACKER TEXT", source="fetch_url(http://example.invalid)")
        assert handle.id == "h1" and store.get("h1") == "ATTACKER TEXT"
        assert victim.read_text() == "original"
    finally:
        shutil.rmtree(outside, ignore_errors=True)


def test_save_round_trips_through_the_run_dir(croot):
    sb, store = _container(croot)
    res = sb.run_code(
        "import pandas as pd\n"
        "from sheath_sandbox import save\n"
        "save('df1', pd.DataFrame({'a': [1, 2, 3]}))\n")
    assert res.error is None, res.error
    assert res.new_handles == ["df1"] and len(store.get("df1")) == 3
    res = sb.run_code("from sheath_sandbox import load\nint(load('df1')['a'].sum())\n")
    assert res.result == 6


def test_direct_write_into_handles_fails_clearly(croot):
    sb, _ = _container(croot)
    res = sb.run_code("open('handles/mine.txt', 'w').write('x')\n")
    assert res.exit_code != 0
    assert "Read-only file system" in res.error or "Permission denied" in res.error


def test_helpers_are_in_scope_without_an_import(croot):
    sb, store = _container(croot)
    store.put([1, 2, 3], source="seed", id="h1")
    res = sb.run_code("d = load('h1'); len(d)\n")
    assert res.error is None, res.error
    assert res.result == 3


def test_save_round_trips(croot):
    check_save_round_trips(*_container(croot))


@pytest.mark.parametrize("name", _HOSTILE_VALUES)
def test_hostile_save(croot, name):
    check_hostile_save(*_container(croot), name)


def test_large_frame_as_last_expression(croot):
    sb, store = _container(croot)
    res = sb.run_code("import pandas as pd\npd.DataFrame({'a': range(5000), 'b': 'x'})\n")
    assert res.error is None, res.error
    (hid,) = res.new_handles
    assert res.result == {"handle": hid, "n_rows": 5000, "n_cols": 2}
    assert list(store.get(hid)["a"]) == list(range(5000))


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize("ending", ["ok", "fails", "times out"])
def test_long_output_becomes_a_handle(croot, stream, ending):
    sb, store = _container(croot, timeout_s=8 if ending == "times out" else 30)
    check_long_output(sb, store, stream, ending)


@pytest.mark.parametrize("name", HOSTILE_OUTPUT)
def test_hostile_output(croot, name):
    store = HandleStore(croot)
    check_hostile_output(ContainerSandbox(
        root=croot, store=store, config=SandboxConfig(backend="container", timeout_s=8),
        limits=ControlPlaneLimits(max_spool_bytes=1_000_000)), store, name)


def test_script_cannot_change_the_copy_of_its_output(croot):
    sb, store = _container(croot)
    res = sb.run_code(
        "import os, time\n"
        "print('x' * 20_000, flush=True)\n"
        "files = []\n"
        "while not files:\n"
        "    time.sleep(0.05)\n"
        "    files = [os.path.join(d, f) for d, _, fs in os.walk('.sheath/tmp') for f in fs]\n"
        "out = []\n"
        "for fn in (lambda: open(files[0], 'a'), lambda: os.unlink(files[0]),\n"
        "           lambda: os.chmod(files[0], 0o666),\n"
        "           lambda: os.symlink('/etc/passwd', '.sheath/tmp/l')):\n"
        "    try:\n        fn(); out.append('ALLOWED')\n"
        "    except OSError:\n        out.append('denied')\n"
        "emit(out)\n")
    assert res.error is None, res.error
    assert res.result == ["denied"] * 4
    assert store.get("h1") == "x" * 20_000 + "\n"


def test_sandboxes_can_start_at_the_same_time(croot):
    from concurrent.futures import ThreadPoolExecutor

    boxes = [_container(croot / str(i))[0] for i in range(4)]

    def run(sb):
        return [sb.run_code("from sheath_sandbox import emit\nemit(1)\n") for _ in range(5)]

    with ThreadPoolExecutor(len(boxes)) as pool:
        results = [r for rs in pool.map(run, boxes) for r in rs]
    assert [r.error for r in results] == [None] * 20


def test_a_script_cannot_get_itself_run_again(croot):
    """It prints what podman prints when a container did not start, and exits like it."""
    sb, _ = _container(croot)
    sb.run_code(
        "import os, sys\nopen('/workspace/runs.txt', 'a').write('x')\n"
        "sys.stderr.write('Error: preparing container ' + 'a' * 64 + ' for attach: x\\n')\n"
        "sys.stderr.flush()\nos._exit(126)\n")
    assert (croot / "runs.txt").read_text() == "x"


# --- a sub-agent's code writes only where the sub-agent may ---

_TRY = """
import errno, os, shutil
def attempt(fn):
    try:
        fn()
        return 'ALLOWED'
    except OSError as e:
        return errno.errorcode[e.errno]
def write(path, mode='w'):
    with open(path, mode) as f:
        f.write('sub')
"""


@pytest.fixture
def team(croot):
    from sheath import Session, SheathConfig

    published = []
    sess = Session.create(SheathConfig(root_dir=croot, sandbox=SandboxConfig(backend="container")),
                          on_publish=lambda pf: published.append(pf.rel_path) or {"id": 1})
    for rel in ("agents/a", "agents/b", "outputs"):
        (croot / rel).mkdir(parents=True)
    for rel in ("top.md", "agents/b/b.md", "outputs/other.csv"):
        (croot / rel).write_text("original")
    sess.published = published
    return sess


def _run_as(sess, node, code):
    with as_agent(node):
        res = run_python(sess, code=_TRY + code)
    assert res["error"] is None, res["error"]
    return res


def test_a_subagent_writes_in_its_folder_and_grants(team):
    node = _node("a", {"outputs/r.csv", "shared", "old.csv"})
    (team.root / "old.csv").write_text("before")
    for _ in range(2):                       # placeholders made, removed and made again
        _run_as(team, node, "1")
        assert not (team.root / "outputs/r.csv").exists() and not (team.root / "shared").exists()
    _run_as(team, node, """
os.makedirs('agents/a/deep')
write('agents/a/deep/n.md')
write('outputs/r.csv')
write('shared/s.md')
write('old.csv')
""")
    for rel in ("agents/a/deep/n.md", "outputs/r.csv", "shared/s.md", "old.csv"):
        assert (team.root / rel).read_text() == "sub", rel
    with as_agent(node):                     # which replaces the file that was just mounted
        write_file(team, "old.csv", "tool")
    assert _run_as(team, node, "open('old.csv').read()")["result"] == "tool"


def test_a_subagent_cannot_write_elsewhere(team):
    res = _run_as(team, _node("a", {"outputs/r.csv"}), """
paths = ['new.md', 'top.md', 'outputs/new.csv', 'outputs/other.csv', 'agents/new.md',
         'agents/b/new.md', 'agents/b/b.md']
out = {p: attempt(lambda: write(p)) for p in paths}
out['mkdir'] = attempt(lambda: os.mkdir('d'))
out['remove'] = attempt(lambda: os.remove('top.md'))
out['chmod'] = attempt(lambda: os.chmod('top.md', 0o777))
read = [open(p).read() for p in ('top.md', 'agents/b/b.md', 'outputs/other.csv')]
emit([out, read, os.getcwd(), os.path.expanduser('~')])
""")
    out, read, cwd, home = res["result"]
    assert set(out.values()) == {"EROFS"}, out
    assert read == ["original"] * 3 and (cwd, home) == ("/workspace", "/tmp")
    assert not (team.root / "new.md").exists()


def test_a_subagent_cannot_reach_out_by_rename_or_link(team):
    res = _run_as(team, _node("a", {"outputs/r.csv"}), """
write('agents/a/mine')
os.symlink('/workspace/top.md', 'agents/a/soft')
os.symlink('../b', 'agents/a/dir')
emit({
    'rename over': attempt(lambda: os.rename('agents/a/mine', 'top.md')),
    'rename away': attempt(lambda: os.rename('agents/b/b.md', 'agents/a/b.md')),
    'rename folder': attempt(lambda: os.rename('agents/a', 'agents/c')),
    'replace grant': attempt(lambda: os.replace('agents/a/mine', 'outputs/r.csv')),
    'hard link in': attempt(lambda: os.link('top.md', 'agents/a/hard')),
    'hard link out': attempt(lambda: os.link('agents/a/mine', 'hard')),
    'soft': attempt(lambda: write('agents/a/soft')),
    'dir': attempt(lambda: write('agents/a/dir/b.md')),
    'fd': attempt(lambda: write('/proc/self/fd/%d' % os.open('top.md', os.O_RDONLY))),
})
""")
    assert "ALLOWED" not in res["result"].values(), res["result"]
    assert (team.root / "top.md").read_text() == "original"
    assert (team.root / "agents/b/b.md").read_text() == "original"


def test_a_subagents_helpers_work(team):
    res = _run_as(team, _node("a"), """
write('agents/a/r.csv')
save('a_data', {'x': 1})
publish('agents/a/r.csv')
emit('answer')
""")
    assert res["result"] == "answer" and res["new_handles"] == ["a_data"]
    assert team.store.get("a_data") == {"x": 1} and team.published == ["agents/a/r.csv"]


def test_a_subagent_publishes_a_dataframe_with_a_grant_for_that_file_only(team):
    import pandas as pd

    from sheath.tools.deliver import publish_handle

    handle = team.store.put(pd.DataFrame({"x": [1]}), source="test")
    for fmt in ("csv", "parquet", "json"):
        with as_agent(_node("a", {f"outputs/r.{fmt}"})):
            out = publish_handle(team, handle.id, format=fmt, name=f"r.{fmt}")
        assert "error" not in out, out
    assert (team.root / "outputs/r.csv").read_text() == "x\n1\n"
    assert sorted(p.name for p in (team.root / "outputs").iterdir()) == [
        "other.csv", "r.csv", "r.json", "r.parquet"]


def test_each_agent_gets_only_its_own_scope(team):
    code = """
emit([attempt(lambda: write(p)) for p in ('agents/a/x', 'agents/b/x', 'a.csv', 'b.csv')])
"""
    a, b = _node("a", {"a.csv"}), _node("b", {"b.csv"})
    assert _run_as(team, a, code)["result"] == ["ALLOWED", "EROFS", "ALLOWED", "EROFS"]
    assert _run_as(team, b, code)["result"] == ["EROFS", "ALLOWED", "EROFS", "ALLOWED"]
    assert run_python(team, code=_TRY + code)["result"] == ["ALLOWED"] * 4      # the top agent
    assert run_python(team, code=_TRY + "write('top.md')")["error"] is None
    assert (team.root / "top.md").read_text() == "sub"


def test_a_folder_swapped_for_a_link_is_not_mounted(team, croot):
    """A lead replaces its sub-agent's folder with a link out of the workspace."""
    outside, _, victim = _sentinels(croot)
    try:
        _run_as(team, _node("lead"), f"os.symlink({str(outside)!r}, 'agents/lead/child')")
        with as_agent(_node("lead/child")), pytest.raises(ValueError, match="agents/lead/child"):
            run_python(team, code="open('agents/lead/child/victim.txt', 'w').write('x')")
        assert victim.read_text() == "original"
    finally:
        shutil.rmtree(outside, ignore_errors=True)


# --- sessions that share a root ---

def test_a_confined_run_waits_for_another_sessions_script(team, croot):
    import threading
    import time

    other, _ = _container(croot)
    ended = []
    script = threading.Thread(target=lambda: ended.append(other.run_code(
        "import os, time\n"
        "os.rename('agents/a', 'kept'); os.symlink('/runtime', 'agents/a')\n"
        "open('swapped', 'w').close(); time.sleep(3)\n"
        "os.remove('agents/a'); os.rename('kept', 'agents/a'); time.time()\n")))
    script.start()
    while not (croot / "swapped").exists():
        assert script.is_alive()
        time.sleep(0.05)
    res = _run_as(team, _node("a"), "import time\nemit(time.time())\n")
    script.join()
    assert ended[0].error is None, ended[0].error
    assert res["result"] > ended[0].result


_GRAB = """
import fcntl, os
def grab():
    got = []
    for folder in ('/workspace/.sheath/locks', '.sheath/locks'):
        got += os.listdir(folder)
        for name in ('scripts.lock', 'mounts.lock'):
            try:
                fd = os.open(folder + '/' + name, os.O_RDONLY)
            except FileNotFoundError:
                continue
            got.append(name)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                pass
    return got
"""


@pytest.mark.parametrize("confined", [True, False])
def test_a_script_cannot_open_the_locks_or_the_records(team, confined):
    """With one open it could lock it, and keep it if its own session died."""
    code = _TRY + _GRAB + """
found = grab()
locks = '.sheath/locks'
emit([found, attempt(lambda: write(locks + '/x')), attempt(lambda: os.rmdir(locks)),
      attempt(lambda: os.rename(locks, 'x')), attempt(lambda: os.link(locks + '/scripts.lock', 'x'))])
"""
    if confined:
        res = _run_as(team, _node("a"), code)
    else:
        res = run_python(team, code=code)
    assert res["error"] is None, res["error"]
    found, *changes = res["result"]
    assert found == [] and "ALLOWED" not in changes, res["result"]
    assert (team.root / ".sheath/locks/scripts.lock").exists()     # so there was one to find


def test_a_killed_processs_container_holds_nobody_up(team):
    """Its script goes on, trying to take the locks its session lost."""
    import signal
    import subprocess
    import sys
    import time

    assert run_python(team, code="1")["error"] is None     # so that the image is there
    script = _GRAB + ("import time\nopen('started', 'w').close()\n"
                      "while True:\n    grab(); time.sleep(0.01)\n")
    host = ("import sys\nfrom sheath import Session, SheathConfig\n"
            "from sheath.config import SandboxConfig\n"
            "config = SheathConfig(root_dir=sys.argv[1], sandbox=SandboxConfig(backend='container'))\n"
            "Session.create(config).sandbox.run_code(sys.argv[2])\n")
    process = subprocess.Popen([sys.executable, "-c", host, str(team.root), script])
    locks, name = team.root / ".sheath/locks", None
    try:
        until = time.monotonic() + 40
        while not (team.root / "started").exists():
            assert process.poll() is None and time.monotonic() < until
            time.sleep(0.05)
        (name,) = [p.name for p in locks.iterdir() if p.suffix != ".lock"]
        process.send_signal(signal.SIGKILL)
        process.wait()

        def running():
            return name in subprocess.run([_RUNTIME, "ps", "--format", "{{.Names}}"], check=True,
                                          capture_output=True, text=True).stdout.split()

        assert running()
        start = time.monotonic()
        assert run_python(team, code="7")["result"] == 7   # the top agent isn't held up by it
        assert running() and time.monotonic() - start < 20
        _run_as(team, _node("a"), "1")
        assert not running() and not (locks / name).exists()
    finally:
        process.kill()
        process.wait()
        if name is not None:
            subprocess.run([_RUNTIME, "rm", "-f", name], capture_output=True)


def test_a_container_left_running_is_removed_before_a_confined_run(team):
    import subprocess

    from sheath import root_lock
    from sheath.container_runtime import image_tag

    assert run_python(team, code="1")["error"] is None     # so that the image is there
    name = f"sheath-{uuid.uuid4().hex[:16]}"
    subprocess.run([_RUNTIME, "run", "-d", "--rm", "--stop-timeout", "0", "--name", name,
                    image_tag(SandboxConfig().preinstalled), "sleep", "120"], check=True,
                   capture_output=True)
    try:
        root_lock.record_container(team.root, name, _RUNTIME)
        _run_as(team, _node("a"), "1")
        left = subprocess.run([_RUNTIME, "ps", "-a", "--format", "{{.Names}}"], check=True,
                              capture_output=True, text=True).stdout.split()
        assert name not in left
    finally:
        subprocess.run([_RUNTIME, "rm", "-f", name], capture_output=True)


# --- a script of another session swaps a folder for a link --------------------------------------

_SWAPPING = """
import ctypes, os, shutil, sys
name, outside = sys.argv[1:]
spare = name + ".spare"
exchange = ctypes.CDLL(None).renameat2      # both names change places at one instant
swaps = 0

def attempt(do, *args):
    try:
        do(*args)
    except OSError:                         # the host was there just now
        pass

def fill():
    with open(name + "/f.txt", "x") as f:
        f.write("own needle")

while not os.path.exists("stop"):
    if not os.path.islink(name):
        attempt(os.mkdir, name)
        attempt(fill)
        if not os.path.islink(spare):
            shutil.rmtree(spare, ignore_errors=True)
            attempt(os.symlink, outside, spare)
    swaps += exchange(-100, name.encode(), -100, spare.encode(), 2) == 0
emit(swaps)
"""


@pytest.mark.parametrize("name", ["d", "outputs"])
def test_tools_stay_inside_while_another_session_swaps_a_folder(croot, name):
    root, outside = croot / "root", croot / "outside"
    outside.mkdir()
    before = {"f.txt": "SECRET needle", "only-outside.txt": "SECRET needle"}
    for file, content in before.items():
        (outside / file).write_text(content)
    published = []
    config = SheathConfig(root_dir=root, sandbox=SandboxConfig(backend="container", timeout_s=300))
    attacker = Session.create(config)
    session = Session.create(config, on_publish=lambda pf: published.append(pf.path.read_text()))
    handle = session.store.put("stored", source="t").id
    tools = {
        "d": [(3000, lambda: write_file(session, "d/new.txt", "evil")),
              (3000, lambda: edit_file(session, "d/f.txt", "needle", "needle!")),
              (3000, lambda: publish_file(session, "d/f.txt")),
              (3000, lambda: read_file(session, "d/f.txt")),
              (3000, lambda: list_files(session, "d")),
              (60, lambda: search(session, "needle"))],
        "outputs": [(3000, lambda: publish_handle(session, handle, name="f.txt"))]}[name]
    with ThreadPoolExecutor() as pool:
        swapping = pool.submit(run_python, attacker, _SWAPPING, args=[name, str(outside)])
        try:
            while not swapping.done() and not (root / name).is_symlink():
                time.sleep(0.001)
            for tries, use in tools:
                for _ in range(tries):
                    try:
                        said = use()
                    except (OSError, ValueError):
                        said = None
                    assert not any(s in f"{said} {published}" for s in ("SECRET", "only-outside"))
                    published.clear()
                assert {p.name: p.read_text() for p in outside.iterdir()} == before
            assert not swapping.done(), swapping.result()
        finally:
            (root / "stop").touch()
    out = swapping.result()
    assert out["error"] is None and out["result"] > 100, out
