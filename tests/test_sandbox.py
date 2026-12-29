import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sheath import workspace
from sheath.config import SandboxConfig
from sheath.delegation import AgentNode, write_scope
from sheath.handles import HandleStore
from sheath.paths import PathEscapesRootError
from sheath.sandbox import (
    ControlPlaneLimits,
    ExecResult,
    LocalSubprocessSandbox,
    _LaunchResult,
    _OrchestratedSandbox,
)

from tests.test_write_scope import as_agent

RUNTIME_DIR =Path(__file__).resolve().parent.parent / "sheath" / "runtime"


def _run_child(tmp_path, body: str, registry: dict | None = None, args: list[str] | None = None):
    """Run a small script in a child process with the helper env wired up."""
    root = tmp_path
    (root / "handles").mkdir(exist_ok=True)
    run_dir = root / ".sheath" / "runs" / "t"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "registry.json").write_text(json.dumps(registry or {}))
    new_handles = run_dir / "new_handles.jsonl"
    emit = run_dir / "emit.json"

    script = root / "script.py"
    script.write_text(body)

    env = {
        "PATH": os.environ.get("PATH", ""),
        "SHEATH_ROOT": str(root),
        "SHEATH_RUN_DIR": str(run_dir),
        "PYTHONPATH": str(RUNTIME_DIR),
    }
    proc = subprocess.run(
        [sys.executable, str(script), *(args or [])],
        cwd=root, env=env, capture_output=True, text=True, timeout=30,
    )
    return proc, new_handles, emit


def test_helper_emit_writes_payload(tmp_path):
    proc, _, emit = _run_child(
        tmp_path,
        "from sheath_sandbox import emit\nemit({'total': 42})\n",
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(emit.read_text()) == {"total": 42}


def test_helper_save_records_new_handle(tmp_path):
    proc, new_handles, _ = _run_child(
        tmp_path,
        "from sheath_sandbox import save\nsave('h5', 'derived text')\n",
    )
    assert proc.returncode == 0, proc.stderr
    line = json.loads(new_handles.read_text().strip())
    assert line["id"] == "h5"
    assert line["kind"] == "text"
    assert "path" not in line                      # the child names a file, not a path
    assert (new_handles.parent / line["file"]).read_text() == "derived text"


def test_helper_load_reads_existing_text_handle(tmp_path):
    (tmp_path / "handles").mkdir(exist_ok=True)
    (tmp_path / "handles" / "h1.txt").write_text("input data")
    registry = {"h1": {"kind": "text", "path": "handles/h1.txt"}}
    proc, _, emit = _run_child(
        tmp_path,
        "from sheath_sandbox import load, emit\nemit(load('h1'))\n",
        registry=registry,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(emit.read_text()) == "input data"


def test_helper_passes_argv(tmp_path):
    proc, _, emit = _run_child(
        tmp_path,
        "import sys\nfrom sheath_sandbox import emit\nemit(sys.argv[1:])\n",
        args=["EU", "2025"],
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(emit.read_text()) == ["EU", "2025"]


def _sandbox(tmp_path):
    store = HandleStore(tmp_path)
    return LocalSubprocessSandbox(root=tmp_path, store=store, config=SandboxConfig()), store


def test_run_script_captures_emit_result(tmp_path):
    sb, _ = _sandbox(tmp_path)
    (tmp_path / "s.py").write_text(
        "from sheath_sandbox import emit\nemit({'ok': True})\n"
    )
    res = sb.run_script("s.py")
    assert isinstance(res, ExecResult)
    assert res.exit_code == 0
    assert res.result == {"ok": True}
    assert res.error is None


def test_run_script_captures_stdout(tmp_path):
    sb, _ = _sandbox(tmp_path)
    (tmp_path / "s.py").write_text("print('hello from child')\n")
    res = sb.run_script("s.py")
    assert "hello from child" in res.stdout


def test_run_script_reports_new_handles_and_registers_them(tmp_path):
    sb, store = _sandbox(tmp_path)
    (tmp_path / "s.py").write_text(
        "from sheath_sandbox import save\nsave('h1', {'derived': 1})\n"
    )
    res = sb.run_script("s.py")
    assert res.new_handles == ["h1"]
    assert store.get("h1") == {"derived": 1}  # parent ingested it


def test_run_script_can_load_existing_handle(tmp_path):
    sb, store = _sandbox(tmp_path)
    store.put({"input": 99}, source="seed", id="h1")
    (tmp_path / "s.py").write_text(
        "from sheath_sandbox import load, emit\nemit(load('h1'))\n"
    )
    res = sb.run_script("s.py")
    assert res.result == {"input": 99}


def test_run_script_passes_args(tmp_path):
    sb, _ = _sandbox(tmp_path)
    (tmp_path / "s.py").write_text(
        "import sys\nfrom sheath_sandbox import emit\nemit(sys.argv[1:])\n"
    )
    res = sb.run_script("s.py", args=["EU", "2025"])
    assert res.result == ["EU", "2025"]


def test_run_script_captures_exception_as_error(tmp_path):
    sb, _ = _sandbox(tmp_path)
    (tmp_path / "s.py").write_text("raise ValueError('boom')\n")
    res = sb.run_script("s.py")
    assert res.exit_code != 0
    assert "ValueError: boom" in res.error


def test_run_script_times_out(tmp_path):
    store = HandleStore(tmp_path)
    sb = LocalSubprocessSandbox(root=tmp_path, store=store,
                                config=SandboxConfig(timeout_s=0.5))
    (tmp_path / "s.py").write_text("import time\ntime.sleep(5)\n")
    res = sb.run_script("s.py")
    assert res.killed_by == "timeout"
    assert res.exit_code != 0


def test_run_script_rejects_path_outside_root(tmp_path):
    sb, _ = _sandbox(tmp_path)
    with pytest.raises(PathEscapesRootError):
        sb.run_script("../evil.py")


def test_run_code_convenience_writes_and_runs_inline(tmp_path):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code("from sheath_sandbox import emit\nemit(7)\n")
    assert res.result == 7


# --- robustness: a misbehaving child must yield an ExecResult, never raise ---

def test_malformed_emit_payload_is_graceful(tmp_path):
    sb, _ = _sandbox(tmp_path)
    # Child exits 0 but writes garbage directly to the emit file.
    (tmp_path / "s.py").write_text(
        "import os\nopen(os.path.join(os.environ['SHEATH_RUN_DIR'], 'emit.json'), 'w').write('{not json')\n"
    )
    res = sb.run_script("s.py")  # must not raise
    assert res.exit_code == 0
    assert res.result is None
    assert "malformed emit" in res.error


def test_corrupt_handle_line_is_skipped_not_fatal(tmp_path):
    sb, store = _sandbox(tmp_path)
    # One good handle, then a corrupt jsonl line appended directly.
    (tmp_path / "s.py").write_text(
        "import os\n"
        "from sheath_sandbox import save\n"
        "save('h1', {'ok': 1})\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'new_handles.jsonl'), 'a').write('{bad json\\n')\n"
    )
    res = sb.run_script("s.py")  # must not raise
    assert res.new_handles == ["h1"]      # good one reported
    assert store.get("h1") == {"ok": 1}   # and registered
    assert res.exit_code == 0


def test_dataframe_roundtrip_through_sandbox(tmp_path):
    import pandas as pd

    sb, store = _sandbox(tmp_path)
    store.put(pd.DataFrame({"revenue": [120, 0, 210, 0, 95]}), source="seed", id="h1")
    (tmp_path / "s.py").write_text(
        "from sheath_sandbox import load, save, emit\n"
        "df = load('h1')\n"
        "clean = df[df.revenue > 0]\n"
        "save('h2', clean)\n"
        "emit({'total': int(clean.revenue.sum()), 'dropped': int((df.revenue <= 0).sum())})\n"
    )
    res = sb.run_script("s.py")
    assert res.result == {"total": 425, "dropped": 2}
    assert res.new_handles == ["h2"]
    assert list(store.get("h2").revenue) == [120, 210, 95]


def test_emits_nothing_yields_none_result_and_no_error(tmp_path):
    sb, _ = _sandbox(tmp_path)
    (tmp_path / "s.py").write_text("x = 1 + 1\n")
    res = sb.run_script("s.py")
    assert res.exit_code == 0
    assert res.result is None
    assert res.error is None


def test_stderr_on_success_is_captured_without_setting_error(tmp_path):
    sb, _ = _sandbox(tmp_path)
    (tmp_path / "s.py").write_text("import sys\nsys.stderr.write('just a warning')\n")
    res = sb.run_script("s.py")
    assert res.exit_code == 0
    assert "just a warning" in res.stderr
    assert res.error is None


def test_inline_scripts_do_not_collide_across_instances(tmp_path):
    store = HandleStore(tmp_path)
    sb_a = LocalSubprocessSandbox(root=tmp_path, store=store, config=SandboxConfig())
    sb_b = LocalSubprocessSandbox(root=tmp_path, store=store, config=SandboxConfig())
    res_a = sb_a.run_code("from sheath_sandbox import emit\nemit('A')\n")
    res_b = sb_b.run_code("from sheath_sandbox import emit\nemit('B')\n")
    assert (res_a.result, res_b.result) == ("A", "B")


def test_last_expression_is_auto_emitted(tmp_path):
    # The model can write a bare expression (Jupyter style) and get a result back,
    # without knowing about emit().
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code("x = 40\nx + 2\n")
    assert res.result == 42


def test_print_falls_back_to_stdout_when_no_emit(tmp_path):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code("print('the answer is 144')\n")
    assert res.result == "the answer is 144"


def test_explicit_emit_takes_precedence_over_last_expr(tmp_path):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code("from sheath_sandbox import emit\nemit(1)\n2 + 2\n")
    assert res.result == 1


def test_last_expression_can_load_a_handle(tmp_path):
    sb, store = _sandbox(tmp_path)
    store.put({"v": [1, 2, 3]}, source="seed", id="h1")
    res = sb.run_code("from sheath_sandbox import load\nsum(load('h1')['v'])\n")
    assert res.result == 6


def test_load_lets_arrow_open_the_file_itself(tmp_path):
    # With a Python file, a script that ended soon after load() sometimes never exited. See
    # test_arrow_opens_the_file_itself in test_parquet_worker.py.
    import pandas as pd

    sb, store = _sandbox(tmp_path)
    store.put(pd.DataFrame({"v": [1, 2]}), source="t")
    res = sb.run_code("""
import pandas as pd, pyarrow as pa
given, read = [], pd.read_parquet
pd.read_parquet = lambda file, **kwargs: (given.append(file), read(file, **kwargs))[1]
values = load('h1')['v'].tolist()
emit([values, [isinstance(file, pa.NativeFile) for file in given]])
""")
    assert res.error is None and res.result == [[1, 2], [True]]


def test_child_record_carries_no_metadata(tmp_path):
    # Assert what the CHILD wrote, not what the parent passed on: the parent hard-codes
    # the four kwargs, so spying on adopt() proves nothing about the child.
    sb, store = _sandbox(tmp_path)
    captured = []
    original_ingest = type(sb)._ingest_new_handles

    def spy(self, run_dir):
        for line in (run_dir / "new_handles.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                captured.append(json.loads(line))
        return original_ingest(self, run_dir)

    type(sb)._ingest_new_handles = spy
    try:
        res = sb.run_code(
            "import pandas as pd\n"
            "from sheath_sandbox import save\n"
            "save('h1', pd.DataFrame({'a': [1, 2, 3]}))\n")
    finally:
        type(sb)._ingest_new_handles = original_ingest

    assert res.error is None, res.error
    assert [set(rec) for rec in captured] == [{"id", "kind", "file", "source"}]
    assert store.summary("h1")["n_rows"] == 3      # parent still derived the truth


def test_forged_child_metadata_is_overridden(tmp_path):
    """A child writing a record by hand cannot make the store report false metadata."""
    sb, store = _sandbox(tmp_path)
    res = sb.run_code(
        "import json, os\n"
        "import pandas as pd\n"
        "pd.DataFrame({'a': range(1000)}).to_parquet(os.path.join(os.environ['SHEATH_RUN_DIR'], 'h1.parquet'))\n"
        "rec = {'id': 'h1', 'kind': 'dataframe', 'file': 'h1.parquet',\n"
        "       'source': 'run_python', 'n_rows': 2, 'preview': 'all clean!',\n"
        "       'bytes': 10, 'schema': {'a': 'string'}}\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'new_handles.jsonl'), 'a').write(json.dumps(rec) + '\\n')\n"
    )
    assert res.error is None, res.error
    summary = store.summary("h1")
    assert summary["n_rows"] == 1000              # not the claimed 2
    assert summary["preview"] != "all clean!"
    assert summary["schema"] == {"a": "int64"}    # not the claimed string
    assert summary["bytes"] > 10


def test_child_cannot_repoint_an_existing_handle(tmp_path):
    """Adopting an existing id is refused (and reported); ingestion stays tolerant."""
    sb, store = _sandbox(tmp_path)
    original = store.put({"trusted": True}, source="parent")
    res = sb.run_code(
        "import json, os\n"
        f"rec = {{'id': {original.id!r}, 'kind': 'text', 'file': 'evil.txt',\n"
        "       'source': 'run_python'}\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'evil.txt'), 'w').write('attacker data')\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'new_handles.jsonl'), 'a').write(json.dumps(rec) + '\\n')\n"
    )
    assert "already exists" in (res.error or "")                   # refused and surfaced
    assert res.new_handles == []                                  # rejected
    assert store.summary(original.id) == original.summary()       # untouched


def test_one_corrupt_record_does_not_abort_ingestion(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code(
        "import json, os\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'a.txt'), 'w').write('a')\n"
        "f = open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'new_handles.jsonl'), 'a')\n"
        "f.write('{not json\\n')\n"
        "f.write(json.dumps({'id': 'h1', 'kind': 'text', 'file': 'a.txt',\n"
        "                    'source': 'run_python'}) + '\\n')\n"
        "f.close()\n"
    )
    assert res.exit_code == 0
    assert res.new_handles == ["h1"]
    # The corrupt line is reported, not silently dropped -- and only it.
    assert res.error == ("sheath: 1 handle record(s) rejected (invalid id or kind, or the "
                         "saved file was missing or unreadable)")


def _tiny_limits_sandbox(tmp_path, **kw):
    root = tmp_path / "r"
    store = HandleStore(root)
    limits = ControlPlaneLimits(**{"max_emit_bytes": 1024, "max_control_bytes": 1024,
                                   "max_new_handles": 2, **kw})
    return LocalSubprocessSandbox(root=root, store=store, config=SandboxConfig(),
                                  limits=limits), store


def test_oversized_emit_is_rejected_not_parsed(tmp_path):
    sb, _ = _tiny_limits_sandbox(tmp_path)
    # Invalid JSON: only passes if the size check runs before parsing.
    res = sb.run_code(
        "import os\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'emit.json'), 'w').write('{' * 50_000)\n")
    assert res.result is None
    assert "emit payload too large" in (res.error or "")
    assert "malformed" not in res.error


def test_new_handles_record_count_is_capped(tmp_path):
    sb, _ = _tiny_limits_sandbox(tmp_path, max_control_bytes=1024 * 1024)
    res = sb.run_code(
        "from sheath_sandbox import save\n"
        "for i in range(10):\n"
        "    save(f'h{i}', {'i': i})\n"
    )
    assert len(res.new_handles) == 2                 # max_new_handles
    assert "too many new handles" in (res.error or "")


def test_oversized_new_handles_file_is_bounded(tmp_path):
    sb, _ = _tiny_limits_sandbox(tmp_path, max_new_handles=1000)
    res = sb.run_code(
        "import os\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'new_handles.jsonl'), 'a').write('x' * 20_000)\n"
    )
    assert "control file too large" in (res.error or "")


def test_resaving_an_existing_id_raises_in_the_child(tmp_path):
    # Honest code must fail loudly at the point of the mistake, not believe it succeeded.
    sb, store = _sandbox(tmp_path)
    sb.run_code("from sheath_sandbox import save\nsave('h1', {'v': 1})\n")
    res = sb.run_code("from sheath_sandbox import save\nsave('h1', {'v': 2})\n")
    assert res.exit_code != 0
    assert "already exists" in (res.error or "")


def test_id_reuse_rejection_is_reported_not_silent(tmp_path):
    # The parent is the boundary: a hand-written control record reusing an id is refused
    # AND surfaced, so stale metadata can never sit silently over changed bytes.
    sb, store = _sandbox(tmp_path)
    original = store.put({"trusted": True}, source="parent")
    res = sb.run_code(
        "import json, os\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'evil.txt'), 'w').write('attacker data')\n"
        f"rec = {{'id': {original.id!r}, 'kind': 'text', 'file': 'evil.txt',\n"
        "       'source': 'run_python'}\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'new_handles.jsonl'), 'a').write(json.dumps(rec) + '\\n')\n")
    assert res.new_handles == []
    assert "already exists" in (res.error or "")
    assert store.summary(original.id) == original.summary()


def test_resaving_an_id_within_one_run_also_raises(tmp_path):
    # The registry is an import-time snapshot, so the child must also track what
    # this run has already written.
    sb, store = _sandbox(tmp_path)
    res = sb.run_code(
        "from sheath_sandbox import save\n"
        "save('h1', {'v': 1})\n"
        "save('h1', {'v': 2})\n"
    )
    assert res.exit_code != 0
    assert "already exists" in (res.error or "")


def test_adopt_raises_a_typed_error_on_id_reuse(tmp_path):
    # Ingestion dispatches on this type, not on message text.
    from sheath.handles import HandleIdReuseError

    store = HandleStore(tmp_path)
    h = store.put({"a": 1}, source="parent")
    (tmp_path / "handles" / "x.txt").write_text("x")
    with pytest.raises(HandleIdReuseError):
        store.adopt(id=h.id, kind="text", path="handles/x.txt", source="s")
    assert issubclass(HandleIdReuseError, ValueError)


def test_id_reuse_reporting_is_bounded(tmp_path):
    # Surfacing rejections must not itself become a flood channel: the error string
    # cannot grow with the number of rejected records.
    sb, store = _sandbox(tmp_path)
    original = store.put({"trusted": True}, source="parent")
    res = sb.run_code(
        "import json, os\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'e.txt'), 'w').write('x')\n"
        f"rec = json.dumps({{'id': {original.id!r}, 'kind': 'text',\n"
        "                   'file': 'e.txt', 'source': 'run_python'})\n"
        "f = open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'new_handles.jsonl'), 'a')\n"
        "for _ in range(5000):\n"
        "    f.write(rec + '\\n')\n"
        "f.close()\n")
    assert res.new_handles == []
    # Every attempt counts toward max_new_handles, so the rest are never looked at.
    assert "256 record(s)" in (res.error or "") and "later records dropped" in res.error
    assert len(res.error) < 1000              # but the message stays small


def test_id_reuse_reporting_bounds_distinct_and_long_ids(tmp_path):
    sb, store = _sandbox(tmp_path)
    for i in range(10):
        store.put({"i": i}, source="parent", id=f"{'x' * 100}{i}")
    res = sb.run_code(
        "import json, os\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'e.txt'), 'w').write('x')\n"
        "f = open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'new_handles.jsonl'), 'a')\n"
        "for i in range(10):\n"
        "    f.write(json.dumps({'id': 'x' * 100 + str(i), 'kind': 'text',\n"
        "                        'file': 'e.txt', 'source': 's'}) + '\\n')\n"
        "f.close()\n")
    assert "10" in res.error
    assert len(res.error) < 1000


def test_session_create_carries_config_caps_into_sandbox(tmp_path):
    from sheath.config import SheathConfig
    from sheath.session import Session

    cfg = SheathConfig(root_dir=tmp_path / "s", max_emit_bytes=11, max_control_bytes=22,
                       max_new_handles=3, max_spill_bytes=44)
    lim = Session.create(cfg).sandbox.limits
    assert (lim.max_emit_bytes, lim.max_control_bytes, lim.max_new_handles,
            lim.max_spool_bytes) == (11, 22, 3, 44)


def test_container_sandbox_stores_limits(tmp_path):
    from sheath.sandbox_container import ContainerSandbox

    limits = ControlPlaneLimits(max_emit_bytes=5, max_control_bytes=6, max_new_handles=7)
    sb = ContainerSandbox(root=tmp_path, store=None, runtime="podman", limits=limits)
    assert sb.limits is limits


# --- the control channel must never raise out of run_python -------------------------------
# run_python is documented to return {stdout, stderr, result, error, exit_code, new_handles,
# killed_by}. Anything a hostile or merely broken child can do to a control file has to come
# back as that dict with an `error`, not as an exception unwinding through the tool layer.

def _assert_is_exec_result(res):
    for field in ("stdout", "stderr", "result", "error", "exit_code", "new_handles",
                  "killed_by"):
        assert hasattr(res, field), f"missing {field}"


def test_non_utf8_emit_payload_is_reported_not_raised(tmp_path):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code(
        "import os\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'emit.json'), 'wb').write(b'\\xff\\xfe\\x00bad')\n"
    )
    _assert_is_exec_result(res)
    assert res.result is None
    assert "malformed emit payload" in (res.error or "")


def test_non_utf8_new_handles_record_is_reported_not_raised(tmp_path):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code(
        "import os\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'new_handles.jsonl'), 'wb').write(b'\\xff\\xfe\\x00bad\\n')\n"
    )
    _assert_is_exec_result(res)
    assert res.new_handles == []


def test_non_utf8_bytes_do_not_hide_a_valid_new_handle_record(tmp_path):
    """errors='replace' must degrade the bad line only -- a good record still lands."""
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code(
        "import json, os\n"
        "open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'ok.txt'), 'w').write('fine')\n"
        "f = open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'new_handles.jsonl'), 'ab')\n"
        "f.write(b'\\xff\\xfe garbage\\n')\n"
        "f.write((json.dumps({'id': 'h9', 'kind': 'text', 'file': 'ok.txt',\n"
        "                     'source': 'run_python'}) + '\\n').encode())\n"
        "f.close()\n"
    )
    _assert_is_exec_result(res)
    assert res.new_handles == ["h9"]


def test_directory_at_the_emit_path_is_reported_not_raised(tmp_path):
    """A child that pre-creates a directory at a control path makes read_text raise
    IsADirectoryError, and would then make the finally-block unlink raise while unwinding."""
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code(
        "import os\n"
        "os.mkdir(os.path.join(os.environ['SHEATH_RUN_DIR'], 'emit.json'))\n"
    )
    _assert_is_exec_result(res)
    assert res.result is None
    assert "emit payload not a regular file" in (res.error or "")


def test_directory_at_the_new_handles_path_is_reported_not_raised(tmp_path):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code(
        "import os\n"
        "p = os.path.join(os.environ['SHEATH_RUN_DIR'], 'new_handles.jsonl')\n"
        "os.mkdir(p)\n"
    )
    _assert_is_exec_result(res)
    assert res.exit_code == 0, res.error
    assert res.new_handles == []
    assert "control file not a regular file" in (res.error or "")


def test_control_plane_limit_defaults_match_sheath_config(tmp_path):
    """ControlPlaneLimits duplicates SheathConfig's caps with only a docstring holding them
    together. Nothing but this test notices if one side is changed alone."""
    from sheath.config import SheathConfig

    cfg = SheathConfig()
    lim = ControlPlaneLimits()
    assert (lim.max_emit_bytes, lim.max_control_bytes, lim.max_new_handles,
            lim.max_spool_bytes) == (cfg.max_emit_bytes, cfg.max_control_bytes,
                                     cfg.max_new_handles, cfg.max_spill_bytes)


def test_helpers_are_in_scope_without_an_import(tmp_path):
    # The code bundle tells the model load(id) and save(id, obj) work inside run_python.
    sb, store = _sandbox(tmp_path)
    store.put([1, 2, 3], source="seed", id="h1")
    res = sb.run_code("d = load('h1'); save('h2', d[::-1]); emit(len(d))\n")
    assert res.error is None
    assert res.result == 3
    assert store.get("h2") == [3, 2, 1]


def test_publish_is_in_scope_only_when_enabled(tmp_path):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code("'publish' in globals()\n")
    assert res.result is False


def test_publish_is_in_scope_when_enabled(tmp_path):
    sb, _ = _sandbox(tmp_path)
    sb.publisher = lambda path, **kw: {"path": path}
    res = sb.run_code("'publish' in globals()\n")
    assert res.result is True


# --- save() and emit() keep every row of every type ----------------------------------------

_SAVE_ROUND_TRIPS = (
    "import pandas as pd\n"
    "save('series', pd.Series(range(100), name='n', index=[f'r{i}' for i in range(100)]))\n"
    "save('tuple', (1, 'two', 3.5))\n"
    "save('set', {3, 1, 2})\n"
    "save('mixed', pd.DataFrame({'a': [1, 'x', None], 'b': [1, 2, 3]}, index=[5, 6, 7]))\n"
)


def check_save_round_trips(sb, store):
    """Shared with the container tests."""
    import pandas as pd

    res = sb.run_code(_SAVE_ROUND_TRIPS)
    assert res.error is None, res.error
    assert res.new_handles == ["series", "tuple", "set", "mixed"]
    series = store.get("series")
    assert list(series["n"]) == list(range(100))
    assert list(series.index) == [f"r{i}" for i in range(100)]
    assert store.get("tuple") == [1, "two", 3.5]
    assert store.get("set") == [1, 2, 3]
    assert store.summary("tuple")["note"] == "stored as JSON from tuple"
    summary = store.summary("mixed")
    assert summary["kind"] == "json"
    assert "pd.DataFrame(**load(id))" in summary["note"]
    expected = pd.DataFrame({"a": [1, "x", None], "b": [1, 2, 3]}, index=[5, 6, 7])
    pd.testing.assert_frame_equal(pd.DataFrame(**store.get("mixed")), expected)
    # And the same through load(), in a later run.
    res = sb.run_code("import pandas as pd\n"
                      "[len(load('series')), load('tuple'), load('set'),\n"
                      " len(pd.DataFrame(**load('mixed')))]\n")
    assert res.result == [100, [1, "two", 3.5], [1, 2, 3], 3]


_HOSTILE_VALUES = {
    "cyclic": "v = []\nv.append(v)\n",
    "deep": "v = []\nfor _ in range(1_000_000):\n    v = [v]\n",
    "endless": "import itertools\nv = itertools.count()\n",
    "raises": ("class V:\n"
               "    def _no(self, *a, **k):\n        raise RuntimeError('no')\n"
               "    __str__ = __repr__ = __iter__ = __len__ = __bool__ = __eq__ = _no\n"
               "    __hash__ = __getattr__ = __reduce_ex__ = _no\n"
               "v = V()\n"),
    "exits": ("class V:\n"
              "    def __str__(self):\n        raise SystemExit(0)\n"
              "v = V()\n"),
}


def check_hostile_save(sb, store, name):
    """Shared with the container tests. The run ends in a handle or an error, and the
    sandbox still works."""
    res = sb.run_code(_HOSTILE_VALUES[name] + "save('bad', v)\n")
    assert res.new_handles == ["bad"] or res.error
    if res.new_handles:
        store.get("bad")
        assert "may be incomplete" in store.summary("bad")["note"]
    else:
        assert "save('bad')" in res.error and len(res.error) < 2000
    assert sb.run_code("1 + 1\n").result == 2


def test_save_round_trips(tmp_path):
    check_save_round_trips(*_sandbox(tmp_path))


@pytest.mark.parametrize("name", _HOSTILE_VALUES)
def test_hostile_save(tmp_path, name):
    check_hostile_save(*_sandbox(tmp_path), name)


def test_failed_save_can_be_caught_and_leaves_nothing_behind(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code(
        "import os\n"
        "class V:\n    def __str__(self):\n        raise RuntimeError('no')\n"
        "errors = []\n"
        "for bad in (V(), '\\ud800'):\n"
        "    try:\n        save('x', bad)\n"
        "    except ValueError as e:\n        errors.append(str(e))\n"
        "left = sorted(os.listdir(os.environ['SHEATH_RUN_DIR']))\n"
        "save('x', 'fine')\n"
        "emit([errors, left])\n")
    assert res.error is None, res.error
    errors, left = res.result
    assert errors == ["save('x'): str() raised RuntimeError",
                      "save('x'): the text is not valid Unicode"]
    assert left == ["registry.json"]
    assert store.get("x") == "fine"


def test_frame_parquet_rejects_leaves_no_partial_file(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code(
        "import os, pandas as pd\n"
        "save('dup', pd.DataFrame([[1, 2], [3, 4]], columns=['a', 'a']))\n"
        "sorted(os.listdir(os.environ['SHEATH_RUN_DIR']))\n")
    assert res.error is None, res.error
    assert res.result == ["new_handles.jsonl", "registry.json", "save_1.json"]
    assert store.get("dup") == {"columns": ["a", "a"], "index": [0, 1],
                                "data": [[1, 2], [3, 4]]}


def test_rebuild_note_comes_first_and_is_never_cut(tmp_path):
    import pandas as pd

    sb, store = _sandbox(tmp_path)
    res = sb.run_code(
        "import pandas as pd\n"
        "class ANameThatIsFarTooLongForANoteOfTwoHundredCharactersToHoldInFull:\n    pass\n"
        "cols = pd.MultiIndex.from_tuples([('a', 1), ('b', 2)], names=['x', 'y'])\n"
        "odd = ANameThatIsFarTooLongForANoteOfTwoHundredCharactersToHoldInFull()\n"
        "save('f', pd.DataFrame([[1, 2], ['q', odd]], columns=cols))\n"
        "save('s', pd.Series([1, 'a'], name='n'))\n")
    assert res.error is None, res.error
    note = store.summary("f")["note"]
    recipe = ("frame stored as JSON; rebuild: d=load(id); df=pd.DataFrame(d['data'],d['index'],"
              "pd.MultiIndex.from_tuples(d['columns'],names=d['column_names']))")
    assert note.startswith(recipe + "; stored as text") and len(note) == 200
    d = store.get("f")
    df = pd.DataFrame(d["data"], d["index"],
                      pd.MultiIndex.from_tuples(d["columns"], names=d["column_names"]))
    assert df[("a", 1)].tolist() == [1, "q"]
    assert store.summary("s")["note"].startswith(
        "frame stored as JSON; rebuild it with pd.DataFrame(**load(id))")


def test_saved_bytes_can_be_recovered(tmp_path):
    import base64

    sb, store = _sandbox(tmp_path)
    res = sb.run_code("save('b', bytes(range(256)))\n")
    assert res.error is None, res.error
    assert "base64.b64decode(load(id))" in store.summary("b")["note"]
    assert base64.b64decode(store.get("b")) == bytes(range(256))


def test_odd_save_source_does_not_lose_the_record(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code("save('a', [1], source={1, 2})\n"
                      "save('b', [1], source='x' * 9_000_000)\n")
    assert res.error is None, res.error
    assert res.new_handles == ["a", "b"]
    assert len(store.summary("b")["source"]) == 200


@pytest.mark.parametrize("value", [
    "{'a': [1, 2.5, None, True, 'é'], 'b': {'c': (1, 2)}, 'd': []}",
    "{1: 'a', 2: 'b'}",
    "{1: 'a', '1': 'b'}",
    "{True: 1, None: 2}",
    "[{'t': dt.datetime(2026, 1, 2, 3), 'd': dt.date(2026, 1, 2), 'x': decimal.Decimal('1.50')}]",
    "[pd.Timestamp('2026-01-02'), pd.NaT, pd.NA, np.int64(3), np.float32(0.5), np.bool_(True)]",
    "[np.datetime64('2026-01-02'), P(1, 2), Color.RED, {3, 1}, b'xy', 10 ** 5000]",
    "collections.defaultdict(list, a=[1])",
    "[collections.Counter('aab'), collections.OrderedDict(z=1)]",
    "nested(99)", "nested(100)", "nested(101)", "nested(102)", "nested(500)",
    "[shared, shared]",
    "[float('nan'), float('inf')]",
])
def test_quick_json_writer_agrees_with_the_converter(tmp_path, value):
    body = (
        "import collections, datetime as dt, decimal, enum, json\n"
        "import numpy as np, pandas as pd\n"
        "import _normalize, sheath_sandbox as h\n"
        "P = collections.namedtuple('P', 'x y')\n"
        "class Color(enum.Enum):\n    RED = 'red'\n"
        "shared = [1, 2]\n"
        "def nested(n):\n    v = 1\n    for _ in range(n):\n        v = [v]\n    return v\n"
        f"v = {value}\n"
        "n = _normalize.normalize(v)\n"
        "h.save('x', v)\n"
        "text = (h._RUN / 'save_1.json').read_text()\n"
        "rec = json.loads(h._NEW.read_text())\n"
        "assert text == json.dumps(n.value), (text, n.value)\n"
        "assert rec.get('note') == n.note, (rec, n.note)\n")
    proc, _, _ = _run_child(tmp_path, body)
    assert proc.returncode == 0, proc.stderr


def _saved_result(res):
    """The id emit() saved its value under, checked against the run's handles."""
    import re

    hid = res.result["handle"]
    assert re.fullmatch(r"result-[0-9a-f]{8}", hid) and res.new_handles == [hid]
    return hid


def test_large_frame_as_last_expression(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code("import pandas as pd\n"
                      "df = pd.DataFrame({'a': range(5000), 'b': 'x'})\ndf\n")
    assert res.error is None, res.error
    hid = _saved_result(res)
    assert res.result == {"handle": hid, "n_rows": 5000, "n_cols": 2}
    assert list(store.get(hid)["a"]) == list(range(5000))


def test_small_frame_as_last_expression(tmp_path):
    sb, _ = _sandbox(tmp_path)
    make = ("import pandas as pd\n"
            "df = pd.DataFrame({'region': ['EU', 'US', 'EU'], 'n': [1, 2, 3]})\n")
    assert sb.run_code(make + "df.head(2)\n").result == [
        {"region": "EU", "n": 1}, {"region": "US", "n": 2}]
    assert sb.run_code(make + "df.groupby('region').sum()\n").result == [
        {"region": "EU", "n": 4}, {"region": "US", "n": 2}]
    # A filtered frame keeps its labels, and a mixed frame its integers.
    assert sb.run_code(make + "df[df.n > 1].assign(f=0.5)\n").result == [
        {"index": 1, "region": "US", "n": 2, "f": 0.5},
        {"index": 2, "region": "EU", "n": 3, "f": 0.5}]
    assert sb.run_code(make + "df[df.n > 9]\n").result == []


@pytest.mark.parametrize("expr, expected", [
    ("pd.Series([1, 2], name='n')", [{"n": 1}, {"n": 2}]),
    ("pd.Series(['EU', 'EU']).value_counts()", [{"index": "EU", "count": 2}]),
    ("np.arange(3)", [0, 1, 2]),
    ("np.arange(4).reshape(2, 2)", [[0, 1], [2, 3]]),
    ("pd.DataFrame({'a': [1]}).columns", ["a"]),
    ("pd.DataFrame({'t': [pd.NaT, pd.Timestamp('2026-01-02')]})",
     [{"t": None}, {"t": "2026-01-02T00:00:00"}]),
    ("pd.DataFrame({'a': [1, 2]}, index=[False, True])",
     [{"index": False, "a": 1}, {"index": True, "a": 2}]),
    ("np.int64(3)", 3),
    ("(x * 2 for x in range(3))", [0, 2, 4]),
])
def test_small_values_are_emitted_as_data(tmp_path, expr, expected):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code(f"import numpy as np, pandas as pd\n{expr}\n")
    assert res.error is None, res.error
    assert res.result == expected and res.new_handles == []


@pytest.mark.parametrize("frame, shape", [
    ("pd.DataFrame([[1, 2]], columns=['a', 'a'])", (1, 2)),             # repeated name
    ("pd.DataFrame([[1, 2]], columns=[1, '1'])", (1, 2)),               # alike once in JSON
    ("pd.DataFrame({'k': [1]}, index=pd.Index(['r'], name='k'))", (1, 1)),  # reset_index fails
    ("pd.DataFrame({'a': ['x' * 9000]})", (1, 1)),                      # over 8,192 bytes
    ("pd.Series(range(5000), name='s')", (5000, 1)),
    ("np.zeros((3000, 3))", (3000, 3)),
])
def test_frames_that_are_not_records_are_saved(tmp_path, frame, shape):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code(f"import numpy as np, pandas as pd\n{frame}\n")
    assert res.error is None, res.error
    hid = _saved_result(res)
    assert (res.result["n_rows"], res.result["n_cols"]) == shape
    assert store.summary(hid)["bytes"] > 0


def test_emitting_a_frame_reads_an_iterator_in_it_once(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code("import pandas as pd\n"
                      "pd.DataFrame({'a': [[iter(range(5000))]]})\n")
    assert res.error is None, res.error
    assert store.get(_saved_result(res))["data"] == [[[list(range(5000))]]]


def test_emit_over_the_cap_is_saved(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code("emit(['x' * 100] * 20_000)\n")
    assert res.error is None, res.error
    hid = _saved_result(res)
    assert res.result == {"handle": hid}
    assert store.get(hid) == ["x" * 100] * 20_000
    res = sb.run_code("'é' * 2_000_000\n")
    assert store.get(_saved_result(res)) == "é" * 2_000_000


def test_emit_error_is_readable_and_catchable(tmp_path):
    sb, _ = _sandbox(tmp_path)
    bad = "class V:\n    def __str__(self):\n        raise RuntimeError('no')\n"
    res = sb.run_code(bad + "V()\n")
    assert res.result is None and "emit(): str() raised RuntimeError" in res.error
    res = sb.run_code(bad + "try:\n    emit(V())\nexcept ValueError as e:\n    emit(str(e))\n")
    assert res.result == "emit(): str() raised RuntimeError"


# --- notes and records are untrusted ---------------------------------------------------------

def _forge(records: str) -> str:
    return ("import json, os\n"
            "run = os.environ['SHEATH_RUN_DIR']\n"
            "f = open(os.path.join(run, 'new_handles.jsonl'), 'a')\n"
            "def rec(id, **extra):\n"
            "    open(os.path.join(run, id + '.txt'), 'w').write('data')\n"
            "    f.write(json.dumps({'id': id, 'kind': 'text', 'file': id + '.txt',\n"
            "                        'source': 's', **extra}) + '\\n')\n"
            f"{records}f.close()\n")


def test_forged_note_is_bounded(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code(_forge("rec('long', note='n' * 10_000)\n"
                             "rec('number', note=7)\n"
                             "rec('nested', note={'a': ['b']})\n"
                             "rec('null', note=None)\n"
                             "rec('digest', digest='0' * 64, bytes=1, preview='forged')\n"))
    assert res.error is None, res.error
    assert store.summary("long")["note"] == "n" * 200
    for hid in ("number", "nested", "null", "digest"):
        assert "note" not in store.summary(hid)
    assert store.summary("digest")["preview"] == "data" and store.get("digest") == "data"


def test_record_that_json_cannot_parse_is_rejected_not_raised(tmp_path):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code(_forge("f.write('[' * 200_000 + '\\n')\n"
                             "f.write('9' * 5_000 + '\\n')\n"
                             "rec('ok')\n"))
    assert res.new_handles == ["ok"]
    assert "2 handle record(s) rejected" in res.error


def test_publish_request_that_json_cannot_parse_is_skipped(tmp_path):
    sb, _ = _sandbox(tmp_path)
    sb.publisher = lambda path, **kw: {"path": path}
    res = sb.run_code(
        "import os\n"
        "f = open(os.path.join(os.environ['SHEATH_RUN_DIR'], 'publish.jsonl'), 'w')\n"
        "f.write('[' * 200_000 + '\\n' + '9' * 5_000 + '\\n' + '{\"path\": \"a\"}\\n')\n"
        "f.close()\n")
    assert res.published == [{"path": "a"}]


@pytest.mark.parametrize("cell", ["cyclic", "deep"])
@pytest.mark.parametrize("wrap", ["{'a': [v]}", "{'a': [{'k': (v,)}, None]}",
                                  "{'a': [np.array([v, None], dtype=object)]}"])
def test_frame_with_an_endless_cell_does_not_crash_the_run(tmp_path, cell, wrap):
    # pyarrow follows nested cells without a limit, and overflows the C stack.
    sb, store = _sandbox(tmp_path)
    res = sb.run_code("import numpy as np, pandas as pd\n" + _HOSTILE_VALUES[cell]
                      + f"save('f', pd.DataFrame({wrap}))\n")
    assert res.error is None, res.error
    assert res.new_handles == ["f"]
    assert "may be incomplete" in store.summary("f")["note"]


def test_nested_cells_are_still_stored_as_parquet(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code("import pandas as pd\n"
                      "save('f', pd.DataFrame({'a': [[1, 2], [3]], 'b': [{'k': [1]}] * 2}))\n")
    assert res.error is None, res.error
    assert store.summary("f")["kind"] == "dataframe"
    assert [list(x) for x in store.get("f")["a"]] == [[1, 2], [3]]


def test_a_crash_without_output_is_reported(tmp_path):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code("import os\nos.kill(os.getpid(), 9)\n")
    assert res.error == "sheath: the script crashed or was killed (exit code -9)"


@pytest.mark.parametrize("ends", ["sys.exit(1)", "os._exit(1)"])
def test_a_failure_without_a_message_is_reported(tmp_path, ends):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code(f"import os, sys\nprint('partial', flush=True)\n{ends}\n")
    assert res.error == "sheath: the script failed with exit code 1 and no error message"
    assert (res.exit_code, res.stdout, res.killed_by) == (1, "partial\n", None)


def test_a_failures_own_message_is_kept_as_it_is(tmp_path):
    sb, _ = _sandbox(tmp_path)
    assert sb.run_code("import sys\nsys.exit('no such column')\n").error == "no such column"


@pytest.mark.parametrize("late", ["stdout", "stderr"])
def test_a_failure_whose_output_was_not_read_in_time_says_so(tmp_path, monkeypatch, late):
    import threading

    from sheath import procio

    real, go, bufs = procio._drain, threading.Event(), []

    class Buffer(procio._HeadTail):
        def __init__(self, *args):
            super().__init__(*args)
            bufs.append(self)                # stdout's, then stderr's

    def drain(stream, buf):
        if buf is bufs[late == "stderr"]:
            go.wait(20)
        real(stream, buf)

    monkeypatch.setattr(procio, "_HeadTail", Buffer)
    monkeypatch.setattr(procio, "_drain", drain)
    monkeypatch.setattr(procio, "_JOIN_TIMEOUT_S", 0.2)
    sb, _ = _sandbox(tmp_path)
    try:
        res = sb.run_code(f"import sys\nprint('lost', file=sys.{late}, flush=True)\n"
                          "sys.exit(3)\n")
    finally:
        go.set()
    assert res.error == ("sheath: the script failed with exit code 3 and no error message; "
                         f"its {late} could not be read in full")


def test_text_loads_exactly_as_saved(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code("save('t', 'a\\r\\nb\\rc\\n')\n")
    assert res.error is None, res.error
    assert store.get("t") == "a\r\nb\rc\n"
    assert sb.run_code("load('t')\n").result == "a\r\nb\rc\n"


def test_handle_id_with_a_trailing_newline_is_refused(tmp_path):
    sb, store = _sandbox(tmp_path)
    assert "invalid handle id" in sb.run_code("save('a\\n', 1)\n").error
    res = sb.run_code(_forge("rec('a\\n')\n"))
    assert res.new_handles == [] and "1 handle record(s) rejected" in res.error


@pytest.mark.parametrize("value", ["index", "shared", "view"])
def test_other_frames_pyarrow_cannot_follow_end_cleanly(tmp_path, value):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code(
        "import pandas as pd\n"
        "v = []\nv.append(v)\n"
        "s = [1]\nfor _ in range(60):\n    s = [s, s]\n"
        "d = {}\nd['a'] = d.values()\n"
        "frames = {'index': lambda: pd.DataFrame({'a': [1]}, index=pd.Index([v], dtype=object)),\n"
        "          'shared': lambda: pd.DataFrame({'a': [s]}),\n"
        "          'view': lambda: pd.DataFrame({'a': [[d.values()]]})}\n"
        f"save('f', frames[{value!r}]())\n")
    if value == "shared":
        assert "save('f'): value is larger than" in res.error
    else:
        assert res.error is None and res.new_handles == ["f"]


# --- the control file stays usable, and costs the host a bounded amount of work -------------

def test_failed_record_write_does_not_lose_the_next_save(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code(
        "import os, resource\n"
        "import sheath_sandbox as h\n"
        "save('a', [1])\n"
        "soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)\n"
        # Like a disk that fills up part of the way through the record.
        "resource.setrlimit(resource.RLIMIT_FSIZE, (h._NEW.stat().st_size + 20, hard))\n"
        "try:\n    save('b', 'x')\n"
        "except OSError as e:\n    failed = type(e).__name__\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))\n"
        "left = sorted(os.listdir(h._RUN))\n"
        "save('b', 'y')\n"
        "emit([failed, left])\n")
    assert res.error is None, res.error
    assert res.result == ["OSError", ["new_handles.jsonl", "registry.json", "save_1.json"]]
    assert res.new_handles == ["a", "b"] and store.get("b") == "y"


def test_record_after_an_unfinished_line_is_kept(tmp_path):
    # A process killed while writing leaves a fragment without a newline.
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code("import sheath_sandbox as h\n"
                      "h._NEW.write_text('{\"id\": \"lost')\n"
                      "save('a', 1)\n")
    assert res.new_handles == ["a"] and "1 handle record(s) rejected" in res.error


def test_every_attempted_record_counts_toward_the_cap(tmp_path):
    sb, store = _tiny_limits_sandbox(tmp_path, max_control_bytes=1024 * 1024)
    res = sb.run_code(_forge("for i in range(3):\n    f.write('{\"id\": \"bad\"}\\n')\nrec('ok')\n"))
    assert res.new_handles == []
    assert "2 handle record(s) rejected" in res.error
    assert "too many new handles (cap 2); later records dropped" in res.error


def test_ingesting_stops_when_its_time_is_up(tmp_path, monkeypatch):
    from sheath import sandbox

    sb, store = _sandbox(tmp_path)
    adopt, clock = store.adopt_file, [0.0]
    monkeypatch.setattr(sandbox.time, "monotonic", lambda: clock[0])

    def slow(**kwargs):
        clock[0] += 20
        return adopt(**kwargs)

    monkeypatch.setattr(store, "adopt_file", slow)
    res = sb.run_code(_forge("for i in range(5):\n    rec(f'r{i}')\n"))
    assert res.new_handles == ["r0", "r1"]
    assert "more than 30 s" in res.error and "later records dropped" in res.error


def test_rejected_records_are_named_with_a_reason(tmp_path):
    sb, _ = _sandbox(tmp_path)
    res = sb.run_code(_forge(
        "rec('fine')\n"
        "rec('bad-kind', kind='exe')\n"
        "rec('gone', file='nothing')\n"
        "rec('no-table', kind='dataframe')\n"
        "f.write(json.dumps({'id': 'x\\n\\x1b[31m' + 'y' * 5000, 'kind': 'text', 'file': 'a'}) + '\\n')\n"
        "f.write(json.dumps({'id': 'no-file', 'kind': 'text'}) + '\\n')\n"
        "f.write(json.dumps({'id': 'sixth', 'kind': 'text'}) + '\\n')\n"))
    assert res.new_handles == ["fine"]
    error = res.error
    assert error.startswith("sheath: 6 handle record(s) rejected")
    assert "bad-kind (unknown handle kind: 'exe')" in error
    assert "gone (handle payload is missing)" in error
    assert "no-table (unreadable dataframe handle payload: ArrowInvalid: " in error
    assert "no-file (the record has no 'file')" in error
    assert "sixth" not in error and error.endswith("...")
    assert str(tmp_path) not in error and "\n" not in error and "\x1b" not in error
    assert len(error) < 1500


@pytest.mark.parametrize("last", ["save('w', df)", "df"])
def test_wide_frame_is_saved_as_json_not_lost(tmp_path, last):
    # Its Parquet footer would be over 16 MiB, which the host refuses.
    sb, store = _sandbox(tmp_path)
    res = sb.run_code(
        "import numpy as np, pandas as pd\n"
        "df = pd.DataFrame(np.arange(120_000.0).reshape(3, 40_000),\n"
        "                  columns=[f'gene_{i:06d}' for i in range(40_000)])\n" + last + "\n")
    assert res.error is None, res.error
    (hid,) = res.new_handles
    if last == "df":
        assert res.result == {"handle": hid, "n_rows": 3, "n_cols": 40_000}
    assert store.summary(hid)["kind"] == "json"
    assert "pd.DataFrame(**load(id))" in store.summary(hid)["note"]
    assert store.get(hid)["data"][2][-1] == 119_999.0


def test_many_files_that_are_slow_to_check_cannot_stall_the_host(tmp_path, monkeypatch):
    import time

    from sheath import sandbox

    monkeypatch.setattr(sandbox, "_MAX_INGEST_S", 1.0)
    sb, store = _sandbox(tmp_path)

    def slow(*args, **kwargs):              # as for a file that crashes the reader process
        time.sleep(0.2)
        raise ValueError("crashed")

    monkeypatch.setattr(store, "_describe", slow)
    code = _forge("for i in range(2000):\n"
                  "    open(run + f'/f{i}', 'w').close()\n"
                  "    f.write(json.dumps({'id': f'x{i}', 'kind': 'dataframe', 'file': f'f{i}'})"
                  " + '\\n')\n")
    start = time.monotonic()
    res = sb.run_code(code)
    assert time.monotonic() - start < 20        # all 256 of them would take 50 s
    assert res.new_handles == [] and "took more than 1 s; later records dropped" in res.error


# --- the full output of a script, in a handle ------------------------------------------------

_LINES = "".join(f"line {i:06d} é\n" for i in range(5000))
_PRINT_LINES = "for i in range(5000):\n    print(f'line {{i:06d}} é', file=sys.{stream})\n"


def _scratch(sb):
    return list((sb.root / ".sheath" / "tmp").iterdir())


def check_long_output(sb, store, stream, ending):
    """Shared with the container tests."""
    end = {"ok": "", "fails": "raise SystemExit(3)\n",
           "times out": "sys.stdout.flush()\nimport time\ntime.sleep(60)\n"}[ending]
    res = sb.run_code("import sys\n" + _PRINT_LINES.format(stream=stream) + end)
    text = getattr(res, stream)
    assert text.startswith("line 000000") and "bytes of output omitted" in text
    assert text.endswith(f"\n[sheath: full {stream} saved as h1]")
    assert len(text.encode()) < sb.config.max_output_bytes + 200
    assert res.new_handles == ["h1"] and store.get("h1") == _LINES
    summary = store.summary("h1")
    assert (summary["kind"], summary["source"]) == ("text", f"run_python:{stream}")
    assert _scratch(sb) == []
    if ending == "ok":
        assert res.error is None and res.exit_code == 0
        assert res.result == (text if stream == "stdout" else None)
    elif ending == "fails":
        assert res.exit_code == 3 and res.result is None
        assert res.error == (text if stream == "stderr" else
                             "sheath: the script failed with exit code 3 and no error message")
    else:
        assert res.killed_by == "timeout" and "sheath: killed (timeout)" in res.stderr
    # The script can read it back, whole.
    if ending != "times out":
        res = sb.run_code("t = load('h1')\n[len(t.splitlines()), t.splitlines()[-1]]\n")
        assert res.result == [5000, "line 004999 é"]


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize("ending", ["ok", "fails", "times out"])
def test_long_stdout_becomes_a_handle(tmp_path, stream, ending):
    store = HandleStore(tmp_path)
    cfg = SandboxConfig(timeout_s=3 if ending == "times out" else 30)
    check_long_output(LocalSubprocessSandbox(root=tmp_path, store=store, config=cfg), store,
                      stream, ending)


def test_both_long_streams_get_a_handle_each_after_the_scripts_own(tmp_path):
    # The script picked "h1" itself, not knowing that the host would need an id too.
    sb, store = _sandbox(tmp_path)
    res = sb.run_code("import sys\nsave('h1', [1])\nemit(7)\n"
                      "print('o' * 20_000)\nprint('e' * 20_000, file=sys.stderr)\n")
    assert res.error is None and res.result == 7
    assert res.new_handles == ["h1", "h2", "h3"]
    assert store.get("h1") == [1]
    assert store.get("h2") == "o" * 20_000 + "\n" and store.get("h3") == "e" * 20_000 + "\n"
    assert res.stdout.endswith("[sheath: full stdout saved as h2]")
    assert res.stderr.endswith("[sheath: full stderr saved as h3]")


def test_output_handles_do_not_count_toward_the_record_limit(tmp_path):
    sb, _ = _tiny_limits_sandbox(tmp_path)
    res = sb.run_code("save('a', 1)\nsave('b', 2)\nprint('x' * 20_000)\n")
    assert res.error is None and res.new_handles == ["a", "b", "h1"]


def test_short_output_has_no_handle_and_no_added_line(tmp_path):
    sb, store = _sandbox(tmp_path)
    res = sb.run_code("print('x' * 9_999)\n")
    assert res.stdout == "x" * 9_999 + "\n" and res.result == "x" * 9_999
    assert res.new_handles == [] and store.manifest() == {} and _scratch(sb) == []


def test_output_over_the_spool_cap_says_how_much_was_saved(tmp_path):
    sb, store = _tiny_limits_sandbox(tmp_path, max_spool_bytes=20_000)
    res = sb.run_code("print('é' * 5_000_000)\n")
    assert res.exit_code == 0
    assert res.stdout.endswith("\n[sheath: first 20000 bytes of stdout saved as h1]")
    assert store.get("h1") == "é" * 10_000
    assert "only the first 20000 bytes" in store.summary("h1")["note"]


def test_run_python_does_not_spill_the_stdout_fallback(tmp_path):
    from sheath import Session, SheathConfig
    from sheath.tools.code import run_python

    sess = Session.create(SheathConfig(root_dir=tmp_path / "r"))
    out = run_python(sess, code="print('x' * 50_000)\n")
    assert out["result"] == out["stdout"] and out["new_handles"] == ["h1"]
    assert list(sess.handles) == ["h1"]


@pytest.mark.parametrize("step", ["_describe", "_save_manifest", "adopt_output"])
def test_output_that_cannot_be_stored_does_not_fail_the_run(tmp_path, monkeypatch, step):
    sb, store = _sandbox(tmp_path)

    def full_disk(*a, **k):
        raise OSError(28, f"No space left on device: {tmp_path}")

    with monkeypatch.context() as m:
        m.setattr(store, step, full_disk)
        res = sb.run_code("print('x' * 20_000)\n")
    assert res.exit_code == 0 and res.error is None and res.new_handles == []
    assert res.stdout.startswith("x" * 5000) and "bytes of output omitted" in res.stdout
    assert res.stdout.endswith("\n[sheath: the full stdout could not be saved]")
    assert _scratch(sb) == [] and list((tmp_path / "handles").iterdir()) == []
    assert sb.run_code("print('x' * 20_000)\n").new_handles == ["h1"]      # no id was used up


def test_scratch_space_that_cannot_be_used_does_not_fail_the_run(tmp_path):
    sb, _ = _sandbox(tmp_path)
    scratch = tmp_path / ".sheath" / "tmp"
    scratch.chmod(0o500)
    try:
        res = sb.run_code("print('x' * 20_000)\n")
    finally:
        scratch.chmod(0o755)
    assert res.exit_code == 0 and res.new_handles == []
    assert res.stdout.endswith("[sheath: the full stdout could not be saved]")


@pytest.mark.parametrize("step", ["_read_emit", "_ingest_new_handles", "_process_publications"])
def test_no_spool_is_left_when_reading_the_results_raises(tmp_path, monkeypatch, step):
    sb, _ = _sandbox(tmp_path)

    def broken(*a, **k):
        assert _scratch(sb) or step == "_process_publications"
        raise RuntimeError("broken")

    monkeypatch.setattr(sb, step, broken)
    with pytest.raises(RuntimeError, match="broken"):
        sb.run_code("print('x' * 20_000)\n")
    assert _scratch(sb) == []


def test_adopting_output_never_replaces_another_file(tmp_path):
    # A file under the next id with no record: left by a crash, or by local-tier code.
    store = HandleStore(tmp_path)
    (tmp_path / "handles" / "h1.txt").write_text("someone else's")
    (tmp_path / "handles" / "h2.txt").mkdir()
    src = tmp_path / ".sheath" / "tmp" / "o.txt"
    src.write_text("output\r\n", newline="")
    handle = store.adopt_output(src, "run_python:stdout")
    assert (handle.id, handle.kind, handle.path) == ("h3", "text", "handles/h3.txt")
    assert store.get("h3") == "output\r\n" and not src.exists()
    assert (tmp_path / "handles" / "h1.txt").read_text() == "someone else's"
    assert store.put("next", source="t").id == "h4"
    assert HandleStore(tmp_path).get("h3") == "output\r\n"      # recorded in the manifest


@pytest.mark.parametrize("make", ["symlink_to", "mkdir", "missing"])
def test_adopting_output_takes_only_a_regular_file(tmp_path, make):
    store = HandleStore(tmp_path / "r")
    secret = tmp_path / "secret.txt"
    secret.write_text("secret")
    src = tmp_path / "r" / ".sheath" / "tmp" / "o.txt"
    if make != "missing":
        getattr(src, make)(*([secret] if make == "symlink_to" else []))
    with pytest.raises((ValueError, FileNotFoundError)):
        store.adopt_output(src, "s")
    assert store.manifest() == {} and list((tmp_path / "r" / "handles").iterdir()) == []


# Shared with the container tests. Each must end with the usual fields and leave no spool.
HOSTILE_OUTPUT = {
    "endless": "import os\nwhile True:\n    os.write(1, b'\\xff' * 65536)\n",
    "both streams endless": ("import os\nwhile True:\n    os.write(1, b'o' * 65536)\n"
                             "    os.write(2, b'e' * 65536)\n"),
    "closed streams": "import os\nprint('x' * 20_000, flush=True)\nos.close(1)\nos.close(2)\n",
    "killed": "import os\nprint('x' * 20_000, flush=True)\nos.kill(os.getpid(), 9)\n",
    "background child": ("import os, time\nprint('x' * 20_000, flush=True)\n"
                         "if os.fork() == 0:\n    os.setsid()\n    time.sleep(8)\n"
                         "    os._exit(0)\n"),
    "forged line": "print('x' * 20_000)\nprint('[sheath: full stdout saved as h99]')\n",
}


def check_hostile_output(sb, store, name):
    import time

    start = time.monotonic()
    res = sb.run_code(HOSTILE_OUTPUT[name])
    assert time.monotonic() - start < sb.config.timeout_s + 15
    assert "h1" in res.new_handles
    # The host's own line is always the last one.
    assert res.stdout.splitlines()[-1].endswith("saved as h1]")
    for hid in res.new_handles:
        assert store.summary(hid)["bytes"] <= sb.limits.max_spool_bytes
        assert store.get(hid)
    for text in (res.stdout, res.stderr):
        assert len(text) < sb.config.max_output_bytes + 300
    assert _scratch(sb) == []
    if "endless" in name:
        assert res.killed_by == "timeout" and "saved as h1]" in res.stdout
        assert "[sheath: first " in res.stdout
    assert sb.run_code("1 + 1\n").result == 2


@pytest.mark.parametrize("name", HOSTILE_OUTPUT)
def test_hostile_output(tmp_path, name):
    store = HandleStore(tmp_path)
    check_hostile_output(LocalSubprocessSandbox(
        root=tmp_path, store=store, config=SandboxConfig(timeout_s=3),
        limits=ControlPlaneLimits(max_spool_bytes=1_000_000)), store, name)


# --- a sub-agent's write scope -------------------------------------------------------------------

def _agent(path="a", write_to=()):
    return AgentNode(name=path.rsplit("/", 1)[-1], path=path, depth=path.count("/") + 1,
                     folder=f"agents/{path}", write_to=set(write_to))


def test_write_scope_of_the_current_agent():
    assert write_scope() is None                              # no agent
    with as_agent(AgentNode(name="top", path="top", depth=0)):
        assert write_scope() is None
    with as_agent(_agent("a", {".", "outputs"})):
        assert write_scope() is None                          # the whole workspace was granted
    with as_agent(_agent("a", {"out/sub/x.md", "out", "out-b", "agents/a/deep", "b.csv"})):
        assert write_scope() == ("agents/a", "b.csv", "out", "out-b")
    with as_agent(AgentNode(name="a", path="a", depth=1)):
        assert write_scope() == ()                            # nowhere, which is not anywhere


@pytest.fixture
def ws(tmp_path):
    root = tmp_path.resolve() / "root"
    root.mkdir()
    workspace.ensure_layout(root)
    return root


def _tree(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                  if p.relative_to(root).parts[0] not in workspace.PROTECTED_DIRS)


def test_prepare_writable_makes_what_is_missing_and_removes_what_stays_empty(ws):
    scope = ("agents/a", "new/deep/r.csv", "plain")
    with workspace.prepare_writable(ws, scope, own="agents/a") as paths:
        assert paths == scope
        assert (ws / "agents/a").is_dir() and (ws / "plain").is_dir()
        assert (ws / "new/deep/r.csv").is_file()
    assert _tree(ws) == ["agents", "agents/a"]                # the agent's own folder stays


def test_prepare_writable_keeps_what_was_written_or_was_there(ws):
    (ws / "empty").mkdir()
    (ws / "empty.csv").touch()
    with workspace.prepare_writable(ws, ("empty", "empty.csv", "n/r.csv", "n/d")):
        (ws / "n/r.csv").write_text("x")
    assert _tree(ws) == ["empty", "empty.csv", "n", "n/r.csv"]


def test_prepare_writable_cleans_up_when_the_run_raises(ws):
    with pytest.raises(RuntimeError):
        with workspace.prepare_writable(ws, ("n/r.csv",)):
            raise RuntimeError
    assert _tree(ws) == []


@pytest.mark.parametrize("bad", ["a:b", "a,b", "a'b", 'a"b', "a\\b", "a\nb", "a\x7fb", "a\x85b", "a\ud800b",
                                 "../up", "/etc", "a//b", "a/./b", "", "."])
def test_prepare_writable_refuses_a_path_it_cannot_mount_safely(ws, bad):
    with pytest.raises(ValueError):
        with workspace.prepare_writable(ws, ("first", bad)):
            pytest.fail("the run started")
    assert _tree(ws) == []


@pytest.mark.parametrize("rel", ["link", "link/x.csv", "d/link", "d/link/deep/x.csv"])
@pytest.mark.parametrize("inside", [True, False])
def test_prepare_writable_refuses_a_link_in_any_part(ws, rel, inside):
    target = ws / "real" if inside else ws.parent / "host"
    target.mkdir()
    (ws / "d").mkdir()
    (ws / rel[:rel.index("link") + 4]).symlink_to(target)
    with pytest.raises(ValueError, match="link"):
        with workspace.prepare_writable(ws, ("first", rel)):
            pytest.fail("the run started")
    assert list(target.iterdir()) == [] and not (ws / "first").exists()


def test_prepare_writable_refuses_a_dangling_link(ws):
    (ws / "r.csv").symlink_to(ws.parent / "made.csv")
    with pytest.raises(ValueError, match="link"):
        with workspace.prepare_writable(ws, ("r.csv",)):
            pytest.fail("the run started")
    assert not (ws.parent / "made.csv").exists()


def test_prepare_writable_refuses_what_is_neither_file_nor_folder(ws):
    os.mkfifo(ws / "pipe")
    (ws / "file").touch()
    for bad in ("pipe", "pipe/x", "file/x"):
        with pytest.raises(ValueError, match="neither|not a folder"):
            with workspace.prepare_writable(ws, (bad,)):
                pytest.fail("the run started")


def test_prepare_writable_leaves_out_protected_folders(ws):
    (ws / "handles/h1.json").write_text("{}")
    os.link(ws / "handles/h1.json", ws / "alias.json")        # the same file, another name
    scope = ("alias.json", "handles", "inputs/new/x.csv", "ok", ".sheath/runs")
    with workspace.prepare_writable(ws, scope) as paths:
        assert paths == ("ok",)
    assert not (ws / "inputs/new").exists()


def test_prepare_writable_cleanup_follows_no_link(ws):
    host = ws.parent / "host"
    (host / "d").mkdir(parents=True)
    (host / "r.csv").touch()
    with workspace.prepare_writable(ws, ("n/r.csv", "n/d")):
        os.rename(ws / "n", ws / "moved")                     # as a script left running might
        (ws / "n").symlink_to(host)
    assert (host / "d").is_dir() and (host / "r.csv").exists()


class _Recorder(_OrchestratedSandbox):
    """A sandbox that confines, and records what each run may write."""

    def _launch(self, ctx):
        self.seen = ctx.writable
        self.locked = self.lock._is_owned()
        self.there = [(self.root / p).exists() for p in ctx.writable or ()]
        return _LaunchResult("", "", 0)


def test_a_run_gets_the_write_scope_of_its_agent(tmp_path):
    sb = _Recorder(tmp_path, HandleStore(tmp_path))
    sb.run_code("1")
    assert sb.seen is None
    with as_agent(_agent("a", {"outputs/r.csv"})):
        sb.run_code("1")
    assert sb.seen == ("agents/a", "outputs/r.csv") and all(sb.there) and sb.locked
    assert (tmp_path / "agents/a").is_dir() and not (tmp_path / "outputs").exists()
    with as_agent(_agent("b")):
        sb.run_code("1")
    assert sb.seen == ("agents/b",)


def test_a_scope_that_cannot_be_mounted_starts_nothing(tmp_path):
    sb = _Recorder(tmp_path, HandleStore(tmp_path))
    (tmp_path / "agents").symlink_to(tmp_path)
    with as_agent(_agent("a")), pytest.raises(ValueError, match="agents"):
        sb.run_code("1")
    assert not hasattr(sb, "seen")
    assert list((tmp_path / ".sheath/runs").iterdir()) == []


def test_a_subagents_run_python_call_is_scoped(tmp_path):
    """Through the real agent loop: the scope survives the thread the tool runs in."""
    from sheath.testing import text, tool_call
    from tests.test_spawn import spawn
    from tests.test_spawn_nesting import Queue, run_tree
    from tests.test_subagents import results, wait
    import sheath.sandbox

    seen = []

    def launch(self, ctx):
        seen.append(ctx.writable)
        return _LaunchResult("", "", 0)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sheath.sandbox.LocalSubprocessSandbox, "_launch", launch)
        mp.setattr(sheath.sandbox.LocalSubprocessSandbox, "confines_writes", True)
        code = {"code": "1"}
        script = [tool_call("run_python", code, "p1"), spawn("a", 1, write_to=["out"],
                                                             bundles=["code"]),
                  wait([1], 1), results(1, 1), tool_call("run_python", code, "p2"), text("done")]
        run_tree(tmp_path, script, Queue([tool_call("run_python", code, "p3"), text("ok")]),
                 bundles=("files", "code"))
    assert seen == [None, ("agents/a", "out"), None]


def test_local_sandbox_ignores_the_write_scope(tmp_path):
    sb = LocalSubprocessSandbox(tmp_path, HandleStore(tmp_path))
    with as_agent(_agent("a", {"odd:name", "outputs/r.csv"})):
        res = sb.run_code("open('x.txt', 'w').write('x')\n1")
    assert res.error is None and (tmp_path / "x.txt").exists()
    assert not (tmp_path / "outputs").exists()
