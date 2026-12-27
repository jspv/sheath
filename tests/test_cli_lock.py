"""``sheath lock`` (and --check, --static, --diff, --probe), ``lock_profile``,
``check_profile``, ``probe_models``, and the static lock check inside ``sheath validate``.

No test reaches the network: the full capture answers with recording clients, and the probe
tests build their clients through a ``provider = "factory"`` profile whose factory is a stub."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

import profile_helpers
from profile_helpers import write_profile
from sheath import check_profile, load_profile, lock_profile
from sheath.cli import run_cli
from sheath.lock import LOCK_FILE, LockError, read_lock
from sheath.lock_capture import probe_models

BASE = """\
format = 1
[agent]
name = "t"
[model]
name = "m1"
"""

PROGRESS_SERVER = Path(__file__).parent / "fixtures" / "mcp_progress_server.py"
SERVER_COPY = PROGRESS_SERVER.read_text(encoding="utf-8")
# The server is started from a path inside the profile folder, so a test can make it
# unreachable without touching sheath.toml (whose MCP declaration is locked config).
LOCAL_SERVER = f"""\
[mcp.progress]
command = {str(sys.executable)!r}
args = ["servers/progress.py"]
"""


def _break_server(d: Path) -> Path:
    """Make the profile's server exit at once (unreachable, sheath.toml unchanged); return the
    marker file it writes each time it is started."""
    marker = d.parent / "server-started"
    (d / "servers/progress.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n"
        "raise SystemExit(1)\n")
    return marker


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Run from an empty folder (no ./.env), with no search key and a fresh probe count."""
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    profile_helpers.PROBE_CALLS.clear()
    profile_helpers.PROBE_BUILDS.clear()


def _profile(tmp_path, extra: str = "", files: dict[str, str] | None = None) -> Path:
    return write_profile(tmp_path, BASE + extra, files)


def _with_server(tmp_path, monkeypatch) -> Path:
    d = _profile(tmp_path, LOCAL_SERVER, {"servers/progress.py": SERVER_COPY})
    monkeypatch.chdir(d)   # the server's path is relative to the profile folder
    return d


def _lock(d: Path, *flags: str) -> int:
    return run_cli(["lock", str(d), *flags])


# --- sheath lock / --check ------------------------------------------------------------------

def test_lock_writes_and_check_is_clean(tmp_path, capsys):
    d = _profile(tmp_path, files={"instructions.md": "Domain rules.\n"})
    assert _lock(d) == 0
    out = capsys.readouterr().out
    assert (d / LOCK_FILE).is_file()
    assert f"wrote {d}/{LOCK_FILE}" in out
    assert read_lock(d).capture == "full"
    assert _lock(d, "--check") == 0
    out = capsys.readouterr().out
    assert "differs" not in out and "To accept" not in out
    assert not any(line.startswith("  ") for line in out.splitlines())
    assert "ok:" in out


def test_lock_is_byte_stable(tmp_path):
    d = _profile(tmp_path, files={"instructions.md": "Domain rules.\n",
                                  "agents/checker.toml": 'description = "Checks."\n'})
    assert _lock(d) == 0
    first = (d / LOCK_FILE).read_bytes()
    assert _lock(d) == 0
    assert (d / LOCK_FILE).read_bytes() == first


def test_check_detects_drift(tmp_path, capsys):
    d = _profile(tmp_path, files={"instructions.md": "Domain rules.\n"})
    assert _lock(d) == 0
    locked = (d / LOCK_FILE).read_bytes()
    (d / "instructions.md").write_text("Other rules.\n")
    capsys.readouterr()
    assert _lock(d, "--check") == 1
    out = capsys.readouterr().out
    assert f"sheath: this run differs from {d}/{LOCK_FILE}" in out
    assert "  ~ prompt: " in out
    assert f"To accept these changes: sheath lock {d}" in out
    assert (d / LOCK_FILE).read_bytes() == locked   # --check writes nothing


def test_relock_reports_against_the_previous_lock(tmp_path, capsys):
    d = _profile(tmp_path, files={"instructions.md": "Domain rules.\n"})
    assert _lock(d) == 0
    (d / "instructions.md").write_text("Other rules.\n")
    capsys.readouterr()
    assert _lock(d) == 0
    out = capsys.readouterr().out
    assert f"wrote {d}/{LOCK_FILE}" in out
    assert "changes from the previous lock:\n  ~ prompt: " in out
    assert "differs" not in out and "To accept" not in out and "--diff" not in out
    assert _lock(d, "--check") == 0
    capsys.readouterr()
    assert _lock(d) == 0                 # nothing changed: no header
    assert "changes from" not in capsys.readouterr().out


def test_check_static(tmp_path, monkeypatch, capfd):
    d = _with_server(tmp_path, monkeypatch)
    assert _lock(d) == 0
    _break_server(d)   # unreachable; config unchanged
    capfd.readouterr()
    assert _lock(d, "--check", "--static") == 0
    assert "not checked" not in capfd.readouterr().out


def test_check_static_sees_static_drift(tmp_path, capsys):
    d = _profile(tmp_path)
    assert _lock(d) == 0
    with (d / "sheath.toml").open("a") as f:
        f.write("[sandbox]\nnetwork = true\n")
    capsys.readouterr()
    assert _lock(d, "--check", "--static") == 1
    assert "  ! security: sandbox.network false -> true" in capsys.readouterr().out


def test_check_unreachable_mcp(tmp_path, monkeypatch, capfd):
    d = _with_server(tmp_path, monkeypatch)
    assert _lock(d) == 0
    assert any(t.source == "mcp:progress" for a in read_lock(d).agents for t in a.tools)
    marker = _break_server(d)
    capfd.readouterr()
    assert _lock(d, "--check") == 3
    assert marker.exists()               # the full check did try to start it
    out = capfd.readouterr().out
    assert 'not checked: MCP server "progress"' in out
    assert "differs" not in out          # its tools are not reported as removed
    # Drift elsewhere wins: exit 1, and the server is still listed as not checked.
    (d / "instructions.md").write_text("New rules.\n")
    assert _lock(d, "--check") == 1
    out = capfd.readouterr().out
    assert "  ~ prompt: " in out and 'not checked: MCP server "progress"' in out


def test_check_unreachable_role_mcp(tmp_path, monkeypatch, capfd):
    d = _profile(tmp_path, files={"agents/r.toml": 'description = "R."\n' + LOCAL_SERVER,
                                  "servers/progress.py": SERVER_COPY})
    monkeypatch.chdir(d)
    assert _lock(d) == 0
    _break_server(d)
    capfd.readouterr()
    assert _lock(d, "--check") == 3
    assert 'not checked: MCP server "progress"' in capfd.readouterr().out


def test_check_unreachable_still_compares_its_declaration(tmp_path, monkeypatch, capfd):
    """An unreachable server's declaration is static config: a change to it is still drift."""
    d = _with_server(tmp_path, monkeypatch)
    assert _lock(d) == 0
    toml = d / "sheath.toml"
    toml.write_text(toml.read_text().replace('"servers/progress.py"', '"servers/gone.py"'))
    capfd.readouterr()
    assert _lock(d, "--check") == 1
    out = capfd.readouterr().out
    assert "  ! security: mcp.progress.args" in out
    assert 'not checked: MCP server "progress"' in out


def test_lock_unreachable_fails(tmp_path, capsys):
    d = _profile(tmp_path, '[mcp.gone]\ncommand = "/nonexistent"\n')
    assert _lock(d) == 1
    out = capsys.readouterr().out
    assert out.startswith("error: ") and "'gone'" in out
    assert not (d / LOCK_FILE).exists()


def test_lock_unreachable_keeps_the_old_lock(tmp_path, monkeypatch):
    d = _with_server(tmp_path, monkeypatch)
    assert _lock(d) == 0
    locked = (d / LOCK_FILE).read_bytes()
    _break_server(d)
    assert _lock(d) == 1
    assert (d / LOCK_FILE).read_bytes() == locked


def test_lock_over_a_malformed_lock(tmp_path, capsys):
    """A lock that cannot be read is regenerated (its error says to run sheath lock)."""
    d = _profile(tmp_path)
    (d / LOCK_FILE).write_text("lock_format = 99\n")
    assert _lock(d) == 0
    assert read_lock(d).capture == "full"
    assert "notice: " in capsys.readouterr().out


def test_lock_profile_error(tmp_path, capsys):
    d = _profile(tmp_path, "[behaviours]\n")
    assert _lock(d) == 1
    assert "error: sheath.toml: " in capsys.readouterr().out
    assert not (d / LOCK_FILE).exists()


def test_check_without_lock(tmp_path, capsys):
    d = _profile(tmp_path)
    assert _lock(d, "--check") == 1
    out = capsys.readouterr().out
    assert out.startswith("error: ") and f"run sheath lock {d}" in out


def test_check_malformed_lock(tmp_path, capsys):
    d = _profile(tmp_path)
    (d / LOCK_FILE).write_text("lock_format = 99\n")
    assert _lock(d, "--check") == 1
    assert capsys.readouterr().out.startswith("error: ")


def test_static_needs_check(tmp_path, capsys):
    d = _profile(tmp_path)
    assert _lock(d, "--static") == 1
    assert "error: " in capsys.readouterr().out
    assert not (d / LOCK_FILE).exists()


def test_flags_are_exclusive(tmp_path):
    d = _profile(tmp_path)
    for flags in (("--check", "--diff"), ("--check", "--probe"), ("--diff", "--probe")):
        with pytest.raises(SystemExit) as e:
            _lock(d, *flags)
        assert e.value.code == 2
    assert not (d / LOCK_FILE).exists()


# --- --diff ---------------------------------------------------------------------------------

def test_diff(tmp_path, capsys):
    d = _profile(tmp_path, files={"instructions.md": "Domain rules.\n"})
    assert _lock(d) == 0
    locked = (d / LOCK_FILE).read_bytes()
    (d / "instructions.md").write_text("Other rules.\n")
    capsys.readouterr()
    assert _lock(d, "--diff") == 0
    out = capsys.readouterr().out
    assert f"--- {LOCK_FILE}" in out and "+++ current" in out
    assert any(line.startswith("+") and "Other rules." in line for line in out.splitlines())
    assert any(line.startswith("-") and "Domain rules." in line for line in out.splitlines())
    assert (d / LOCK_FILE).read_bytes() == locked


def test_diff_clean_prints_nothing(tmp_path, capsys):
    d = _profile(tmp_path)
    assert _lock(d) == 0
    capsys.readouterr()
    assert _lock(d, "--diff") == 0
    assert capsys.readouterr().out == ""


def test_diff_without_lock(tmp_path, capsys):
    d = _profile(tmp_path)
    assert _lock(d, "--diff") == 1
    assert f"run sheath lock {d}" in capsys.readouterr().out


# --- --probe --------------------------------------------------------------------------------

PROBE_MODEL = """\
format = 1
[agent]
name = "t"
[model]
name = "m1"
provider = "factory"
client_factory = "profile_helpers:probe_client_factory"
"""


def test_probe_records_snapshots(tmp_path, capsys):
    d = write_profile(tmp_path, PROBE_MODEL, {
        "agents/a.toml": 'description = "A."\nmodel = "m2"\n',
        "agents/b.toml": 'description = "B."\nmodel = "m1"\n',
        "agents/c.toml": 'description = "C."\n'})
    assert _lock(d, "--probe") == 0
    out = capsys.readouterr().out
    assert "probe" in out.lower() and f"wrote {d}/{LOCK_FILE}" in out
    assert read_lock(d).snapshots == {"m1": "m-2026-01-01", "m2": "m-2026-01-01"}
    # The factory built one client per distinct model, and each made one minimal call.
    assert sorted(profile_helpers.PROBE_BUILDS) == ["m1", "m2"]
    assert sorted(c["model"] for c in profile_helpers.PROBE_CALLS) == ["m1", "m2"]
    for call in profile_helpers.PROBE_CALLS:
        assert call["text"] == "Reply with OK."
        assert call["options"]["max_tokens"] == 16


def test_no_model_call_without_probe(tmp_path):
    d = write_profile(tmp_path, PROBE_MODEL)
    assert _lock(d) == 0
    assert _lock(d, "--check") == 0
    assert _lock(d, "--diff") == 0
    assert profile_helpers.PROBE_CALLS == [] and profile_helpers.PROBE_BUILDS == []
    assert read_lock(d).snapshots == {}


def test_probe_leaves_out_a_model_without_an_id(tmp_path, monkeypatch):
    monkeypatch.setattr(profile_helpers, "PROBE_ANSWER", None)
    profile = load_profile(write_profile(tmp_path, PROBE_MODEL))
    assert asyncio.run(probe_models(profile)) == {}
    assert len(profile_helpers.PROBE_CALLS) == 1


def test_probe_sends_the_profiles_store_setting(tmp_path):
    profile = load_profile(write_profile(tmp_path, PROBE_MODEL))
    asyncio.run(probe_models(profile))
    assert profile_helpers.PROBE_CALLS[0]["options"]["store"] is False


def test_probe_factory_error(tmp_path, monkeypatch, capsys):
    def broken(model):
        raise RuntimeError("no client today")

    monkeypatch.setattr(profile_helpers, "probe_client_factory", broken)
    d = write_profile(tmp_path, PROBE_MODEL)
    assert _lock(d, "--probe") == 1
    assert "error: " in capsys.readouterr().out
    assert not (d / LOCK_FILE).exists()


def test_check_against_a_probed_lock(tmp_path):
    """--check makes no model call, so a probed lock's snapshots are not compared."""
    d = write_profile(tmp_path, PROBE_MODEL)
    assert _lock(d, "--probe") == 0
    profile_helpers.PROBE_CALLS.clear()
    assert _lock(d, "--check") == 0
    assert profile_helpers.PROBE_CALLS == []


# --- validate -------------------------------------------------------------------------------

def test_validate_reports_static_drift(tmp_path, capsys):
    d = _profile(tmp_path)
    assert run_cli(["validate", str(d)]) == 0
    out = capsys.readouterr().out
    assert f"notice: no sheath.lock; run sheath lock {d} to pin this profile" in out
    assert _lock(d) == 0
    capsys.readouterr()
    assert run_cli(["validate", str(d)]) == 0
    out = capsys.readouterr().out
    assert "sheath.lock" not in out and "ok:" in out
    with (d / "sheath.toml").open("a") as f:
        f.write("[sandbox]\nnetwork = true\n")
    assert run_cli(["validate", str(d)]) == 0
    out = capsys.readouterr().out
    assert "notice: ! security: sandbox.network false -> true" in out
    assert f"notice: To accept these changes: sheath lock {d}" in out
    assert "ok:" in out


def test_validate_malformed_lock_is_a_notice(tmp_path, capsys):
    d = _profile(tmp_path)
    (d / LOCK_FILE).write_text("lock_format = 99\n")
    assert run_cli(["validate", str(d)]) == 0
    out = capsys.readouterr().out
    assert "notice: " in out and "sheath.lock" in out and "ok:" in out


def test_validate_imports_nothing_and_starts_nothing(tmp_path, monkeypatch, capfd):
    """validate's lock check is static: no MCP server is started, no profile code imported."""
    d = _with_server(tmp_path, monkeypatch)
    assert _lock(d) == 0
    marker = _break_server(d)
    imported = d.parent / "tool-imported"
    (d / "tools").mkdir()
    (d / "tools/__init__.py").write_text(
        f"from pathlib import Path\nPath({str(imported)!r}).write_text('ran')\n")
    capfd.readouterr()
    assert run_cli(["validate", str(d)]) == 0
    out = capfd.readouterr().out
    assert "ok:" in out
    assert not marker.exists() and not imported.exists()


# --- Python API -----------------------------------------------------------------------------

def test_python_api(tmp_path):
    d = _profile(tmp_path)
    lock = lock_profile(d)
    assert read_lock(d) == lock and lock.capture == "full"
    report = check_profile(d)
    assert report.has_drift is False
    assert check_profile(d, static=True).has_drift is False
    (d / "instructions.md").write_text("Changed.\n")
    assert check_profile(d).has_drift is True


def test_python_api_probe(tmp_path):
    d = write_profile(tmp_path, PROBE_MODEL)
    assert lock_profile(d, probe=True).snapshots == {"m1": "m-2026-01-01"}


def test_check_profile_without_lock(tmp_path):
    d = _profile(tmp_path)
    with pytest.raises(LockError, match="run sheath lock"):
        check_profile(d)
    assert not (d / LOCK_FILE).exists()


def test_check_profile_lists_unreachable(tmp_path, monkeypatch):
    d = _with_server(tmp_path, monkeypatch)
    lock_profile(d)
    _break_server(d)
    report = check_profile(d)
    assert report.has_drift is False
    assert report.not_checked == ('MCP server "progress"',)


def test_help_lists_lock(capsys):
    with pytest.raises(SystemExit):
        run_cli(["--help"])
    assert "sheath lock" in capsys.readouterr().out


def test_probe_call_error_names_the_model(tmp_path, monkeypatch, capsys):
    from sheath.testing import StubChatClient, text

    class Down(StubChatClient):
        def _inner_get_response(self, **kwargs):
            raise ConnectionError("provider down")

    monkeypatch.setattr(profile_helpers, "probe_client_factory", lambda model: Down([text("")]))
    d = write_profile(tmp_path, PROBE_MODEL)
    assert _lock(d, "--probe") == 1
    out = capsys.readouterr().out
    assert out.splitlines()[-1].startswith("error: ") and "'m1'" in out and "provider down" in out
    assert not (d / LOCK_FILE).exists()


def test_wrote_line_keeps_the_folder_as_given(tmp_path, monkeypatch, capsys):
    d = _profile(tmp_path)
    monkeypatch.chdir(d)
    assert run_cli(["lock", "."]) == 0
    assert "wrote ./sheath.lock" in capsys.readouterr().out


def test_check_unreachable_host_mcp_tool_is_an_error(tmp_path, capfd):
    """Only a declared MCP server is left out as "not checked"; a profile tool that is an
    MCP tool object and fails to connect stops the check (exit 1), naming its reference."""
    d = _profile(tmp_path)
    assert _lock(d) == 0
    write_profile(tmp_path, BASE + '[tools]\npython = ["tools.srv:server"]\n', {
        "tools/__init__.py": "",
        "tools/srv.py": ("from agent_framework import MCPStdioTool\n"
                         "server = MCPStdioTool(name='mod', command='/nonexistent')\n")})
    capfd.readouterr()
    assert _lock(d, "--check") == 1
    out = capfd.readouterr().out
    assert out.startswith("error: ") and "tools.srv:server" in out


# --- fix round 1 ----------------------------------------------------------------------------

def _unreadable(d: Path) -> Path:
    lock = d / LOCK_FILE
    lock.write_text("lock_format = 1\n")
    lock.chmod(0)
    try:
        lock.read_bytes()
    except PermissionError:
        return lock
    lock.chmod(0o644)
    pytest.skip("chmod 000 does not stop this user reading the file (root?)")


def test_validate_non_utf8_lock_is_a_notice(tmp_path, capsys):
    d = _profile(tmp_path)
    (d / LOCK_FILE).write_bytes(b"lock_format = 1\n\xff\xfe\n")
    assert run_cli(["validate", str(d)]) == 0
    out = capsys.readouterr().out
    assert f"notice: {LOCK_FILE} cannot be read: " in out
    assert "sheath lock" in out and "ok:" in out


def test_validate_unreadable_lock_is_a_notice(tmp_path, capsys):
    d = _profile(tmp_path)
    lock = _unreadable(d)
    try:
        assert run_cli(["validate", str(d)]) == 0
    finally:
        lock.chmod(0o644)
    out = capsys.readouterr().out
    assert f"{LOCK_FILE} cannot be read: " in out and "ok:" in out


def test_check_non_utf8_lock_names_it(tmp_path, capsys):
    d = _profile(tmp_path)
    (d / LOCK_FILE).write_bytes(b"\xff\xfe")
    assert _lock(d, "--check") == 1
    out = capsys.readouterr().out
    assert out.startswith(f"error: {LOCK_FILE} cannot be read: ")


def test_check_unreadable_lock_names_it(tmp_path, capsys):
    d = _profile(tmp_path)
    lock = _unreadable(d)
    try:
        assert _lock(d, "--check") == 1
    finally:
        lock.chmod(0o644)
    assert capsys.readouterr().out.startswith(f"error: {LOCK_FILE} cannot be read: ")


def test_lock_replaces_a_non_utf8_lock(tmp_path, capsys):
    d = _profile(tmp_path)
    (d / LOCK_FILE).write_bytes(b"\xff\xfe")
    assert _lock(d) == 0
    out = capsys.readouterr().out
    assert "notice: " in out and f"wrote {d}/{LOCK_FILE}" in out
    assert read_lock(d).capture == "full"


def test_lock_write_error_is_an_error_line(tmp_path, capsys):
    d = _profile(tmp_path)
    d.chmod(0o555)   # the lock's temporary file cannot be created
    try:
        if _writable(d):
            pytest.skip("chmod 555 does not stop this user writing the folder (root?)")
        assert _lock(d) == 1
    finally:
        d.chmod(0o755)
    out = capsys.readouterr().out
    last = out.splitlines()[-1]
    assert last.startswith("error: ") and LOCK_FILE in last   # the OS error names the file
    assert not (d / LOCK_FILE).exists()


def _writable(d: Path) -> bool:
    try:
        (d / ".w").write_text("")
    except PermissionError:
        return False
    (d / ".w").unlink()
    return True


def test_relock_carries_snapshots_forward(tmp_path, monkeypatch):
    d = write_profile(tmp_path, PROBE_MODEL, {"agents/a.toml": 'description = "A."\nmodel = "m2"\n'})
    assert _lock(d, "--probe") == 0
    profile_helpers.PROBE_CALLS.clear()
    assert _lock(d) == 0
    assert profile_helpers.PROBE_CALLS == []
    assert read_lock(d).snapshots == {"m1": "m-2026-01-01", "m2": "m-2026-01-01"}
    assert lock_profile(d).snapshots == {"m1": "m-2026-01-01", "m2": "m-2026-01-01"}
    # A model no longer configured loses its snapshot.
    (d / "agents/a.toml").unlink()
    assert _lock(d) == 0
    assert read_lock(d).snapshots == {"m1": "m-2026-01-01"}
    # --probe replaces them.
    monkeypatch.setattr(profile_helpers, "PROBE_ANSWER", "m-2026-02-02")
    assert _lock(d, "--probe") == 0
    assert read_lock(d).snapshots == {"m1": "m-2026-02-02"}


def test_relock_over_an_unreadable_lock_carries_nothing(tmp_path):
    d = write_profile(tmp_path, PROBE_MODEL)
    assert _lock(d, "--probe") == 0
    text = (d / LOCK_FILE).read_text()
    assert "m-2026-01-01" in text
    (d / LOCK_FILE).write_bytes(text.encode() + b"\xff")
    assert _lock(d) == 0
    assert read_lock(d).snapshots == {}


def test_probe_covers_spawn_models(tmp_path):
    d = write_profile(tmp_path, PROBE_MODEL + '[spawn]\nmodels = ["m4", "m1", "m3"]\n',
                      {"agents/a.toml": 'description = "A."\nmodel = "m3"\n'})
    assert _lock(d, "--probe") == 0
    assert sorted(profile_helpers.PROBE_BUILDS) == ["m1", "m3", "m4"]   # once each
    assert read_lock(d).snapshots == {m: "m-2026-01-01" for m in ("m1", "m3", "m4")}


def test_probe_leaves_out_an_empty_or_odd_model_id(tmp_path, monkeypatch):
    profile = load_profile(write_profile(tmp_path, PROBE_MODEL))
    for answer in ("", None):
        monkeypatch.setattr(profile_helpers, "PROBE_ANSWER", answer)
        assert asyncio.run(probe_models(profile)) == {}


def test_probe_closes_its_clients(tmp_path, monkeypatch):
    from sheath.testing import StubChatClient

    closed: list = []

    async def close(self):
        closed.append(self)

    monkeypatch.setattr(StubChatClient, "close", close, raising=False)
    profile = load_profile(write_profile(tmp_path, PROBE_MODEL + '[spawn]\nmodels = ["m1", "m2"]\n'))
    asyncio.run(probe_models(profile))
    assert len(closed) == 2


def test_lock_prints_no_experimental_warning(tmp_path, monkeypatch, capfd):
    import warnings

    from agent_framework import _feature_stage

    # The framework warns once per process; forget any earlier warning so this one counts.
    monkeypatch.setattr(_feature_stage, "_WARNED_FEATURES", set())
    # verify = true builds the framework's (experimental) agent loop middleware.
    d = _profile(tmp_path, "[behaviors]\nplan = true\ntodos = true\nverify = true\n")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert _lock(d) == 0
        assert _lock(d, "--check") == 0
    assert not [w for w in seen if "experimental" in str(w.message).lower()]
    assert "ExperimentalWarning" not in capfd.readouterr().err


def test_diff_profile(tmp_path):
    from sheath import diff_profile

    d = _profile(tmp_path, files={"instructions.md": "Domain rules.\n"})
    with pytest.raises(LockError, match="run sheath lock"):
        diff_profile(d)
    lock_profile(d)
    assert diff_profile(d) == ""
    (d / "instructions.md").write_text("Other rules.\n")
    assert "+Other rules." in diff_profile(d).replace("+ ", "+")


# --- final-review fixes -------------------------------------------------------------------------

def test_diff_keeps_the_snapshots_lock_keeps(tmp_path, capsys):
    """--diff shows what sheath lock would write: the previous snapshots of a model still
    configured are kept, so they are not shown as dropped."""
    import dataclasses

    from sheath.lock import write_lock

    d = _profile(tmp_path)
    lock = lock_profile(d)
    write_lock(d, dataclasses.replace(lock, snapshots={"m1": "m1-2026", "gone": "g-1"}))
    assert _lock(d, "--diff") == 0
    out = capsys.readouterr().out
    assert "-[snapshots]" not in out
    assert '-m1 = "m1-2026"' not in out
    assert '-gone = "g-1"' in out           # a model no longer configured is dropped


def test_lock_build_error_is_an_error_line_not_a_crash(tmp_path, capsys):
    d = _profile(tmp_path, "[limits]\nsubagent_max_concurrent = 0\n",
                 {"agents/helper.toml": 'description = "Helps"\n'})
    assert _lock(d) == 1
    out = capsys.readouterr().out
    assert out.startswith("error: ")
    assert "1 error(s)" in out
    assert not (d / LOCK_FILE).exists()


def test_capture_leaves_the_warning_filters_alone(tmp_path, monkeypatch):
    """The library suppresses no warning (a filter is process-wide); only the lock command
    hides the framework's experimental-feature notice."""
    import warnings

    import sheath.lock_capture as lock_capture

    real = lock_capture._run
    seen: list = []

    async def spy(*args, **kwargs):
        seen.append(list(warnings.filters))
        return await real(*args, **kwargs)

    monkeypatch.setattr(lock_capture, "_run", spy)
    before = list(warnings.filters)
    lock_profile(_profile(tmp_path))
    assert seen == [before]


def test_probe_keeps_a_response_whose_client_fails_to_close(tmp_path, monkeypatch):
    from sheath.testing import StubChatClient

    async def close(self):
        raise RuntimeError("close failed")

    monkeypatch.setattr(StubChatClient, "close", close, raising=False)
    profile = load_profile(write_profile(tmp_path, PROBE_MODEL))
    assert asyncio.run(probe_models(profile)) == {"m1": "m-2026-01-01"}


def test_check_names_version_only_differences(tmp_path, capsys):
    import dataclasses

    from sheath.lock import write_lock

    d = _profile(tmp_path)
    lock = lock_profile(d)
    current = lock.versions["sheath"]
    write_lock(d, dataclasses.replace(lock, versions={**lock.versions, "sheath": "0.0.1"}))
    capsys.readouterr()
    assert _lock(d, "--check") == 0
    out = capsys.readouterr().out
    assert out == (f"ok: {d} matches its {LOCK_FILE} (versions differ: sheath 0.0.1 -> "
                   f"{current}; re-lock to record them)\n")


def test_lock_runs_when_the_frameworks_warning_class_moved(tmp_path, monkeypatch, capsys):
    """The framework's experimental-warning class is private: if it moves, sheath lock still
    works (the notice is then shown), and no other command is affected."""
    import builtins

    import sheath.cli as cli

    assert not hasattr(cli, "ExperimentalWarning")       # not imported with the CLI
    real = builtins.__import__

    def moved(name, globals=None, *args, **kwargs):
        if name == "agent_framework._feature_stage" and (globals or {}).get(
                "__name__") == "sheath.cli":
            raise ImportError("moved")
        return real(name, globals, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", moved)
    assert _lock(_profile(tmp_path)) == 0
    assert "wrote" in capsys.readouterr().out
