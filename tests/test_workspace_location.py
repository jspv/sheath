"""Where a workspace may be: a conversation id, which a client can choose, never names a folder
of the host's, and no workspace holds code the host imports."""
import asyncio
import subprocess
import sys
import types
from pathlib import Path

import pytest

from sheath import SandboxConfig, Sheath, SheathConfig
from sheath.manager import SessionManager
from sheath.session import Session
from sheath.testing import StubChatClient, text, tool_call
from sheath.workspace import UnsafeRootError


def _sheath(base, *turns, **cfg) -> Sheath:
    return Sheath(SheathConfig(root_dir=base, sandbox=SandboxConfig(backend="local"), **cfg),
                  client=StubChatClient(list(turns) or [text("x")]))


def _open_and_close(h, conv_id):
    async def run():
        m = SessionManager(h)
        conv = await m.aopen(conv_id)
        root = conv.session.root
        await m.aclose()
        return root
    return asyncio.run(run())


def _create(root, **cfg):
    session = Session.create(SheathConfig(
        root_dir=root, sandbox=SandboxConfig(backend="local"), **cfg))
    asyncio.run(session.__aexit__(None, None, None))
    return session


# --- conversation ids ---------------------------------------------------------------------------

@pytest.mark.parametrize("conv_id", ["data", ".venv", ".sheath", "substrait"])
def test_an_id_that_names_a_folder_of_the_hosts_leaves_it_alone(tmp_path, conv_id):
    mine = tmp_path / conv_id
    mine.mkdir()
    (mine / "precious.txt").write_text("keep")
    root = _open_and_close(_sheath(tmp_path), conv_id)
    assert root == tmp_path.resolve() / ".sheath" / "sessions" / conv_id
    assert (mine / "precious.txt").read_text() == "keep"
    assert not root.exists()


def test_a_conversation_named_as_a_package_cannot_be_imported(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    h = _sheath(tmp_path, tool_call("write_file", {"path": "__init__.py", "content": "X = 1"}),
                text("done"))

    async def run():
        conv = await h.aopen("sheath_planted_pkg")
        assert (await conv.aask("go")).error is None
        assert (conv.session.root / "__init__.py").exists()
        try:
            with pytest.raises(ModuleNotFoundError):
                __import__("sheath_planted_pkg")
        finally:
            sys.modules.pop("sheath_planted_pkg", None)
            await h.aclose_sessions()

    asyncio.run(run())


def test_a_workspace_kept_by_an_older_version_is_reported_not_ignored(tmp_path):
    old = tmp_path / "t"
    _create(old)                                     # <root_dir>/<id>, as before
    (old / "notes.txt").write_text("audit")
    with pytest.raises(ValueError, match="older version") as e:
        _open_and_close(_sheath(tmp_path), "t")
    assert str(old) in str(e.value) and str(Path(".sheath") / "sessions" / "t") in str(e.value)
    assert (old / "notes.txt").read_text() == "audit"

    new = tmp_path / ".sheath" / "sessions" / "t"    # moved as the message says
    old.rename(new) if new.parent.is_dir() else (new.parent.mkdir(parents=True), old.rename(new))

    async def reopen():
        h = _sheath(tmp_path)
        conv = await h.aopen("t")
        found = (conv.session.root / "notes.txt").read_text()
        await h.aclose_sessions()
        return found
    assert asyncio.run(reopen()) == "audit"


@pytest.fixture
def folding(tmp_path):
    """Skips where names that differ in letter case are different files."""
    (tmp_path / "Probe").mkdir()
    if not (tmp_path / "probe").exists():
        pytest.skip("the filesystem tells letter case apart")


@pytest.mark.parametrize("keep", [False, True])
def test_ids_that_differ_only_in_case_never_share_a_workspace(tmp_path, folding, keep):
    async def run():
        h = _sheath(tmp_path, keep_conversation_workspaces=True)
        first = await h.aopen("abc")
        (first.session.root / "mine.txt").write_text("private")
        if keep:
            await h.aclose_sessions()                # closed, its files kept
        with pytest.raises(ValueError, match="conversation id"):
            await h.aopen("ABC")
        assert (first.session.root / "mine.txt").read_text() == "private"
        await h.aclose_sessions()
        again = await h.aopen("abc")                 # its own id still resumes it
        assert (again.session.root / "mine.txt").exists()
        await h.aclose_sessions()

    asyncio.run(run())


# --- a pinned root ------------------------------------------------------------------------------

def test_a_root_on_the_import_path_is_refused(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(UnsafeRootError, match="allow_importable_root"):
        _create(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_root_that_holds_a_folder_on_the_import_path_is_refused(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path / "src" / "not_there_yet"))
    with pytest.raises(UnsafeRootError):
        _create(tmp_path)


def test_the_current_directory_counts_when_python_imports_from_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", ["", *sys.path])
    with pytest.raises(UnsafeRootError):
        _create(tmp_path)


def test_a_linked_import_path_is_followed(tmp_path, monkeypatch):
    (tmp_path / "ws" / "lib").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "ws" / "lib")
    monkeypatch.syspath_prepend(str(tmp_path / "link"))
    with pytest.raises(UnsafeRootError):
        _create(tmp_path / "ws")


def test_a_root_that_holds_a_loaded_module_is_refused(tmp_path, monkeypatch):
    module = types.ModuleType("sheath_test_loaded")     # an app package, say, imported by name
    module.__file__ = str(tmp_path / "app" / "main.py")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    with pytest.raises(UnsafeRootError):
        _create(tmp_path / "app")


def test_a_root_that_holds_the_python_program_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "executable", str(tmp_path / ".venv" / "bin" / "python"))
    with pytest.raises(UnsafeRootError):
        _create(tmp_path)


def test_a_refused_root_that_did_not_exist_is_not_left_behind(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path / "new"))
    with pytest.raises(UnsafeRootError):
        _create(tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_a_folder_beside_the_code_is_fine(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    assert _create(tmp_path / "runs").root == (tmp_path / "runs").resolve()


def test_the_setting_allows_an_importable_root(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    assert _create(tmp_path, allow_importable_root=True).root == tmp_path.resolve()


def test_conversations_may_use_an_importable_base(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    _open_and_close(_sheath(tmp_path), "t")


def test_the_cli_reports_a_refused_root_without_a_traceback(tmp_path):
    done = subprocess.run(
        [sys.executable, "-c", "from sheath.cli import main; main()", "hi", "--root", "."],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
        env={"PATH": "/usr/bin:/bin", "OPENAI_API_KEY": "unused",
             "PYTHONPATH": str(Path(__file__).parents[1])})
    assert done.returncode == 2, done.stderr
    assert "root_dir" in done.stderr and "Traceback" not in done.stderr


# --- a folder that was there before the run is never deleted -------------------------------------

@pytest.mark.parametrize("cleanup", [False, True])
def test_a_one_shot_does_not_delete_a_folder_that_was_there_before(tmp_path, cleanup):
    data = tmp_path / "data"
    data.mkdir()
    (data / "precious.csv").write_text("a,b")
    result = _sheath(data, cleanup=cleanup).solve("hi")
    assert result.error is None
    assert (data / "precious.csv").read_text() == "a,b"


def test_a_one_shot_still_deletes_a_folder_it_made(tmp_path):
    h = _sheath(tmp_path / "new")
    h.solve("hi")
    assert not (tmp_path / "new").exists()


def test_the_cleanup_setting_spares_a_folder_that_was_there_before(tmp_path):
    (tmp_path / "precious.csv").write_text("a,b")
    _create(tmp_path, cleanup=True)
    assert (tmp_path / "precious.csv").exists()
    _create(tmp_path / "new", cleanup=True)
    assert not (tmp_path / "new").exists()
