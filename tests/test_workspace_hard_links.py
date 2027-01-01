"""A session does not open on a workspace that holds a second name of a file the host runs.

The links here are to real files of this environment, so nothing may write through one, and each
is removed when its test ends.
"""
import asyncio
import errno
import gc
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

import dateutil
import pandas as pd
import pytest

from sheath import SandboxConfig, Sheath, SheathConfig, parquet_worker
from sheath import session as session_module
from sheath.handles import HandleStore
from sheath.parquet_worker import ParquetWorker, ParquetWorkerUnavailableError
from sheath.session import Session
from sheath.testing import StubChatClient, text
from sheath.workspace import UnsafeRootError

PACKAGE_FILE = Path(dateutil.__file__).with_name("easter.py")
SHEATH = Path(parquet_worker.__file__).parent
OPENS = ("one-shot", "pinned", "conversation")


@pytest.fixture
def hard_link():
    """Gives a real file of the host's a second name, until the test ends."""
    made = []

    def link(file, name):
        name.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(file, name)
        except OSError as e:
            if e.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP):
                raise
            pytest.skip(f"cannot hard-link {file} here: {e.strerror}")
        made.append(name)
        if not os.path.samefile(file, name):
            pytest.skip("an overlay filesystem gives a file of its lower layer and a new link to it "
                        "different numbers")
        return name

    yield link
    for name in made:
        name.unlink(missing_ok=True)


def _config(root, **cfg):
    return SheathConfig(root_dir=root, sandbox=SandboxConfig(backend="local"), **cfg)


def _folder(base, how):
    """The workspace that ``_open`` opens."""
    folder = base / ".sheath" / "sessions" / "c" if how == "conversation" else base
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _open(base, how, **cfg):
    """Open and close a workspace; whether a script's dataframes would have been read in it."""
    config = _config(base, keep_conversation_workspaces=True, **cfg)
    if how == "pinned":
        session = Session.create(config)
        try:
            return _reads(session.store._parquet, base.parent)
        finally:
            asyncio.run(session.aclose())
    sheath = Sheath(config, client=StubChatClient([text("done")]))
    if how == "one-shot":
        result = sheath.solve("hi")
        assert result.error is None and result.final_text == "done"
        return None

    async def conversation():
        conv = await sheath.aopen("c")
        try:
            return _reads(conv.session.store._parquet, base.parent)
        finally:
            await sheath.aclose_sessions()

    return asyncio.run(conversation())


def _reads(worker, folder):
    pd.DataFrame({"a": [1]}).to_parquet(folder / "sample.parquet")
    try:
        return worker.describe(folder / "sample.parquet")["n_rows"] == 1
    except ParquetWorkerUnavailableError as e:
        assert "the Parquet reader could not start" in str(e)
        return False
    finally:
        worker.close()


def _tree(folder):
    return {p: (p.lstat().st_ino, p.lstat().st_mtime_ns) for p in [folder, *folder.rglob("*")]}


@pytest.mark.parametrize("how", OPENS)
@pytest.mark.parametrize("name, file", [
    ("the installed dateutil", PACKAGE_FILE),
    ("the Python program", Path(os.path.realpath(sys.executable))),
    *(("the installed sheath", SHEATH / file)
      for file in ("parquet_worker.py", "session.py", "__init__.py", "tools/files.py"))])
def test_a_workspace_that_shares_a_file_with_the_host_is_refused(tmp_path, hard_link, how, name,
                                                                 file):
    base = tmp_path / "ws"
    folder = _folder(base, how)
    hard_link(file, folder / "venv" / "lib" / "x.py")
    before = _tree(base)
    with pytest.raises(UnsafeRootError) as e:
        _open(base, how)
    message = str(e.value)
    assert name in message and "'venv/lib/x.py'" in message
    assert str(folder) in message and "root_dir" in message
    assert 'link-mode = "copy"' in message and "UV_LINK_MODE=copy" in message
    assert "uv sync --reinstall" in message and "uv pip install --reinstall" in message
    title = "Hard links to the host's code"
    guide = SHEATH.parent / "docs" / "security.md"
    assert f'"{title}" in https://github.com/jspv/sheath/blob/main/docs/{guide.name}' in message
    assert f"## {title}\n" in guide.read_text(encoding="utf-8")
    assert "allow_importable_root=True" in message
    assert _tree(base) == before      # nothing made, changed or removed


@pytest.mark.parametrize("how", OPENS)
def test_the_setting_opens_it_with_dataframes_off(tmp_path, hard_link, caplog, how):
    base = tmp_path / "ws"
    link = hard_link(PACKAGE_FILE, _folder(base, how) / "x")
    assert not _open(base, how, allow_importable_root=True)
    if how == "one-shot":       # which has no frame to read in these tests
        return
    (record,) = [r for r in caplog.records if r.name == "sheath.parquet_worker"]
    assert "can change the installed dateutil" in record.getMessage()
    # Its scripts may have used the link, so this holds though the link is gone.
    link.unlink()
    assert _open(base, how) is False


@pytest.mark.parametrize("how", OPENS[1:])
def test_a_refused_workspace_works_once_it_is_mended(tmp_path, hard_link, how):
    base = tmp_path / "ws"
    link = hard_link(PACKAGE_FILE, _folder(base, how) / "x")
    for _ in range(2):
        with pytest.raises(UnsafeRootError):
            _open(base, how)
    link.unlink()
    assert _open(base, how) is True


def test_a_remembered_refusal_does_not_hide_a_link(tmp_path, hard_link):
    hard_link(PACKAGE_FILE, tmp_path / "ws" / "x")
    assert _open(tmp_path / "ws", "pinned", allow_importable_root=True) is False
    with pytest.raises(UnsafeRootError):
        _open(tmp_path / "ws", "pinned")
    assert _open(tmp_path / "ws", "pinned", allow_importable_root=True) is False


def test_a_refusal_is_remembered_if_a_session_was_open_there_before(tmp_path, hard_link):
    # That one's scripts may have used the link, whoever removes it now.
    base = tmp_path / "ws"
    first = Session.create(_config(base))
    link = hard_link(PACKAGE_FILE, base / "x")
    with pytest.raises(UnsafeRootError):
        Session.create(_config(base))
    link.unlink()
    assert _reads(first.store._parquet, tmp_path) is False
    asyncio.run(first.aclose())
    assert _open(base, "pinned") is False


def test_the_name_in_the_message_is_escaped_and_bounded(tmp_path, hard_link):
    odd = "a\n\x1b[2J\u202e" + "\u6f22" * 60
    hard_link(PACKAGE_FILE, tmp_path / "ws" / odd / odd / odd / "x")
    with pytest.raises(UnsafeRootError) as e:
        _open(tmp_path / "ws", "pinned")
    message = str(e.value)
    assert "a\\n\\x1b[2J\\u202e\\u6f22" in message
    assert message.isprintable() and message.isascii()
    assert len(message) < 1200 + len(str(tmp_path))


@pytest.mark.parametrize("first", ["closed", "not opened"])
def test_a_folder_that_cannot_be_searched_does_not_hide_a_link(tmp_path, hard_link, monkeypatch,
                                                               first):
    # A script of an earlier session can leave a closed folder.
    base = tmp_path / "ws"
    for name in "ab":
        hard_link(PACKAGE_FILE, base / name / "x")
    failed = _fails_once(monkeypatch, base,
                         errno.EACCES if first == "closed" else errno.EMFILE)
    with pytest.raises(UnsafeRootError):
        _open(base, "pinned")
    assert failed


def test_a_search_that_fails_opens_with_dataframes_off(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(parquet_worker, "MAX_SEARCH_SECONDS", -1.0)
    (tmp_path / "ws").mkdir()
    session = Session.create(_config(tmp_path / "ws"))
    with pytest.raises(ParquetWorkerUnavailableError, match="too many files"):
        session.store._parquet.describe(tmp_path / "p")
    asyncio.run(session.aclose())


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """A folder that the host seems to have loaded dateutil from."""
    folder = tmp_path / "site" / "dateutil"
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text("")
    module = type(sys)("dateutil")
    module.__file__ = str(folder / "__init__.py")
    monkeypatch.setitem(sys.modules, "dateutil", module)
    return folder


def test_symbolic_links_do_not_refuse_the_open(tmp_path, stand_in):
    # A package's file that is a link into the workspace is no hard link.
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "part.py").write_text("")
    (stand_in / "part.py").symlink_to(tmp_path / "ws" / "part.py")
    assert _open(tmp_path / "ws", "pinned") is False


def test_a_hard_link_is_found_beside_such_a_file(tmp_path, stand_in):
    (tmp_path / "ws" / "deeper").mkdir(parents=True)
    (tmp_path / "ws" / "part.py").write_text("")        # found first
    (stand_in / "part.py").symlink_to(tmp_path / "ws" / "part.py")
    os.link(stand_in / "__init__.py", tmp_path / "ws" / "deeper" / "x")
    with pytest.raises(UnsafeRootError, match="'deeper/x'"):
        _open(tmp_path / "ws", "pinned")


def test_a_virtual_environment_with_copies_opens(tmp_path):
    base = tmp_path / "ws"
    venv.create(base / ".venv", symlinks=False)
    shutil.copy2(os.path.realpath(sys.executable), base / ".venv" / "python-copy")
    shutil.copytree(PACKAGE_FILE.parent, base / ".venv" / "lib" / "dateutil")
    assert _open(base, "pinned") is True


@pytest.mark.parametrize("cfg", [{}, {"allow_importable_root": True}])
@pytest.mark.parametrize("linked", [False, True])
def test_an_open_searches_once(tmp_path, hard_link, monkeypatch, cfg, linked):
    (tmp_path / "ws").mkdir()
    if linked:
        hard_link(PACKAGE_FILE, tmp_path / "ws" / "x")
    searches, search = [], parquet_worker._refuse_links
    monkeypatch.setattr(parquet_worker, "_refuse_links",
                        lambda *a: (searches.append(a), search(*a)))
    try:
        Session.create(_config(tmp_path / "ws", **cfg)).store.close()
    except UnsafeRootError:
        assert linked and not cfg
    assert len(searches) == 1


@pytest.mark.parametrize("how", OPENS)
def test_a_refused_open_leaves_nothing_open(tmp_path, hard_link, monkeypatch, how):
    base = tmp_path / "ws"
    hard_link(PACKAGE_FILE, _folder(base, how) / "x")
    connected = []
    monkeypatch.setattr(Session, "_attach_mcp", lambda *a, **k: connected.append(a))
    with pytest.raises(UnsafeRootError):    # what is opened once and kept
        _open(base, how)
    gc.collect()
    before = len(os.listdir("/dev/fd"))
    for _ in range(3):
        with pytest.raises(UnsafeRootError):
            _open(base, how)
    gc.collect()
    # Not `==`: what an earlier test left open can be closed meanwhile. A leak here adds three.
    assert len(os.listdir("/dev/fd")) <= before
    assert not connected


def test_a_refused_conversation_does_not_block_its_id(tmp_path, hard_link):
    base = tmp_path / "ws"
    link = hard_link(PACKAGE_FILE, _folder(base, "conversation") / "x")
    sheath = Sheath(_config(base), client=StubChatClient([text("done")]))

    async def run():
        with pytest.raises(UnsafeRootError):
            await sheath.aopen("c")
        link.unlink()
        conv = await asyncio.wait_for(sheath.aopen("c"), 30)
        assert (await conv.aask("hi")).final_text == "done"
        await sheath.aclose_sessions()

    asyncio.run(run())


def test_the_cli_reports_it_without_a_traceback(tmp_path, hard_link):
    hard_link(PACKAGE_FILE, tmp_path / "ws" / "x")
    done = subprocess.run(
        [sys.executable, "-c", "from sheath.cli import main; main()", "hi", "--root", "ws"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
        env={"PATH": "/usr/bin:/bin", "OPENAI_API_KEY": "unused",
             "PYTHONPATH": str(Path(__file__).parents[1])})
    assert done.returncode == 2, done.stderr
    assert "hard link" in done.stderr and "Traceback" not in done.stderr


def test_a_store_of_its_own_only_turns_dataframes_off(tmp_path, hard_link):
    # Without a session there is no setting that could accept the risk.
    hard_link(PACKAGE_FILE, tmp_path / "ws" / "x")
    store = HandleStore(tmp_path / "ws")
    assert _reads(store._parquet, tmp_path) is False
    assert isinstance(store._parquet, ParquetWorker)


# --- what is remembered -------------------------------------------------------------------------

def _refused_then_mended(base, link):
    """Another open finds the hard link ``link``, which is then removed."""
    with pytest.raises(UnsafeRootError):
        Session.create(_config(base))
    link.unlink()


@pytest.mark.parametrize("why", ["closed", "too late"])
def test_a_refusal_for_another_reason_does_not_hide_a_link(tmp_path, hard_link, monkeypatch, why):
    base = tmp_path / "ws"
    (base / "closed").mkdir(parents=True)
    with monkeypatch.context() as m:
        if why == "closed":
            _fails_once(m, base, errno.EACCES)
        else:
            m.setattr(parquet_worker, "MAX_SEARCH_SECONDS", -1.0)
        assert _open(base, "pinned") is False
    link = hard_link(PACKAGE_FILE, base / "x")
    _refused_then_mended(base, link)
    assert _open(base, "pinned") is False       # as it was


def _fails_once(monkeypatch, base, number):
    """The first folder below ``base`` that is looked into can't be listed."""
    failed, scandir = [], os.scandir

    below = {(st.st_dev, st.st_ino) for p in base.iterdir() for st in [p.stat()]}

    def fails(path):
        st = os.stat(path)
        if not failed and (st.st_dev, st.st_ino) in below:
            failed.append(path)
            raise OSError(number, os.strerror(number))
        return scandir(path)

    monkeypatch.setattr(parquet_worker.os, "scandir", fails)
    return failed


def test_a_session_counts_as_open_though_its_search_failed(tmp_path, hard_link, monkeypatch):
    base = tmp_path / "ws"
    (base / "folder").mkdir(parents=True)
    with monkeypatch.context() as m:
        failed = _fails_once(m, base, errno.EMFILE)
        first = Session.create(_config(base))
        assert failed
    _refused_then_mended(base, hard_link(PACKAGE_FILE, base / "x"))
    assert _open(base, "pinned") is False
    asyncio.run(first.aclose())


def test_every_workspace_counts_as_opened_when_the_record_is_full(tmp_path, hard_link,
                                                                 monkeypatch):
    monkeypatch.setattr(parquet_worker, "_opened", set())
    monkeypatch.setattr(parquet_worker, "_MAX_ROOTS", 1)
    assert _open(tmp_path / "other", "pinned") and _open(tmp_path / "ws", "pinned")
    assert len(parquet_worker._opened) == 1
    _refused_then_mended(tmp_path / "ws", hard_link(PACKAGE_FILE, tmp_path / "ws" / "x"))
    assert _open(tmp_path / "ws", "pinned") is False


def _during_the_first_search(monkeypatch, act):
    """Call ``act`` when the next search has come to its end."""
    search, done = parquet_worker._refuse_links, []

    def then_act(*args):
        first = not done
        done.append(True)
        try:
            return search(*args)
        finally:
            if first:
                act()

    monkeypatch.setattr(parquet_worker, "_refuse_links", then_act)


def test_a_link_found_while_another_session_opens_counts_for_it(tmp_path, hard_link, monkeypatch):
    base = tmp_path / "ws"
    base.mkdir()
    # It comes after the first has looked, whose scripts can use it before it goes.
    _during_the_first_search(monkeypatch, lambda: _refused_then_mended(
        base, hard_link(PACKAGE_FILE, base / "x")))
    first = Session.create(_config(base))
    assert _reads(first.store._parquet, tmp_path) is False
    assert _open(base, "pinned") is False
    asyncio.run(first.aclose())


def test_two_refused_opens_at_once_are_not_held_against_a_workspace(tmp_path, hard_link,
                                                                   monkeypatch):
    base = tmp_path / "ws"
    link = hard_link(PACKAGE_FILE, base / "x")
    _during_the_first_search(monkeypatch, lambda: _refused_then_mended(base, link))
    with pytest.raises(UnsafeRootError):
        Session.create(_config(base))
    assert _open(base, "pinned") is True


@pytest.mark.parametrize("cfg", [{}, {"allow_importable_root": True}])
def test_a_start_that_fails_does_not_count_as_open(tmp_path, hard_link, monkeypatch, cfg):
    base = tmp_path / "ws"
    base.mkdir()
    link = hard_link(PACKAGE_FILE, base / "x") if cfg else None

    def fails(*args):
        raise RuntimeError("no sandbox")

    with monkeypatch.context() as m:
        m.setattr(session_module, "_build_sandbox", fails)
        with pytest.raises(RuntimeError, match="no sandbox"):
            Session.create(_config(base, **cfg))
    _refused_then_mended(base, link or hard_link(PACKAGE_FILE, base / "x"))
    assert _open(base, "pinned") is True


# --- the host's own files -----------------------------------------------------------------------

@pytest.mark.parametrize("way", ["package", "a folder of it", "Python"])
def test_a_link_on_the_way_does_not_hide_a_hard_link(tmp_path, stand_in, monkeypatch, way):
    ws = tmp_path / "ws"
    ws.mkdir()
    if way == "package":        # neither its name nor its real place is in the workspace
        (ws / "site").symlink_to(stand_in.parent)
        (tmp_path / "way").symlink_to(ws / "site")
        sys.modules["dateutil"].__file__ = str(tmp_path / "way" / "dateutil" / "__init__.py")
    elif way == "Python":
        (ws / "python").symlink_to(os.path.realpath(sys.executable))
        (tmp_path / "python").symlink_to(ws / "python")
        monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    else:
        (tmp_path / "apart").mkdir()
        (ws / "link").symlink_to(tmp_path / "apart")
        (stand_in / "sub").symlink_to(ws / "link")
    assert _open(ws, "pinned") is False
    os.link(stand_in / "__init__.py", ws / "x")
    with pytest.raises(UnsafeRootError, match="'x', a hard link"):
        _open(ws, "pinned")


def test_a_file_of_sheath_that_was_replaced_is_looked_for(tmp_path, monkeypatch):
    # As an editor does, in a source tree.
    part = tmp_path / "package" / "sub" / "part.py"
    part.parent.mkdir(parents=True)
    part.write_text("")
    (tmp_path / "package" / "worker.py").write_text("")
    monkeypatch.setattr(parquet_worker, "__file__", str(tmp_path / "package" / "worker.py"))
    Session.create(_config(tmp_path / "ws")).store.close()
    (tmp_path / "new").write_text("")
    os.replace(tmp_path / "new", part)
    os.link(part, tmp_path / "ws" / "x")
    with pytest.raises(UnsafeRootError, match="the installed sheath"):
        _open(tmp_path / "ws", "pinned")


def test_a_workspace_in_a_package_is_not_taken_for_the_package(stand_in):
    ws = stand_in / "ws"
    ws.mkdir()
    (ws / "a").write_text("")
    os.link(ws / "a", ws / "b")
    assert _open(ws, "pinned") is False


def test_the_log_says_that_a_closed_folder_may_hide_a_link(tmp_path, monkeypatch, caplog):
    (tmp_path / "ws" / "closed").mkdir(parents=True)
    _fails_once(monkeypatch, tmp_path / "ws", errno.EACCES)
    assert _open(tmp_path / "ws", "pinned") is False
    (record,) = [r for r in caplog.records if r.name == "sheath.parquet_worker"]
    assert "may hide a hard link" in record.getMessage()
