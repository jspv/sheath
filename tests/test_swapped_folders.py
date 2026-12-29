"""A script of another session on the same root can swap a folder for a link at any moment. Here
that happens before every single step of each host-side access, for good or for just that step:
nothing outside the root may be read, listed or changed. (tests/tools/test_files.py has such tests
of the file tools.)"""

import builtins
import io
import itertools
import json
import os
import shutil
import sys
import threading
from contextlib import contextmanager, suppress
from pathlib import Path

import pandas as pd
import pytest

from sheath import Session, SheathConfig, parquet_worker
from sheath.handles import HandleStore, HandleUncheckedError
from sheath.nofollow import make_folder
from sheath.paths import safe_path
from sheath.sandbox import ExecResult
from sheath.session import _holds_a_file, _remove_root_locked
from sheath.tools._search_worker import scan
from sheath.tools.deliver import publish_file, publish_handle
from sheath.tools.documents import read_document
from sheath.tools.search import search

_STEPS = ("open", "stat", "lstat", "scandir", "listdir", "mkdir", "chmod", "replace", "rename",
          "unlink", "link", "readlink")
_FILES = {"f.txt": "{} data\n", "deep/f.txt": "{} data\n"}


def _fill(folder: Path, word: str) -> None:
    for name, content in _FILES.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(content.format(word))


def _tree(top: Path) -> dict:
    return {p: (p.lstat().st_mode, p.read_bytes() if p.is_file() else None)
            for p in (top, *top.rglob("*"))}


_paused = []


@contextmanager
def _not_a_step():
    """What is done in here is not done by the tool."""
    _paused.append(True)
    try:
        yield
    finally:
        _paused.pop()


@contextmanager
def _at_step(number: int, act, undo):
    """Call ``act`` just before the ``number``-th filesystem call made in this thread, and ``undo``
    just after it. Yields a list that is empty if there was no such call, and the inodes of all
    that was opened or listed."""
    done, opened, calls, here = [], set(), itertools.count(), threading.get_ident()

    def stepping(real):
        def call(*args, **kwargs):
            if _paused or threading.get_ident() != here:
                return real(*args, **kwargs)
            swap = not done and next(calls) == number
            if swap:
                done.append(True)
                act()
            try:
                if real in (os_scandir, os_listdir):   # before: it may be there no more after
                    with suppress(OSError):
                        opened.add(os_stat(args[0]).st_ino)
                result = real(*args, **kwargs)
                if real in (os_open, builtin_open):
                    opened.add(os.fstat(result if real is os_open else result.fileno()).st_ino)
                return result
            finally:
                if swap:
                    undo()
        return call

    os_open, builtin_open = os.open, builtins.open
    os_scandir, os_listdir, os_stat = os.scandir, os.listdir, os.stat
    with pytest.MonkeyPatch.context() as patch:
        for name in _STEPS:
            patch.setattr(os, name, stepping(getattr(os, name)))
        opening = stepping(builtins.open)
        patch.setattr(builtins, "open", opening)
        patch.setattr(io, "open", opening)
        yield done, opened


@pytest.fixture(params=["for good", "for one step"])
def at_every_step(request, tmp_path):
    """``at_every_step(rel, use)``: ``use(session, host)`` in a new workspace, once for each
    filesystem call it makes, with the folder ``rel`` swapped for a link just before that call.
    ``host`` collects what is published. Returns what ``use`` returned or raised each time."""
    outside = tmp_path / "outside"
    _fill(outside, "secret")
    outside.chmod(0o750)   # to see a chmod

    def run(rel, use, *, may_open=False):
        results = []
        for number in itertools.count():
            root = tmp_path / f"r{number}"
            host = []
            session = Session.create(SheathConfig(root_dir=root),
                                     on_publish=lambda pf: host.append(pf.path.read_text()))
            _fill(root / rel, "own")

            def swap():
                if os.path.lexists(root / rel):
                    os.rename(root / rel, root / "moved")
                os.symlink(outside, root / rel)

            def swap_back():
                if request.param == "for one step" and os.path.islink(root / rel):
                    os.unlink(root / rel)
                    if os.path.lexists(root / "moved"):
                        os.rename(root / "moved", root / rel)

            before = _tree(outside)
            with _at_step(number, swap, swap_back) as (swapped, opened):
                try:
                    results.append(use(session, host))
                except (OSError, ValueError, HandleUncheckedError) as e:
                    results.append(e)
            assert _tree(outside) == before, f"changed outside at step {number}"
            assert may_open or opened.isdisjoint(p.lstat().st_ino for p in before), (
                f"opened outside at step {number}")
            assert "secret" not in f"{results[-1]} {host}", f"read outside at step {number}"
            session.cleanup()
            if not swapped:
                assert number > 3
                return results

    return run


def _refused(results) -> list[str]:
    """What was said each time it was refused. The last time, nothing was swapped."""
    said = [r["error"] if isinstance(r, dict) and "error" in r
            else str(r) if isinstance(r, Exception) else "" for r in results]
    assert said[-1] == ""
    return [s for s in said if s]


def test_publish_file(at_every_step):
    results = at_every_step("d", lambda session, host: publish_file(session, "d/deep/f.txt"))
    assert _refused(results)


@pytest.mark.parametrize("kind", ["text", "dataframe"])
def test_publish_handle(at_every_step, kind):
    def use(session, host):
        class Box:
            """Writes as a container does: into the workspace, wherever the links there lead."""
            def run_code(self, code, args):
                with _not_a_step():
                    if not (session.root / "outputs").is_symlink():
                        (session.root / args[2]).write_text("a\n1\n")
                return ExecResult("", "", None, None, 0)

        value = "own data\n" if kind == "text" else pd.DataFrame({"a": [1]})
        with _not_a_step():
            handle = session.store.put(value, source="t")
        if kind == "dataframe":
            session.sandbox = Box()
        return publish_handle(session, handle.id, name="f.txt" if kind == "text" else "f.csv")

    assert _refused(at_every_step("outputs", use))


def test_read_document(at_every_step):
    results = at_every_step("d", lambda session, host: read_document(
        session, "d/deep/f.txt", convert=lambda path: Path(path).read_text()))
    assert _refused(results)


@pytest.mark.parametrize("base, glob", [("", None), ("d", None), ("d/deep", None),
                                        ("d/f.txt", None), ("", "d/*.txt"), ("", "**/deep/*")])
def test_the_scan_of_search(at_every_step, base, glob):
    results = at_every_step("d", lambda session, host: scan(
        session.root, session.root / base, "data", False, 100, glob))
    assert results[-1]


@pytest.mark.parametrize("output", ["hits", "files"])
def test_search_without_ripgrep(at_every_step, monkeypatch, output):
    module = sys.modules["sheath.tools.search"]
    monkeypatch.setattr(module, "_search_python", lambda root, base, pattern, ignore_case, most,
                        glob, output: scan(root, base, pattern, ignore_case, most, glob, output))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    results = at_every_step("d", lambda session, host: search(
        session, "data", "d", context=output == "hits", output=output))
    assert len(results[-1]) == 2
    # A file that can't be opened again to check it is reported without what was found in it.
    assert any(isinstance(r, list) and {"file": "d/f.txt", "error": "could not be checked"} in r
               for r in results)


def test_checking_a_file_that_a_search_found(at_every_step):
    at_every_step("d", lambda session, host: session.store.file_check().check("d/f.txt"))


def test_a_record_of_a_file_that_is_not_a_handles(at_every_step):
    def use(session, host):
        with _not_a_step():
            (session.root / ".sheath/manifest.json").write_text(json.dumps(
                {"x": {"id": "x", "kind": "text", "path": "d/f.txt", "source": "s"}}))
        return HandleStore(session.root).manifest()

    assert at_every_step("d", use)[-1] == {}


def test_looking_for_hard_links_to_the_packages(at_every_step, tmp_path):
    package = tmp_path / "installed.py"
    package.write_text("")
    at_every_step("d", lambda session, host: parquet_worker._refuse_links(
        session.root, [("package", package)], lambda: False))


def test_looking_for_any_file_after_a_failed_start(at_every_step):
    assert at_every_step("top/d", lambda session, host: _holds_a_file(session.root / "top"))[-1]


def test_making_a_folder(at_every_step):
    results = at_every_step("agents", lambda session, host: make_folder(
        session.root, safe_path(session.root, "agents/a/b")))
    assert _refused(results)


def test_the_list_of_files_in_a_result(at_every_step, tmp_path):
    (tmp_path / "outside/hidden-secret.txt").write_text("x")
    results = at_every_step("d", lambda session, host: session.artifacts)
    assert results[-1] == ["d/deep/f.txt", "d/f.txt"]


def test_removing_the_root(at_every_step, tmp_path):
    os.chmod(tmp_path / "outside/deep", 0o500)

    def use(session, host):
        _remove_root_locked(session.root, session.io_lock)
        with _not_a_step():
            return session.root.exists()

    # shutil.rmtree opens a folder, then compares it with what it expected before going on.
    assert at_every_step("d", use, may_open=True)[-1] is False
