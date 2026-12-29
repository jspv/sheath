import os
import shutil
from contextlib import contextmanager

import pytest

from sheath import nofollow
from sheath.nofollow import (
    LinkedPathError,
    LostFolderError,
    folder_at,
    make_real_folder,
    open_file,
    replace_file,
    walk,
    walk_everything,
    walk_files,
)
from sheath.session import _holds_a_file
from sheath.workspace import ProtectedFiles, ensure_layout, prepare_writable


@pytest.fixture
def root(tmp_path):
    root = tmp_path.resolve() / "r"
    (root / "a/b").mkdir(parents=True)
    (root / "a/b/f.txt").write_text("own")
    outside = root.parent / "outside"
    outside.mkdir()
    (outside / "f.txt").write_text("secret")
    return root


@pytest.fixture
def linked(root):
    (root / "link").symlink_to(root.parent / "outside")
    return root


def _outside(root):
    return {p.name: p.read_text() for p in (root.parent / "outside").iterdir()}


def _none_beyond(path):
    raise AssertionError(f"left out: {path}")


def test_folder_at_opens_and_makes_folders(root):
    with folder_at(root, ("a", "b")) as fd:
        assert os.path.samestat(os.fstat(fd), os.stat(root / "a/b"))
    with folder_at(root, ()) as fd:
        assert os.path.samestat(os.fstat(fd), os.stat(root))
    with pytest.raises(FileNotFoundError, match="r/a/new'"), folder_at(root, ("a", "new", "x")):
        pass
    old = os.umask(0o027)
    try:
        with folder_at(root, ("a", "new", "x"), make=True) as fd:
            assert os.path.samestat(os.fstat(fd), os.stat(root / "a/new/x"))
    finally:
        os.umask(old)
    assert os.stat(root / "a/new").st_mode & 0o777 == 0o750


@pytest.mark.parametrize("make", [False, True])
@pytest.mark.parametrize("parts", [("link",), ("link", "x"), ("a", "up", "x")])
def test_folder_at_refuses_a_link(linked, parts, make):
    (linked / "a/up").symlink_to(linked.parent / "outside")
    with pytest.raises(ValueError, match="link"), folder_at(linked, parts, make=make):
        pass
    assert _outside(linked) == {"f.txt": "secret"}


@pytest.mark.parametrize("part", ["..", "/etc", "a/b"])
def test_folder_at_refuses_a_part_that_is_not_one_name(root, part):
    with pytest.raises(ValueError, match="invalid folder name"), folder_at(root, (part,)):
        pass


def test_folder_at_does_not_wait_for_a_fifo(root):
    os.mkfifo(root / "pipe")
    with pytest.raises(NotADirectoryError), folder_at(root, ("pipe",)):
        pass


@pytest.mark.parametrize("appears", ["folder", "link"])
def test_folder_at_when_a_missing_folder_appears_just_then(root, monkeypatch, appears):
    real = os.mkdir

    def another_first(name, *args, **kwargs):
        monkeypatch.setattr(os, "mkdir", real)
        if appears == "folder":
            (root / "a/new").mkdir()
        else:
            (root / "a/new").symlink_to(root.parent / "outside")
        real(name, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", another_first)
    if appears == "folder":
        with folder_at(root, ("a", "new"), make=True) as fd:
            assert os.path.samestat(os.fstat(fd), os.stat(root / "a/new"))
    else:
        with pytest.raises(ValueError, match="link"):
            with folder_at(root, ("a", "new", "x"), make=True):
                pass
        assert _outside(root) == {"f.txt": "secret"}


def test_no_descriptor_stays_open(linked):
    def attempt():
        with folder_at(linked, ("a", "b")):
            pass
        os.close(open_file(linked, linked / "a/b/f.txt", os.O_RDONLY, "f"))
        replace_file(linked, linked / "a/b/f.txt", b"x", None)
        list(walk_files(linked, linked, _none_beyond))
        stopped = walk_files(linked, linked, _none_beyond)
        next(stopped)   # two folders down
        stopped.close()
        for rel in ("link/f.txt", "a/b", "link"):
            with pytest.raises(ValueError):
                open_file(linked, linked / rel, os.O_RDONLY, rel)

    before = os.listdir("/dev/fd")
    attempt()
    assert len(os.listdir("/dev/fd")) == len(before)


def test_open_file_opens_only_a_regular_file(linked):
    fd = open_file(linked, linked / "a/b/f.txt", os.O_RDONLY, "shown")
    assert os.read(fd, 10) == b"own"
    os.close(fd)
    (linked / "one").symlink_to(linked / "a/b/f.txt")
    os.mkfifo(linked / "pipe")
    for rel, message in [("link/f.txt", "'link' changed, or is a symbolic link"),
                         ("one", "'shown' is a symlink"), ("a", "not a regular file: 'shown'"),
                         ("pipe", "not a regular file: 'shown'"),
                         ("", "not a regular file: 'shown'")]:
        with pytest.raises(ValueError, match=message):
            open_file(linked, linked / rel, os.O_RDONLY, "shown")
    with pytest.raises(FileNotFoundError, match="r/a/none'"):
        open_file(linked, linked / "a/none", os.O_RDONLY, "shown")


def test_replace_file_replaces_a_link_and_keeps_the_mode(linked, monkeypatch):
    real, modes = os.fchmod, []
    monkeypatch.setattr(os, "fchmod", lambda fd, mode: (modes.append(mode), real(fd, mode)))
    target = linked / "a/one"
    target.symlink_to(linked.parent / "outside/f.txt")
    replace_file(linked, target, b"new", 0o107640)
    assert modes == [0o640]   # asked for exactly this: a write can clear setuid by itself
    assert not target.is_symlink() and target.read_bytes() == b"new"
    assert os.stat(target).st_mode & 0o7777 == 0o640
    with pytest.raises(ValueError, match="link"):
        replace_file(linked, linked / "link/f.txt", b"evil", None)
    assert _outside(linked) == {"f.txt": "secret"}


@pytest.mark.parametrize("moment", ["before", "after"])
def test_replace_file_stays_in_the_folder_it_opened(root, monkeypatch, moment):
    real = nofollow._create_temp

    def swap():
        (root / "a/b").rename(root / "a/moved")
        (root / "a/b").symlink_to(root.parent / "outside")

    def and_swap(*args):
        if moment == "before":
            swap()
        made = real(*args)
        assert _outside(root) == {"f.txt": "secret"}   # no temp file there either
        if moment == "after":
            swap()
        return made

    monkeypatch.setattr(nofollow, "_create_temp", and_swap)
    replace_file(root, root / "a/b/f.txt", b"new", None)
    assert _outside(root) == {"f.txt": "secret"}
    assert os.listdir(root / "a/moved") == ["f.txt"]
    assert (root / "a/moved/f.txt").read_bytes() == b"new"


@pytest.mark.parametrize("failing", ["write", "fsync", "replace"])
def test_replace_file_leaves_no_temp_file_on_failure(root, monkeypatch, failing):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, failing, fail)
    with pytest.raises(OSError, match="disk full"):
        replace_file(root, root / "a/b/f.txt", b"new", 0o600)
    assert os.listdir(root / "a/b") == ["f.txt"]
    assert (root / "a/b/f.txt").read_text() == "own"


def test_walk_files_yields_regular_files_in_path_order(linked):
    for rel in ("a.txt", "a/z", "a-b/c", "a/b/deep/er/g"):
        (linked / rel).parent.mkdir(parents=True, exist_ok=True)
        (linked / rel).write_text("x")
    (linked / "a/one").symlink_to(linked / "a.txt")
    os.mkfifo(linked / "a/pipe")
    found = list(walk_files(linked, linked, _none_beyond))
    assert found == sorted(found)
    assert [p.relative_to(linked).as_posix() for p in found] == [
        "a/b/deep/er/g", "a/b/f.txt", "a/z", "a-b/c", "a.txt"]
    assert list(walk_files(linked, linked / "a.txt", _none_beyond)) == [linked / "a.txt"]
    assert list(walk_files(linked, linked / "none", _none_beyond)) == []
    for rel in ("link", "link/f.txt", "a/one"):
        with pytest.raises(ValueError, match="link"):
            list(walk_files(linked, linked / rel, _none_beyond))


def test_walk_files_goes_on_in_the_folder_it_opened(root):
    (root / "a/c").mkdir()
    (root / "a/c/g.txt").write_text("own")
    walk = walk_files(root, root / "a", _none_beyond)
    assert next(walk) == root / "a/b/f.txt"
    (root / "a").rename(root / "moved")
    (root / "a").symlink_to(root.parent / "outside")
    assert list(walk) == [root / "a/c/g.txt"]


def _long_file(root, *above):
    """Make a file whose folder's path fits in a walk, but its own does not."""
    parts = (*above, *("x" * 200 for _ in range(4)), "y" * 190)
    with folder_at(root, parts, make=True) as folder:
        os.close(os.open("z" * 60, os.O_CREAT | os.O_WRONLY, 0o600, dir_fd=folder))
        os.close(os.open("short", os.O_CREAT | os.O_WRONLY, 0o600, dir_fd=folder))
    return parts


def test_walk_reports_a_file_whose_path_is_too_long(root):
    parts = _long_file(root, "long")
    missed = []
    found = [path for path, _, _ in walk(root, ("long",), lambda *what: missed.append(what))]
    assert found == [(*parts[1:], "short")]
    assert missed == [((*parts[1:], "z" * 60), None)]


def test_a_linked_file_is_protected_when_a_path_in_the_state_is_too_long(root):
    ensure_layout(root)
    os.link(root / "a/b/f.txt", root / "two")
    linked = root / "two"
    assert ProtectedFiles(root).holding(linked, os.stat(linked)) is None
    _long_file(root, ".sheath", "runs")
    assert ProtectedFiles(root).holding(linked, os.stat(linked)) == ".sheath"


def test_a_folder_that_can_not_be_listed_is_closed(root, monkeypatch):
    def fail(fd):
        raise OSError("no memory")

    before = len(os.listdir("/dev/fd"))
    monkeypatch.setattr(os, "scandir", fail)
    missed = []
    assert list(walk(root, ("a",), lambda *what: missed.append(what))) == []
    monkeypatch.undo()
    assert [(path, str(error)) for path, error in missed] == [((), "no memory")]
    assert len(os.listdir("/dev/fd")) == before


def test_prepare_writable_cleans_up_when_a_folder_it_made_became_a_link(root):
    ensure_layout(root)
    with prepare_writable(root, ("new/x",)) as ready:
        assert ready == ("new/x",)
        (root / "new").rename(root / "moved")
        (root / "new").symlink_to(root.parent / "outside")
        (root.parent / "outside/x").mkdir()
    assert (root.parent / "outside/x").is_dir()


def test_prepare_writable_says_what_cannot_run_when_a_folder_becomes_a_link(root, monkeypatch):
    ensure_layout(root)
    real = os.stat

    def stat_then_swap(path, *args, **kwargs):
        found = real(path, *args, **kwargs)
        if path == "a" and not (root / "a").is_symlink():
            (root / "a").rename(root / "moved")
            (root / "a").symlink_to(root.parent / "outside")
        return found

    monkeypatch.setattr(os, "stat", stat_then_swap)
    with pytest.raises(ValueError, match="^run_python cannot run: 'a/b', where you may write, "
                                         "is or goes through a symbolic link$"):
        with prepare_writable(root, ("a/b",)):
            pass


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any folder")
def test_a_folder_that_can_only_be_passed_through(root):
    (root / "a").chmod(0o311)
    try:
        os.close(open_file(root, root / "a/b/f.txt", os.O_RDONLY, "f"))
        replace_file(root, root / "a/new", b"x", None)
        assert (root / "a/new").read_bytes() == b"x"
    finally:
        (root / "a").chmod(0o755)


@pytest.mark.parametrize("appears", ["folder", "link"])
def test_make_real_folder_when_something_appears_just_then(root, monkeypatch, appears):
    real = os.mkdir

    def mkdir(name, *args, **kwargs):
        monkeypatch.setattr(os, "mkdir", real)
        if appears == "folder":
            real(root / "outputs")
        else:
            (root / "outputs").symlink_to(root.parent / "outside")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", mkdir)
    make_real_folder(root, "outputs")
    assert (root / "outputs").is_dir() and not (root / "outputs").is_symlink()
    assert _outside(root) == {"f.txt": "secret"}


def test_make_real_folder_gives_up_in_the_end(root, monkeypatch):
    def mkdir(name, *args, **kwargs):
        raise FileExistsError(17, "File exists", name)

    monkeypatch.setattr(os, "mkdir", mkdir)
    with pytest.raises(FileExistsError):
        make_real_folder(root, "outputs")


def test_walk_everything_has_no_limits_but_opens_few_folders(root):
    parts = ("n" * 100,) * 200
    with folder_at(root, parts, make=True):
        pass
    for depth in (0, 63, 64, 65, 136, 200):     # a second way on from each
        with folder_at(root, (*parts[:depth], "side"), make=True) as folder:
            os.close(os.open("g", os.O_CREAT | os.O_WRONLY, 0o600, dir_fd=folder))
    before, missed, most, found = len(os.listdir("/dev/fd")), [], 0, []
    for below, name, _, _ in walk_everything(root, lambda *what: missed.append(what)):
        most = max(most, len(os.listdir("/dev/fd")))
        found.append((*below, name))
    assert sorted(below[:-2] for below in found if below[-1] == "g") == [
        parts[:depth] for depth in (0, 63, 64, 65, 136, 200)]
    assert len(found) == len(set(found)) and missed == []
    assert most <= before + 66 and len(os.listdir("/dev/fd")) == before


def _chains(root, *above, count=3, depth=80):
    """``count`` chains of folders below ``above``, each with a file at its end. Which of them a
    walk enters first depends on the file system."""
    for number in range(count):
        with folder_at(root, (*above, f"m{number}", *["n"] * depth), make=True) as folder:
            os.close(os.open("end", os.O_CREAT | os.O_WRONLY, 0o600, dir_fd=folder))


@contextmanager
def _at_the_first_end(act):
    """Call ``act`` when the end of one of the ``_chains`` is about to be listed."""
    real, done = os.scandir, []

    def scandir(fd):
        if not done and isinstance(fd, int) and "end" in os.listdir(fd):
            done.append(True)
            act()
        return real(fd)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "scandir", scandir)
        yield done
    assert done


@pytest.mark.parametrize("how", ["deleted", "moved"])
def test_walk_everything_goes_on_when_the_way_back_is_gone(root, how):
    _chains(root, count=1)
    for name in ("b", "c", "y", "z"):
        (root / name).mkdir()
        (root / name / "here").write_text("")
    before, missed, seen = len(os.listdir("/dev/fd")), [], []

    def act():
        if how == "deleted":
            shutil.rmtree(root / "m0")
        else:
            (root / "m0").rename(root.parent / "m0")

    with _at_the_first_end(act):
        for below, name, _, _ in walk_everything(root, lambda *what: missed.append(what)):
            seen.append((*below, name))
    assert {(name, "here") for name in "bcyz"} < set(seen) and ("a", "b", "f.txt") in seen
    assert missed == []     # nothing in the chain was left to look into
    assert len(os.listdir("/dev/fd")) == before


@pytest.mark.parametrize("how", ["deleted", "moved", "replaced", "a link"])
def test_walk_everything_reports_what_it_can_not_come_back_to(root, how):
    _chains(root, "p", "q")
    before, missed, seen = len(os.listdir("/dev/fd")), [], []

    def act():
        (root / "p/q").rename(root.parent / "q")
        if how == "replaced":
            _chains(root, "p", "q")
        elif how == "a link":
            (root / "p/q").symlink_to(root.parent / "q")
        elif how == "deleted":
            shutil.rmtree(root.parent / "q")

    with _at_the_first_end(act):
        for below, name, _, _ in walk_everything(root, lambda *what: missed.append(what)):
            seen.append((*below, name))
    assert [(path, type(error)) for path, error in missed] == [(["p", "q"], LostFolderError)]
    assert ("a", "b", "f.txt") in seen
    assert len(os.listdir("/dev/fd")) == before


@pytest.mark.parametrize("how", ["deleted", "moved"])
def test_a_root_may_hold_a_file_when_a_folder_is_lost(tmp_path, how):
    root = tmp_path.resolve() / "root"
    root.mkdir()
    _chains(root)
    (root / "b").mkdir()

    def act():      # the one being listed is not known: put a new file in place of all three
        for number in range(3):
            chain = root / f"m{number}"
            if how == "deleted":
                shutil.rmtree(chain)
            else:
                chain.rename(tmp_path / f"m{number}")
            chain.mkdir()
            (chain / "f").write_text("")

    with _at_the_first_end(act):
        assert _holds_a_file(root)


def test_a_root_may_hold_a_file_in_a_folder_that_can_not_be_reached_again(root):
    shutil.rmtree(root / "a")
    _chains(root, "p", "q")
    with _at_the_first_end(lambda: shutil.rmtree(root / "p")):
        assert _holds_a_file(root)


def test_walk_everything_can_be_ended_on_the_way_back(root):
    _chains(root, *["n"] * 100)
    ended, opened, real = [], [], os.open

    def opening(*args, **kwargs):
        opened.extend(ended)
        return real(*args, **kwargs)

    def before_open():
        if ended:
            raise RuntimeError("ended")

    with _at_the_first_end(lambda: ended.append(True)), pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "open", opening)
        with pytest.raises(RuntimeError, match="ended"):
            for _ in walk_everything(root, lambda *what: None, before_open=before_open):
                pass
    assert len(opened) < 5


def test_walk_everything_passes_over_a_folder_that_became_a_link(root):
    missed = []
    for _, name, _, is_folder in walk_everything(root, lambda *what: missed.append(what)):
        if name == "a" and is_folder:
            (root / "a").rename(root / "moved")
            (root / "a").symlink_to(root.parent / "outside")
    assert ["a"] in [path for path, error in missed if isinstance(error, LinkedPathError)]
