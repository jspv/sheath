import os

import pytest

from sheath import nofollow
from sheath.nofollow import folder_at, open_file, replace_file, walk_files
from sheath.workspace import ensure_layout, prepare_writable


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


def test_folder_at_opens_and_makes_folders(root):
    with folder_at(root, ("a", "b")) as fd:
        assert os.listdir(fd) == ["f.txt"]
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
        list(walk_files(linked, linked))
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


def test_replace_file_replaces_a_link_and_keeps_the_mode(linked):
    target = linked / "a/one"
    target.symlink_to(linked.parent / "outside/f.txt")
    replace_file(linked, target, b"new", 0o4640)
    assert not target.is_symlink() and target.read_bytes() == b"new"
    assert os.stat(target).st_mode & 0o7777 == 0o640
    with pytest.raises(ValueError, match="link"):
        replace_file(linked, linked / "link/f.txt", b"evil", None)
    assert _outside(linked) == {"f.txt": "secret"}


def test_replace_file_stays_in_the_folder_it_opened(root, monkeypatch):
    real = nofollow._create_temp

    def then_swap(*args):
        made = real(*args)
        (root / "a/b").rename(root / "a/moved")
        (root / "a/b").symlink_to(root.parent / "outside")
        return made

    monkeypatch.setattr(nofollow, "_create_temp", then_swap)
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
    found = list(walk_files(linked, linked))
    assert found == sorted(found)
    assert [p.relative_to(linked).as_posix() for p in found] == [
        "a/b/deep/er/g", "a/b/f.txt", "a/z", "a-b/c", "a.txt"]
    assert list(walk_files(linked, linked / "a.txt")) == [linked / "a.txt"]
    assert list(walk_files(linked, linked / "none")) == []
    for rel in ("link", "link/f.txt", "a/one"):
        with pytest.raises(ValueError, match="link"):
            list(walk_files(linked, linked / rel))


def test_walk_files_goes_on_in_the_folder_it_opened(root):
    (root / "a/c").mkdir()
    (root / "a/c/g.txt").write_text("own")
    walk = walk_files(root, root / "a")
    assert next(walk) == root / "a/b/f.txt"
    (root / "a").rename(root / "moved")
    (root / "a").symlink_to(root.parent / "outside")
    assert list(walk) == [root / "a/c/g.txt"]


def test_walk_files_survives_a_very_deep_tree(root):
    # A folder per level must not cost a descriptor per level.
    resource = pytest.importorskip("resource")
    parts = ("n",) * 300
    with folder_at(root, parts, make=True) as fd:
        os.close(os.open("f", os.O_CREAT | os.O_WRONLY, 0o600, dir_fd=fd))
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (200, hard))
    try:
        assert list(walk_files(root, root / "n")) == [root.joinpath(*parts, "f")]
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_prepare_writable_cleans_up_when_a_folder_it_made_became_a_link(root):
    ensure_layout(root)
    with prepare_writable(root, ("new/x",)) as ready:
        assert ready == ("new/x",)
        (root / "new").rename(root / "moved")
        (root / "new").symlink_to(root.parent / "outside")
        (root.parent / "outside/x").mkdir()
    assert (root.parent / "outside/x").is_dir()
