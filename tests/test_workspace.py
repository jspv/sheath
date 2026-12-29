import contextlib
import io
import os
from pathlib import Path

import pytest

from sheath import workspace
from sheath.workspace import (ControlFileError, ProtectedFiles, WorkspaceTamperedError,
                              ensure_layout, is_protected, iter_bounded_lines, locks_dir,
                              new_run_dir, read_control_file, require_regular, scratch_dir, verify_layout)


def test_ensure_layout_creates_real_protected_dirs(tmp_path):
    ensure_layout(tmp_path)
    for name in workspace.PROTECTED_DIRS:
        assert (tmp_path / name).is_dir() and not (tmp_path / name).is_symlink()
    ensure_layout(tmp_path)   # idempotent


@pytest.mark.parametrize("name", workspace.PROTECTED_DIRS)
def test_layout_refuses_a_symlinked_protected_dir(tmp_path, name):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    (root / name).symlink_to(outside)
    with pytest.raises(WorkspaceTamperedError):
        ensure_layout(root)
    with pytest.raises(WorkspaceTamperedError):
        verify_layout(root)


def test_verify_layout_refuses_a_missing_or_file_protected_dir(tmp_path):
    ensure_layout(tmp_path)
    (tmp_path / "inputs").rmdir()
    with pytest.raises(WorkspaceTamperedError):
        verify_layout(tmp_path)
    (tmp_path / "inputs").write_text("x")
    with pytest.raises(WorkspaceTamperedError):
        verify_layout(tmp_path)


def test_is_protected(tmp_path):
    ensure_layout(tmp_path)
    root = tmp_path.resolve()
    assert is_protected(root, root / "handles" / "h1.json")
    assert is_protected(root, root / ".sheath")
    assert not is_protected(root, root / "outputs" / "a.csv")
    assert not is_protected(root, root)


def test_is_protected_case_variant_on_case_insensitive_fs(tmp_path):
    """On case-insensitive filesystems, must decide by inode identity, not spelling."""
    ensure_layout(tmp_path)
    root = tmp_path.resolve()
    # On case-insensitive FS, HANDLES and handles refer to the same directory
    if (tmp_path / "HANDLES").exists():
        # Case-insensitive filesystem (e.g., macOS APFS)
        assert is_protected(root, root / "HANDLES" / "x")
        assert is_protected(root, root / ".SHEATH")
    else:
        # Case-sensitive filesystem
        pytest.skip("case-sensitive filesystem")


def test_is_protected_nonexistent_first_component(tmp_path):
    """A path with non-existent first component (not a protected dir) is not protected."""
    ensure_layout(tmp_path)
    root = tmp_path.resolve()
    assert not is_protected(root, root / "outputs" / "new.txt")


def test_run_dirs_are_unique_and_under_state(tmp_path):
    ensure_layout(tmp_path)
    a, b = new_run_dir(tmp_path), new_run_dir(tmp_path)
    assert a != b and a.is_dir() and b.is_dir()
    assert a.parent == tmp_path.resolve() / ".sheath" / "runs"
    assert scratch_dir(tmp_path) == tmp_path.resolve() / ".sheath" / "tmp"
    assert scratch_dir(tmp_path).is_dir()


def test_read_control_file_returns_bytes_or_none(tmp_path):
    assert read_control_file(tmp_path, "emit.json", 100) is None
    (tmp_path / "emit.json").write_bytes(b"{}")
    assert read_control_file(tmp_path, "emit.json", 100) == b"{}"


def test_read_control_file_refuses_a_symlink(tmp_path):
    secret = tmp_path / "secret.json"
    secret.write_text('{"k": "v"}')
    run = tmp_path / "run"
    run.mkdir()
    (run / "emit.json").symlink_to(secret)
    with pytest.raises(ControlFileError, match="not a regular file"):
        read_control_file(run, "emit.json", 100)


def test_read_control_file_refuses_directory_and_fifo(tmp_path):
    (tmp_path / "emit.json").mkdir()
    with pytest.raises(ControlFileError, match="not a regular file"):
        read_control_file(tmp_path, "emit.json", 100)
    os.mkfifo(tmp_path / "new_handles.jsonl")
    with pytest.raises(ControlFileError, match="not a regular file"):
        read_control_file(tmp_path, "new_handles.jsonl", 100)   # must not block


def test_read_control_file_enforces_the_cap(tmp_path):
    (tmp_path / "emit.json").write_bytes(b"x" * 101)
    with pytest.raises(ControlFileError, match=r"too large \(101 bytes > 100\)"):
        read_control_file(tmp_path, "emit.json", 100)


def test_read_control_file_refuses_a_name_with_a_separator(tmp_path):
    with pytest.raises(ValueError):
        read_control_file(tmp_path, "../x", 100)


def test_require_regular(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x")
    assert require_regular(f) == f
    with pytest.raises(ValueError, match="not a regular file"):
        require_regular(tmp_path)
    os.mkfifo(tmp_path / "p")
    with pytest.raises(ValueError, match="not a regular file"):
        require_regular(tmp_path / "p")
    with pytest.raises(FileNotFoundError):
        require_regular(tmp_path / "missing")


def test_iter_bounded_lines_truncates_long_lines_without_miscounting():
    f = io.StringIO("a\n" + "b" * 200_000 + "\nc")
    lines = list(iter_bounded_lines(f, max_line_chars=10))
    assert lines == ["a\n", "b" * 10, "c"]


@pytest.mark.parametrize("width", [65534, 65535, 65536, 131071])
def test_iter_bounded_lines_counts_crlf_once_at_a_chunk_boundary(width):
    # width 65535 / 131071: the "\r" is the last char of a 65536-char readline chunk.
    text = ("y" * width + "\r\n") * 2 + "end\r\n"
    f = io.StringIO(text, newline="")
    lines = list(iter_bounded_lines(f, max_line_chars=width + 2))
    assert lines == ["y" * width + "\r\n"] * 2 + ["end\r\n"]


def test_iter_bounded_lines_crlf_at_chunk_boundary_when_truncated():
    f = io.StringIO(("y" * 65535 + "\r\n") * 2 + "z", newline="")
    assert list(iter_bounded_lines(f, max_line_chars=10)) == ["y" * 10] * 2 + ["z"]


def test_iter_bounded_lines_bare_cr_at_chunk_boundary_still_splits():
    f = io.StringIO("y" * 65535 + "\r" + "next\rlast", newline="")
    assert list(iter_bounded_lines(f, max_line_chars=70000)) == [
        "y" * 65535 + "\r", "next\r", "last"]


def test_iter_bounded_lines_mixed_endings():
    f = io.StringIO("a\r\nb\rc\nd", newline="")
    assert list(iter_bounded_lines(f, max_line_chars=10)) == ["a\r\n", "b\r", "c\n", "d"]


STATE_SUBDIRS = ("tmp", "runs", "locks", "empty")


def test_ensure_layout_creates_real_state_subdirs(tmp_path):
    ensure_layout(tmp_path)
    for sub in STATE_SUBDIRS:
        p = tmp_path / ".sheath" / sub
        assert p.is_dir() and not p.is_symlink()


def test_ensure_layout_while_another_session_makes_it(tmp_path, monkeypatch):
    """Even if it looks first, another session may make them all before it does."""
    ensure_layout(tmp_path)
    monkeypatch.setattr("sheath.workspace.os.path.lexists", lambda path: False)
    ensure_layout(tmp_path)
    (tmp_path / "handles").rmdir()
    (tmp_path / "handles").symlink_to(tmp_path / "inputs")
    with pytest.raises(WorkspaceTamperedError):
        ensure_layout(tmp_path)
    (tmp_path / "handles").unlink()
    (tmp_path / "handles").write_text("x")
    with pytest.raises(WorkspaceTamperedError):
        ensure_layout(tmp_path)


@pytest.mark.parametrize("sub", STATE_SUBDIRS)
def test_layout_refuses_a_planted_state_subdir_link(tmp_path, sub):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    root = tmp_path / "root"
    (root / ".sheath").mkdir(parents=True)
    os.symlink(elsewhere, root / ".sheath" / sub)      # e.g. carried over from an old root
    with pytest.raises(WorkspaceTamperedError):
        ensure_layout(root)
    with pytest.raises(WorkspaceTamperedError):
        verify_layout(root)
    with pytest.raises(WorkspaceTamperedError):
        {"tmp": scratch_dir, "runs": new_run_dir, "locks": locks_dir,
         "empty": verify_layout}[sub](root)
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("sub", STATE_SUBDIRS)
def test_verify_layout_refuses_a_file_state_subdir(tmp_path, sub):
    ensure_layout(tmp_path)
    (tmp_path / ".sheath" / sub).rmdir()
    (tmp_path / ".sheath" / sub).write_text("x")
    with pytest.raises(WorkspaceTamperedError):
        verify_layout(tmp_path)


def test_scratch_and_run_dir_never_follow_a_link_planted_after_layout(tmp_path):
    ensure_layout(tmp_path)
    elsewhere = tmp_path.parent / (tmp_path.name + "-elsewhere")
    elsewhere.mkdir()
    for sub in ("tmp", "runs"):
        (tmp_path / ".sheath" / sub).rmdir()
        os.symlink(elsewhere, tmp_path / ".sheath" / sub)
    with pytest.raises(WorkspaceTamperedError):
        scratch_dir(tmp_path)
    with pytest.raises(WorkspaceTamperedError):
        new_run_dir(tmp_path)
    assert list(elsewhere.iterdir()) == []


# -- files inside protected directories, however the path is spelled ----------------------

def _case_insensitive(root):
    return (root / ".SHEATH").exists()


def test_protected_files_by_name_and_link(tmp_path):
    root = tmp_path.resolve()
    ensure_layout(root)
    secret, plain = root / ".sheath" / "tmp" / "s.txt", root / "plain.txt"
    secret.write_text("s")
    plain.write_text("p")
    os.link(secret, root / "hard.txt")
    os.link(plain, root / "other-name.txt")
    state = ProtectedFiles(root, (".sheath",))
    assert state.holding(secret) == ".sheath"
    assert state.holding(root / ".sheath") == ".sheath"
    assert state.holding(root / "hard.txt", os.lstat(root / "hard.txt")) == ".sheath"
    assert state.holding(root / "plain.txt", os.lstat(plain)) is None      # linked elsewhere
    assert state.holding(root / "handles" / "h1.txt") is None               # not asked about
    assert ProtectedFiles(root).holding(root / "handles" / "h1.txt") == "handles"
    assert state.holding(root) is None and state.holding(tmp_path.parent) is None
    if _case_insensitive(root):
        assert state.holding(root / ".SHEATH" / "TMP" / "S.TXT") == ".sheath"


def test_protected_files_need_no_layout(tmp_path):
    (tmp_path / "a").write_text("x")
    os.link(tmp_path / "a", tmp_path / "b")
    assert ProtectedFiles(tmp_path).holding(tmp_path / "a", os.lstat(tmp_path / "a")) is None


@pytest.mark.skipif(os.geteuid() == 0, reason="root can list any directory")
def test_a_linked_file_is_protected_when_the_directory_cannot_be_listed(tmp_path):
    root = tmp_path.resolve()
    ensure_layout(root)
    (root / "a").write_text("x")
    os.link(root / "a", root / "b")
    hidden = root / ".sheath" / "runs"
    hidden.chmod(0)
    try:
        assert ProtectedFiles(root).holding(root / "a", os.lstat(root / "a")) is not None
    finally:
        hidden.chmod(0o755)


def _state_with_a_run(tmp_path):
    """A root whose file ``a`` has a second name outside, and the folder of a running script,
    which can change it at any moment (it is mounted read-write as /sheath-run)."""
    root = tmp_path.resolve() / "r"
    root.mkdir()
    ensure_layout(root)
    (root / "a").write_text("x")
    outside = tmp_path.resolve() / "outside"
    outside.mkdir()
    os.link(root / "a", outside / "a")
    run = new_run_dir(root)
    (run / "d").mkdir()
    return root, outside, run


def test_looking_for_linked_files_never_leaves_the_state_folder(tmp_path, monkeypatch):
    root, outside, run = _state_with_a_run(tmp_path)
    lstat, scandir = os.lstat, os.scandir

    def swap():   # just after d was seen to be a folder
        if not (run / "d").is_symlink():
            (run / "d").rmdir()
            (run / "d").symlink_to(outside)

    def lstat_then_swap(path, *args, **kwargs):
        found = lstat(path, *args, **kwargs)
        if Path(path) == run / "d":
            swap()
        return found

    def scandir_then_swap(path):
        found = list(scandir(path))
        if "d" in [entry.name for entry in found]:
            swap()
        return contextlib.nullcontext(found)

    monkeypatch.setattr(os, "lstat", lstat_then_swap)
    monkeypatch.setattr(os, "scandir", scandir_then_swap)
    assert ProtectedFiles(root).holding(root / "a", os.stat(root / "a")) is None
    assert (run / "d").is_symlink()


def test_a_linked_file_is_protected_when_the_state_is_too_deep_to_search(tmp_path):
    root, _, run = _state_with_a_run(tmp_path)
    linked = os.stat(root / "a")
    assert ProtectedFiles(root).holding(root / "a", linked) is None
    (run / "/".join("d" * 70)).mkdir(parents=True)
    assert ProtectedFiles(root).holding(root / "a", linked) == ".sheath"
