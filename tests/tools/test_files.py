import contextlib
import os
import threading
import time

import pytest

from sheath import SheathConfig, PathEscapesRootError, Session
from sheath.nofollow import folder_at
from sheath.tools.files import list_files, read_file, write_file


def _session(tmp_path):
    return Session.create(SheathConfig(root_dir=tmp_path / "r"))


def test_write_then_read_roundtrip(tmp_path):
    sess = _session(tmp_path)
    msg = write_file(sess, "notes/a.txt", "hello\nworld\n")
    assert "a.txt" in msg
    assert read_file(sess, "notes/a.txt") == "hello\nworld\n"


def test_read_is_bounded_by_limit_and_start_line(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "big.txt", "".join(f"line{i}\n" for i in range(1, 101)))
    out = read_file(sess, "big.txt", start_line=10, limit=3)
    assert out == "line10\nline11\nline12\n"


def test_read_file_caps_total_characters_on_long_lines(tmp_path):
    # Minified-HTML style: one enormous line. limit=lines doesn't bound chars, so the
    # char cap must kick in to protect the context window.
    sess = _session(tmp_path)
    write_file(sess, "big.html", "x" * 200_000)  # single 200k-char line
    out = read_file(sess, "big.html")
    assert len(out) <= 50_000 + 200  # cap + truncation note
    assert "truncated" in out.lower()


def test_read_past_eof_returns_empty(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "one\ntwo\n")
    assert read_file(sess, "a.txt", start_line=100) == ""


def test_read_rejects_start_line_below_one_or_negative_limit(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "one\ntwo\n")
    with pytest.raises(ValueError, match="1-based"):
        read_file(sess, "a.txt", start_line=0)
    with pytest.raises(ValueError):
        read_file(sess, "a.txt", limit=-1)


def test_write_rejects_path_outside_root(tmp_path):
    sess = _session(tmp_path)
    with pytest.raises(PathEscapesRootError):
        write_file(sess, "../escape.txt", "x")


def test_read_rejects_path_outside_root(tmp_path):
    sess = _session(tmp_path)
    with pytest.raises(PathEscapesRootError):
        read_file(sess, "/etc/passwd")


def test_list_files_empty_path_means_root(tmp_path):
    # A model passing "" for "current dir" should get the root listing, not an error.
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "1")
    assert "a.txt" in list_files(sess, "")


def test_list_files_returns_relative_paths(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "1")
    write_file(sess, "sub/b.txt", "2")
    listing = set(list_files(sess, "."))
    assert "a.txt" in listing
    assert "sub/b.txt" in listing


def test_list_files_rejects_path_outside_root(tmp_path):
    sess = _session(tmp_path)
    with pytest.raises(PathEscapesRootError):
        list_files(sess, "..")



def test_read_file_rejects_binary(tmp_path):
    sess = _session(tmp_path)
    (sess.root / "blob.bin").write_bytes(b"\x00\x01\x02PK\x03\x04" * 100)
    with pytest.raises(ValueError, match="binary file"):
        read_file(sess, "blob.bin")


def test_read_file_replaces_invalid_utf8_instead_of_raising(tmp_path):
    sess = _session(tmp_path)
    (sess.root / "latin.txt").write_bytes("caf\xe9\n".encode("latin-1"))
    assert read_file(sess, "latin.txt") == "caf�\n"


def test_read_file_refuses_a_fifo_without_blocking(tmp_path):
    sess = _session(tmp_path)
    os.mkfifo(sess.root / "pipe")
    with pytest.raises(ValueError, match="not a regular file"):
        read_file(sess, "pipe")


def test_read_file_does_not_load_a_huge_line_whole(tmp_path, monkeypatch):
    sess = _session(tmp_path)
    (sess.root / "one_line.txt").write_text("x" * 5_000_000)
    from pathlib import Path

    def boom(self, *a, **k):
        raise AssertionError("read_text must not be used")

    monkeypatch.setattr(Path, "read_text", boom)
    out = read_file(sess, "one_line.txt")
    assert len(out) <= 50_000 + 200 and "truncated" in out.lower()


@pytest.mark.parametrize("target", ["handles/h1.txt", "inputs/x/a.csv", ".scripts/s.py",
                                    ".sheath/manifest.json"])
def test_write_file_refuses_protected_directories(tmp_path, target):
    sess = _session(tmp_path)
    with pytest.raises(ValueError, match="managed by sheath"):
        write_file(sess, target, "x")


def test_write_file_refuses_a_link_into_a_protected_directory(tmp_path):
    sess = _session(tmp_path)
    (sess.root / "alias").symlink_to(sess.root / "handles")
    with pytest.raises(ValueError, match="managed by sheath"):
        write_file(sess, "alias/h9.txt", "x")


def test_list_files_skips_state_dir_and_links_and_is_capped(tmp_path):
    sess = _session(tmp_path)
    sess.store.put("x", source="t")
    (sess.root / "a.txt").write_text("1")
    (sess.root / "link").symlink_to(sess.root / "a.txt")
    listed = list_files(sess)
    assert "a.txt" in listed and "handles/h1.txt" in listed
    assert "link" not in listed and not any(p.startswith(".sheath") for p in listed)
    (sess.root / "many").mkdir()
    for i in range(2100):
        (sess.root / "many" / f"f{i:04d}").write_text("")
    listed = list_files(sess, "many")
    assert len(listed) == 2001 and "100 more" in listed[-1]


def test_file_tools_wait_for_the_sandbox_lock(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "hi\n")
    done = []
    sess.io_lock.acquire()
    t = threading.Thread(target=lambda: done.append(read_file(sess, "a.txt")))
    t.start()
    time.sleep(0.2)
    assert done == []                      # blocked while a run holds the lock
    sess.io_lock.release()
    t.join(timeout=5)
    assert done == ["hi\n"]


def test_read_file_refuses_a_symlink_swapped_in_after_the_check(tmp_path, monkeypatch):
    sess = _session(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("top-secret\n")
    (sess.root / "link.txt").symlink_to(outside)
    monkeypatch.setattr("sheath.tools.files.safe_path", lambda root, p: root / p)
    with pytest.raises(ValueError, match="symlink"):
        read_file(sess, "link.txt")


def test_write_file_refuses_a_symlink_swapped_in_after_the_check(tmp_path, monkeypatch):
    sess = _session(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("original\n")
    (sess.root / "link.txt").symlink_to(outside)
    monkeypatch.setattr("sheath.tools.files.safe_path", lambda root, p: root / p)
    with pytest.raises(ValueError, match="symlink"):
        write_file(sess, "link.txt", "pwned")
    assert outside.read_text() == "original\n"


def test_write_file_to_a_fifo_fails_promptly(tmp_path):
    sess = _session(tmp_path)
    os.mkfifo(sess.root / "pipe")
    with pytest.raises(ValueError, match="not a regular file"):
        write_file(sess, "pipe", "x")


def test_write_file_to_a_directory_is_refused(tmp_path):
    sess = _session(tmp_path)
    (sess.root / "d").mkdir()
    with pytest.raises(ValueError):
        write_file(sess, "d", "x")


def test_read_file_splits_bare_carriage_return_lines(tmp_path):
    sess = _session(tmp_path)
    (sess.root / "mac.txt").write_bytes(b"one\rtwo\rthree\r")
    assert read_file(sess, "mac.txt", start_line=2, limit=1) == "two\r"
    assert read_file(sess, "mac.txt", start_line=3, limit=5) == "three\r"


@pytest.mark.parametrize("width", [65535, 131071])
def test_read_file_counts_crlf_lines_once_at_a_chunk_boundary(tmp_path, width):
    sess = _session(tmp_path)
    line = b"y" * width + b"\r\n"
    (sess.root / "dos.txt").write_bytes(line * 3 + b"tail\r\n")
    big = 10 * width
    assert read_file(sess, "dos.txt", start_line=2, limit=1, max_chars=big) == line.decode()
    assert read_file(sess, "dos.txt", start_line=4, limit=5, max_chars=big) == "tail\r\n"
    assert read_file(sess, "dos.txt", limit=100, max_chars=big) == (
        (line * 3 + b"tail\r\n").decode())


def test_write_file_with_unencodable_content_leaves_the_file_intact(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "keep.txt", "precious")
    with pytest.raises(UnicodeEncodeError):
        write_file(sess, "keep.txt", "bad \ud800 surrogate")
    assert (sess.root / "keep.txt").read_text() == "precious"


# --- read_file line_numbers -------------------------------------------------------------

def test_read_file_line_numbers_prefix_each_line(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "one\ntwo\nthree\n")
    assert read_file(sess, "a.txt", start_line=2, line_numbers=True) == (
        "     2\ttwo\n     3\tthree\n")


# --- list_files pattern -----------------------------------------------------------------

def _tree(sess):
    for rel in ("a.csv", "b.txt", "data/c.csv", "data/deep/d.csv", "data/e.json"):
        write_file(sess, rel, "x")


def test_list_files_pattern_star_stays_in_one_folder(tmp_path):
    sess = _session(tmp_path)
    _tree(sess)
    assert list_files(sess, ".", "*.csv") == ["a.csv"]


def test_list_files_pattern_double_star_spans_folders(tmp_path):
    sess = _session(tmp_path)
    _tree(sess)
    assert list_files(sess, ".", "**/*.csv") == ["a.csv", "data/c.csv", "data/deep/d.csv"]


def test_list_files_pattern_is_relative_to_path(tmp_path):
    sess = _session(tmp_path)
    _tree(sess)
    assert list_files(sess, "data", "*.json") == ["data/e.json"]
    assert list_files(sess, "data", "deep/*") == ["data/deep/d.csv"]


def test_list_files_pattern_on_a_single_file(tmp_path):
    sess = _session(tmp_path)
    _tree(sess)
    assert list_files(sess, "b.txt", "*.txt") == ["b.txt"]
    assert list_files(sess, "b.txt", "*.csv") == []


@pytest.mark.parametrize("bad", ["/etc/*", "../*", "data/../../x"])
def test_list_files_rejects_escaping_patterns(tmp_path, bad):
    sess = _session(tmp_path)
    with pytest.raises(ValueError, match="invalid pattern"):
        list_files(sess, ".", bad)


# --- edit_file --------------------------------------------------------------------------

from sheath.tools.files import edit_file  # noqa: E402


def test_edit_file_replaces_a_unique_match_and_shows_numbered_lines(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.py", "x = 1\ny = 2\nz = 3\n")
    out = edit_file(sess, "a.py", "y = 2", "y = 20")
    assert read_file(sess, "a.py") == "x = 1\ny = 20\nz = 3\n"
    assert out.startswith("replaced 1 occurrence(s) in a.py")
    assert "     2\ty = 20\n" in out


def test_edit_file_refuses_an_ambiguous_match_and_names_the_lines(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "dup\nother\ndup\n")
    with pytest.raises(ValueError, match=r"occurs 2 times.*lines 1, 3"):
        edit_file(sess, "a.txt", "dup", "new")
    assert read_file(sess, "a.txt") == "dup\nother\ndup\n"


def test_edit_file_replace_all(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "dup\nother\ndup\n")
    assert edit_file(sess, "a.txt", "dup", "new", replace_all=True).startswith(
        "replaced 2 occurrence(s)")
    assert read_file(sess, "a.txt") == "new\nother\nnew\n"


def test_edit_file_can_delete_text(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "keep\ndrop\nkeep2\n")
    edit_file(sess, "a.txt", "drop\n", "")
    assert read_file(sess, "a.txt") == "keep\nkeep2\n"


def test_edit_file_no_match_points_at_a_near_match(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "one\nHello World\n")
    with pytest.raises(ValueError, match="case-insensitive match starts on line 2"):
        edit_file(sess, "a.txt", "hello world", "x")
    with pytest.raises(ValueError, match="differing only in whitespace starts on line 2"):
        edit_file(sess, "a.txt", "Hello   World", "x")
    with pytest.raises(ValueError, match="not found"):
        edit_file(sess, "a.txt", "absent", "x")


@pytest.mark.parametrize("old,new", [("", "x"), ("same", "same")])
def test_edit_file_rejects_empty_or_identical_text(tmp_path, old, new):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "same\n")
    with pytest.raises(ValueError):
        edit_file(sess, "a.txt", old, new)


def test_edit_file_keeps_crlf_line_endings_and_permissions(tmp_path):
    sess = _session(tmp_path)
    target = sess.root / "dos.txt"
    target.write_bytes(b"a\r\nb\r\nc\r\n")
    os.chmod(target, 0o640)
    out = edit_file(sess, "dos.txt", "b", "B")
    assert target.read_bytes() == b"a\r\nB\r\nc\r\n"
    assert target.stat().st_mode & 0o777 == 0o640
    assert "     2\tB\r\n" in out
    assert [p.name for p in sess.root.iterdir() if p.name.endswith(".tmp")] == []


def test_edit_file_line_numbers_match_read_file_with_bare_cr(tmp_path):
    sess = _session(tmp_path)
    (sess.root / "mac.txt").write_bytes(b"one\rtwo\rtwo\r")
    with pytest.raises(ValueError, match="lines 2, 3"):
        edit_file(sess, "mac.txt", "two", "x")


@pytest.mark.parametrize("rel", ["handles/x.txt", "inputs/x.txt", ".sheath/x.txt"])
def test_edit_file_refuses_protected_directories(tmp_path, rel):
    sess = _session(tmp_path)
    target = sess.root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("data\n")
    with pytest.raises(ValueError, match="managed by sheath"):
        edit_file(sess, rel, "data", "evil")
    assert target.read_text() == "data\n"


def test_edit_file_refuses_escaping_links_binary_and_non_utf8(tmp_path):
    sess = _session(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("data\n")
    os.symlink(outside, sess.root / "link.txt")
    with pytest.raises(PathEscapesRootError):
        edit_file(sess, "link.txt", "data", "x")
    assert outside.read_text() == "data\n"
    (sess.root / "bin.dat").write_bytes(b"data\0\0")
    with pytest.raises(ValueError, match="binary"):
        edit_file(sess, "bin.dat", "data", "x")
    (sess.root / "latin.txt").write_bytes(b"caf\xe9 data\n")
    with pytest.raises(ValueError, match="UTF-8"):
        edit_file(sess, "latin.txt", "data", "x")


def test_edit_file_refuses_files_over_the_size_cap(tmp_path, monkeypatch):
    import sheath.tools.files as files
    monkeypatch.setattr(files, "_MAX_EDIT_BYTES", 10)
    sess = _session(tmp_path)
    write_file(sess, "big.txt", "data " * 10)
    with pytest.raises(ValueError, match="run_python"):
        edit_file(sess, "big.txt", "data", "x")


def test_edit_file_rejects_path_outside_root(tmp_path):
    sess = _session(tmp_path)
    with pytest.raises(PathEscapesRootError):
        edit_file(sess, "../escape.txt", "a", "b")


def test_edit_file_preview_is_bounded(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "start\n")
    out = edit_file(sess, "a.txt", "start", "\n".join("y" * 200 for _ in range(500)))
    assert len(out) <= 4200
    assert "preview truncated" in out


# -- handle files are refused once altered ---------------------------------------------


def _tampered(tmp_path, *, tamper=True):
    """A session holding one text handle, altered on disk after it was stored."""
    sess = _session(tmp_path)
    handle = sess.store.put("alpha original\n", source="t")
    if tamper:
        (sess.root / handle.path).write_text("alpha forged!!\n", encoding="utf-8")
    return sess, handle


def test_read_file_refuses_a_tampered_handle(tmp_path):
    sess, h = _tampered(tmp_path)
    with pytest.raises(ValueError, match="changed on disk"):
        read_file(sess, h.path)


def test_read_file_refuses_a_tampered_handle_under_any_spelling(tmp_path):
    sess, h = _tampered(tmp_path)
    name = h.path.split("/")[1]
    (sess.root / "outputs").mkdir(exist_ok=True)
    (sess.root / "linked").symlink_to(sess.root / "handles")
    os.link(sess.root / h.path, sess.root / "outputs/hard.txt")
    spellings = [f"./{h.path}", f"outputs/../{h.path}", str(sess.root / h.path),
                 f"linked/{name}", "outputs/hard.txt"]
    if (sess.root / h.path.upper()).exists():   # a case-insensitive filesystem
        spellings.append(h.path.upper())
    for spelling in spellings:
        with pytest.raises(ValueError, match="changed on disk"):
            read_file(sess, spelling)


def test_read_file_refuses_a_handle_path_redirected_to_another_file(tmp_path):
    sess, h = _tampered(tmp_path, tamper=False)
    (sess.root / "forged.txt").write_text("alpha forged!!\n", encoding="utf-8")
    (sess.root / h.path).unlink()
    (sess.root / h.path).symlink_to(sess.root / "forged.txt")
    with pytest.raises(ValueError, match="changed on disk"):
        read_file(sess, h.path)


def test_read_file_refuses_a_tampered_binary_looking_handle_and_input(tmp_path):
    sess, h = _tampered(tmp_path)
    (sess.root / h.path).write_bytes(b"\0forged")
    with pytest.raises(ValueError, match="changed on disk"):
        read_file(sess, h.path)
    upload = sess.add_input(b"a,b\n1,2\n", input_id="u1", name="u.csv")
    assert read_file(sess, upload.path) == "a,b\n1,2\n"
    os.chmod(sess.root / upload.path, 0o644)
    (sess.root / upload.path).write_text("a,b\n9,9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed on disk"):
        read_file(sess, upload.path)


def test_read_file_reads_the_file_it_checked(tmp_path, monkeypatch):
    sess, h = _tampered(tmp_path, tamper=False)
    real = sess.store.verify_file

    def check_then_swap(rel, **kwargs):
        real(rel, **kwargs)
        other = sess.root / "other.txt"
        other.write_text("alpha forged!!\n", encoding="utf-8")
        os.replace(other, sess.root / h.path)

    monkeypatch.setattr(sess.store, "verify_file", check_then_swap)
    assert read_file(sess, h.path) == "alpha original\n"


def test_verify_file_ignores_other_missing_and_digestless_files(tmp_path):
    sess, h = _tampered(tmp_path)
    write_file(sess, "plain.txt", "x\n")
    sess.store.verify_file("plain.txt")
    sess.store.verify_file("no/such/file")
    sess.store.manifest_handles()[h.id].digest = None
    sess.store.verify_file(h.path)


def test_missing_handle_file_keeps_the_usual_error(tmp_path):
    sess, h = _tampered(tmp_path)
    (sess.root / h.path).unlink()
    sess.store.verify_file(h.path)
    with pytest.raises(FileNotFoundError):
        read_file(sess, h.path)


def test_ordinary_files_are_unaffected(tmp_path):
    sess, h = _tampered(tmp_path, tamper=False)
    assert read_file(sess, h.path) == "alpha original\n"   # an intact handle
    write_file(sess, "notes.txt", "one\n")
    write_file(sess, "notes.txt", "two\n")
    assert read_file(sess, "notes.txt") == "two\n"


def test_edit_file_refuses_a_hard_link_to_a_tampered_handle(tmp_path):
    # edit_file replies with the lines around the edit; handles/ itself is already refused.
    sess, h = _tampered(tmp_path)
    (sess.root / "outputs").mkdir(exist_ok=True)
    os.link(sess.root / h.path, sess.root / "outputs/hard.txt")
    with pytest.raises(ValueError, match="changed on disk") as error:
        edit_file(sess, "outputs/hard.txt", "alpha", "beta")
    assert "forged" not in str(error.value)
    assert (sess.root / "outputs/hard.txt").read_text() == "alpha forged!!\n"


def test_edit_file_refuses_the_file_a_handle_path_was_redirected_to(tmp_path):
    sess, h = _tampered(tmp_path, tamper=False)
    (sess.root / "forged.txt").write_text("alpha forged!!\n", encoding="utf-8")
    (sess.root / h.path).unlink()
    (sess.root / h.path).symlink_to(sess.root / "forged.txt")
    with pytest.raises(ValueError, match="changed on disk"):
        edit_file(sess, "forged.txt", "alpha", "beta")


def test_edit_file_edits_a_link_to_an_intact_handle_without_touching_it(tmp_path):
    sess, h = _tampered(tmp_path, tamper=False)
    (sess.root / "outputs").mkdir(exist_ok=True)
    os.link(sess.root / h.path, sess.root / "outputs/hard.txt")
    assert "beta original" in edit_file(sess, "outputs/hard.txt", "alpha", "beta")
    assert sess.store.get(h.id) == "alpha original\n"


# -- sheath's own state is never read, however the path is spelled ---------------------

_STATE_FILE = ".sheath/transcript.jsonl"


def _with_state(tmp_path):
    sess = _session(tmp_path)
    (sess.root / _STATE_FILE).write_text("SENSITIVE needle\n", encoding="utf-8")
    (sess.root / "outputs").mkdir(exist_ok=True)
    os.link(sess.root / _STATE_FILE, sess.root / "outputs/hard.txt")
    (sess.root / "outputs/soft").symlink_to(sess.root / ".sheath")
    (sess.root / "outputs/soft.txt").symlink_to(sess.root / _STATE_FILE)
    return sess


def _state_paths(sess):
    paths = [_STATE_FILE, "./outputs/../.sheath/transcript.jsonl", str(sess.root / _STATE_FILE),
             "outputs/hard.txt", "outputs/soft/transcript.jsonl", "outputs/soft.txt"]
    if (sess.root / ".SHEATH").exists():   # a case-insensitive filesystem
        paths += [".SHEATH/transcript.jsonl", ".Sheath/TRANSCRIPT.JSONL", "OUTPUTS/HARD.TXT"]
    return paths


def test_read_file_refuses_state_dir(tmp_path):
    sess = _with_state(tmp_path)
    for path in _state_paths(sess):
        with pytest.raises(ValueError, match="private to sheath"):
            read_file(sess, path)
    with pytest.raises(ValueError, match="private to sheath"):   # not even whether it exists
        read_file(sess, ".sheath/missing.txt")


def test_edit_file_refuses_state_dir(tmp_path):
    sess = _with_state(tmp_path)
    for path in _state_paths(sess):
        with pytest.raises(ValueError, match="managed by sheath|private to sheath"):
            edit_file(sess, path, "needle", "x")
    assert (sess.root / _STATE_FILE).read_text() == "SENSITIVE needle\n"


def test_write_file_never_changes_state(tmp_path):
    sess = _with_state(tmp_path)
    for path in _state_paths(sess):
        try:
            write_file(sess, path, "x")
        except ValueError:
            pass
    assert (sess.root / _STATE_FILE).read_text() == "SENSITIVE needle\n"


def test_read_file_still_reads_handles_and_linked_files(tmp_path):
    sess = _with_state(tmp_path)
    h = sess.store.put("alpha\n", source="t", kind="text")
    os.link(sess.root / h.path, sess.root / "outputs/handle.txt")
    write_file(sess, "a.txt", "mine\n")
    os.link(sess.root / "a.txt", sess.root / "b.txt")
    assert read_file(sess, h.path) == read_file(sess, "outputs/handle.txt") == "alpha\n"
    assert read_file(sess, "b.txt") == "mine\n"


def test_list_files_skips_state_dir_however_it_is_spelled(tmp_path):
    sess = _with_state(tmp_path)
    assert list_files(sess, ".sheath") == list_files(sess, "outputs/soft") == []
    if (sess.root / ".SHEATH").exists():
        assert list_files(sess, ".SHEATH") == []
        os.rename(sess.root / ".sheath", sess.root / ".Sheath")
        assert not any(p.lower().startswith(".sheath") for p in list_files(sess))


# --- a folder swapped for a link between the check and the use ---------------------------
# What a script of another session on the same root can do at any moment.

@pytest.fixture
def swapped(tmp_path, monkeypatch):
    """``swapped(rel, after, to)``: once ``after`` (a function of the files module) returns, the
    path ``rel`` is a link to ``to``, by default a folder outside. Nothing there may change."""
    sess = _session(tmp_path)
    outside = tmp_path / "outside"
    for folder in (outside, outside / "deep"):
        folder.mkdir()
        (folder / "f.txt").write_text("secret data\n")

    def tree(top):
        return {p: (p.lstat().st_mode, p.read_bytes() if p.is_file() else None)
                for p in top.rglob("*")}

    def arrange(rel, after="safe_path", to=outside):
        import sheath.tools.files as files
        real = getattr(files, after)

        def then_swap(*args, **kwargs):
            result = real(*args, **kwargs)
            path = sess.root / rel
            if not path.is_symlink():
                if path.exists():
                    path.rename(tmp_path / "moved")
                path.symlink_to(to)
                swaps.append(rel)
            return result

        monkeypatch.setattr(files, after, then_swap)
        return sess

    swaps = []
    before = tree(outside)
    yield arrange
    assert swaps and tree(outside) == before


def _fill(tmp_path):
    for rel in ("d/f.txt", "d/deep/f.txt"):
        path = tmp_path / "r" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("own data\n")


@pytest.mark.parametrize("rel, part", [("d/f.txt", "d"), ("d/deep/f.txt", "d"),
                                       ("d/deep/f.txt", "d/deep"), ("d/f.txt", "d/f.txt")])
@pytest.mark.parametrize("tool", ["read", "write", "edit"])
def test_file_tools_refuse_a_part_swapped_for_a_link(tmp_path, swapped, tool, rel, part):
    _fill(tmp_path)
    to = tmp_path / "outside" / ("f.txt" if part == rel else "")
    sess = swapped(part, to=to)
    with pytest.raises(ValueError, match="link") as error:
        if tool == "read":
            read_file(sess, rel)
        elif tool == "write":
            write_file(sess, rel, "evil")
        else:
            edit_file(sess, rel, "data", "evil")
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("tool, after", [("write", "check_write"), ("write", "_check_overwrite"),
                                         ("edit", "check_write"), ("edit", "_written_by_other")])
@pytest.mark.parametrize("part", ["d", "d/deep"])
def test_writes_refuse_a_folder_swapped_at_a_later_moment(tmp_path, swapped, tool, after, part):
    _fill(tmp_path)
    sess = swapped(part, after)
    with pytest.raises(ValueError, match="link"):
        if tool == "write":
            write_file(sess, "d/deep/f.txt", "evil")
        else:
            edit_file(sess, "d/deep/f.txt", "data", "evil")


@pytest.mark.parametrize("tool, after", [("write", "_check_overwrite"),
                                         ("edit", "_written_by_other")])
def test_writes_replace_a_link_put_at_the_name_itself(tmp_path, swapped, tool, after):
    _fill(tmp_path)
    sess = swapped("d/f.txt", after, tmp_path / "outside/f.txt")
    if tool == "write":
        write_file(sess, "d/f.txt", "new data\n")
    else:
        edit_file(sess, "d/f.txt", "own", "new")
    assert not (sess.root / "d/f.txt").is_symlink()
    assert (sess.root / "d/f.txt").read_text() == "new data\n"


@pytest.mark.parametrize("part", ["new", "new/er"])
def test_write_file_refuses_a_missing_folder_that_appears_as_a_link(tmp_path, swapped, part):
    sess = swapped(part)
    (sess.root / part).parent.mkdir(exist_ok=True)
    with pytest.raises(ValueError, match="link"):
        write_file(sess, "new/er/folder/f.txt", "evil")


@pytest.mark.parametrize("tool", ["read", "write", "edit", "list"])
@pytest.mark.parametrize("protected", ["handles", "inputs", ".scripts", ".sheath"])
def test_file_tools_refuse_a_swap_to_a_protected_folder(tmp_path, swapped, tool, protected):
    _fill(tmp_path)
    inside = tmp_path / "r" / protected
    sess = swapped("d", to=inside)
    (inside / "f.txt").write_text("state data\n")
    names = sorted(os.listdir(inside))
    with pytest.raises(ValueError, match="link"):
        if tool == "read":
            read_file(sess, "d/f.txt")
        elif tool == "write":
            write_file(sess, "d/f.txt", "evil")
        elif tool == "edit":
            edit_file(sess, "d/f.txt", "data", "evil")
        else:
            list_files(sess, "d")
    assert sorted(os.listdir(inside)) == names
    assert (inside / "f.txt").read_text() == "state data\n"


@pytest.mark.parametrize("path, part", [("d", "d"), ("d/deep", "d"), ("d/deep", "d/deep"),
                                        ("d/f.txt", "d"), ("d/f.txt", "d/f.txt")])
def test_list_files_refuses_a_part_swapped_for_a_link(tmp_path, swapped, path, part):
    _fill(tmp_path)
    to = tmp_path / "outside" / ("f.txt" if part == "d/f.txt" else "")
    sess = swapped(part, to=to)
    with pytest.raises(ValueError, match="link"):
        list_files(sess, path)


def test_list_files_skips_a_folder_swapped_during_the_walk(tmp_path, monkeypatch):
    sess = _session(tmp_path)
    _fill(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("x")
    real, seen = os.scandir, []
    folder = os.stat(sess.root / "d")

    def scan_then_swap(path="."):
        if not os.path.samestat(os.stat(path), folder):
            return real(path)
        if not seen:   # any later scan of the folder also ends just before the swap
            seen.extend(real(path))
            (sess.root / "d/deep").rename(tmp_path / "moved")
            (sess.root / "d/deep").symlink_to(outside)
        return contextlib.nullcontext(seen)

    monkeypatch.setattr(os, "scandir", scan_then_swap)
    assert list_files(sess, "d") == ["d/f.txt"]
    assert seen


def test_file_tools_still_use_a_link_that_stays_inside(tmp_path):
    sess = _session(tmp_path)
    _fill(tmp_path)
    (sess.root / "alias").symlink_to(sess.root / "d")
    (sess.root / "one.txt").symlink_to(sess.root / "d/f.txt")
    assert read_file(sess, "alias/f.txt") == read_file(sess, "one.txt") == "own data\n"
    assert write_file(sess, "alias/new/g.txt", "x") == "wrote 1 bytes to d/new/g.txt"
    edit_file(sess, "one.txt", "own", "our")
    assert (sess.root / "one.txt").is_symlink()
    assert (sess.root / "d/f.txt").read_text() == "our data\n"
    assert list_files(sess, "alias") == ["d/deep/f.txt", "d/f.txt", "d/new/g.txt"]


def test_list_files_order_and_paths_with_nothing_to_list(tmp_path):
    sess = _session(tmp_path)
    for rel in ("a/z.txt", "a.txt", "a-b/c.txt", "B.txt", ".hidden/x"):
        write_file(sess, rel, "x")
    assert list_files(sess) == [".hidden/x", "B.txt", "a/z.txt", "a-b/c.txt", "a.txt"]
    os.mkfifo(sess.root / "pipe")
    assert list_files(sess, "missing") == list_files(sess, "pipe") == []
    assert list_files(sess, "a.txt/x") == []


def test_errors_for_a_missing_file_and_a_file_in_the_way(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "x")
    with pytest.raises(FileNotFoundError, match="r/no/f.txt'"):
        read_file(sess, "no/f.txt")
    with pytest.raises(NotADirectoryError, match="r/a.txt/f.txt'"):
        read_file(sess, "a.txt/f.txt")
    with pytest.raises(FileExistsError, match="r/a.txt'"):
        write_file(sess, "a.txt/f.txt", "x")
    for tool in (lambda: read_file(sess, "."), lambda: write_file(sess, ".", "x")):
        with pytest.raises(ValueError, match="not a regular file: '.'"):
            tool()


# --- a tree made to be slow to list ------------------------------------------------------

def _chain(sess, first, depth, name="n"):
    with folder_at(sess.root, (first, *(name,) * depth), make=True) as fd:
        os.close(os.open("f.txt", os.O_CREAT | os.O_WRONLY, 0o600, dir_fd=fd))


def test_list_files_opens_a_deep_folder_once_and_says_what_it_left_out(tmp_path, monkeypatch):
    sess = _session(tmp_path)
    for i in range(5):
        _chain(sess, f"deep{i}", 200)
        _chain(sess, f"fine{i}", 50)
    real, opened, most = os.open, [], []

    def counting(*args, **kwargs):
        opened.append(args[0])
        most.append(len(os.listdir("/dev/fd")))
        return real(*args, **kwargs)

    before = len(os.listdir("/dev/fd"))
    monkeypatch.setattr(os, "open", counting)
    listed = list_files(sess)
    monkeypatch.undo()
    assert len(opened) < 5 * (64 + 52) + 50   # once per folder, not once per folder above it
    assert max(most) < before + 80
    assert listed[:-1] == [f"fine{i}/" + "n/" * 50 + "f.txt" for i in range(5)]
    assert listed[-1] == ("... [5 folders or files not reached. If they are too deep, list a folder "
                          "further down; if their path is too long, first move them nearer to the "
                          "workspace root with run_python]")
    assert list_files(sess, "deep0/" + "n/" * 150) == ["deep0/" + "n/" * 200 + "f.txt"]


def test_list_files_leaves_out_paths_too_long_to_use(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "x")
    _chain(sess, "long", 9, "\u00e9" * 60)   # counted in bytes: 120 each
    listed = list_files(sess)
    assert listed[0] == "a.txt" and "1 folders or files not reached" in listed[1]
    assert len(listed) == 2
    # What the note advises: listing further down does not help here, moving does.
    deep = "long/" + "/".join(["\u00e9" * 60] * 7)
    assert "not reached" in list_files(sess, deep)[-1]
    (sess.root / deep).rename(sess.root / "near")
    assert list_files(sess, "near") == ["near/" + "/".join(["\u00e9" * 60] * 2) + "/f.txt"]


def test_list_files_does_not_mention_what_is_too_deep_in_its_own_state(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "x")
    _chain(sess, ".sheath", 100)
    assert list_files(sess) == ["a.txt"]


def test_read_file_ignores_a_link_put_into_the_state_of_a_running_script(tmp_path, monkeypatch):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "own\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    os.link(sess.root / "a.txt", outside / "a.txt")
    run = sess.root / ".sheath/runs/one"
    (run / "d").mkdir(parents=True)
    real = os.lstat, os.open

    def swap():
        if not (run / "d").is_symlink():
            (run / "d").rmdir()
            (run / "d").symlink_to(outside)

    def lstat(path, *args, **kwargs):
        found = real[0](path, *args, **kwargs)
        if os.fspath(path) == str(run / "d"):
            swap()
        return found

    def opening(path, *args, **kwargs):
        if path == "d":
            swap()
        return real[1](path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "open", opening)
    assert read_file(sess, "a.txt") == "own\n"
    assert real[0](run / "d").st_mode & 0o170000 == 0o120000   # it was swapped
