import importlib
import os
from pathlib import Path

import pytest

from sheath import SheathConfig, PathEscapesRootError, Session
from sheath.root_lock import RootLock, WorkspaceBusyError
from sheath.tools.files import list_files, write_file
from sheath.tools.search import _search_python, search


def _session(tmp_path):
    return Session.create(SheathConfig(root_dir=tmp_path / "r"))


def _seed(sess):
    write_file(sess, "a.txt", "alpha\nbeta\nGAMMA gamma\n")
    write_file(sess, "sub/b.txt", "delta\nalpha again\n")


def test_search_finds_matches_across_files(tmp_path):
    sess = _session(tmp_path)
    _seed(sess)
    hits = search(sess, "alpha")
    files = {h["file"] for h in hits}
    assert files == {"a.txt", "sub/b.txt"}
    assert all("line" in h and "text" in h for h in hits)


def test_search_can_target_a_single_file(tmp_path):
    sess = _session(tmp_path)
    _seed(sess)
    hits = search(sess, "alpha", path="a.txt")
    assert {h["file"] for h in hits} == {"a.txt"}
    assert hits[0]["line"] == 1


def test_search_ignore_case(tmp_path):
    sess = _session(tmp_path)
    _seed(sess)
    insensitive = search(sess, "gamma", ignore_case=True)
    assert any("GAMMA" in h["text"] for h in insensitive)


def test_search_respects_max_matches(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "many.txt", "x\n" * 50)
    hits = search(sess, "x", max_matches=5)
    assert len(hits) == 5


def test_search_rejects_path_outside_root(tmp_path):
    sess = _session(tmp_path)
    with pytest.raises(PathEscapesRootError):
        search(sess, "x", path="..")


def test_python_fallback_matches_directly(tmp_path):
    # Exercise the fallback regardless of whether rg is installed.
    sess = _session(tmp_path)
    _seed(sess)
    hits = _search_python(sess.root, sess.root, "alpha", ignore_case=False, max_matches=100)
    assert {h["file"] for h in hits} == {"a.txt", "sub/b.txt"}


def test_rg_and_python_backends_agree(tmp_path):
    # The two backends must return identical results (guards env-dependent drift):
    # one hit per matching line, char-offset col, same text.
    from sheath.tools.files import write_file

    sess = _session(tmp_path)
    write_file(sess, "p.txt", "xx xx xx\naaé match here\nnothing\nxx again\n")

    rg_hits = search(sess, "xx")  # rg path (installed on this machine)
    py_hits = _search_python(sess.root, sess.root, "xx", ignore_case=False, max_matches=100)
    assert rg_hits == py_hits

    # Non-ASCII line: col is a CHARACTER offset on both backends.
    rg_m = search(sess, "match")
    py_m = _search_python(sess.root, sess.root, "match", ignore_case=False, max_matches=100)
    assert rg_m == py_m
    assert rg_m[0]["col"] == 4  # 'aaé ' is 4 characters


def test_long_matching_line_is_clipped(tmp_path):
    # Minified-HTML style: a single enormous line. The hit text must be bounded so a
    # search result can't flood the model context.
    from sheath.tools.files import write_file

    sess = _session(tmp_path)
    write_file(sess, "min.html", "x" * 100_000 + "NEEDLE" + "y" * 100_000)
    hits = search(sess, "NEEDLE")
    assert len(hits) == 1
    assert len(hits[0]["text"]) <= 300        # clipped, not 200k chars
    assert "NEEDLE" in hits[0]["text"]         # window is centered on the match
    assert hits[0]["text"].startswith("…")     # truncation markers present


def test_one_hit_per_line_even_with_multiple_matches(tmp_path):
    from sheath.tools.files import write_file

    sess = _session(tmp_path)
    write_file(sess, "m.txt", "xx xx xx\n")
    assert len(search(sess, "xx")) == 1  # one hit for the line, not three


def test_invalid_regex_raises_valueerror(tmp_path):
    from sheath.tools.files import write_file

    sess = _session(tmp_path)
    write_file(sess, "a.txt", "hello\n")
    with pytest.raises(ValueError):
        search(sess, "(unclosed")  # invalid on both rg and Python backends


def test_search_refuses_a_fifo_base(tmp_path):
    import os
    import pytest
    sess = _session(tmp_path)
    os.mkfifo(sess.root / "pipe")
    with pytest.raises(ValueError, match="not a regular file or directory"):
        search(sess, "x", path="pipe")


def test_search_clamps_max_matches(tmp_path):
    sess = _session(tmp_path)
    (sess.root / "big.txt").write_text("hit\n" * 5000)
    assert len(search(sess, "hit", max_matches=10**9)) == 1000


@pytest.mark.skipif(__import__("shutil").which("rg") is None, reason="ripgrep not on PATH")
def test_rg_search_skips_links_fifos_and_oversized_files_and_stops_early(tmp_path, monkeypatch):
    import os
    search_mod = importlib.import_module("sheath.tools.search")  # the package re-exports the function
    monkeypatch.setattr(search_mod, "_MAX_SEARCH_FILE_BYTES", 1000)
    sess = _session(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("needle outside\n")
    (sess.root / "link.txt").symlink_to(outside)
    os.mkfifo(sess.root / "pipe")
    (sess.root / "big.txt").write_text("needle " + "x" * 2000 + "\n")
    (sess.root / "real.txt").write_text("needle here\n" * 50)
    hits = search(sess, "needle", max_matches=5)
    assert len(hits) == 5 and {h["file"] for h in hits} == {"real.txt"}
    with pytest.raises(ValueError):
        search(sess, "(unclosed")


def test_python_search_skips_links_fifos_and_bounds_lines(tmp_path, monkeypatch):
    import os
    search_mod = importlib.import_module("sheath.tools.search")  # the package re-exports the function
    monkeypatch.setattr(search_mod.shutil, "which", lambda name: None)   # force the fallback
    sess = _session(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("needle outside\n")
    (sess.root / "link.txt").symlink_to(outside)
    os.mkfifo(sess.root / "pipe")
    (sess.root / "real.txt").write_text("x" * 3_000_000 + " needle tail\nneedle here\n")
    hits = search(sess, "needle")
    assert [(h["file"], h["line"]) for h in hits] == [("real.txt", 2)]


def _force_fallback(monkeypatch):
    importlib.import_module("sheath.tools.search")
    import sys
    monkeypatch.setattr(sys.modules["sheath.tools.search"].shutil, "which", lambda name: None)


@pytest.mark.parametrize("glob", ["../*", "/etc/*", "a/../../*", "..\\*"])
def test_search_rejects_escaping_globs(tmp_path, monkeypatch, glob):
    _force_fallback(monkeypatch)
    sess = _session(tmp_path)
    (tmp_path / "secret.txt").write_text("needle top-secret\n")
    with pytest.raises(ValueError, match="invalid glob"):
        search(sess, "needle", glob=glob)


def test_python_search_does_not_follow_a_linked_directory_out_of_the_root(tmp_path, monkeypatch):
    _force_fallback(monkeypatch)
    sess = _session(tmp_path)
    outdir = tmp_path / "outdir"
    outdir.mkdir()
    (outdir / "s.txt").write_text("needle outside\n")
    (sess.root / "linkdir").symlink_to(outdir)
    assert search(sess, "needle") == []


@pytest.mark.skipif(__import__("shutil").which("rg") is None, reason="ripgrep not on PATH")
def test_rg_search_handles_non_utf8_lines_and_names(tmp_path):
    sess = _session(tmp_path)
    (sess.root / "latin.txt").write_bytes(b"caf\xe9 needle\n")
    hits = search(sess, "needle")
    assert len(hits) == 1 and "needle" in hits[0]["text"] and hits[0]["col"] == 5


def test_search_result_is_capped_by_total_size(tmp_path):
    import json
    sess = _session(tmp_path)
    (sess.root / "big.txt").write_text(("needle " + "y" * 2000 + "\n") * 1000)
    hits = search(sess, "needle", max_matches=1000)
    assert len(json.dumps(hits)) <= 61_000
    assert "more matches omitted" in hits[-1]["note"]


def test_python_fallback_bounds_a_catastrophic_regex(tmp_path, monkeypatch):
    # A model-supplied pattern with exponential backtracking against a model-written file
    # must not pin the host process: the scan runs in a child that is killed on timeout.
    import threading
    import time

    _force_fallback(monkeypatch)
    search_mod = importlib.import_module("sheath.tools.search")
    monkeypatch.setattr(search_mod, "_PY_TIMEOUT_S", 1.0)
    sess = _session(tmp_path)
    (sess.root / "evil.txt").write_text("a" * 30 + "!\n")
    ticks = []
    done = threading.Event()

    def heartbeat():
        while not done.is_set():
            ticks.append(time.monotonic())
            time.sleep(0.05)

    hb = threading.Thread(target=heartbeat, daemon=True)
    hb.start()
    start = time.monotonic()
    try:
        with pytest.raises(ValueError, match="search timed out"):
            search(sess, "(a+)+$")
    finally:
        done.set()
    elapsed = time.monotonic() - start
    assert elapsed < 10
    assert len(ticks) >= 10          # the host kept running Python while the search ran


def test_python_fallback_worker_keeps_confinement_and_results(tmp_path, monkeypatch):
    _force_fallback(monkeypatch)
    sess = _session(tmp_path)
    _seed(sess)
    hits = search(sess, "alpha", glob="*.txt")
    assert [(h["file"], h["line"], h["col"]) for h in hits] == [("a.txt", 1, 0),
                                                              ("sub/b.txt", 2, 0)]
    with pytest.raises(ValueError, match="invalid search pattern"):
        search(sess, "(unclosed")


@pytest.mark.skipif(__import__("shutil").which("rg") is None, reason="ripgrep not on PATH")
def test_rg_error_text_never_contains_the_host_root(tmp_path):
    import os
    sess = _session(tmp_path)
    locked = sess.root / "sub" / "locked.txt"
    locked.parent.mkdir()
    locked.write_text("needle\n")
    os.chmod(locked, 0)
    try:
        with pytest.raises(ValueError) as ei:
            search(sess, "needle", path="sub")
    finally:
        os.chmod(locked, 0o644)
    assert str(sess.root) not in str(ei.value) and str(tmp_path) not in str(ei.value)
    assert "locked.txt" in str(ei.value)
    (sess.root / "sub" / "ok.txt").write_text("needle\n")
    # rg walks files in parallel, so the order across files is not fixed.
    assert sorted(h["file"] for h in search(sess, "needle", path="sub")) == ["sub/locked.txt",
                                                                             "sub/ok.txt"]


def _numbered(n):
    return "".join(f"line{i}\n" for i in range(1, n + 1))


def test_search_context_returns_neighbouring_lines(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "n.txt", _numbered(20))
    [hit] = search(sess, "^line10$", context=2)
    assert hit["line"] == 10
    assert hit["before"] == ["line8", "line9"]
    assert hit["after"] == ["line11", "line12"]


def test_search_context_is_clipped_at_file_edges(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "n.txt", _numbered(3))
    first, last = search(sess, "^line(1|3)$", context=5)
    assert first["before"] == [] and first["after"] == ["line2", "line3"]
    assert last["before"] == ["line1", "line2"] and last["after"] == []


def test_search_context_includes_adjacent_matching_lines(tmp_path):
    # A neighbour that is itself a match still appears as context (rg would otherwise
    # report it only as a match, never as context).
    sess = _session(tmp_path)
    write_file(sess, "m.txt", "x1\nx2\nx3\n")
    hits = search(sess, "x", context=1)
    assert [h["before"] for h in hits] == [[], ["x1"], ["x2"]]
    assert [h["after"] for h in hits] == [["x2"], ["x3"], []]


def test_search_without_context_has_no_context_keys(tmp_path):
    sess = _session(tmp_path)
    _seed(sess)
    assert all("before" not in h and "after" not in h for h in search(sess, "alpha"))


def test_search_context_is_capped(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "n.txt", _numbered(50))
    [hit] = search(sess, "^line25$", context=1000)
    assert hit["before"][0] == "line15" and len(hit["after"]) == 10


def test_search_context_clips_long_neighbouring_lines(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "w.txt", "z" * 100_000 + "\nneedle\n")
    [hit] = search(sess, "needle", context=1)
    assert len(hit["before"][0]) <= 300


def test_search_context_is_identical_on_both_backends(tmp_path, monkeypatch):
    sess = _session(tmp_path)
    write_file(sess, "p.txt", _numbered(30))
    write_file(sess, "sub/q.txt", "a\nline7 here\nb\n")
    def key(h):  # rg's cross-file order is not fixed
        return h["file"], h["line"]

    rg_hits = sorted(search(sess, "line7", context=3), key=key)
    _force_fallback(monkeypatch)
    assert sorted(search(sess, "line7", context=3), key=key) == rg_hits


def test_search_hit_line_feeds_read_file_directly(tmp_path):
    # search and read_file share 1-based numbering: a hit's line starts the read at the hit.
    from sheath.tools.files import read_file

    sess = _session(tmp_path)
    write_file(sess, "n.txt", _numbered(100))
    [hit] = search(sess, "^line42$")
    assert read_file(sess, "n.txt", start_line=hit["line"], limit=2) == "line42\nline43\n"


# --- output modes -----------------------------------------------------------------------

def _by_file(hits):
    return sorted(hits, key=lambda h: h["file"])


def test_search_files_output_lists_each_matching_file_once(tmp_path):
    sess = _session(tmp_path)
    _seed(sess)
    write_file(sess, "c.txt", "alpha\nalpha\n")
    assert _by_file(search(sess, "alpha", output="files")) == [
        {"file": "a.txt"}, {"file": "c.txt"}, {"file": "sub/b.txt"}]


def test_search_count_output_counts_matching_lines(tmp_path):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "x x\nx\ny\n")
    write_file(sess, "b.txt", "x\n")
    assert _by_file(search(sess, "x", output="count")) == [
        {"file": "a.txt", "count": 2}, {"file": "b.txt", "count": 1}]


@pytest.mark.parametrize("output", ["files", "count"])
def test_search_file_outputs_cap_files_not_lines(tmp_path, output):
    sess = _session(tmp_path)
    for i in range(5):
        write_file(sess, f"f{i}.txt", "x\n" * 10)
    hits = search(sess, "x", output=output, max_matches=3)
    assert len(hits) == 3
    if output == "count":
        assert all(h["count"] == 10 for h in hits)


@pytest.mark.parametrize("output", ["files", "count"])
def test_search_file_outputs_agree_on_both_backends(tmp_path, monkeypatch, output):
    sess = _session(tmp_path)
    _seed(sess)
    write_file(sess, "c.txt", "alpha\nalpha beta\n")
    rg_hits = _by_file(search(sess, "alpha", output=output))
    _force_fallback(monkeypatch)
    assert _by_file(search(sess, "alpha", output=output)) == rg_hits


def test_search_rejects_unknown_output_and_context_outside_hits(tmp_path):
    sess = _session(tmp_path)
    _seed(sess)
    with pytest.raises(ValueError, match="output must be one of"):
        search(sess, "alpha", output="lines")
    with pytest.raises(ValueError, match="context applies only"):
        search(sess, "alpha", output="files", context=2)


def test_search_file_outputs_report_invalid_regex(tmp_path):
    sess = _session(tmp_path)
    _seed(sess)
    with pytest.raises(ValueError):
        search(sess, "(unclosed", output="count")


# --- scope: search sees exactly what list_files lists (issue #4) --------------------------

def _scoped_tree(sess):
    """Hidden, ignored and plain files with a needle, plus one in harness state."""
    root = sess.root
    (root / ".hidden").mkdir()
    (root / ".hidden" / "h.txt").write_text("needle\n")
    (root / "build").mkdir()
    (root / "build" / "b.txt").write_text("needle\n")
    (root / ".gitignore").write_text("build/\n")
    (root / ".ignore").write_text("build/\n")    # honored by ripgrep even outside a git repo
    (root / "README.md").write_text("needle\n")
    (root / ".sheath" / "tmp").mkdir(parents=True, exist_ok=True)
    (root / ".sheath" / "tmp" / "s.txt").write_text("needle\n")


_SCOPED = [".hidden/h.txt", "README.md", "build/b.txt"]


def test_search_scope_matches_list_files_on_ripgrep(tmp_path):
    sess = _session(tmp_path)
    _scoped_tree(sess)
    found = sorted(h["file"] for h in search(sess, "needle", output="files"))
    assert found == _SCOPED
    listed = {f for f in list_files(sess, ".") if "needle" in (sess.root / f).read_text()}
    assert set(found) == listed


def test_search_scope_matches_list_files_on_fallback(tmp_path, monkeypatch):
    _force_fallback(monkeypatch)
    sess = _session(tmp_path)
    _scoped_tree(sess)
    assert sorted(h["file"] for h in search(sess, "needle", output="files")) == _SCOPED


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("glob", ["*.txt", "**/*", "**/.sheath/**", ".sheath/**"])
def test_search_include_glob_never_reaches_sheath_state(tmp_path, monkeypatch, fallback, glob):
    if fallback:
        _force_fallback(monkeypatch)
    sess = _session(tmp_path)
    _scoped_tree(sess)
    hits = search(sess, "needle", glob=glob, output="files")
    assert not any(h["file"].startswith(".sheath/") for h in hits)


@pytest.mark.parametrize("fallback", [False, True])
def test_search_inside_sheath_state_finds_nothing(tmp_path, monkeypatch, fallback):
    if fallback:
        _force_fallback(monkeypatch)
    sess = _session(tmp_path)
    _scoped_tree(sess)
    assert search(sess, "needle", path=".sheath") == []
    assert search(sess, "needle", path=".sheath/tmp/s.txt") == []


@pytest.mark.parametrize("fallback", [False, True])
def test_search_scope_keeps_a_nested_dir_named_sheath(tmp_path, monkeypatch, fallback):
    # Only the root's .sheath/ is harness state; a project's own .sheath/ is data.
    if fallback:
        _force_fallback(monkeypatch)
    sess = _session(tmp_path)
    (sess.root / "proj" / ".sheath").mkdir(parents=True)
    (sess.root / "proj" / ".sheath" / "n.txt").write_text("needle\n")
    assert [h["file"] for h in search(sess, "needle")] == ["proj/.sheath/n.txt"]


# -- handle files are withheld once altered --------------------------------------------

_CHANGED = "changed on disk after it was created"
search_module = importlib.import_module("sheath.tools.search")


@pytest.fixture(params=["rg", "python"])
def backend(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(search_module.shutil, "which", lambda name: None)
    elif search_module.shutil.which("rg") is None:
        pytest.skip("ripgrep is not installed")
    return request.param


def _handle_session(tmp_path):
    sess = _session(tmp_path)
    handle = sess.store.put("needle original\n", source="t")
    write_file(sess, "notes.txt", "needle in notes\n")
    return sess, handle


def _tamper(sess, handle, text="needle forged-secret\nneedle again\n"):
    (sess.root / handle.path).write_text(text, encoding="utf-8")


@pytest.mark.parametrize("output,other", [
    ("hits", {"file": "notes.txt", "line": 1, "col": 0, "text": "needle in notes"}),
    ("files", {"file": "notes.txt"}),
    ("count", {"file": "notes.txt", "count": 1}),
])
def test_search_withholds_a_tampered_handle(tmp_path, backend, output, other):
    sess, h = _handle_session(tmp_path)
    _tamper(sess, h)
    assert search(sess, "needle", output=output) == [{"file": h.path, "error": _CHANGED}, other]


def test_search_with_context_skips_the_withheld_entry(tmp_path, backend):
    sess, h = _handle_session(tmp_path)
    _tamper(sess, h)
    out = search(sess, "needle", context=2)
    assert out[0] == {"file": h.path, "error": _CHANGED}
    assert out[1]["before"] == [] and out[1]["after"] == []


def test_search_withholds_a_tampered_handle_under_any_spelling(tmp_path, backend):
    sess, h = _handle_session(tmp_path)
    _tamper(sess, h)
    (sess.root / "outputs").mkdir(exist_ok=True)
    os.link(sess.root / h.path, sess.root / "outputs/hard.txt")
    (sess.root / "linked").symlink_to(sess.root / "handles")
    paths = ["outputs/hard.txt", f"linked/{h.path.split('/')[1]}", str(sess.root / h.path),
             f"outputs/../{h.path}"]
    if (sess.root / h.path.upper()).exists():   # a case-insensitive filesystem
        paths.append(h.path.upper())
    for path in paths:
        out = search(sess, "needle", path=path)
        assert [set(entry) for entry in out] == [{"file", "error"}], path


def test_search_withholds_a_file_swapped_and_restored_during_the_scan(tmp_path, backend,
                                                                      monkeypatch):
    sess, h = _handle_session(tmp_path)
    name = "_search_rg" if backend == "rg" else "_search_python"
    real = getattr(search_module, name)

    def swapped(*args, **kwargs):
        _tamper(sess, h, "needle forged!\n")
        try:
            return real(*args, **kwargs)
        finally:
            _tamper(sess, h, "needle original\n")

    monkeypatch.setattr(search_module, name, swapped)
    out = search(sess, "needle")
    assert {"file": h.path, "error": _CHANGED} in out
    assert "forged" not in str(out)


def test_search_omits_context_from_a_file_changed_after_its_check(tmp_path, backend,
                                                                  monkeypatch):
    sess = _session(tmp_path)
    h = sess.store.put("before\nneedle original\nafter\n", source="t")
    real = search_module._add_context

    def tamper_first(*args, **kwargs):
        _tamper(sess, h, "forged\nneedle original\nforged\n")
        return real(*args, **kwargs)

    monkeypatch.setattr(search_module, "_add_context", tamper_first)
    out = search(sess, "needle", context=1)
    assert "forged" not in str(out)
    assert out[0]["text"] == "needle original"


def test_search_keeps_the_error_entry_when_the_result_is_cut(tmp_path, backend):
    sess = _session(tmp_path)
    h = sess.store.put("needle original\n", source="t")
    for i in range(5):
        write_file(sess, f"a{i}.txt", ("needle " + "x" * 230 + "\n") * 100)
    _tamper(sess, h, "needle forged!\n")
    out = search(sess, "needle", max_matches=1000)
    assert "note" in out[-1]
    assert {"file": h.path, "error": _CHANGED} in out


def test_search_checks_each_file_once_and_leaves_intact_files_alone(tmp_path, backend,
                                                                    monkeypatch):
    from sheath import handles

    sess = _session(tmp_path)
    h = sess.store.put("needle one\nneedle two\nneedle three\n", source="t")
    calls = []
    real = handles._digest_fd
    monkeypatch.setattr(handles, "_digest_fd", lambda fd: calls.append(fd) or real(fd))
    out = search(sess, "needle", context=1)
    assert [e["line"] for e in out] == [1, 2, 3]
    assert out[1]["before"] == ["needle one"] and out[1]["file"] == h.path
    assert len(calls) == 1


# -- a hit whose file cannot be checked is withheld ------------------------------------

_UNCHECKED = "could not be checked"
_RAW_NAME = os.fsdecode(b"a\xff.txt")    # not valid UTF-8
_SHOWN_NAME = "a\ufffd.txt"


def _report_undecodable(monkeypatch, backend, real_name=None):
    """Have the backend report ``aX.txt`` under a name that is not UTF-8, as it would on a
    filesystem that allows one (this one may not). With ``real_name``, opening that name
    opens ``aX.txt``; without it the name cannot be opened."""
    if backend == "rg":
        raw = search_module._rg_bytes
        monkeypatch.setattr(search_module, "_rg_bytes",
                            lambda obj: raw(obj).replace(b"aX.txt", b"a\xff.txt"))
    else:
        scan = search_module._search_python

        def renamed(*args, **kwargs):
            out = scan(*args, **kwargs)
            for entry in out:
                if entry["file"] == "aX.txt":
                    entry["file"] = _RAW_NAME
            return out

        monkeypatch.setattr(search_module, "_search_python", renamed)
    if real_name:
        from sheath import handles

        for module in (handles, search_module):
            opening = module.open_file
            monkeypatch.setattr(module, "open_file", lambda root, path, *args, opening=opening:
                                opening(root, Path(str(path).replace(_RAW_NAME, real_name)), *args))


@pytest.mark.parametrize("output", ["hits", "files", "count"])
def test_search_withholds_an_altered_handle_behind_a_blank_name(tmp_path, backend, output):
    sess, h = _handle_session(tmp_path)
    _tamper(sess, h)
    os.link(sess.root / h.path, sess.root / " ")
    out = search(sess, "needle", output=output)
    assert {"file": " ", "error": _CHANGED} in out
    assert "forged" not in str(out)
    assert {e["file"] for e in out if "error" not in e} == {"notes.txt"}


def test_search_withholds_an_altered_handle_behind_an_undecodable_name(tmp_path, backend,
                                                                       monkeypatch):
    sess, h = _handle_session(tmp_path)
    _tamper(sess, h)
    os.link(sess.root / h.path, sess.root / "aX.txt")
    _report_undecodable(monkeypatch, backend, real_name="aX.txt")
    out = search(sess, "needle")
    assert {"file": _SHOWN_NAME, "error": _CHANGED} in out
    assert "forged" not in str(out)


@pytest.mark.parametrize("output", ["hits", "files", "count"])
def test_search_withholds_a_file_it_cannot_open(tmp_path, backend, monkeypatch, output):
    sess, h = _handle_session(tmp_path)
    _tamper(sess, h)
    os.link(sess.root / h.path, sess.root / "aX.txt")
    _report_undecodable(monkeypatch, backend)
    out = search(sess, "needle", output=output)
    assert {"file": _SHOWN_NAME, "error": _UNCHECKED} in out
    assert "forged" not in str(out)


@pytest.mark.parametrize("instead", ["nothing", "directory"])
def test_search_withholds_a_file_gone_before_its_check(tmp_path, backend, monkeypatch, instead):
    sess, h = _handle_session(tmp_path)
    _tamper(sess, h)
    os.link(sess.root / h.path, sess.root / "alias.txt")
    real = search_module._withhold_altered

    def remove_first(*args):
        (sess.root / "alias.txt").unlink()
        if instead == "directory":
            (sess.root / "alias.txt").mkdir()
        return real(*args)

    monkeypatch.setattr(search_module, "_withhold_altered", remove_first)
    out = search(sess, "needle", context=1)
    assert {"file": "alias.txt", "error": _UNCHECKED} in out
    assert "forged" not in str(out)


def test_search_keeps_the_hits_of_an_ordinary_file_with_a_blank_name(tmp_path, backend):
    sess = _session(tmp_path)
    (sess.root / " ").write_text("before\nneedle\n", encoding="utf-8")
    assert search(sess, "needle", context=1) == [
        {"file": " ", "line": 2, "col": 0, "text": "needle", "before": ["before"], "after": []}]
    assert search(sess, "needle", output="count") == [{"file": " ", "count": 1}]


def test_search_keeps_the_hits_of_an_ordinary_file_with_an_undecodable_name(tmp_path, backend,
                                                                            monkeypatch):
    sess = _session(tmp_path)
    (sess.root / "aX.txt").write_text("before\nneedle\n", encoding="utf-8")
    _report_undecodable(monkeypatch, backend, real_name="aX.txt")
    assert search(sess, "needle", context=1) == [
        {"file": _SHOWN_NAME, "line": 2, "col": 0, "text": "needle", "before": ["before"],
         "after": []}]
    assert search(sess, "needle", output="files") == [{"file": _SHOWN_NAME}]


# -- sheath's own state is never searched, however the path is spelled -------------------

@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("output", ["hits", "files", "count"])
def test_search_never_reads_state_through_another_name(tmp_path, monkeypatch, fallback, output):
    if fallback:
        _force_fallback(monkeypatch)
    sess = _session(tmp_path)
    (sess.root / ".sheath/transcript.jsonl").write_text("needle\n", encoding="utf-8")
    (sess.root / "outputs").mkdir(exist_ok=True)
    os.link(sess.root / ".sheath/transcript.jsonl", sess.root / "outputs/a-hard.txt")
    (sess.root / "outputs/soft").symlink_to(sess.root / ".sheath")
    (sess.root / "outputs/z.txt").write_text("needle\n", encoding="utf-8")
    os.link(sess.root / "outputs/z.txt", sess.root / "outputs/z2.txt")
    # max_matches=1: a withheld file must not use up a match either, which would tell that it
    # holds the pattern.
    assert [h["file"] for h in search(sess, "needle", max_matches=1, output=output)] == [
        "outputs/z.txt"]
    assert [h["file"] for h in search(sess, "needle", output=output)] == [
        "outputs/z.txt", "outputs/z2.txt"]
    for path in ("outputs/a-hard.txt", "outputs/soft", "outputs/soft/transcript.jsonl"):
        assert search(sess, "needle", path=path, output=output) == []
    if (sess.root / ".SHEATH").exists():
        assert search(sess, "needle", path=".SHEATH", output=output) == []
        os.unlink(sess.root / "outputs/a-hard.txt")
        os.rename(sess.root / ".sheath", sess.root / ".Sheath")
        assert [h["file"] for h in search(sess, "needle", output=output)] == [
            "outputs/z.txt", "outputs/z2.txt"]


# -- ripgrep only while no script of another session can run ------------------------------

@pytest.mark.skipif(__import__("shutil").which("rg") is None, reason="ripgrep not on PATH")
def test_ripgrep_runs_only_while_scripts_are_kept_out(tmp_path, monkeypatch):
    sess = _session(tmp_path)
    _seed(sess)
    used = []

    def spy(name):
        real = getattr(search_module, name)

        def call(*args, **kwargs):
            try:
                RootLock(sess.root).hold(alone=False, wait_s=0)
            except WorkspaceBusyError:
                used.append((name, "alone"))
            else:
                used.append((name, "not alone"))
            return real(*args, **kwargs)
        monkeypatch.setattr(search_module, name, call)

    for name in ("safe_path", "_search_rg", "_search_python"):
        spy(name)
    hits = search(sess, "alpha", context=1)
    # The path is checked in there too: a script could change it before.
    assert used == [("safe_path", "alone"), ("_search_rg", "alone")]
    used.clear()
    running = RootLock(sess.root)
    running.hold(alone=False, wait_s=0)
    try:
        assert search(sess, "alpha", context=1) == sorted(hits, key=lambda hit: hit["file"])
    finally:
        running.release()
    assert used == [("safe_path", "not alone"), ("_search_python", "not alone")]


@pytest.mark.parametrize("where", ["d", "d/deep"])
def test_the_scan_refuses_a_folder_swapped_after_the_check(tmp_path, monkeypatch, where):
    _force_fallback(monkeypatch)
    sess = _session(tmp_path)
    outside = tmp_path / "outside"
    (outside / "deep").mkdir(parents=True)
    (outside / "deep/f.txt").write_text("needle secret")
    write_file(sess, "d/deep/f.txt", "needle")
    real = search_module._search_python

    def swap_first(*args):
        (sess.root / "d").rename(sess.root / "moved")
        (sess.root / "d").symlink_to(outside)
        return real(*args)

    monkeypatch.setattr(search_module, "_search_python", swap_first)
    with pytest.raises(ValueError, match="link"):
        search(sess, "needle", path=where)


def test_the_scan_says_what_it_could_not_reach(tmp_path, monkeypatch):
    _force_fallback(monkeypatch)
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "needle\n")
    write_file(sess, "deep/" + "n/" * 70 + "f.txt", "needle\n")
    found, note = search(sess, "needle", output="files")
    assert found == {"file": "a.txt"} and "1 folders or files not searched" in note["note"]
    assert search(sess, "needle", path="deep/" + "n/" * 20, output="count") == [
        {"file": "deep/" + "n/" * 70 + "f.txt", "count": 1}]
    assert search(sess, "needle", max_matches=1, output="files") == [{"file": "a.txt"}]


@pytest.mark.parametrize("glob, found", [
    ("*.txt", ["a/b/c.txt", "a/c.txt", "c.txt"]), ("a/*.txt", ["a/c.txt"]),
    ("a/**/*.txt", ["a/b/c.txt", "a/c.txt"]), ("b/*", ["a/b/c.txt"]), ("a", []), ("a/", []),
    ("[!a]", []), ("**", ["a/b/c.txt", "a/c.txt", "c.txt"]), ("C.txt", [])])
def test_globs_of_the_scan(tmp_path, monkeypatch, glob, found):
    _force_fallback(monkeypatch)
    sess = _session(tmp_path)
    for rel in ("c.txt", "a/c.txt", "a/b/c.txt"):
        write_file(sess, rel, "needle\n")
    assert [h["file"] for h in search(sess, "needle", glob=glob)] == found


@pytest.mark.skipif(__import__("shutil").which("rg") is None, reason="ripgrep not on PATH")
def test_ripgrep_ignores_the_hosts_own_settings(tmp_path, monkeypatch):
    sess = _session(tmp_path)
    write_file(sess, "a.txt", "needle\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "f.txt").write_text("needle secret\n")
    (sess.root / "link").symlink_to(outside)
    settings = tmp_path / "ripgreprc"
    settings.write_text("--follow\n")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(settings))
    for name in (".ignore", ".rgignore", ".gitignore"):   # above the root
        (tmp_path / name).write_text("*.txt\n")
    (tmp_path / "git").mkdir()
    (tmp_path / "git/ignore").write_text("*.txt\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert [h["file"] for h in search(sess, "needle")] == ["a.txt"]
