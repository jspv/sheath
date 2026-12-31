import asyncio
import logging
import os

import pytest

from sheath import trust
from sheath.trust import (DERIVED, REPORTED, TRUSTED, UNTRUSTED, CallTrust, TrustMark,
                          bind_call, current_call, note_handle, note_label)
from sheath.workspace import ensure_layout


@pytest.fixture
def root(tmp_path):
    path = tmp_path / "root"
    path.mkdir()
    ensure_layout(path)
    return path


def state_file(root):
    return root / ".sheath" / "trust"


def test_the_label_values():
    assert (TRUSTED, UNTRUSTED, DERIVED, REPORTED) == (
        "trusted", "untrusted", "derived", "reported")


# --- the workspace mark -----------------------------------------------------------------------

def test_a_root_without_a_state_file_is_marked(root):
    assert TrustMark(root).marked is True


def test_start_clean_then_set_is_kept_and_seen_by_another_session(root):
    a, b = TrustMark(root), TrustMark(root)
    a.start(clean=True)
    assert (a.marked, b.marked) == (False, False)
    assert state_file(root).read_bytes() == b"clean"
    b.set()
    assert a.marked is True and TrustMark(root).marked is True
    assert state_file(root).read_bytes() == b"marked"


def test_a_mark_that_was_written_is_not_written_again(root, monkeypatch):
    writes = []
    real = trust.replace_file

    def flaky(*args):
        writes.append(args)
        if len(writes) == 1:
            raise OSError("disk full")
        real(*args)

    monkeypatch.setattr(trust, "replace_file", flaky)
    m = TrustMark(root)
    for _ in range(4):       # once for each untrusted handle, say
        m.set()
    assert len(writes) == 2 and state_file(root).read_bytes() == b"marked"


def test_start_clean_never_clears_a_marked_root(root):
    TrustMark(root).start(clean=False)
    assert state_file(root).read_bytes() == b"marked"
    m = TrustMark(root)
    m.start(clean=True)
    assert m.marked is True


@pytest.mark.parametrize("content", [b"", b"CLEAN", b"clean\nmarked", b"\xff", b"x" * 10_000])
def test_an_unreadable_state_reads_as_marked(root, content):
    state_file(root).write_bytes(content)
    m = TrustMark(root)
    assert m.marked is True
    m.start(clean=True)
    assert m.marked is True and state_file(root).read_bytes() == content


def test_a_folder_as_the_state_file_reads_as_marked(root):
    state_file(root).mkdir()
    m = TrustMark(root)
    m.start(clean=True)
    m.set()
    assert m.marked is True and TrustMark(root).marked is True


def test_a_linked_state_file_is_not_followed_and_reads_as_marked(root, tmp_path):
    outside = tmp_path / "outside"
    outside.write_bytes(b"clean")
    state_file(root).symlink_to(outside)
    m = TrustMark(root)
    assert m.marked is True
    m.start(clean=True)
    assert m.marked is True
    m.set()
    assert outside.read_bytes() == b"clean"
    assert not state_file(root).is_symlink() and state_file(root).read_bytes() == b"marked"


def test_start_clean_does_not_write_through_a_dangling_link(root, tmp_path):
    state_file(root).symlink_to(tmp_path / "nowhere")
    TrustMark(root).start(clean=True)
    assert not (tmp_path / "nowhere").exists()
    assert TrustMark(root).marked is True


@pytest.mark.parametrize("clean", [True, False])
def test_a_linked_state_folder_is_not_followed(tmp_path, clean):
    root, outside = tmp_path / "root", tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / ".sheath").symlink_to(outside)
    m = TrustMark(root)
    m.start(clean=clean)
    assert list(outside.iterdir()) == []
    (outside / "trust").write_bytes(b"clean")
    assert m.marked is True
    m.set()
    assert (outside / "trust").read_bytes() == b"clean"


def test_a_failed_write_still_marks_and_says_so(root, monkeypatch, caplog):
    TrustMark(root).start(clean=True)

    def full(*args, **kwargs):
        raise OSError("secret text of the error")

    monkeypatch.setattr(os, "replace", full)
    m = TrustMark(root)
    with caplog.at_level(logging.WARNING, logger="sheath.trust"):
        m.set()
    assert m.marked is True
    # the stale "clean" is taken away, so other sessions see the mark too
    assert TrustMark(root).marked is True
    assert "OSError" in caplog.text and "secret text" not in caplog.text


def test_resolve(root):
    m = TrustMark(root)
    m.start(clean=True)
    assert [m.resolve(x) for x in ("trusted", "untrusted", "derived", "reported", "?")] == \
        ["trusted", "untrusted", "trusted", "untrusted", "untrusted"]
    m.set()
    assert m.resolve("derived") == "untrusted" and m.resolve("trusted") == "trusted"


# --- one call's trust -------------------------------------------------------------------------

def test_a_new_call_has_noted_nothing():
    call = CallTrust(TRUSTED)
    assert (call.label, call.labels, call.handles, call.only_handles) == (
        "trusted", [], {}, False)
    assert call.verdict_of("h1") is None


def test_a_note_from_a_worker_thread_reaches_the_binder():
    async def run():
        with bind_call(CallTrust(REPORTED)) as call:
            await asyncio.to_thread(note_label, UNTRUSTED)
            await asyncio.to_thread(note_handle, "h1", DERIVED)
        return call

    call = asyncio.run(run())
    assert call.labels == ["untrusted"] and call.handles == {"h1": "derived"}


def test_nested_binds_restore_the_outer_call():
    outer, inner = CallTrust(REPORTED), CallTrust(REPORTED)
    assert current_call() is None
    with bind_call(outer) as bound:
        assert bound is outer is current_call()
        with pytest.raises(RuntimeError), bind_call(inner):
            assert current_call() is inner
            raise RuntimeError
        assert current_call() is outer
        note_label(TRUSTED)
    assert current_call() is None
    assert outer.labels == ["trusted"] and inner.labels == []


def test_notes_outside_a_call_do_nothing():
    note_label(UNTRUSTED)
    note_handle("h1", UNTRUSTED)
    assert current_call() is None


@pytest.mark.parametrize(("first", "second", "kept"), [
    (UNTRUSTED, TRUSTED, UNTRUSTED), (TRUSTED, UNTRUSTED, UNTRUSTED),
    (DERIVED, TRUSTED, DERIVED), (TRUSTED, DERIVED, DERIVED),
    (DERIVED, UNTRUSTED, UNTRUSTED), (TRUSTED, "?", UNTRUSTED),
])
def test_a_handle_label_only_gets_less_trusted(first, second, kept):
    call = CallTrust(REPORTED)
    call.note_handle("h1", first)
    call.note_handle("h1", second)
    assert call.handles == {"h1": kept}


@pytest.mark.parametrize(("noted", "effective"), [
    ((), UNTRUSTED),
    ((TRUSTED,), TRUSTED),
    ((TRUSTED, DERIVED), DERIVED),
    ((DERIVED, UNTRUSTED, TRUSTED), UNTRUSTED),
    ((TRUSTED, "?"), UNTRUSTED),
])
def test_a_reported_call_takes_the_least_trusted_label_noted(noted, effective):
    call = CallTrust(REPORTED)
    for label in noted:
        call.note(label)
    assert call.effective() == effective


@pytest.mark.parametrize("label", [TRUSTED, UNTRUSTED, DERIVED])
def test_any_other_call_keeps_its_own_label(label):
    call = CallTrust(label)
    call.note(UNTRUSTED)
    call.note(TRUSTED)
    assert call.effective() == label
