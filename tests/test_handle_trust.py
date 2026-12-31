"""Trust labels on handles, uploads and input trees, and the mark a workspace starts with."""

import asyncio
import contextlib
import json

import pandas as pd
import pytest

from sheath import Session, Sheath, SheathConfig
from sheath import handles as handles_module
from sheath import input_trees
from sheath import session as session_module
from sheath.config import SandboxConfig, ScreenConfig
from sheath.conversation import Conversation
from sheath.handles import Handle, HandleStore
from sheath.runtime._normalize import normalize
from sheath.testing import StubChatClient, text
from sheath.trust import (DERIVED, REPORTED, TRUSTED, UNTRUSTED, CallTrust, TrustMark, bind_call)
from test_screen_gate import Fake


@pytest.fixture
def root(tmp_path):
    return tmp_path / "root"


def open_store(root, *, clean=True, **kw):
    store = HandleStore(root, **kw)
    if clean:
        store.mark.start(clean=True)
    return store


def _payload(store, name="p"):
    src = store.root / ".sheath" / "tmp" / name
    src.write_text("payload")
    return src


def _in_place(store, rel):
    (store.root / rel).write_text("a,b\n1,2\n")
    return rel


WAYS_IN = {
    "put": lambda s: s.put({"a": 1}, source="t"),
    "put a frame": lambda s: s.put(pd.DataFrame({"a": [1]}), source="t"),
    "put a frame as json": lambda s: s.put(pd.DataFrame([[1, 2]], columns=["a", "a"]), source="t"),
    "put_normalized": lambda s: s.put_normalized(normalize("text"), "t"),
    "put_normalized a frame as json": lambda s: s.put_normalized(
        normalize(pd.DataFrame([[1, 2]], columns=["a", "a"])), "t"),
    "register": lambda s: s.register(
        {"id": "x", "kind": "text", "path": _in_place(s, "handles/x.txt"), "trust": "trusted"}),
    "adopt": lambda s: s.adopt(
        id="x", kind="text", path=_in_place(s, "handles/x.txt"), source="t"),
    "adopt_file": lambda s: s.adopt_file(id="x", kind="text", src=_payload(s), source="t"),
    "adopt_output": lambda s: s.adopt_output(_payload(s), "t"),
    "put_input": lambda s: s.put_input(
        path=_in_place(s, "inputs/a.csv"), source="t", input_id="a"),
}


@pytest.fixture(params=WAYS_IN)
def store_one(request):
    return WAYS_IN[request.param]


# --- a new handle -----------------------------------------------------------------------------

def test_trusted_stays_trusted(root, store_one):
    store = open_store(root)
    with bind_call(CallTrust(TRUSTED)):
        h = store_one(store)
    assert (h.trust, store.trust_of(h.id), store.mark.marked) == (TRUSTED, TRUSTED, False)


def test_untrusted_marks_the_workspace(root, store_one):
    store = open_store(root)
    with bind_call(CallTrust(UNTRUSTED)):
        h = store_one(store)
    assert (h.trust, store.trust_of(h.id)) == (UNTRUSTED, UNTRUSTED)
    assert TrustMark(root).marked is True


def test_without_a_call_a_handle_is_untrusted(root, store_one):
    store = open_store(root)
    assert store_one(store).trust == UNTRUSTED
    assert TrustMark(root).marked is True


@pytest.mark.parametrize(("clean", "label"), [(True, TRUSTED), (False, UNTRUSTED)])
def test_derived_follows_the_mark(root, store_one, clean, label):
    store = open_store(root, clean=clean)
    with bind_call(CallTrust(DERIVED)):
        assert store_one(store).trust == label
    assert store.mark.marked is not clean


@pytest.mark.parametrize(("noted", "label"), [
    ([], UNTRUSTED), ([TRUSTED], TRUSTED), ([TRUSTED, UNTRUSTED], UNTRUSTED)])
def test_a_reported_call_gives_the_least_trusted_of_what_it_read(root, store_one, noted, label):
    store = open_store(root)
    with bind_call(CallTrust(REPORTED, labels=noted)):
        assert store_one(store).trust == label


def test_an_explicit_label_wins_over_the_call(root):
    store = open_store(root)
    path = _in_place(store, "inputs/a.csv")
    with bind_call(CallTrust(UNTRUSTED)):
        made = [store.put("x", source="t", trust=TRUSTED),
                store.put_normalized(normalize("x"), "t", trust=TRUSTED),
                store.put_input(path=path, source="t", input_id="a", trust=TRUSTED)]
    assert [h.trust for h in made] == [TRUSTED] * 3
    assert store.mark.marked is False
    with bind_call(CallTrust(TRUSTED)):
        assert store.put("x", source="t", trust=UNTRUSTED).trust == UNTRUSTED
        assert store.put("x", source="t", trust="yes").trust == UNTRUSTED
    assert store.mark.marked is True


@pytest.mark.parametrize("way", sorted(WAYS_IN.keys() - {"register", "adopt", "put_input"}))
def test_the_workspace_is_marked_before_the_file_is_in_place(root, monkeypatch, way):
    """The three left out are told of a file that is there already."""
    store = open_store(root)
    marked = []
    for name in ("replace", "rename"):
        real = getattr(handles_module.os, name)

        def spy(src, dst, *a, _real=real, **kw):
            if str(dst).startswith(str(store.dir)):
                marked.append(TrustMark(root).marked)
            return _real(src, dst, *a, **kw)

        monkeypatch.setattr(handles_module.os, name, spy)
    WAYS_IN[way](store)
    assert marked and all(marked)


def test_a_replaced_handle_gets_the_new_label(root):
    store = open_store(root)
    store.put("one", source="t", id="x", trust=TRUSTED)
    store.put("two", source="t", id="x", trust=UNTRUSTED)
    assert store.trust_of("x") == UNTRUSTED


def test_trust_of_an_unknown_or_unlabelled_handle_is_untrusted(root):
    store = open_store(root)
    store._handles["old"] = Handle(id="old", kind="text", path="handles/old.txt", source="t",
                                   bytes=0, preview="")
    assert store.trust_of("old") == store.trust_of("nope") == UNTRUSTED


# --- what is recorded, and what the model reads --------------------------------------------------

def test_the_record_has_the_label_and_the_summary_does_not(root):
    store = open_store(root)
    fields = dict(id="h1", kind="text", path="handles/h1.txt", source="t", bytes=1, preview="x")
    plain = Handle(**fields)
    for label in (TRUSTED, UNTRUSTED):
        labelled = Handle(**fields, trust=label)
        assert labelled.record()["trust"] == label
        assert json.dumps(labelled.summary()) == json.dumps(plain.summary()) == json.dumps(fields)
        assert labelled.summary(max_chars=90) == plain.summary(max_chars=90)
    assert plain.record()["trust"] == UNTRUSTED
    h = store.put("x", source="t")
    assert not {"trust", "digest"} & (store.summary(h.id).keys() | store.manifest()[h.id].keys())
    assert "digest" not in h.record()


# --- a reopened store ----------------------------------------------------------------------------

def _rewrite_manifest(root, change, name=".sheath/manifest.json"):
    records = json.loads((root / ".sheath" / "manifest.json").read_text())
    for record in records.values():
        change(record)
    (root / name).write_text(json.dumps(records))


def test_a_believed_label_survives_a_reopen(root):
    store = open_store(root)
    store.put("mine", source="t", id="a", trust=TRUSTED)
    again = HandleStore(root, believe_trust=True)
    assert (again.trust_of("a"), again.mark.marked) == (TRUSTED, False)
    store.put("theirs", source="t", id="b", trust=UNTRUSTED)
    again = HandleStore(root, believe_trust=True)
    assert (again.trust_of("a"), again.trust_of("b")) == (TRUSTED, UNTRUSTED)
    assert again.mark.marked is True


@pytest.mark.parametrize("change", [
    lambda r: r.pop("trust"), lambda r: r.update(trust="yes"), lambda r: r.update(trust=True),
    lambda r: r.update(trust=["trusted"]), lambda r: r.update(trust=UNTRUSTED)])
def test_any_other_label_reads_as_untrusted_and_marks_the_workspace(root, change):
    open_store(root).put("mine", source="t", id="a", trust=TRUSTED)
    _rewrite_manifest(root, change)
    assert TrustMark(root).marked is False
    again = HandleStore(root, believe_trust=True)
    assert again.trust_of("a") == UNTRUSTED and "a" in again.manifest()
    assert TrustMark(root).marked is True


def test_no_label_is_believed_by_default(root):
    open_store(root).put("mine", source="t", id="a", trust=TRUSTED)
    assert HandleStore(root).trust_of("a") == UNTRUSTED
    assert TrustMark(root).marked is True


def test_the_label_of_a_record_in_the_old_place_is_never_believed(root):
    open_store(root).put("mine", source="t", id="a", trust=TRUSTED)
    _rewrite_manifest(root, lambda r: None, name="handles/_manifest.json")
    (root / ".sheath" / "manifest.json").unlink()
    for _ in range(2):   # the second reads what the first moved
        again = HandleStore(root, believe_trust=True)
        assert again.trust_of("a") == UNTRUSTED
    assert again.mark.marked is True


@pytest.mark.parametrize("believed", [True, False])
def test_a_record_that_could_not_be_read_yet_keeps_no_label_that_is_not_believed(
        root, monkeypatch, believed):
    open_store(root).put(pd.DataFrame({"a": [1]}), source="t", id="a", trust=TRUSTED)
    with monkeypatch.context() as m:
        m.setattr(HandleStore, "_describe_dataframe",
                  lambda self, path: (_ for _ in ()).throw(OSError("not now")))
        store = HandleStore(root, believe_trust=believed)
        assert store.manifest() == {}
        assert store.mark.marked is not believed
        store.put("x", source="t", trust=TRUSTED)     # saves the manifest
    again = HandleStore(root, believe_trust=True)
    assert again.trust_of("a") == (TRUSTED if believed else UNTRUSTED)


def test_a_label_is_believed_only_for_the_bytes_it_was_given_for(root):
    store = open_store(root)
    h = store.put("mine", source="t", id="a", trust=TRUSTED)
    (root / h.path).write_text("other")
    again = HandleStore(root, believe_trust=True)
    assert again.get("a") == "other" and again.trust_of("a") == UNTRUSTED
    assert again.mark.marked is True


@pytest.mark.parametrize("change", [
    lambda r: r.pop("digest"), lambda r: r.update(digest=None), lambda r: r.update(digest="v2:")])
def test_a_label_without_the_digest_of_its_file_is_not_believed(root, change):
    open_store(root).put("mine", source="t", id="a", trust=TRUSTED)
    _rewrite_manifest(root, change)
    again = HandleStore(root, believe_trust=True)
    assert (again.trust_of("a"), again.mark.marked) == (UNTRUSTED, True)


def test_the_digest_is_checked_when_a_frame_can_be_read_again(root, monkeypatch):
    h = open_store(root).put(pd.DataFrame({"a": [1]}), source="t", id="a", trust=TRUSTED)
    with monkeypatch.context() as m:
        m.setattr(HandleStore, "_describe_dataframe",
                  lambda self, path: (_ for _ in ()).throw(OSError("not now")))
        HandleStore(root, believe_trust=True).put("x", source="t", trust=TRUSTED)
    pd.DataFrame({"a": [2]}).to_parquet(root / h.path)
    assert HandleStore(root, believe_trust=True).trust_of("a") == UNTRUSTED


def test_a_record_that_cannot_be_checked_marks_the_workspace(root):
    h = open_store(root).put("mine", source="t", id="a", trust=TRUSTED)
    (root / h.path).write_bytes(b"\xff\xfe")
    again = HandleStore(root, believe_trust=True)
    assert again.manifest() == {} and again.mark.marked is True


def test_two_stores_that_use_one_id_do_not_share_its_label(root):
    a, b = open_store(root), open_store(root)
    assert b.put("mine", source="t", trust=TRUSTED).id == "h1"
    assert a.put("theirs", source="t", trust=UNTRUSTED).id == "h1"
    b.put("more", source="t", trust=TRUSTED)      # saves what b knows of h1
    again = HandleStore(root, believe_trust=True)
    assert again.get("h1") == "theirs" and again.trust_of("h1") == UNTRUSTED


def test_distrust_is_saved_later_if_it_could_not_be(root, monkeypatch):
    store = open_store(root)
    store.put("mine", source="t", id="a", trust=TRUSTED)
    with monkeypatch.context() as m:
        m.setattr(store, "_atomic", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        for _ in range(2):
            with pytest.raises(OSError, match="disk full"):
                store.distrust("a")
            assert store.trust_of("a") == UNTRUSTED
    store.distrust("a")
    assert HandleStore(root, believe_trust=True).trust_of("a") == UNTRUSTED


def test_reopening_an_empty_store_marks_nothing(root):
    open_store(root)
    assert HandleStore(root).mark.marked is False


# --- finding a file's handle -------------------------------------------------------------------

def test_handle_at_finds_a_handle_by_its_file(root):
    store = open_store(root)
    h = store.put("x", source="t")
    assert store.handle_at(h.path) is h
    assert store.handle_at("./handles//h1.txt") is h
    for rel in ("h1.txt", "handles", "", "handles/h2.txt", "/handles/h1.txt"):
        assert store.handle_at(rel) is None


def test_handle_at_gives_the_least_trusted_of_two_with_one_file(root):
    store = open_store(root)
    h = store.put("x", source="t", trust=TRUSTED)
    with bind_call(CallTrust(UNTRUSTED)):
        other = store.register({"id": "again", "kind": "text", "path": h.path})
    assert store.handle_at(h.path) is other


# --- sessions ------------------------------------------------------------------------------------

@pytest.fixture
def container(monkeypatch):
    """Sessions of the container tier, with no container runtime."""
    import sheath.container_runtime as cr
    monkeypatch.setattr(cr, "require_usable_runtime", lambda override, **kw: "podman")
    monkeypatch.setattr(cr, "detect_runtime", lambda override, **kw: "podman")


@pytest.fixture(autouse=True)
def screen(monkeypatch):
    """A screen for the sessions that have it on, though nothing here is scanned."""
    monkeypatch.setattr(session_module, "default_screen", Fake)


def _config(root, *, enabled=True, backend="container", network=False, trust_inputs=False, **kw):
    return SheathConfig(root_dir=root, sandbox=SandboxConfig(backend=backend, network=network),
                        screen=ScreenConfig(enabled=enabled, trust_inputs=trust_inputs), **kw)


def test_a_root_the_session_made_starts_clean(container, root):
    sess = Session.create(_config(root))
    assert sess.mark is sess.store.mark
    assert sess.mark.marked is False and TrustMark(root).marked is False


@pytest.mark.parametrize("kw", [{"enabled": False}, {"backend": "local"}, {"network": True}])
def test_a_root_starts_marked_unless_everything_is_tracked(container, root, kw):
    assert Session.create(_config(root, **kw)).mark.marked is True
    assert Session.create(_config(root)).mark.marked is True      # and stays so


@pytest.mark.parametrize("kw", [{"enabled": False}, {"backend": "local"}, {"network": True}])
def test_a_clean_root_is_marked_by_a_session_that_does_not_track(container, root, kw):
    Session.create(_config(root))
    Session.create(_config(root, **kw))
    assert TrustMark(root).marked is True


def test_a_folder_that_was_there_already_is_marked(container, root):
    root.mkdir()
    (root / "mail.txt").write_text("from anyone")
    assert Session.create(_config(root)).mark.marked is True


def test_a_clean_workspace_is_clean_when_it_is_opened_again(container, root):
    first = Session.create(_config(root))
    first.store.put("x", source="t", id="a", trust=TRUSTED)
    again = Session.create(_config(root))
    assert (again.mark.marked, again.store.trust_of("a")) == (False, TRUSTED)
    assert Session.create(_config(root, backend="local")).store.trust_of("a") == UNTRUSTED


def test_a_failed_start_still_leaves_nothing_behind(container, root, monkeypatch):
    def fail(*a, **kw):
        raise RuntimeError("no")

    monkeypatch.setattr(session_module, "_build_sandbox", fail)
    with pytest.raises(RuntimeError):
        Session.create(_config(root))
    assert not root.exists()


def test_a_new_conversation_workspace_is_clean(container, tmp_path):
    async def run():
        sheath = Sheath(_config(tmp_path), client=StubChatClient([text("ok")]), bundles=("files",))
        try:
            return (await sheath.aopen("t1")).session.mark.marked
        finally:
            await sheath.aclose_sessions()

    assert asyncio.run(run()) is False


# --- uploads and input trees ---------------------------------------------------------------------

@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "source"
    folder.mkdir()
    (folder / "a.txt").write_text("a")
    return folder


@pytest.fixture(params=["upload", "tree"])
def add(request, source):
    """Adds an input to a session, and gives back whether it is recorded as trusted."""
    def add(sess, **kw):
        if request.param == "tree":
            return sess.add_input_tree(source, input_id="i", **kw).trusted
        return sess.add_input(b"a,b\n", input_id="i", name="a.csv", **kw).trust == TRUSTED

    add.recorded = lambda sess: (
        sess.input_trees["i"].trusted if request.param == "tree"
        else sess.store.trust_of(sess.inputs["i"].id) == TRUSTED)
    return add


def test_an_input_is_untrusted_by_default(container, root, add):
    sess = Session.create(_config(root))
    assert (add(sess), add.recorded(sess), sess.mark.marked) == (False, False, True)


def test_an_input_the_host_trusts_does_not_mark(container, root, add):
    sess = Session.create(_config(root))
    assert (add(sess, trusted=True), add.recorded(sess), sess.mark.marked) == (True, True, False)
    again = Session.create(_config(root))
    assert (add.recorded(again), again.mark.marked) == (True, False)


def test_trust_inputs_changes_the_default_only(container, root, add):
    sess = Session.create(_config(root, trust_inputs=True))
    assert (add(sess), sess.mark.marked) == (True, False)
    assert (add(sess, trusted=False), add.recorded(sess), sess.mark.marked) == (False, False, True)


def test_the_label_of_an_input_in_the_local_tier_is_not_believed(root, add):
    add(Session.create(_config(root, backend="local")), trusted=True)
    assert add.recorded(Session.create(_config(root, backend="local"))) is False


def test_a_tree_is_never_trusted_in_the_local_tier(root, source):
    sess = Session.create(_config(root, backend="local"))
    tree = sess.add_input_tree(source, input_id="i", trusted=True)
    assert tree.trusted is False and sess.input_trees["i"] == tree


@pytest.mark.parametrize("value", ["true", 1, 0, "", TRUSTED])
def test_trusted_must_be_a_bool(container, root, add, value):
    sess = Session.create(_config(root))
    with pytest.raises(TypeError, match="trusted"):
        add(sess, trusted=value)
    assert not sess.inputs and not sess.input_trees
    assert [p for p in (root / "inputs").rglob("*")] == []


def test_the_workspace_is_marked_before_an_input_is_copied(container, root, add, monkeypatch):
    sess = Session.create(_config(root))
    marked = []
    for owner, name in ((session_module, "_copy_bounded"), (input_trees, "copy_tree")):
        real = getattr(owner, name)

        def spy(*a, _real=real, **kw):
            marked.append(TrustMark(root).marked)
            return _real(*a, **kw)

        monkeypatch.setattr(owner, name, spy)
    add(sess)
    assert marked == [True]


@pytest.mark.parametrize("trusted", [True, False])
def test_an_upload_that_fails_leaves_no_trusted_record(container, root, monkeypatch, trusted):
    sess = Session.create(_config(root))
    sess.add_input(b"one", input_id="i", name="a.txt", trusted=True)

    def fail(self, *a, **kw):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(HandleStore, "put_input", fail)
        with pytest.raises(OSError, match="disk full"):
            sess.add_input(b"two", input_id="i", name="a.txt", trusted=trusted)
    assert (root / "inputs/i/a.txt").read_bytes() == b"two"
    assert sess.mark.marked is True
    assert sess.store.trust_of(sess.inputs["i"].id) == UNTRUSTED
    again = Session.create(_config(root))
    assert again.store.trust_of(again.inputs["i"].id) == UNTRUSTED


def test_the_same_upload_given_as_untrusted_and_failing_leaves_no_trusted_record(
        container, root, monkeypatch):
    sess = Session.create(_config(root))
    sess.add_input(b"one", input_id="i", name="a.txt", trusted=True)
    monkeypatch.setattr(HandleStore, "put_input", lambda *a, **kw: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        sess.add_input(b"one", input_id="i", name="a.txt", trusted=False)
    assert sess.store.trust_of(sess.inputs["i"].id) == UNTRUSTED


@pytest.mark.parametrize("trusted", [True, False])
@pytest.mark.parametrize("fails", ["copy_tree", "save"])
def test_a_tree_that_fails_leaves_no_trusted_record(container, root, source, monkeypatch,
                                                    trusted, fails):
    sess = Session.create(_config(root))
    sess.add_input_tree(source, input_id="i", trusted=True)
    calls = []

    def fail(*a, **kw):
        calls.append(a)
        if fails == "save" and len(calls) == 1:   # the one that lowers the old record
            return real(*a, **kw)
        raise OSError("disk full")

    real = getattr(input_trees, fails)
    with monkeypatch.context() as m:
        m.setattr(input_trees, fails, fail)
        with pytest.raises(OSError, match="disk full"):
            sess.add_input_tree(source, input_id="i", replace=True, trusted=trusted)
    assert sess.input_trees["i"].trusted is False
    assert sess.mark.marked is True


def test_a_failure_that_leaves_nothing_untrusted_does_not_mark(container, root, source):
    sess = Session.create(_config(root, max_input_bytes=3, max_input_tree_files=0))
    sess.add_input(b"one", input_id="i", name="a.txt", trusted=True)
    with pytest.raises(ValueError, match="too large"):
        sess.add_input(b"four", input_id="i", name="a.txt", trusted=True)
    with pytest.raises(ValueError, match="max_input_tree_files"):
        sess.add_input_tree(source, input_id="t", trusted=True)
    assert sess.mark.marked is False and sess.inputs["i"].trust == TRUSTED


def test_a_stale_record_of_another_session_does_not_vouch_for_a_new_upload(container, root):
    a = Session.create(_config(root))
    a.add_input(b"mine", input_id="u", name="a.txt", trusted=True)
    b = Session.create(_config(root))
    a.add_input(b"theirs", input_id="u", name="a.txt", trusted=False)
    b.store.put("x", source="t", trust=TRUSTED)      # saves what b knows of the upload
    again = Session.create(_config(root))
    path = again.inputs["u"].path
    assert (root / path).read_bytes() == b"theirs"
    assert again.label_at(path) == (UNTRUSTED, again.inputs["u"].id)


def test_an_upload_tried_again_while_nothing_can_be_saved_is_not_trusted(
        container, root, monkeypatch):
    sess = Session.create(_config(root))
    sess.add_input(b"mine", input_id="u", name="a.txt", trusted=True)
    with monkeypatch.context() as m:
        m.setattr(HandleStore, "_atomic", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        for _ in range(2):
            with pytest.raises(OSError, match="disk full"):
                sess.add_input(b"theirs", input_id="u", name="a.txt", trusted=False)
    again = Session.create(_config(root))
    h = again.inputs["u"]
    assert (root / h.path).read_bytes() == b"mine"
    assert again.mark.marked is True


def test_a_tree_tried_again_while_nothing_can_be_saved_is_not_replaced(
        container, root, source, monkeypatch):
    sess = Session.create(_config(root))
    sess.add_input_tree(source, input_id="i", trusted=True)
    (source / "a.txt").write_text("theirs")
    with monkeypatch.context() as m:
        m.setattr(input_trees, "save", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        for _ in range(2):
            with pytest.raises(OSError, match="disk full"):
                sess.add_input_tree(source, input_id="i", replace=True, trusted=False)
    assert (root / "inputs/i/a.txt").read_text() == "a"
    assert sess.mark.marked is True


def test_a_label_lowered_while_another_tree_is_copied_stays_lowered(container, root, source):
    a, b = Session.create(_config(root)), Session.create(_config(root))
    a.add_input_tree(source, input_id="i", trusted=True)

    def meanwhile(rel):
        b.add_input_tree(source, input_id="i", trusted=False)
        return False

    assert a.add_input_tree(source, input_id="new", trusted=True, ignore=meanwhile).trusted is True
    assert (a.input_trees["i"].trusted, a.input_trees["new"].trusted) == (False, True)


def test_a_tree_record_does_not_vouch_for_a_folder_that_replaced_it(
        container, root, source, monkeypatch):
    a, b = Session.create(_config(root)), Session.create(_config(root))
    real = input_trees.stage

    def stage(*args, **kw):
        staged = real(*args, **kw)
        monkeypatch.setattr(input_trees, "stage", real)
        (source / "a.txt").write_text("theirs")
        b.add_input_tree(source, input_id="i", replace=True, trusted=False)
        return staged

    monkeypatch.setattr(input_trees, "stage", stage)
    a.add_input_tree(source, input_id="i", trusted=True)      # its record is saved last
    again = Session.create(_config(root))
    assert (root / "inputs/i/a.txt").read_text() == "theirs"
    assert again.label_at("inputs/i/a.txt") == (UNTRUSTED, None)


def test_a_tree_added_again_can_only_lose_trust(container, root, source):
    sess = Session.create(_config(root))
    sess.add_input_tree(source, input_id="mine", trusted=True)
    (source / "b.txt").write_text("b")
    assert sess.add_input_tree(source, input_id="mine", trusted=True).trusted is True
    assert sess.mark.marked is False
    lowered = sess.add_input_tree(source, input_id="mine", trusted=False)
    assert (lowered.trusted, lowered.files) == (False, 1)      # not copied again
    assert sess.input_trees["mine"] == lowered and sess.mark.marked is True
    assert sess.add_input_tree(source, input_id="mine", trusted=True).trusted is False
    assert sess.input_trees["mine"].trusted is False
    assert sess.add_input_tree(source, input_id="mine", trusted=True, replace=True).trusted is True


@pytest.mark.parametrize("change", [
    lambda r: r.pop("trusted"), lambda r: r.update(trusted="yes"), lambda r: r.update(trusted=1)])
def test_a_tree_record_without_a_true_label_is_untrusted(container, root, source, change):
    Session.create(_config(root)).add_input_tree(source, input_id="i", trusted=True)
    file = root / ".sheath" / "input_trees.json"
    records = json.loads(file.read_text())
    change(records["i"])
    file.write_text(json.dumps(records))
    again = Session.create(_config(root))
    assert again.input_trees["i"].trusted is False
    assert again.mark.marked is True


def test_label_at(container, root, source):
    sess = Session.create(_config(root))
    mine = sess.store.put("x", source="t", trust=TRUSTED)
    upload = sess.add_input(b"x", input_id="up", name="a.txt", trusted=True)
    sess.add_input_tree(source, input_id="tree", trusted=True)
    (root / "notes.txt").write_text("n")
    assert sess.label_at(mine.path) == (TRUSTED, mine.id)
    assert sess.label_at(upload.path) == (TRUSTED, upload.id)
    assert sess.label_at("inputs/tree/a.txt") == (TRUSTED, None)
    assert sess.label_at("inputs/tree/sub/none.txt") == (TRUSTED, None)
    for rel in ("notes.txt", "inputs", "inputs/up/other.txt", "inputs/trees/a.txt", "tree/a.txt",
                "inputs/tree/../../notes.txt", str(root / "inputs/tree/a.txt"), ""):
        assert sess.label_at(rel) == (DERIVED, None), rel
    assert sess.mark.marked is False
    theirs = sess.store.put("x", source="t")
    sess.add_input_tree(source, input_id="other")
    assert sess.label_at(theirs.path) == (UNTRUSTED, theirs.id)
    assert sess.label_at("inputs/other/a.txt") == (UNTRUSTED, None)


def test_a_conversation_passes_the_label_on(container, root, source):
    async def run():
        conv = await Conversation.acreate(id="c", config=_config(root),
                                          client=StubChatClient([text("ok")]), bundles=("files",))
        async with contextlib.AsyncExitStack() as stack:
            stack.push_async_callback(conv.aclose)
            for trusted, label in ((True, TRUSTED), (False, UNTRUSTED), (None, UNTRUSTED)):
                name = str(trusted)
                kw = {} if trusted is None else {"trusted": trusted}
                assert conv.add_input(b"x", input_id=name, name="a", **kw).trust == label
                h = await conv.aadd_input(b"x", input_id="a" + name, name="a", **kw)
                assert h.trust == label
                tree = conv.add_input_tree(source, input_id="t" + name, **kw)
                atree = await conv.aadd_input_tree(source, input_id="u" + name, **kw)
                assert tree.trusted is atree.trusted is (label == TRUSTED)
                assert conv.session.mark.marked is (trusted is not True)

    asyncio.run(run())
