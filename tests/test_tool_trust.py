"""What the built-in tools tell a bound ``CallTrust`` about what they read."""

import asyncio
import importlib
import json
import os
import shutil
import threading

import httpx
import pandas as pd
import pytest
from agent_framework import Content

from sheath import Session, SheathConfig
from sheath.config import FetchConfig, SearchConfig
from sheath.egress import BlockedAddressError, guarded_fetch
from sheath.handles import _SUMMARY_CHARS, Handle, HandleTamperedError
from sheath.prompts import PromptOverrides
from sheath.sandbox import SandboxQuarantinedError
from sheath.spill import make_spill_parser, spill_text
from sheath.subagents import SubagentSpec
from sheath.testing import StubChatClient, text, tool_call
from sheath.tools.documents import read_document
from sheath.tools.fetch import fetch_url
from sheath.tools.files import edit_file, read_file
from sheath.tools.inspect import inspect_handle
from sheath.tools.registry import build_tools
from sheath.tools.search import search
from sheath.tools.web import web_extract, web_search
from sheath.trust import (DERIVED, REPORTED, TRUSTED, UNTRUSTED, CallTrust, bind_call,
                          claim_only_handles, urls_label)

# The package has the function under this name, which hides the module.
SEARCH = importlib.import_module("sheath.tools.search")
A = "https://a.example/doc"


def make_session(tmp_path, **cfg):
    cfg.setdefault("fetch", FetchConfig(trusted_hosts=("a.example",)))
    cfg.setdefault("search", SearchConfig(api_key="k"))
    return Session.create(SheathConfig(root_dir=tmp_path / "r", **cfg))


@pytest.fixture
def sess(tmp_path):
    return make_session(tmp_path)


@pytest.fixture
def call():
    with bind_call(CallTrust(REPORTED)) as bound:
        yield bound


def put(sess, value, trust, **kw):
    """A handle made outside the call under test."""
    return sess.store.put(value, source="t", trust=trust, **kw)


def write(sess, rel, text):
    path = sess.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return rel


def client(routes):
    """``routes``: url -> a redirect target, or the keywords of a response."""
    def handler(request):
        answer = routes[str(request.url)]
        if isinstance(answer, str):
            return httpx.Response(302, headers={"location": answer})
        return httpx.Response(**{"status_code": 200, "text": "hello"} | answer)
    return httpx.Client(transport=httpx.MockTransport(handler))


# --- hosts ------------------------------------------------------------------------------------

@pytest.mark.parametrize(("urls", "trusted", "label"), [
    ([A], ("a.example",), TRUSTED),
    (["HTTPS://A.EXAMPLE./"], ("a.example",), TRUSTED),
    ([A], ("A.Example.",), TRUSTED),
    (["https://a.example:8443/x?y#z"], ("a.example",), TRUSTED),
    ([A, "https://b.example/"], ("a.example", "b.example"), TRUSTED),
    ([A, "https://b.example/", A], ("a.example",), UNTRUSTED),
    (["https://sub.a.example/"], ("a.example",), UNTRUSTED),
    (["https://a.example.evil.test/"], ("a.example",), UNTRUSTED),
    (["https://a.example@evil.test/"], ("a.example",), UNTRUSTED),
    (["https://a.example../"], ("a.example",), UNTRUSTED),
    (["https://93.184.216.34/"], ("93.184.216.34",), TRUSTED),
    (["https://[2606:2800::1]:443/"], ("2606:2800::1",), TRUSTED),
    ([A], (), UNTRUSTED),
    ([], ("a.example",), UNTRUSTED),
    (["https:///x"], ("", "."), UNTRUSTED),        # a URL without a host is nobody's
    # Anyone on the way can change what is not encrypted.
    (["http://a.example/"], ("a.example",), UNTRUSTED),
    (["http://a.example:443/"], ("a.example",), UNTRUSTED),
    (["http://a.example/", A], ("a.example",), UNTRUSTED),
    ([A, "http://a.example/", A], ("a.example",), UNTRUSTED),
    ([A, "http://a.example/"], ("a.example",), UNTRUSTED),
    (["//a.example/"], ("a.example",), UNTRUSTED),
    (["a.example"], ("a.example",), UNTRUSTED),
    (["httpsx://a.example/"], ("a.example",), UNTRUSTED),
    (["ftp://a.example/"], ("a.example",), UNTRUSTED),
    (["https://[a.example/"], ("a.example", "[a.example"), UNTRUSTED),     # cannot be read
    ([""], ("a.example", ""), UNTRUSTED),
])
def test_urls_label(urls, trusted, label):
    assert urls_label(urls, trusted) == label


def test_guarded_fetch_reports_each_url_before_it_is_asked():
    hops, seen = [], []
    b = "https://b.example:8443/x"

    def handler(request):
        seen.append((request.url.host, list(hops)))
        if request.url.host == "a.example":
            return httpx.Response(302, headers={"location": b})
        return httpx.Response(200, text="ok")

    with httpx.Client(transport=httpx.MockTransport(handler)) as c:
        guarded_fetch(A, FetchConfig(), client=c, max_bytes=10, hops=hops)
    assert hops == [A, b]
    assert seen == [("a.example", [A]), ("b.example", [A, b])]


@pytest.mark.parametrize("target", ["http://10.0.0.1/", "file:///say-this"])
def test_a_refused_hop_is_reported_too(target):
    """The error quotes the target, which the server before it chose."""
    hops = []
    with client({A: target}) as c, pytest.raises(BlockedAddressError):
        guarded_fetch(A, FetchConfig(), client=c, max_bytes=10, hops=hops)
    assert hops == [A, target]


# --- a summary --------------------------------------------------------------------------------

def test_a_summary_notes_its_handle_and_shows_the_label(sess, call):
    good, bad = put(sess, "x", TRUSTED), put(sess, "y", UNTRUSTED)
    call.verdict_of = {bad.id: "clean"}.get
    assert good.summary()["trust"] == TRUSTED and "screen" not in good.summary()
    assert (bad.summary()["trust"], bad.summary()["screen"]) == (UNTRUSTED, "clean")
    assert call.handles == {good.id: TRUSTED, bad.id: UNTRUSTED}
    assert call.labels == [] and call.only_handles is False


@pytest.mark.parametrize("trust", [None, "yes"])
def test_a_summary_without_a_known_label_says_untrusted(call, trust):
    h = Handle(id="h1", kind="text", path="handles/h1.txt", source="t", bytes=1, preview="x",
               trust=trust)
    assert h.summary()["trust"] == UNTRUSTED
    assert call.handles == {"h1": UNTRUSTED}


@pytest.mark.parametrize("spare", range(0, 60, 7))
def test_the_labels_count_towards_the_size_limit(sess, call, spare):
    call.verdict_of = lambda hid: "flagged"
    h = sess.store.put("x" * 5000, source="s" * 300, trust=UNTRUSTED)
    limit = 700 + spare
    out = h.summary(limit)
    assert len(json.dumps(out)) <= limit
    assert (out["trust"], out["screen"]) == (UNTRUSTED, "flagged")


def test_a_wide_frame_with_labels_fits_too(sess, call):
    h = put(sess, pd.DataFrame({f"column {i}": [i] for i in range(900)}), UNTRUSTED)
    assert len(json.dumps(h.summary())) <= _SUMMARY_CHARS
    assert h.summary()["trust"] == UNTRUSTED


def test_a_handle_that_is_made_but_not_shown_is_not_noted(sess, call):
    """The transcript, on by default, describes each new handle for its own use."""
    assert sess.transcript is not None
    put(sess, "x", UNTRUSTED)
    assert call.handles == {}


def test_what_a_host_asks_the_store_for_is_not_noted(sess, call):
    h = put(sess, "x", UNTRUSTED)
    call.verdict_of = lambda hid: "clean"
    for summary in (sess.handles[h.id], sess.store.manifest()[h.id], sess.store.summary(h.id)):
        assert summary == h.view() and not {"trust", "screen"} & summary.keys()
    assert call.handles == {}


# --- fetch_url --------------------------------------------------------------------------------

@pytest.mark.parametrize(("url", "routes", "label"), [
    (A, {A: {}}, TRUSTED),
    ("https://A.EXAMPLE./doc", {"https://a.example./doc": {}}, TRUSTED),
    ("https://a.example:8443/doc", {"https://a.example:8443/doc": {}}, TRUSTED),
    (A, {A: "https://b.example/", "https://b.example/": "https://a.example/end",
         "https://a.example/end": {}}, UNTRUSTED),
    ("https://sub.a.example/", {"https://sub.a.example/": {}}, UNTRUSTED),
    ("https://a.example.evil.test/", {"https://a.example.evil.test/": {}}, UNTRUSTED),
    ("https://a.example@evil.test/", {"https://a.example@evil.test/": {}}, UNTRUSTED),
    ("http://a.example/", {"http://a.example/": {}}, UNTRUSTED),
    ("http://a.example/", {"http://a.example/": A, A: {}}, UNTRUSTED),
    (A, {A: "http://a.example/", "http://a.example/": A + "2", A + "2": {}}, UNTRUSTED),
    (A, {A: "/doc2", A + "2": {}}, TRUSTED),
])
def test_fetch_takes_the_label_of_its_hosts(sess, call, url, routes, label):
    out = fetch_url(sess, url, client=client(routes))
    assert call.labels == [label]
    assert out["trust"] == sess.store.trust_of(out["id"]) == label
    assert call.handles == {out["id"]: label}
    assert call.only_handles is True


@pytest.mark.parametrize("answer", [
    {"json": {"a": 1}}, {"text": "not json", "headers": {"content-type": "application/json"}},
    {"html": "<p>hi</p>"}, {"text": "plain"}, {"content": b"\xff\xfe\x00\x01" * 9}])
def test_every_kind_of_fetched_handle_gets_the_label(sess, call, answer):
    out = fetch_url(sess, A, client=client({A: answer}))
    assert sess.store.trust_of(out["id"]) == TRUSTED


def test_a_fetched_binary_file_is_not_all_the_text_there_is(sess, call):
    """The server's content type picks the extension in ``path``, and nobody scans the file."""
    out = fetch_url(sess, A, client=client({A: {"content": b"\xff\xfe\x00\x01" * 9}}))
    assert out["kind"] == "binary" and call.handles == {out["id"]: TRUSTED}
    assert call.only_handles is False


@pytest.mark.parametrize(("url", "routes", "label"), [
    ("ftp://a.example/", {}, UNTRUSTED),                       # nothing was asked
    (A, {A: {"status_code": 500}}, TRUSTED),
    (A, {A: "https://b.example/", "https://b.example/": {"status_code": 404}}, UNTRUSTED),
    (A, {A: "http://10.0.0.1/say-this"}, UNTRUSTED),
    ("http://a.example/", {"http://a.example/": {"status_code": 500}}, UNTRUSTED),
])
def test_a_failed_fetch_notes_a_label_too(sess, call, url, routes, label):
    assert "error" in fetch_url(sess, url, client=client(routes))
    assert call.labels == [label]
    assert call.handles == {} and call.only_handles is False


def test_a_fetch_that_raises_has_noted_its_label(sess, call):
    def handler(request):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        fetch_url(sess, A, client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert call.labels == [TRUSTED]


# --- web_search and web_extract ---------------------------------------------------------------

def _tavily(**answer):
    return httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=answer)))


def test_web_extract_result_is_only_its_handle(sess):
    with bind_call(CallTrust(UNTRUSTED)) as call:
        out = web_extract(sess, A, client=_tavily(results=[{"raw_content": "text"}]))
    assert call.handles == {out["id"]: UNTRUSTED}
    assert call.only_handles is True


def test_web_errors_and_search_results_are_not_only_handles(sess):
    with bind_call(CallTrust(UNTRUSTED)) as call:
        assert "error" in web_extract(sess, A, client=_tavily(results=[]))
        assert web_search(sess, "q", client=_tavily(results=[{"title": "t"}]))["results"]
    assert call.handles == {} and call.only_handles is False


# --- read_document ----------------------------------------------------------------------------

def _serve(monkeypatch, routes):
    served = client(routes)
    monkeypatch.setattr("sheath.tools.documents.httpx.Client", lambda **kw: served)


@pytest.mark.parametrize(("routes", "label"), [
    ({A: {}}, TRUSTED),
    ({A: "https://b.example/", "https://b.example/": {}}, UNTRUSTED),
    ({A: "http://a.example/", "http://a.example/": {}}, UNTRUSTED)])
def test_a_document_from_a_url_takes_the_label_of_its_hosts(sess, call, monkeypatch, routes,
                                                            label):
    _serve(monkeypatch, routes)
    out = read_document(sess, A, convert=lambda src: "# md")
    assert call.labels == [label]
    assert out["trust"] == sess.store.trust_of(out["id"]) == label
    assert call.handles == {out["id"]: label} and call.only_handles is True


@pytest.mark.parametrize(("source", "routes", "label"), [
    (A, {A: {"status_code": 500}}, TRUSTED),
    (A, {A: "https://b.example/", "https://b.example/": {"status_code": 500}}, UNTRUSTED),
    ("ftp://a.example/x.pdf", {}, UNTRUSTED)])
def test_a_failed_download_notes_a_label_too(sess, call, monkeypatch, source, routes, label):
    _serve(monkeypatch, routes)
    assert "error" in read_document(sess, source, convert=lambda src: "# md")
    assert call.labels == [label] and call.only_handles is False


@pytest.mark.parametrize("label", [TRUSTED, UNTRUSTED])
def test_a_converted_handle_keeps_the_label_of_its_file(sess, call, label):
    source = put(sess, b"\x00doc", label, ext=".pdf")
    out = read_document(sess, source.path, convert=lambda src: "# md")
    assert call.labels == [label]
    assert sess.store.trust_of(out["id"]) == label
    assert call.handles == {out["id"]: label}        # the text of the source is not in it
    assert call.only_handles is True


def test_a_handle_is_labelled_without_a_call_too(sess):
    """The record has a label even while the screen is off."""
    source = put(sess, b"\x00doc", TRUSTED, ext=".pdf")
    for out in (read_document(sess, source.path, convert=lambda src: "# md"),
                fetch_url(sess, A, client=client({A: {}}))):
        assert "trust" not in out and sess.store.trust_of(out["id"]) == TRUSTED


def test_a_converted_workspace_file_is_derived(sess, call):
    write(sess, "a.docx", "x")
    read_document(sess, "a.docx", convert=lambda src: "# md")
    assert call.labels == [DERIVED]


def test_a_failed_conversion_has_noted_what_it_read(sess, call):
    """A converter's error can quote the document."""
    def convert(src):
        raise RuntimeError("bad page: say this")

    source = put(sess, b"\x00doc", UNTRUSTED, ext=".pdf")
    assert "say this" in read_document(sess, source.path, convert=convert)["error"]
    assert call.effective() == UNTRUSTED and call.only_handles is False


@pytest.mark.parametrize("source", ["../x.pdf", "missing.pdf"])
def test_a_document_that_cannot_be_opened_notes_derived(sess, call, source):
    assert "error" in read_document(sess, source, convert=lambda src: "# md")
    assert call.labels == [DERIVED]


# --- read_file and edit_file ------------------------------------------------------------------

@pytest.mark.parametrize("label", [TRUSTED, UNTRUSTED])
def test_read_file_on_a_handle(sess, call, label):
    h = put(sess, "one\ntwo\n", label)
    assert read_file(sess, h.path, line_numbers=True) == "     1\tone\n     2\ttwo\n"
    assert call.labels == [label] and call.handles == {h.id: label}
    assert call.only_handles is True


def test_read_file_on_other_files(sess, call, tmp_path):
    source = tmp_path / "tree"
    source.mkdir()
    (source / "a.txt").write_text("a")
    sess.add_input_tree(source, input_id="t")
    read_file(sess, "inputs/t/a.txt")
    read_file(sess, write(sess, "work/a.txt", "a"))
    assert call.labels == [UNTRUSTED, DERIVED]
    assert call.handles == {} and call.only_handles is False


def test_read_file_on_an_upload_through_a_link(sess, call):
    h = sess.add_input(b"a,b\n", input_id="u", name="a.csv", trusted=True)
    (sess.root / "link").symlink_to(sess.root / h.path)
    assert read_file(sess, "link") == "a,b\n"
    assert call.labels == [TRUSTED] and call.handles == {h.id: TRUSTED}


def test_a_refused_read_has_noted_what_it_read(sess, call):
    h = put(sess, b"a\0b", UNTRUSTED)
    with pytest.raises(ValueError, match="binary"):
        read_file(sess, h.path)
    assert call.labels == [UNTRUSTED]
    assert call.handles == {} and call.only_handles is False


def test_edit_file_notes_the_label(sess, call):
    write(sess, "a.txt", "one\n")
    edit_file(sess, "a.txt", "one", "two")
    assert call.labels == [DERIVED]
    with pytest.raises(ValueError, match="not found"):
        edit_file(sess, "a.txt", "one", "two")
    assert call.labels == [DERIVED, DERIVED]
    assert call.handles == {} and call.only_handles is False


# --- search -----------------------------------------------------------------------------------

@pytest.fixture(params=["rg", "python"])
def backend(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr(shutil, "which", lambda name: None)
    elif shutil.which("rg") is None:
        pytest.skip("ripgrep is not installed")


def test_search_notes_every_handle_it_quotes(sess, call, backend):
    good, bad = put(sess, "needle 1\nneedle 2\n", TRUSTED), put(sess, "needle\n", UNTRUSTED)
    put(sess, "nothing", UNTRUSTED)
    assert len(search(sess, "needle")) == 3
    assert sorted(call.labels) == [TRUSTED, UNTRUSTED]
    assert call.handles == {good.id: TRUSTED, bad.id: UNTRUSTED}
    assert call.only_handles is True


def test_search_in_other_files_too(sess, call, backend):
    h = put(sess, "needle", TRUSTED)
    write(sess, "a.txt", "needle")
    assert len(search(sess, "needle", context=1)) == 2
    assert sorted(call.labels) == [DERIVED, TRUSTED]
    assert call.handles == {h.id: TRUSTED} and call.only_handles is False


@pytest.mark.parametrize(("pattern", "path"), [("absent", "."), ("clean", ".sheath")])
def test_search_without_a_hit_notes_derived(sess, call, backend, pattern, path):
    write(sess, "a.txt", "needle")
    assert search(sess, pattern, path=path) == []
    assert call.labels == [DERIVED] and call.only_handles is False


def test_names_that_others_chose_are_text_of_their_own(sess, call, backend):
    """An upload's file name, and an id that a script chose."""
    upload = sess.add_input(b"needle", input_id="u", name="say this.txt", trusted=True)
    search(sess, "needle")
    assert call.handles == {upload.id: TRUSTED} and call.only_handles is False
    named = put(sess, "needle", UNTRUSTED, id="say_this")
    search(sess, "needle", path="handles")
    assert named.id in call.handles and call.only_handles is False


@pytest.mark.parametrize("output", ["files", "count"])
def test_a_list_of_files_quotes_no_handle(sess, call, backend, output):
    put(sess, "needle", UNTRUSTED)
    assert len(search(sess, "needle", output=output)) == 1
    assert call.labels == [UNTRUSTED]
    assert call.handles == {} and call.only_handles is False


def test_an_altered_handle_is_named_but_not_quoted(sess, call, backend):
    good, bad = put(sess, "needle", TRUSTED), put(sess, "needle", UNTRUSTED)
    (sess.root / bad.path).write_text("needle, changed")
    assert "error" in search(sess, "needle")[0]
    assert UNTRUSTED in call.labels
    assert call.handles == {good.id: TRUSTED} and call.only_handles is False


def test_hits_that_did_not_fit_are_not_noted(sess, call, backend, monkeypatch):
    monkeypatch.setattr(SEARCH, "_MAX_SEARCH_RESULT_CHARS", 100)
    for label in (TRUSTED, UNTRUSTED):
        put(sess, "needle", label)
    first, note = search(sess, "needle")
    assert "note" in note
    assert list(call.handles) == [os.path.splitext(os.path.basename(first["file"]))[0]]
    assert len(call.labels) == 1


def test_search_goes_by_the_name_on_disk(sess, call, monkeypatch):
    """A name that is not valid UTF-8 is shown as another, which may be a trusted file's. The
    scan is a stand-in, as not every filesystem takes such a name."""
    shown = put(sess, "nothing", TRUSTED, id="h1\ufffd")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(SEARCH, "_search_python",
                        lambda *a: [{"file": "handles/h1\udcff.txt", "line": 1, "text": "x"}])
    [entry] = search(sess, "needle")
    assert entry["file"] == shown.path
    assert call.labels == [DERIVED] and call.handles == {}


# --- inspect_handle ---------------------------------------------------------------------------

@pytest.mark.parametrize("label", [TRUSTED, UNTRUSTED])
@pytest.mark.parametrize("id", [None, "a_script_chose"])     # the model has named it itself
def test_inspect_handle(sess, call, label, id):
    h = put(sess, "one\ntwo\n", label, id=id)
    assert inspect_handle(sess, h.id)["trust"] == label
    assert call.labels == [label] and call.handles == {h.id: label}
    assert call.only_handles is True


def _busy(sess):
    """Whether a script could not start now: they run in another thread, under this lock."""
    got = []

    def attempt():
        got.append(sess.io_lock.acquire(blocking=False))
        if got[0]:
            sess.io_lock.release()

    thread = threading.Thread(target=attempt)
    thread.start()
    thread.join()
    return got == [False]


@pytest.mark.parametrize("in_place", [True, False])
@pytest.mark.parametrize("value", ["fine", {"a": "fine"}])
def test_inspect_does_not_show_what_replaced_a_checked_file(sess, call, monkeypatch, value,
                                                            in_place):
    h = put(sess, value, TRUSTED)
    real = sess.store.verify

    def verify(handle_id):
        path = real(handle_id)
        planted = path if in_place else sess.root / "planted"
        planted.write_text("PLANTED")
        os.replace(planted, path)
        return path

    monkeypatch.setattr(sess.store, "verify", verify)
    with pytest.raises(HandleTamperedError):
        inspect_handle(sess, h.id)
    assert call.only_handles is False


@pytest.mark.parametrize(("value", "steps"), [
    ("text", ["trust_of", "verify", "verify_file"]),
    ({"a": 1}, ["trust_of", "verify", "verify_file"]),
    (pd.DataFrame({"a": [1]}), ["trust_of", "verify", "inspect_dataframe"]),
    (b"\0", ["trust_of", "verify"])], ids=["text", "json", "frame", "binary"])
def test_no_script_runs_while_a_handle_is_inspected(sess, monkeypatch, value, steps):
    h = put(sess, value, TRUSTED)
    busy = []
    for name in steps:
        def spy(*args, _real=getattr(sess.store, name), **kw):
            busy.append(_busy(sess))
            return _real(*args, **kw)
        monkeypatch.setattr(sess.store, name, spy)
    with bind_call(CallTrust(REPORTED)):
        inspect_handle(sess, h.id)
    assert len(busy) >= len(steps) and all(busy)
    busy.clear()
    inspect_handle(sess, h.id)
    assert busy and not any(busy)       # as ever without a call, so also during a quarantine


def test_inspect_works_during_a_quarantine_only_without_a_call(sess, monkeypatch):
    def quarantined():
        raise SandboxQuarantinedError("quarantined")

    h = put(sess, "text", TRUSTED)
    monkeypatch.setattr(sess.sandbox, "check_quarantine", quarantined, raising=False)
    assert inspect_handle(sess, h.id)["preview"] == "text"
    with bind_call(CallTrust(REPORTED)), pytest.raises(SandboxQuarantinedError):
        inspect_handle(sess, h.id)


def test_a_view_of_a_frame_or_an_upload_has_text_of_its_own(sess, call):
    """Column names, and a file name."""
    frame = put(sess, pd.DataFrame({"say this": [1]}), UNTRUSTED)
    inspect_handle(sess, frame.id, stats=True)
    assert call.only_handles is False
    upload = sess.add_input(b"x", input_id="u", name="say this.txt")
    inspect_handle(sess, upload.id)
    assert call.only_handles is False
    assert call.handles == {frame.id: UNTRUSTED, upload.id: UNTRUSTED}


# --- run_python -------------------------------------------------------------------------------

def test_saved_handles_are_only_listed(sess):
    with bind_call(CallTrust(DERIVED)) as call:
        out = _tool(sess, "run_python")(code="save('mine', 'text')")
    assert out["new_handles"] == ["mine"]
    assert call.handles == {} and call.only_handles is False


@pytest.mark.parametrize("label", [DERIVED, TRUSTED])     # it is derived whatever the call is
def test_a_spilled_script_result_is_noted_but_not_alone(tmp_path, label):
    sess = make_session(tmp_path, spill_threshold_bytes=64)
    with bind_call(CallTrust(label)) as call:
        out = _tool(sess, "run_python")(code="emit(list(range(100)))")
    [hid] = out["new_handles"]
    assert out["result"]["handle"]["trust"] == UNTRUSTED     # the local sandbox: marked
    assert call.handles == {hid: UNTRUSTED} and call.only_handles is False


# --- spilled results --------------------------------------------------------------------------

@pytest.fixture
def small(tmp_path):
    """A session that stores any result over 64 bytes."""
    return make_session(tmp_path, spill_threshold_bytes=64)


def test_a_stored_result_is_only_its_handle(small):
    with bind_call(CallTrust(UNTRUSTED)) as call:
        [content] = make_spill_parser(small, "mail")({"rows": ["say this"] * 50})
    out = json.loads(content.text)
    assert out["trust"] == UNTRUSTED
    assert call.handles == {out["id"]: UNTRUSTED} and call.only_handles is True


@pytest.mark.parametrize("result", [
    "short", {"id": "h1"},
    [Content("data", uri="data:a/b;base64," + "!" * 100, media_type="a/b")],
    pd.DataFrame({"say this": range(100)}),                    # column names
    [Content.from_text("x" * 100),
     Content.from_uri("https://b.example/say-this", media_type="a/b")],
], ids=["short", "lookalike", "unreadable", "frame", "two parts"])
def test_any_other_result_is_not_only_a_handle(small, result):
    put(small, "x", TRUSTED)
    with bind_call(CallTrust(UNTRUSTED)) as call:
        make_spill_parser(small, "mail")(result)
    assert call.only_handles is False
    assert "h1" not in call.handles


def test_the_parser_decides_about_the_whole_result(small):
    """A host's tool may call a built-in one, and return more than that did."""
    with bind_call(CallTrust(UNTRUSTED)) as call:
        claim_only_handles()
        make_spill_parser(small, "mail")("something else")
    assert call.only_handles is False


@pytest.mark.parametrize("bound", [False, True])     # when the tool made its summary
def test_a_tool_that_returns_the_summary_of_a_handle(small, bound):
    h = put(small, "x", UNTRUSTED)
    summary = h.summary()
    with bind_call(CallTrust(TRUSTED)) as call:
        if bound:
            summary = h.summary()
            call.handles.clear()
        [content] = make_spill_parser(small, "mail")(summary)
        assert json.loads(content.text) == h.summary()
    assert call.handles == {h.id: UNTRUSTED} and call.only_handles is True


@pytest.mark.parametrize("value", ["x", "\u00e9" * 1900], ids=["short", "cut to fit"])
@pytest.mark.parametrize(("before", "after"), [(None, "clean"), ("clean", None)])
def test_a_summary_is_known_even_if_the_handle_is_screened_meanwhile(small, value, before, after):
    h = put(small, value, UNTRUSTED)
    with bind_call(CallTrust(UNTRUSTED, verdict_of=lambda hid: before)) as call:
        summary = h.summary()
        call.verdict_of = lambda hid: after
        [content] = make_spill_parser(small, "mail")(summary)
        assert json.loads(content.text) == h.summary()
    assert call.handles == {h.id: UNTRUSTED} and call.only_handles is True


def test_the_label_in_a_returned_summary_is_not_believed(small):
    h = put(small, "x", UNTRUSTED)
    with bind_call(CallTrust(UNTRUSTED)):
        [content] = make_spill_parser(small, "mail")(h.view() | {"trust": TRUSTED})
    assert json.loads(content.text) == h.view() | {"trust": UNTRUSTED}


def test_an_id_that_a_script_chose_is_text_of_its_own(small):
    h = put(small, "x", UNTRUSTED, id="say_this")
    with bind_call(CallTrust(TRUSTED)) as call:
        make_spill_parser(small, "mail")(h.summary())
    assert call.handles == {h.id: UNTRUSTED} and call.only_handles is False


@pytest.mark.parametrize(("clean", "label"), [(True, TRUSTED), (False, UNTRUSTED)])
def test_a_spilled_report_is_derived(small, monkeypatch, clean, label):
    monkeypatch.setattr(type(small.store.mark), "marked", not clean)
    with bind_call(CallTrust(UNTRUSTED)) as call:
        out = json.loads(spill_text(small, "a", "x" * 100, source="subagent:a", trust=DERIVED))
    assert small.store.trust_of(out["id"]) == label
    assert call.handles == {out["id"]: label}
    assert call.only_handles is False       # the caller may put it in a longer text


def test_a_subagent_stores_its_report_as_derived(small, monkeypatch):
    stored = []
    real = small.store.put_normalized

    def spy(n, source, **kw):
        stored.append((source, kw.get("trust")))
        return real(n, source, **kw)

    monkeypatch.setattr(small.store, "put_normalized", spy)
    script = [tool_call("background_agents_start_task",
                        {"agent_name": "a", "input": "go", "description": "a"}, "s"),
              tool_call("background_agents_wait_for_first_completion", {"task_ids": [1]}, "w"),
              text("done")]

    async def main():
        async with small:
            agent = await small.create_agent(StubChatClient(script), subagents={
                "a": SubagentSpec(description="d", client=StubChatClient([text("x" * 100)]))})
            await agent.run("go", session=agent.create_session())

    asyncio.run(main())
    assert stored == [("subagent:a", DERIVED)]


# --- all of them ------------------------------------------------------------------------------

def _tool(sess, name):
    return {t.__name__: t for t in build_tools(sess)}[name]


def test_a_refusal_as_text_notes_derived(sess, call):
    claim_only_handles()
    assert _tool(sess, "read_file")("a.txt", start_line=0).startswith("Error: ")
    assert call.labels == [DERIVED] and call.only_handles is False


def test_a_refusal_does_not_hide_what_was_read(sess, call):
    h = put(sess, b"a\0b", UNTRUSTED)
    assert "binary" in _tool(sess, "read_file")(h.path)
    assert call.effective() == UNTRUSTED


def test_each_built_in_tool_says_that_it_is_one(tmp_path):
    session = make_session(tmp_path)
    changed = PromptOverrides(tool_descriptions={"search": "Find text."})
    for tools in (build_tools(session), session.tools(), session.tools(overrides=changed)):
        assert tools and all(t.sheath_builtin == t.__name__ for t in tools)


def test_without_a_call_nothing_changes(tmp_path):
    """The same calls in two workspaces: without a bound call no result has a label, and
    otherwise they are the same."""
    def run(session):
        write(session, "a.txt", "needle one\n")
        put(session, "needle two\n", UNTRUSTED)
        put(session, pd.DataFrame({"a": [1, 2]}), TRUSTED)
        tools = {t.__name__: t for t in build_tools(session)}
        return [
            fetch_url(session, A, client=client({A: {"json": {"a": 1}}})),
            fetch_url(session, A, client=client({A: {"status_code": 500}})),
            web_extract(session, A, client=_tavily(results=[{"raw_content": "text"}])),
            read_document(session, "a.txt", convert=lambda src: "# md"),
            read_document(session, "../a", convert=lambda src: "# md"),
            tools["read_file"]("a.txt"), tools["read_file"]("handles/h1.txt"),
            tools["read_file"]("a.txt", start_line=0),
            tools["edit_file"]("a.txt", "one", "two"),
            # ripgrep has no fixed order of files
            sorted(tools["search"]("needle", context=1), key=lambda hit: hit["file"]),
            tools["search"]("absent"),
            tools["list_files"]("handles"),
            tools["inspect_handle"]("h1"), tools["inspect_handle"]("h2", stats=True),
            tools["run_python"](code="print(1); save('mine', 'x')"),
            make_spill_parser(session, "t")("x" * 20_000)[0].text,
        ]

    plain = run(make_session(tmp_path / "1"))
    with bind_call(CallTrust(REPORTED)):
        labelled = run(make_session(tmp_path / "2"))

    def without(value):
        if isinstance(value, str) and value.startswith('{"id"'):
            return json.dumps(without(json.loads(value)))
        return ({k: v for k, v in value.items() if k != "trust"} if isinstance(value, dict)
                else value)

    assert json.dumps(plain) == json.dumps([without(value) for value in labelled])
    assert '"trust"' not in json.dumps(plain).replace("\\", "")
    assert '"trust"' in json.dumps(labelled)
