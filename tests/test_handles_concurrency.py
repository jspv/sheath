import json
import threading
import time

import pandas as pd
import pytest

from sheath import Session, SheathConfig
from sheath.handles import HandleIdReuseError, HandleStore
from sheath.parquet_worker import ParquetWorkerUnavailableError
from sheath.runtime._normalize import normalize
from sheath.spill import make_spill_parser


def test_concurrent_puts_all_succeed_with_distinct_ids(tmp_path):
    store = HandleStore(tmp_path)
    ids, errors = [], []

    def work():
        for _ in range(50):
            try:
                ids.append(store.put("x" * 100, source="t").id)
            except Exception as e:  # noqa: BLE001 - the test reports any failure
                errors.append(e)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(ids) == 200 and len(set(ids)) == 200
    assert len(HandleStore(tmp_path).manifest()) == 200


def test_readers_do_not_race_concurrent_puts(tmp_path):
    store = HandleStore(tmp_path)
    done = threading.Event()
    errors = []

    def writer():
        try:
            for _ in range(200):
                store.put("x", source="t")
        finally:
            done.set()

    t = threading.Thread(target=writer)
    t.start()
    while not done.is_set():
        try:
            store.manifest()
            store.inputs()
            store.manifest_handles()
            if store._handles:
                store.summary(next(iter(list(store._handles))))
        except Exception as e:  # noqa: BLE001 - the test reports any failure
            errors.append(e)
            break
    t.join()
    assert errors == []


# --- while the reader process checks a file ---------------------------------------------------
# A check can take many seconds, and large results are stored on the host's event loop. So a check
# holds only its id, never the store's lock.

class _Check:
    """Creates a dataframe handle in a thread of its own, held up inside the check."""

    def __init__(self, store, how="adopt_file", hid="x", outcome=None):
        self.store, self.outcome = store, outcome
        self.result = self.error = None
        self._inside, self._go = threading.Event(), threading.Event()
        self._describe = store._parquet.describe
        store._parquet.describe = self._held_up
        self.file = store.dir / f"{hid}.parquet"
        src = store.root / "payload" if how == "adopt_file" else self.file
        pd.DataFrame({"a": [1, 2]}).to_parquet(src)
        named = {"id": hid, "kind": "dataframe", "source": "s"}
        there = named | {"path": f"handles/{hid}.parquet"}
        self._create = {
            "adopt_file": lambda: store.adopt_file(**named, src=src, note="n"),
            "adopt": lambda: store.adopt(**there),
            "register": lambda: store.register(there)}[how]
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _held_up(self, path):
        self.store._parquet.describe = self._describe
        self._inside.set()
        assert self._go.wait(60)
        if self.outcome is not None:
            raise self.outcome
        return self._describe(path)

    def _run(self):
        try:
            self.result = self._create()
        except BaseException as e:  # noqa: BLE001 - the test looks at it
            self.error = e

    def __enter__(self):
        self._thread.start()
        assert self._inside.wait(10)
        return self

    def __exit__(self, *exc):
        self._go.set()
        self._thread.join(30)
        assert not self._thread.is_alive()


def _promptly(call):
    """What ``call()`` returns; fails if it waits for the check."""
    out = []
    thread = threading.Thread(target=lambda: out.append(call()), daemon=True)
    thread.start()
    thread.join(5)
    assert out, "it waited for the check, or raised"
    return out[0]


def _raises(error, call):
    def attempt():
        with pytest.raises(error):
            call()
        return True

    assert _promptly(attempt)


@pytest.mark.parametrize("how", ["adopt_file", "adopt", "register"])
def test_the_store_works_while_a_file_is_checked(tmp_path, how):
    store = HandleStore(tmp_path)
    (tmp_path / "inputs" / "a.csv").write_text("a", encoding="utf-8")
    (tmp_path / "printed").write_text("out", encoding="utf-8")
    with _Check(store, how) as check:
        made = [_promptly(call).id for call in (
            lambda: store.put("a", source="s"),
            lambda: store.put(pd.DataFrame({"b": [1]}), source="s"),
            lambda: store.put_normalized(normalize({"c": 1}), "s"),
            lambda: store.adopt_output(tmp_path / "printed", "s"),
            lambda: store.put_input(path="inputs/a.csv", source="s", input_id="i"))]
        assert made == ["h1", "h2", "h3", "h4", "h5"]
        assert _promptly(lambda: store.get("h1")) == "a"
    assert check.error is None and check.result.n_rows == 2
    assert list(store.manifest()) == [*made, "x"]
    assert list(HandleStore(tmp_path).manifest()) == [*made, "x"]


def test_a_handle_being_checked_is_not_visible(tmp_path):
    session = Session.create(SheathConfig(root_dir=tmp_path))
    store, seen = session.store, []
    record = store.on_create
    store.on_create = lambda handle: (seen.append(handle.id), record(handle))
    with _Check(store) as check:
        assert _promptly(lambda: store.put("a", source="s")).id == "h1"
        assert store.find("x") is None
        assert _promptly(lambda: (
            list(store.manifest()), list(store.manifest_handles()), list(session.handles),
            list(json.loads(store._manifest_file.read_text())),
            list(HandleStore(tmp_path).manifest()))) == (["h1"],) * 5
        _raises(KeyError, lambda: store.get("x"))
        out = _promptly(lambda: make_spill_parser(session, "t")({"id": "x", "kind": "text"}))
        assert out[0].text == '{"id": "x", "kind": "text"}'
        assert seen == ["h1"]
    assert check.result.note == "n" and store.find("x") is check.result
    assert seen == ["h1", "x"] and list(store.manifest()) == ["h1", "x"]
    lines = (tmp_path / ".sheath" / "transcript.jsonl").read_text().splitlines()
    assert [e["id"] for e in map(json.loads, lines) if e["event"] == "handle"] == ["h1", "x"]
    session.cleanup()


@pytest.mark.parametrize("how", ["adopt_file", "adopt"])
@pytest.mark.parametrize("hid", ["x", "X"])
def test_an_id_being_checked_cannot_be_taken(tmp_path, how, hid):
    store = HandleStore(tmp_path)
    (tmp_path / "other").write_text("other", encoding="utf-8")
    (store.dir / "loose.txt").write_text("loose", encoding="utf-8")
    loose = {"id": hid, "kind": "text", "path": "handles/loose.txt", "source": "s"}
    with _Check(store, how) as check:
        data = check.file.read_bytes()
        for call in (lambda: store.put("a", source="s", id=hid),
                     lambda: store.put(pd.DataFrame({"b": [1]}), source="s", id=hid),
                     lambda: store.adopt_file(id=hid, kind="text", src=tmp_path / "other",
                                              source="s"),
                     lambda: store.adopt(**loose),
                     lambda: store.register(loose)):
            _raises(HandleIdReuseError, call)
        assert check.file.read_bytes() == data and (tmp_path / "other").exists()
    assert check.error is None and store.manifest_handles() == {"x": check.result}
    assert store.get("x")["a"].tolist() == [1, 2]
    assert sorted(p.name for p in store.dir.iterdir()) == ["loose.txt", "x.parquet"]


@pytest.mark.parametrize("hid", ["h1", "H1"])
def test_an_automatic_id_passes_over_one_being_checked(tmp_path, hid):
    store = HandleStore(tmp_path)
    (tmp_path / "printed").write_text("out", encoding="utf-8")
    with _Check(store, hid=hid) as check:
        assert _promptly(lambda: store.put(pd.DataFrame({"b": [1]}), source="s")).id == "h2"
        assert _promptly(lambda: store.adopt_output(tmp_path / "printed", "s")).id == "h3"
    assert check.error is None
    assert store.get(hid)["a"].tolist() == [1, 2] and store.get("h2")["b"].tolist() == [1]
    assert store.put("a", source="s").id == "h4"


def test_a_creation_undone_meanwhile_leaves_the_check_alone(tmp_path, monkeypatch):
    store = HandleStore(tmp_path)
    real = store._atomic

    def full(dst, write):
        if dst.name == "manifest.json":
            raise OSError("disk full")
        real(dst, write)

    with _Check(store) as check:
        with monkeypatch.context() as m:
            m.setattr(store, "_atomic", full)
            _raises(OSError, lambda: store.put("a", source="s"))
            _raises(OSError, lambda: store.put("a", source="s", id="y"))
        _raises(HandleIdReuseError, lambda: store.put("a", source="s", id="x"))
    assert check.error is None and list(store.manifest()) == ["x"]
    assert store.get("x")["a"].tolist() == [1, 2]


@pytest.mark.parametrize("outcome, raised", [
    (ValueError("bad"), ValueError), (ParquetWorkerUnavailableError("no"), ValueError),
    (MemoryError(), ValueError), (KeyboardInterrupt(), KeyboardInterrupt),
])
def test_a_failed_or_interrupted_check_leaves_nothing(tmp_path, outcome, raised):
    store = HandleStore(tmp_path)
    with _Check(store, outcome=outcome) as check:
        assert _promptly(lambda: store.put("a", source="s")).id == "h1"
    assert type(check.error) is raised
    assert list(store.manifest()) == ["h1"] and not check.file.exists()
    assert store.put("b", source="s", id="x").id == "x"      # the id is free again


@pytest.mark.parametrize("outcome", [ValueError("bad"), KeyboardInterrupt()])
def test_a_failed_check_of_a_file_already_there_keeps_it(tmp_path, outcome):
    store = HandleStore(tmp_path)
    with _Check(store, "adopt", outcome=outcome) as check:
        pass
    assert check.error is outcome and check.file.exists() and store.manifest() == {}
    assert store.adopt(id="x", kind="dataframe", path="handles/x.parquet", source="s").n_rows == 2


def test_closing_the_store_ends_a_check(tmp_path, monkeypatch):
    asked = tmp_path / "asked"
    fake = tmp_path / "reader" / "fake.py"      # not beside the workspace, where it is refused
    fake.parent.mkdir()
    fake.write_text(                            # gets ready, then never answers
        "import time\nprint('{\"ready\": true}', flush=True)\ninput()\n"
        f"open({str(asked)!r}, 'w').close()\ntime.sleep(60)\n")
    monkeypatch.setattr("sheath.parquet_worker.__file__", str(fake))
    store = HandleStore(tmp_path / "root")
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "payload")
    errors = []

    def adopt():
        try:
            store.adopt_file(id="x", kind="dataframe", src=tmp_path / "payload", source="s")
        except ValueError as e:
            errors.append(str(e))

    thread = threading.Thread(target=adopt)
    thread.start()
    deadline = time.monotonic() + 10
    while not asked.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    store.close()
    thread.join(5)
    assert not thread.is_alive() and "crashed the Parquet reader" in errors[0]
    assert store.manifest() == {} and list(store.dir.iterdir()) == []
    assert store.put("a", source="s", id="x").id == "x"


def test_a_summary_given_back_is_recognized_without_the_lock(tmp_path):
    session = Session.create(SheathConfig(root_dir=tmp_path))
    summary = session.store.put("a", source="s").summary()
    held, release = threading.Event(), threading.Event()

    def hold():
        with session.store._lock:
            held.set()
            release.wait(30)

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert held.wait(10)
        out = _promptly(lambda: make_spill_parser(session, "t")(dict(summary)))
        assert json.loads(out[0].text) == summary
    finally:
        release.set()
        thread.join()
    session.cleanup()
