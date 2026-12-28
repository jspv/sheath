"""The session transcript: an audit log of JSON lines that no value it records can break."""

import collections
import datetime
import fcntl
import json
import os
import re
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from urllib.parse import quote, quote_plus

import httpx
import numpy as np
import pandas as pd
import pydantic
import pytest

from sheath import Session, SheathConfig
from sheath import transcript as transcript_module
from sheath.handles import Handle, HandleStore
from sheath.status import bind_agent
from sheath.tools.web import web_extract
from sheath.transcript import CURRENT_CALL, Transcript, handle_label, labels_for, redact_values

SECRET = 'pa"ss\nword-XYZZY'


def _path(root):
    return root / ".sheath" / "transcript.jsonl"


def _lines(root):
    raw = _path(root).read_bytes()
    assert raw.endswith(b"\n")
    return [json.loads(line, parse_constant=pytest.fail) for line in raw.splitlines()]


def _open(tmp_path, mode="full"):
    """(a transcript, its warnings, a store that reports to it)"""
    warnings = []
    log = Transcript(tmp_path, mode, on_failure=warnings.append)
    store = HandleStore(tmp_path)
    store.on_create = log.handle_created
    return log, warnings, store


def _recorded(tmp_path, value):
    """``value`` as the transcript holds it."""
    log, warnings, _ = _open(tmp_path)
    log.write("tool_call", arguments=value)
    assert warnings == []
    return _lines(tmp_path)[-1]["arguments"]


@pytest.fixture
def current_call():
    CURRENT_CALL.set(("call_7", "run_python"))
    yield
    CURRENT_CALL.set(None)


# -- the file and its lines -----------------------------------------------------------------

def test_events_are_json_lines(tmp_path):
    log, warnings, _ = _open(tmp_path)
    log.write("turn_start", task="count\nthe rows")
    log.write("model", agent="top/sub", text="ok", usage={"input_token_count": 3})
    first, second = _lines(tmp_path)     # the writer is still open
    assert list(first) == ["v", "ts", "event", "agent", "task"]
    assert (first["v"], first["event"], first["agent"]) == (1, "turn_start", None)
    assert first["task"] == "count\nthe rows"
    assert second["agent"] == "top/sub" and second["usage"] == {"input_token_count": 3}
    when = datetime.datetime.fromisoformat(first["ts"])
    assert when.utcoffset() == datetime.timedelta(0)
    assert stat.S_IMODE(_path(tmp_path).stat().st_mode) == 0o600
    assert warnings == []


def test_a_reopened_workspace_appends(tmp_path):
    for n in range(2):
        log, warnings, _ = _open(tmp_path)
        log.write("turn_start", task=n)
        log.close()
        os.chmod(_path(tmp_path), 0o644)
    log.write("turn_start", task="after close")     # ignored
    log, warnings, _ = _open(tmp_path)
    log.write("turn_start", task=2)
    assert [line["task"] for line in _lines(tmp_path)] == [0, 1, 2]
    assert stat.S_IMODE(_path(tmp_path).stat().st_mode) == 0o600
    assert warnings == []


def test_off_creates_nothing(tmp_path):
    log = Transcript(tmp_path, "off", on_failure=pytest.fail)
    log.write("turn_start", task=object())
    log.handle_created(None)
    assert list(tmp_path.iterdir()) == []


def test_an_unknown_mode_is_refused(tmp_path):
    with pytest.raises(ValueError, match="transcript"):
        Transcript(tmp_path, "loud", on_failure=print)


def test_a_line_left_incomplete_is_not_continued(tmp_path):
    log, warnings, _ = _open(tmp_path)
    log.write("turn_start", task=1)
    with _path(tmp_path).open("ab") as f:
        f.write(b'{"v": 1, "ts"')        # a crash part-way through a line
    log.write("turn_start", task=2)
    log.write("turn_start", task=3)
    lines = _path(tmp_path).read_text().splitlines()
    assert len(lines) == 4 and [json.loads(lines[i])["task"] for i in (0, 2, 3)] == [1, 2, 3]
    assert warnings == []


def test_short_writes_are_finished(tmp_path, monkeypatch):
    log, warnings, _ = _open(tmp_path)
    real = os.write
    monkeypatch.setattr(transcript_module.os, "write", lambda fd, data: real(fd, data[:7]))
    log.write("turn_start", task="x" * 100)
    log.write("turn_start", task="y" * 100)
    monkeypatch.undo()
    assert [line["task"][0] for line in _lines(tmp_path)] == ["x", "y"]


# -- failures -------------------------------------------------------------------------------

def _plant_symlink(path, target):
    path.symlink_to(target)


def _plant_hard_link(path, target):
    os.link(target, path)


def _plant_fifo(path, target):
    os.mkfifo(path)


def _plant_directory(path, target):
    path.mkdir()


@pytest.mark.parametrize("plant", [_plant_symlink, _plant_hard_link, _plant_fifo,
                                   _plant_directory])
def test_write_failure_warns_once(tmp_path, plant):
    root, victim = tmp_path / "r", tmp_path / "victim.txt"
    victim.write_text("precious\n")
    victim.chmod(0o644)
    log, warnings, store = _open(root)
    plant(_path(root), victim)
    for _ in range(3):
        log.write("turn_start", task="x")
    store.put("text", source="t")
    assert len(warnings) == 1 and "transcript" in warnings[0]
    assert victim.read_text() == "precious\n"
    assert stat.S_IMODE(victim.stat().st_mode) == 0o644


def test_a_linked_state_directory_is_not_followed(tmp_path):
    root, elsewhere = tmp_path / "r", tmp_path / "elsewhere"
    root.mkdir()
    elsewhere.mkdir()
    (root / ".sheath").symlink_to(elsewhere)
    warnings = []
    Transcript(root, "full", on_failure=warnings.append).write("turn_start", task="x")
    assert len(warnings) == 1 and list(elsewhere.iterdir()) == []


def test_another_users_file_is_refused(tmp_path, monkeypatch):
    log, warnings, _ = _open(tmp_path)
    _path(tmp_path).write_text("")
    monkeypatch.setattr(transcript_module.os, "geteuid", lambda: os.getuid() + 1)
    log.write("turn_start", task="x")
    assert len(warnings) == 1 and _path(tmp_path).read_text() == ""


def test_a_full_disk_warns_once_and_leaves_at_most_one_partial_line(tmp_path, monkeypatch):
    log, warnings, _ = _open(tmp_path)
    log.write("turn_start", task="before")
    real, calls = os.write, []

    def full(fd, data):
        calls.append(1)
        if len(calls) > 1:
            raise OSError(28, "No space left on device")
        return real(fd, data[:20])

    monkeypatch.setattr(transcript_module.os, "write", full)
    for _ in range(3):
        log.write("turn_start", task="x")
    monkeypatch.undo()
    log.write("turn_start", task="x")
    assert len(warnings) == 1 and "No space left" in warnings[0]
    assert _path(tmp_path).read_bytes().count(b"\n") == 1

    again, warnings, _ = _open(tmp_path)
    again.write("turn_start", task="later")
    assert json.loads(_path(tmp_path).read_bytes().splitlines()[-1])["task"] == "later"


def test_a_removed_file_is_noticed(tmp_path):
    log, warnings, _ = _open(tmp_path)
    log.write("turn_start", task="x")
    _path(tmp_path).unlink()
    log.write("turn_start", task="x")
    log.write("turn_start", task="x")
    assert len(warnings) == 1 and not _path(tmp_path).exists()


def _replace_folder(root):
    (root / ".sheath").rename(root / "moved")
    (root / ".sheath").mkdir()


def _replace_file(root):
    _path(root).rename(root / "moved.jsonl")
    _path(root).write_text("")


@pytest.mark.parametrize("move", [
    lambda root: _path(root).rename(root / "moved.jsonl"), _replace_file, _replace_folder,
    lambda root: (root / ".sheath").rename(root / "moved")],
    ids=["file", "file replaced", "folder replaced", "folder"])
def test_a_moved_log_is_noticed(tmp_path, move):
    log, warnings, _ = _open(tmp_path)
    log.write("turn_start", task="x")
    move(tmp_path)
    log.write("turn_start", task="y")
    log.write("turn_start", task="z")
    assert len(warnings) == 1 and "moved" in warnings[0]
    (kept,) = [p for p in (tmp_path / "moved.jsonl", tmp_path / "moved" / "transcript.jsonl")
               if p.exists()]
    assert kept.read_bytes().count(b"\n") == 1
    assert not _path(tmp_path).exists() or _path(tmp_path).read_bytes() == b""


def test_a_raising_or_writing_on_failure_is_harmless(tmp_path):
    calls = []

    def on_failure(message):
        calls.append(message)
        log.write("result", error=message)
        raise RuntimeError("no")

    log = Transcript(tmp_path / "missing", "full", on_failure=on_failure)
    log.write("turn_start", task="x")
    log.write("turn_start", task="x")
    assert len(calls) == 1


def test_a_forked_child_warns_once_and_writes_nothing(tmp_path):
    body = """
import os, sys, threading
from pathlib import Path
from sheath.transcript import Transcript
warnings = []
log = Transcript(Path(sys.argv[1]), "full", on_failure=warnings.append)
log.write("turn_start", task="parent")
log._lock.acquire()                    # as if another thread were writing at the fork
pid = os.fork()
if pid == 0:
    log.write("turn_start", task="child")
    log.write("turn_start", task="child")
    os._exit(0 if len(warnings) == 1 else 1)
log._lock.release()
status = os.waitpid(pid, 0)[1]
log.write("turn_start", task="parent")
assert status == 0 and warnings == [], (status, warnings)
"""
    subprocess.run([sys.executable, "-W", "ignore", "-c", body, str(tmp_path)], check=True,
                   timeout=60)
    assert [line["task"] for line in _lines(tmp_path)] == ["parent", "parent"]


# -- concurrency ------------------------------------------------------------------------------

def _run_threads(work, n):
    threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not any(t.is_alive() for t in threads)


def test_concurrent_writes_stay_whole(tmp_path):
    log, warnings, _ = _open(tmp_path)
    other = Transcript(tmp_path, "full", on_failure=warnings.append)

    def work(i):
        for n in range(200):
            (log if i % 2 else other).write("model", text=f"{i}-{n}-" + "x" * (n * 10))

    _run_threads(work, 8)
    lines = _lines(tmp_path)
    assert len({line["text"].rstrip("x") for line in lines}) == len(lines) == 1600
    assert warnings == []


def test_processes_share_a_file(tmp_path):
    body = """
import os, sys
from pathlib import Path
from sheath import transcript
transcript._LOCK_PATIENCE_S = 60
real = os.write
transcript.os.write = lambda fd, data: real(fd, data[:50])      # every line takes many writes
log = transcript.Transcript(Path(sys.argv[1]), "full", on_failure=sys.exit)
for n in range(60):
    log.write("model", text=f"{sys.argv[2]}-{n}-" + "x" * 300)
"""
    running = [subprocess.Popen([sys.executable, "-c", body, str(tmp_path), str(i)])
               for i in range(4)]
    assert [p.wait(60) for p in running] == [0] * 4
    lines = _lines(tmp_path)
    assert len({line["text"].rstrip("x") for line in lines}) == len(lines) == 240


def test_a_held_file_lock_cannot_stop_the_log(tmp_path, monkeypatch):
    monkeypatch.setattr(transcript_module, "_LOCK_PATIENCE_S", 0.5)
    # Sandboxed code can open the file read-only, which is enough to lock it.
    log, warnings, _ = _open(tmp_path)
    log.write("turn_start", task=0)
    with _path(tmp_path).open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        started = time.monotonic()
        for n in range(1, 50):
            log.write("turn_start", task=n)
        assert time.monotonic() - started < 5
    assert [line["task"] for line in _lines(tmp_path)] == list(range(50))
    assert warnings == []


# -- values that are long, deep, odd or hostile -----------------------------------------------

def test_long_fields_are_cut(tmp_path):
    text = "a" * 50_000 + "b" * 50_000
    got = _recorded(tmp_path, text)
    assert got.startswith("a" * 5000 + "\n") and got.endswith("\n" + "b" * 5000)
    assert "90000 characters omitted" in got and len(got) < 10_100
    assert _recorded(tmp_path, "c" * 10_000) == "c" * 10_000
    nested = _recorded(tmp_path, {"code": text})
    assert nested == {"code": got}


def test_no_value_can_break_or_forge_a_line(tmp_path):
    hostile = 'x"}\n{"v": 1, "event": "result"}\r\x85\u2028\u2029\x00\x1b[2J\ud800'
    log, warnings, _ = _open(tmp_path)
    log.write("tool_call", agent=hostile, name=hostile, arguments={hostile: [hostile]},
              v=99, ts="never")
    raw = _path(tmp_path).read_bytes()
    assert raw.count(b"\n") == 1 and len(raw.decode("ascii").splitlines()) == 1
    (line,) = _lines(tmp_path)
    assert line["v"] == 1 and line["ts"] != "never" and line["event"] == "tool_call"
    assert line["arguments"] == {hostile: [hostile]} and line["agent"] == hostile


class _Text(str):
    def __str__(self):
        return "SENSITIVE"


def _nested(depth, value="deep"):
    for _ in range(depth):
        value = [value]
    return value


def _laughs():
    value = ["ha"]
    for _ in range(60):
        value = [value] * 10
    return value


def _cycle():
    value = {}
    value["self"] = value
    return value


def _is(text):
    return lambda got, value: got == text


def _starts(value, got, n):
    """The first ``n`` items are there, and the last entry counts exactly what is left out."""
    items = list(got.items()) if isinstance(got, dict) else got
    marker = f"<{len(value) - len(items) + 1} more items omitted>"
    last = items[-1][1] if isinstance(got, dict) else items[-1]
    return len(items) > n and last == marker


def _head_and_tail(got, value):
    return got == f"{value[:5000]}\n… {len(value) - 10_000} characters omitted …\n{value[-5000:]}"


@pytest.mark.parametrize("make, check", [
    (lambda: {f"key {i}": i for i in range(1_000_000)}, lambda got, v: _starts(v, got, 1000)),
    (lambda: list(range(1_000_000)), lambda got, v: _starts(v, got, 1000)),
    (lambda: set(range(300_000)), _is("<set, too large to record>")),
    (lambda: ["\U0001f600" * 20_000] * 500,
     lambda got, v: (_starts(v, got, 10) and _head_and_tail(got[0], v[0])
                     and set(got[1:-1]) == {"<20000 characters omitted>"})),
    (lambda: {"\U0001f600" * 5000 + str(i): 1 for i in range(200)},
     lambda got, v: _starts(v, got, 20)),
    (lambda: "\U0001f600" * 5_000_000, _head_and_tail),
    (lambda: [[[]] * 10] * 100_000, lambda got, v: _starts(v, got, 100)),
    (lambda: _nested(50_000), lambda got, v: got == _nested(32, "<nested too deeply>")),
    (_laughs, lambda got, v: got[-1].endswith("more items omitted>")),
    (_cycle, _is({"self": "<circular reference>"})),
    (lambda: 10 ** 100_000, _is("<integer of 332193 bits>")),
    (lambda: collections.UserDict({i: "x" * 1000 for i in range(20_000)}),
     _is("<UserDict, too large to record>")),
    (lambda: pd.DataFrame({"a": range(1_000_000)}), _is("<DataFrame, shape (1000000, 1)>")),
    (lambda: [pd.DataFrame({"a": ["x" * 100] * 100_000})] * 100,
     _is(["<DataFrame, shape (100000, 1)>"] * 100)),
    (lambda: np.zeros((1000, 1000)), _is("<ndarray, shape (1000, 1000)>")),
    (lambda: b"\0" * 10_000_000, _is("<bytes, 10000000 bytes>")),
    (lambda: _Text("ab" * 600_000), _head_and_tail),
    (lambda: _Point(1, "x" * 1_100_000), _is("<_Point, too large to record>")),
    (lambda: _Raises(), _is("<_Raises, not recorded>")),
], ids=["keys", "items", "set", "emoji", "long keys", "long text", "empties", "nested",
        "laughs", "cycle", "integer", "odd mapping", "frame", "frames", "array", "bytes",
        "text subclass", "dataclass", "raises"])
def test_lines_are_bounded(tmp_path, make, check):
    value = make()
    log, warnings, _ = _open(tmp_path)
    log.write("turn_start", task="open")
    before = _path(tmp_path).stat().st_size
    started = time.monotonic()
    log.write("tool_result", id="call_1", result=value, ok=True, seconds=1.5)
    assert time.monotonic() - started < 5
    assert _path(tmp_path).stat().st_size - before < transcript_module.MAX_LINE_BYTES
    line = _lines(tmp_path)[-1]
    assert (line["id"], line["ok"], line["seconds"]) == ("call_1", True, 1.5)
    assert check(line["result"], value) and warnings == []


def test_an_oversized_value_does_not_cost_the_others(tmp_path):
    big = [_Point(i, "x" * 1_100_000) for i in range(30)]
    got = _recorded(tmp_path, {"text": _Text("t"), "big": big, "after": "small",
                               "point": _Point(1, "small"), _Text("key"): 1, "n": [1, 2]})
    assert got == {"text": "t", "big": ["<_Point, too large to record>"] * 30, "after": "small",
                   "point": {"x": 1, "who": "small"}, "key": 1, "n": [1, 2]}


def test_a_failed_values_type_name_is_redacted(tmp_path):
    log, _, _ = _open(tmp_path)
    log.add_redactor(redact_values([SECRET]))
    named = type(SECRET, (collections.UserDict,), {})
    log.write("tool_call", arguments=[named(a="x" * 1_100_000), named(a=1)])
    assert _lines(tmp_path)[0]["arguments"] == ["<[redacted], too large to record>", {"a": 1}]


class _Model(pydantic.BaseModel):
    rows: list


def test_many_oversized_values_are_not_each_walked(tmp_path):
    rows = list(range(3_000_000))
    odd = collections.UserList(rows)
    model = _Model.model_construct(rows=rows)
    for make in (lambda: odd, lambda: _Point(1, odd), lambda: set(range(200_000)),
                 lambda: _Point(1, model), lambda: _Point(1, ["x" * 50] * 20_000)):
        values = [make() for _ in range(300)]
        started = time.monotonic()
        got = _recorded(tmp_path, values)
        assert time.monotonic() - started < 3
        name = type(values[0]).__name__
        assert got[0] == f"<{name}, too large to record>"
        assert set(got) <= {got[0], f"<{name}, not recorded>"} and len(got) == 300


def test_many_long_fields_are_bounded(tmp_path):
    log, _, _ = _open(tmp_path)
    log.write("mystery", **{f"field_{i}": "\U0001f600" * 9000 for i in range(200)})
    assert _path(tmp_path).stat().st_size < transcript_module.MAX_LINE_BYTES
    assert _lines(tmp_path)[0]["fields_omitted"] > 100


def test_what_is_left_out_is_counted(tmp_path):
    got = _recorded(tmp_path, list(range(1_000_000)))
    assert got[:3] == [0, 1, 2] and len(got) > 1000
    assert got[-1] == f"<{1_000_000 - len(got) + 1} more items omitted>"
    got = _recorded(tmp_path, {str(i): i for i in range(1_000_000)})
    assert got["…"] == f"<{1_000_000 - len(got) + 1} more items omitted>"


class _Hidden(pydantic.BaseModel, frozen=True):
    name: str
    password: str = pydantic.Field(exclude=True)

    def __str__(self):
        return self.password


@dataclass
class _Point:
    x: int
    who: object


class _Raises:
    def __str__(self):
        raise RuntimeError("no")

    __repr__ = __str__


def test_objects_are_converted_without_showing_hidden_fields(tmp_path):
    hidden = _Hidden(name="ann", password="SENSITIVE")
    value = {"model": hidden, "point": _Point(1, hidden), "raises": _Raises(), hidden: 1,
             "nan": float("nan"), "none": None, "flag": True, 7: b"SENSITIVE",
             "when": datetime.date(2026, 1, 2), "tuple": (1, np.int64(2)),
             "frame": pd.DataFrame({"a": [1]})}
    got = _recorded(tmp_path, value)
    assert got["model"] == {"name": "ann"}
    assert got["point"] == {"x": 1, "who": {"name": "ann"}}
    assert got["when"] == "2026-01-02" and got["tuple"] == [1, 2] and got["nan"] == "nan"
    assert got["none"] is None and got["flag"] is True
    assert got["7"] == "<bytes, 9 bytes>"
    assert "_Raises" in got["raises"]
    assert got["frame"]["columns"] == ["a"]
    assert "SENSITIVE" not in _path(tmp_path).read_text()


def test_iterators_are_not_consumed(tmp_path):
    endless = iter(int, 1)
    rows = iter([1, 2, 3])
    got = _recorded(tmp_path, {"a": rows, "b": _Point(1, rows), "c": {"d"}, "e": endless,
                               "f": collections.deque([rows])})
    assert got["a"] == got["b"]["who"] == got["f"][0] == "<list_iterator, not read>"
    assert list(rows) == [1, 2, 3]


def test_a_value_that_changes_while_it_is_read_is_harmless(tmp_path):
    class Growing(dict):
        def items(self):
            raise RuntimeError("SENSITIVE")

    assert "SENSITIVE" not in json.dumps(_recorded(tmp_path, [Growing(a=1)]))


def test_a_failing_conversion_in_metadata_mode_leaves_the_field_out(tmp_path):
    class Bad(dict):
        def items(self):
            raise RuntimeError("SENSITIVE")

    log, warnings, _ = _open(tmp_path, "metadata")
    log.write("model", usage=Bad(a=1), seconds=1)
    log.write(["no event"], id=1)
    first, second = _lines(tmp_path)
    assert first["seconds"] == 1 and "usage" not in first
    assert second["event"] == "unknown" and warnings == []


# -- redaction ----------------------------------------------------------------------------------

def test_redaction(tmp_path):
    log, warnings, store = _open(tmp_path)
    log.add_redactor(redact_values([SECRET, "", None]))
    log.write("tool_call", agent=SECRET, name=SECRET, handles=[SECRET],
              arguments={"a": {"b": [f"x {SECRET} y", (SECRET,)]}, SECRET: 1,
                         "model": _Point(1, SECRET), "err": ValueError(SECRET)})
    store.put({"k": 1}, source=f"fetch_url({SECRET})", note=SECRET)
    store.put(pd.DataFrame({SECRET: [1]}), source="t")
    raw = _path(tmp_path).read_text()
    assert "XYZZY" not in raw and "pa\\" not in raw and "word-" not in raw
    call = _lines(tmp_path)[0]
    assert call["arguments"]["a"] == {"b": ["x [redacted] y", ["[redacted]"]]}
    assert call["arguments"]["[redacted]"] == 1

    def broken(text):
        raise RuntimeError(text)

    log.add_redactor(broken)
    log.write("tool_call", name="t", arguments={"k": SECRET})
    assert _lines(tmp_path)[-1]["arguments"] == {"[redaction failed]": "[redaction failed]"}
    assert _lines(tmp_path)[-1]["event"] == "tool_call"
    assert warnings == []


def test_a_known_secret_is_redacted_in_the_forms_it_takes(tmp_path):
    log, _, store = _open(tmp_path)
    log.add_redactor(redact_values([SECRET]))
    as_json = json.dumps({"k": SECRET})
    log.write("tool_result", result=as_json)
    log.write("tool_result", result=json.dumps({"out": as_json}))
    log.write("tool_result", result=repr([SECRET]) + quote(SECRET) + quote_plus(SECRET))
    store.put({"k": SECRET}, source="t")
    store.put(pd.DataFrame({"a": [SECRET]}), source="t")
    raw = _path(tmp_path).read_text()
    assert "XYZZY" not in raw and "word" not in raw and raw.count("[redacted]") == 7


@pytest.mark.parametrize("secret", ["abc'defgh", "abc'd\"efgh", "abc'd\\e\nfgh"])
def test_a_known_secret_is_redacted_in_any_python_quotes(secret):
    redact = redact_values([secret])
    for around in ("", "'", '"', "'\""):
        shown = redact(repr(f"{around} {secret}"))
        assert "abc" not in shown and "fgh" not in shown, shown


@pytest.mark.parametrize("bad", [lambda t: None, lambda t: t.encode(), lambda t: 1 / 0])
def test_a_redactor_that_gives_no_text_failed(tmp_path, bad):
    log, _, _ = _open(tmp_path)
    log.add_redactor(bad)
    log.write("turn_start", task="x")
    assert _lines(tmp_path)[0]["task"] == "[redaction failed]"


def test_keys_that_redact_alike_are_all_kept(tmp_path):
    log, _, _ = _open(tmp_path)
    log.add_redactor(lambda t: re.sub(r"sk-\w+", "[key]", t))
    log.write("tool_call", arguments={"sk-aa": 1, "sk-bb": 2, "sk-cc": 3})
    assert _lines(tmp_path)[0]["arguments"] == {"[key]": 1, "[key] (2)": 2, "[key] (3)": 3}


@pytest.mark.parametrize("length", [12_000, 40_000, 60_000, 3_000_000])
def test_no_part_of_a_secret_survives_a_cut(tmp_path, length):
    secret = "Q" * 3000
    log, _, _ = _open(tmp_path)
    log.add_redactor(lambda t: t.replace(secret, "~"))
    window = transcript_module.SCAN_CHARS
    for at in {3000, 4999, 5000 - len(secret) // 2, length - 5000 - 1500, window - 1500,
               length - window - 1500, length - 4000}:
        if 0 <= at <= length - len(secret):
            text = "." * at + secret + "." * (length - at - len(secret))
            log.write("model", text=text)
            log.write("tool_call", arguments={text: text})
    # Redaction can shorten an end so much that the edge of what was scanned comes into view.
    many = (secret + ".") * 8            # the last one crosses that edge
    assert len(many) - len(secret) < window < len(many)
    log.write("model", text=many + "." * length + many[::-1])
    assert "Q" not in _path(tmp_path).read_text()


def test_redaction_of_huge_text_is_bounded(tmp_path):
    log, _, _ = _open(tmp_path)
    seen = []
    log.add_redactor(lambda t: seen.append(len(t)) or "")   # what is written stays small
    log.write("tool_call", arguments=["x" * 30_000] * 5000 + ["y" * 50_000_000])
    assert sum(seen) < 3_000_000


def test_a_redactor_that_writes_does_not_loop(tmp_path):
    log, _, _ = _open(tmp_path)

    def noisy(text):
        log.write("model", text=text)
        return text

    log.add_redactor(noisy)
    log.write("tool_call", arguments=["a", "b", "c"])
    assert len(_lines(tmp_path)) == 1


# -- handles --------------------------------------------------------------------------------------

def _src(tmp_path, text="payload"):
    src = tmp_path / ".sheath" / "tmp" / "p"
    src.write_text(text)
    return src


def test_every_creation_path_is_described(tmp_path):
    _, warnings, store = _open(tmp_path)
    store.put({"a": 1}, source="put")
    store.put(pd.DataFrame({"a": [1, 2]}), source="frame")
    store.put(pd.DataFrame([[1, 2]], columns=["a", "a"]), source="frame as json")
    (tmp_path / "handles" / "x1.txt").write_text("adopted")
    store.adopt(id="x1", kind="text", path="handles/x1.txt", source="adopt")
    store.adopt_file(id="x2", kind="text", src=_src(tmp_path), source="adopt_file", note="n")
    store.adopt_output(_src(tmp_path, "out"), "adopt_output")
    (tmp_path / "inputs" / "a.csv").write_text("a,b\n1,2\n")
    new = store.put_input(path="inputs/a.csv", source="upload:a.csv", input_id="u1")
    assert store.put_input(path="inputs/a.csv", source="again", input_id="u1") is new
    store.put_input(path="inputs/a.csv", source="replaced", input_id="u1", replace=True)
    store.put("over", source="overwritten", id="x1")

    events = _lines(tmp_path)
    assert [e["source"] for e in events] == [
        "put", "frame", "frame as json", "adopt", "adopt_file", "adopt_output", "upload:a.csv",
        "replaced", "overwritten"]
    for e in events:
        assert e["event"] == "handle" and e["created_by"] == "host"
        assert e["id"] and e["kind"] and e["bytes"] > 0 and e["preview"]
    assert events[0] | {"ts": 0} == {
        "v": 1, "ts": 0, "event": "handle", "agent": None, "created_by": "host",
        **store.summary(events[0]["id"])}
    assert events[1]["n_rows"] == 2 and events[1]["schema"] == {"a": "int64"}
    assert events[2]["kind"] == "json" and "rebuild" in events[2]["note"]

    log = Transcript(tmp_path, "full", on_failure=warnings.append)
    again = HandleStore(tmp_path)
    again.on_create = log.handle_created
    assert len(again.manifest()) == 7 and len(_lines(tmp_path)) == len(events)
    assert warnings == []


def test_created_by(tmp_path, current_call):
    _, _, store = _open(tmp_path)
    with bind_agent("scout"):
        store.put("a", source="s")
    CURRENT_CALL.set(None)
    store.put("b", source="s")
    CURRENT_CALL.set(object())
    store.put("c", source="s")
    got = [(e["created_by"], e["agent"]) for e in _lines(tmp_path)]
    assert got == [("call_7 run_python", "scout"), ("host", None), ("host", None)]


def test_a_very_wide_or_odd_handle_is_described_quickly(tmp_path):
    log, warnings, _ = _open(tmp_path)
    wide = Handle(id="h1", kind="dataframe", path="handles/h1.parquet", source="s" * 10**6,
                  bytes=1, preview="p" * 10**6, schema={f"c{i}": "int64" for i in range(100_000)},
                  n_rows=1, n_cols=100_000, note="n" * 10**6)
    started = time.monotonic()
    log.handle_created(wide)
    assert time.monotonic() - started < 1
    (event,) = _lines(tmp_path)
    assert event["n_cols"] == 100_000 and len(event["schema"]) > 50
    assert event["schema_omitted"] == 100_000 - len(event["schema"])
    log.handle_created(None)                 # not a handle: no exception
    assert warnings == []


def test_a_secret_cut_by_the_summary_does_not_survive(tmp_path):
    log, _, store = _open(tmp_path)
    secret = "Q" * 40
    log.add_redactor(lambda t: t.replace(secret, "[redacted]"))
    for at in range(440, 520, 7):
        store.put("x" * 9000, source="." * at + secret + "." * 5000, note="é" * at + secret * 30)
    assert "Q" not in _path(tmp_path).read_text()


def test_labels(tmp_path):
    _, _, store = _open(tmp_path)
    store.put("one", source="fetch_url(https://user:pw@example.com/a(b)?token=SENSITIVE)")
    store.put({"a": 1}, source="run_python:result")
    store.put(pd.DataFrame({"a": np.zeros(48_210)}), source="run_python")
    frame = "h3 (dataframe, 48,210 rows, from run_python)"
    page = "h1 (text, 3 bytes, from fetch_url(https://example.com))"
    assert labels_for({"code": 'load("h3")'}, store) == [frame]
    assert labels_for({"code": "h30"}, store) == []
    assert labels_for({"code": "load(h3) or \"h30\" or 'xh3' or \"h3"}, store) == []
    assert labels_for({"code": "load('h3'); load('h1'); load(`h3`)"}, store) == [frame, page]
    assert labels_for({"handle_id": "h3"}, store) == [frame]        # quoted once serialized
    assert labels_for(json.dumps({"out": json.dumps({"id": "h3"})}), store) == [frame]
    assert labels_for([{"h3": 1}, (_Point(1, "'h1'"),)], store) == [frame, page]
    assert labels_for(None, store) == labels_for(object(), store) == []
    assert handle_label(store.manifest_handles()["h1"]) == page


def test_a_label_keeps_no_part_of_a_secret(tmp_path):
    secrets = ["pa(ss?word1", "pw://QQ/ss", "QQQ" * 30]
    for mode in ("full", "metadata"):
        log, _, store = _open(tmp_path / mode, mode)
        log.add_redactor(redact_values(secrets))
        for n, secret in enumerate(secrets, 1):
            store.put("x", source=f"tool {secret}")
            assert log.labels_for(f"'h{n}'", store) == [f"h{n} (text, 1 bytes, from tool [redacted])"]
            log.write("tool_call", handles=log.labels_for(f"'h{n}'", store))
        raw = _path(tmp_path / mode).read_text()
        assert "pa(" not in raw and "pw:" not in raw and "Q" not in raw
    redact = redact_values(secrets)
    assert labels_for("'h1'", store, redact=redact) == ["h1 (text, 1 bytes, from tool [redacted])"]
    assert handle_label(store.find("h1"), redact=redact) == (
        "h1 (text, 1 bytes, from tool [redacted])")
    log.add_redactor(lambda text: 1 / 0)
    assert log.labels_for("'h1'", store) == ["h1 (text, 1 bytes, from [redaction failed])"]
    assert handle_label(store.find("h1"), redact=lambda text: 1 / 0) == "h1 (text, 1 bytes)"
    off = Transcript(tmp_path, "off", on_failure=pytest.fail)
    assert off.labels_for("'h1'", store) == []


def test_a_label_cannot_grow_or_break(tmp_path):
    base = {"id": "h1", "kind": "text", "path": "p", "bytes": 5, "preview": ""}
    # A source is never changed or cut part-way: what is left of a secret would not be redacted.
    assert handle_label(Handle(source="a\nb", **base)) == "h1 (text, 5 bytes)"
    assert handle_label(Handle(source="tool(a?b)", **base)) == "h1 (text, 5 bytes, from tool)"
    assert handle_label(Handle(source="tool(" + "Q" * 5000 + ")", **base)) == (
        "h1 (text, 5 bytes, from tool)")
    assert handle_label(Handle(source="Q" * 5000, **base)) == "h1 (text, 5 bytes)"
    assert handle_label(Handle(source=None, **base)) == "h1 (text, 5 bytes)"


def test_label_work_is_bounded(tmp_path):
    _, _, store = _open(tmp_path)
    for _ in range(60):
        store.put("x", source="s")
    everything = " ".join(f"'h{i}'" for i in range(1, 61))
    labels = labels_for(everything, store)
    assert len(labels) == transcript_module.MAX_LABELS and labels[0].startswith("h1 ")
    rows = iter(["'h1'"])
    hostile = ['"' * 5_000_000, "'" + "a" * 5_000_000, "\"a" * 2_000_000, "'h1" + "\\" * 10**6,
               _cycle(), _nested(50_000), _laughs(), rows, ["x"] * 3_000_000]
    started = time.monotonic()
    for value in hostile:
        assert labels_for(value, store) == []
    assert time.monotonic() - started < 5
    assert next(rows) == "'h1'"


def test_labels_do_not_wait_for_the_store(tmp_path):
    # An adoption can hold the store's lock for many seconds; the event loop calls this.
    _, _, store = _open(tmp_path)
    store.put("x", source="s")
    held, done = threading.Event(), threading.Event()

    def hold():
        with store._lock:
            held.set()
            done.wait(30)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(30)
    started = time.monotonic()
    try:
        assert labels_for("'h1'", store) == ["h1 (text, 1 bytes, from s)"]
        assert time.monotonic() - started < 5
    finally:
        done.set()
        t.join()


# -- metadata mode -------------------------------------------------------------------------------

def test_metadata_mode_has_no_content(tmp_path):
    log, warnings, store = _open(tmp_path, "metadata")
    s = "SENSITIVE"
    url = f"fetch_url(https://u:{s}@example.com:81/{s}(x)?q=a {s}&b=(c) {s}#{s})"
    store.put(pd.DataFrame({s: [s]}), source=url, note=s)
    store.put(s, source=f"see example.com/?q={s}")
    (tmp_path / "inputs" / "a.csv").write_text(s)
    store.put_input(path="inputs/a.csv", source="upload:a.csv", input_id="u1", description=s,
                    content_type=s)
    log.write("session", sheath="1", model="m", instructions=s)
    log.write("turn_start", task=s)
    log.write("model", text=s, usage={"input_token_count": 3, "note": s, s: 4, "x": [s]},
              instructions_sha256="ab", tools_sha256="cd")
    log.write("tool_call", id="call_1", name="run_python", arguments={"code": s, s: s},
              handles=labels_for("'h1' 'h2' 'h3'", store))
    log.write("tool_result", id="call_1", name="run_python", result=s, seconds=0.5, ok=False,
              handles=[], error=s)
    log.write("tool_result", id={"x": s}, name=[s], result=s, seconds=s, ok=s, handles=s)
    log.write("turn_end", answer=s, error=s)
    log.write("result", error=s, warnings=[s])
    log.write("mystery", anything=s, id=s, name=s)
    assert s not in _path(tmp_path).read_text() and warnings == []

    lines = _lines(tmp_path)
    frame, _, _, session, start, model, call, result, bad = lines[:9]
    common = {"v": 1, "agent": None}
    for line in lines:
        line.pop("ts")
    assert frame == common | {"event": "handle", "id": "h1", "kind": "dataframe",
                              "source": "fetch_url(https://example.com)", "n_rows": 1,
                              "n_cols": 1, "bytes": frame["bytes"], "created_by": "host"}
    assert session == common | {"event": "session", "sheath": "1", "model": "m"}
    assert start == common | {"event": "turn_start"}
    assert model == common | {"event": "model", "usage": {"input_token_count": 3},
                              "instructions_sha256": "ab", "tools_sha256": "cd"}
    assert call["id"] == "call_1" and call["name"] == "run_python" and len(call["handles"]) == 3
    assert result == common | {"event": "tool_result", "id": "call_1", "name": "run_python",
                               "seconds": 0.5, "ok": False, "handles": []}
    assert bad == common | {"event": "tool_result"}
    assert lines[-1] == common | {"event": "mystery"}


def test_a_url_without_a_scheme_is_cut_to_the_host(tmp_path):
    session = Session.create(SheathConfig(root_dir=tmp_path / "r"))
    session.config.search.api_key = "k"
    log = Transcript(session.root, "metadata", on_failure=pytest.fail)
    session.store.on_create = log.handle_created
    reply = httpx.MockTransport(lambda request: httpx.Response(
        200, json={"results": [{"raw_content": "text"}]}))
    with httpx.Client(transport=reply) as client:
        out = web_extract(session, "example.com/patients/jane-doe", client=client)
    labels = log.labels_for(out, session.store)
    assert labels == [handle_label(session.store.find(out["id"]))] == [
        "h1 (text, 4 bytes, from web_extract(example.com))"]
    log.write("tool_result", handles=labels)
    assert _lines(session.root)[0]["source"] == "web_extract(example.com)"
    assert "jane" not in _path(session.root).read_text()


@pytest.mark.parametrize("source, shown", [
    ("fetch_url(https://example.com/a?b=c)", "fetch_url(https://example.com)"),
    ("web_extract(example.com/patients/jane-doe)", "web_extract(example.com)"),
    ("web_extract(u:pw@example.com:81/x)", "web_extract(example.com)"),
    ("web_extract(example.com#jane)", "web_extract(example.com)"),
    ("web_extract(//example.com/jane)", "web_extract(example.com)"),
    ("web_extract( example.com/jane)", "web_extract(example.com)"),
    ("web_extract(example.com/jane/https://other.org/x)", "web_extract(example.com)"),
    ("web_extract(example.com/jane?u=https://other.org/x)", "web_extract(example.com)"),
    ("fetch_url(http://localhost:80/jane)", "fetch_url(http://localhost)"),
    ("fetch_url(https://[::1]/jane)", "fetch_url(https://[::1])"),
    ("fetch_url(ftp://u:jane@example.com/jane)", "fetch_url(example.com)"),
    ("web_extract([::1]:80/jane)", "web_extract([::1])"),
    ("fetch_url(https://jane:p/w@example.com)", "fetch_url"),   # not a port: a cut password?
    ("web_extract(jane-doe)", "web_extract"),
    ("web_extract(patients/jane)", "web_extract"),
    ("web_extract(/patients/jane.doe)", "web_extract"),
    ("web_extract(https:/example.com/jane)", "web_extract"),
    ("web_extract(https://exam…", "web_extract"),               # cut by the summary
    ("web_extract()", "web_extract"),
    ("read_document(reports/q3.pdf)", "read_document(reports/q3.pdf)"),
    ("upload:example.com/a.csv", "upload:example.com/a.csv"),
    ("https://example.com", "https://example.com"),
    ("HTTPS://[::1]:80/x y", "HTTPS://[::1]"),
    ("ftp://a:b@c@host.org/x https://other/", "ftp://host.org"),
    ("tool://", "tool://"),
    ("run_python", "run_python"),
    ("x?token=1", "x"),
])
def test_sources_are_cut_to_the_host(source, shown):
    assert transcript_module._cut_urls(source) == shown
