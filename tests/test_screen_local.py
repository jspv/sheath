"""The local classifier. No test here needs the network or a real model. Most need none of the
extra's packages either: ``packages`` puts fakes in their place."""

import dataclasses
import hashlib
import json
import logging
import struct
import subprocess
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from sheath import ScreenUnavailable
from sheath import screen_local
from sheath.screen_local import (DEFAULT_MODEL, HORIZON_SMALL, WOLF_SMALL, LocalScreen, ScreenModel,
                                 prefetch, windows)

BOS, EOS, BAD = 1, 2, ord("!")     # the fake tokenizer has one token for each character
REVISION = "0123456789abcdef" * 2 + "01234567"
WEIGHTS, TOKENIZER = b"", b"{}"    # an empty message is a valid ONNX file as far as we check


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make_model(weights=WEIGHTS, tokenizer=TOKENIZER, **changes):
    given = {"repo": "acme/guard", "revision": REVISION, "flagged_label": 1, "window": 12,
             "overlap": 4, "threshold": 0.5,
             "files": {"onnx/model.onnx": sha(weights), "tokenizer.json": sha(tokenizer)}}
    return ScreenModel(**{**given, **changes})


def make_folder(root, weights=WEIGHTS, tokenizer=TOKENIZER):
    (root / "onnx").mkdir(parents=True)
    (root / "onnx" / "model.onnx").write_bytes(weights)
    (root / "tokenizer.json").write_bytes(tokenizer)
    return root


class FakeTokenizer:
    @classmethod
    def from_buffer(cls, data):
        assert data == TOKENIZER
        return cls()

    def __init__(self):
        self.truncates = self.pads = True
        self.encode_special_tokens = False

    def no_truncation(self):
        self.truncates = False

    def no_padding(self):
        self.pads = False

    def encode(self, text, add_special_tokens=True):
        assert not self.truncates and not self.pads and self.encode_special_tokens
        ids = [ord(c) for c in text]
        if not add_special_tokens:
            return types.SimpleNamespace(ids=ids)
        return types.SimpleNamespace(ids=[BOS, *ids, EOS],
                                     special_tokens_mask=[1, *[0] * len(ids), 1])

    def encode_batch_fast(self, texts, add_special_tokens=True):
        return [self.encode(text, add_special_tokens) for text in texts]


class FakeSession:
    """Scores a window by how many ``!`` it has: 0, 1, 2 ... give 0.12, 0.5, 0.88 ..."""

    inputs = ("input_ids", "attention_mask")

    def __init__(self, data, options, providers):
        assert data == WEIGHTS and providers == ["CPUExecutionProvider"]
        self.options = options
        self.feeds = []

    def get_inputs(self):
        return [types.SimpleNamespace(name=name) for name in self.inputs]

    def run(self, outputs, feed):
        self.feeds.append(feed)
        ids = np.where(feed["attention_mask"] == 1, feed["input_ids"], 0)
        bad = (ids == BAD).sum(axis=1)
        return [np.stack([np.zeros(len(ids)), 2.0 * bad - 2.0], axis=1).astype(np.float32)]


@pytest.fixture(autouse=True)
def nothing_open(monkeypatch):
    monkeypatch.setattr(screen_local, "_open_models", {})


@pytest.fixture
def packages(monkeypatch):
    """Fakes of the extra's packages. ``sessions`` has every ONNX session that was opened; a call
    of ``huggingface_hub`` fails the test."""
    fakes = types.SimpleNamespace(sessions=[], session=FakeSession, tokenizer=FakeTokenizer)

    def open_session(*args, **kwargs):
        fakes.sessions.append(fakes.session(*args, **kwargs))
        return fakes.sessions[-1]

    def no_call(**kwargs):
        raise AssertionError("huggingface_hub was called")

    fakes.hub = types.SimpleNamespace(hf_hub_download=no_call)
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(
        InferenceSession=open_session, SessionOptions=types.SimpleNamespace))
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(
        Tokenizer=types.SimpleNamespace(from_buffer=lambda b: fakes.tokenizer.from_buffer(b))))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fakes.hub)
    return fakes


@pytest.fixture
def default(monkeypatch):
    """The model that ``sheath-prefetch-screen`` downloads."""
    monkeypatch.setattr(screen_local, "DEFAULT_MODEL", make_model())
    return screen_local.DEFAULT_MODEL


@pytest.fixture
def folder(tmp_path):
    return make_folder(tmp_path / "model")


# --- windows ----------------------------------------------------------------------------------

def test_no_ids_give_one_empty_window():
    assert [list(w) for w in windows([], 5, 2)] == [[]]


@pytest.mark.parametrize("count", [1, 4, 5])
def test_ids_that_fit_give_one_window(count):
    assert [list(w) for w in windows(range(count), 5, 2)] == [list(range(count))]


@pytest.mark.parametrize("size, overlap", [(5, 2), (5, 0), (5, 4), (1, 0)])
@pytest.mark.parametrize("count", [6, 7, 8, 9, 23])
def test_windows_cover_every_id_and_share_exactly_the_overlap(count, size, overlap):
    got = [list(w) for w in windows(range(count), size, overlap)]
    assert all(len(w) == size for w in got[:-1]) and overlap < len(got[-1]) <= size
    assert got[0] + [i for w in got[1:] for i in w[overlap:]] == list(range(count))
    for one, two in zip(got, got[1:]):
        assert one[size - overlap:] == two[:overlap]


@pytest.mark.parametrize("size, overlap", [(5, 5), (5, 6), (0, 0), (5, -1)])
def test_windows_that_cannot_advance_are_refused(size, overlap):
    with pytest.raises(ValueError):
        windows(range(9), size, overlap)


# --- which files ------------------------------------------------------------------------------

@pytest.mark.parametrize("files", [
    {"l2/model.onnx": "0" * 64, "tokenizer.json": "0" * 64},
    {"model.onnx": "0" * 64, "l2/tokenizer.json": "0" * 64},
    {"L2/model.onnx": "0" * 64, "tokenizer.json": "0" * 64},
    {"./l2/model.onnx": "0" * 64, "tokenizer.json": "0" * 64},
    {"onnx/../l2/model.onnx": "0" * 64, "tokenizer.json": "0" * 64},
    {"l2\\model.onnx": "0" * 64, "tokenizer.json": "0" * 64},
    {"/model.onnx": "0" * 64, "tokenizer.json": "0" * 64},
    {"../model.onnx": "0" * 64, "tokenizer.json": "0" * 64},
    {"model.onnx": "0" * 64},
    {"tokenizer.json": "0" * 64},
    {"model.onnx": "0" * 64, "other.onnx": "0" * 64},
    {"model.onnx": "0" * 64, "model.onnx_data": "0" * 64, "tokenizer.json": "0" * 64},
    {"model.onnx": "main", "tokenizer.json": "0" * 64},
])
def test_only_one_model_and_its_tokenizer_with_checksums(files):
    with pytest.raises(ValueError):
        make_model(files=files)


@pytest.mark.parametrize("changes", [
    {"revision": "main"}, {"window": 4}, {"overlap": -1}, {"flagged_label": -1},
    {"threshold": float("nan")}, {"threshold": 1.0}, {"threshold": -0.1},
])
def test_settings_that_cannot_work_are_refused(changes):
    with pytest.raises(ValueError):
        make_model(**changes)


def test_the_files_of_a_model_do_not_change():
    files = dict(make_model().files)
    model = make_model(files=files)
    files["l2/model.onnx"] = "0" * 64
    assert "l2/model.onnx" not in model.files
    assert {model, dataclasses.replace(model)} == {model}


def test_the_pinned_models():
    assert WOLF_SMALL.repo == "patronus-studio/wolf-defender-prompt-injection-small"
    assert WOLF_SMALL.revision == "abe07c1cb4a50eee451db8a931f36b14ca3e3787"
    assert HORIZON_SMALL.repo == "Horizon-Labs/prompt-injection-guard-small"
    assert HORIZON_SMALL.revision == "e06f9626dc214338093993e1ac7a6bc687b1a555"
    assert WOLF_SMALL.flagged_label == HORIZON_SMALL.flagged_label == 1
    # The compressed file that its authors made for any processor: their other one can return scores
    # near random on some.
    assert DEFAULT_MODEL is WOLF_SMALL
    assert WOLF_SMALL.weights == "onnx/int8_int4_embeddings_x86/model.onnx"


# --- the packages -----------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["onnxruntime", "tokenizers"])
def test_without_the_packages_there_is_no_screen(packages, folder, monkeypatch, name):
    monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ScreenUnavailable, match=r"sheath\[screen\]"):
        LocalScreen(make_model(), path=folder)


def test_a_folder_needs_no_huggingface_hub(packages, folder, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    LocalScreen(make_model(), path=folder)
    with pytest.raises(ScreenUnavailable, match=r"sheath\[screen\]"):
        LocalScreen(make_model())
    with pytest.raises(ScreenUnavailable, match=r"sheath\[screen\]"):
        prefetch(make_model())


def test_importing_the_module_imports_none_of_them():
    code = ("import sys, sheath, sheath.screen_local; "
            "print([m for m in ('onnxruntime', 'tokenizers', 'huggingface_hub') "
            "if m in sys.modules])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


# --- a folder ---------------------------------------------------------------------------------

def test_files_missing_in_the_folder(packages, folder, default):
    (folder / "tokenizer.json").unlink()
    (folder / "onnx" / "model.onnx").unlink()
    with pytest.raises(ScreenUnavailable) as e:
        LocalScreen(default, path=folder)
    for part in ("onnx/model.onnx", "tokenizer.json", "acme/guard", "140 MB",
                 f"sheath-prefetch-screen --path {folder}"):
        assert part in str(e.value)


@pytest.mark.parametrize("name", ["onnx/model.onnx", "tokenizer.json"])
def test_a_file_with_another_checksum_is_not_loaded(packages, folder, default, name, caplog):
    (folder / name).write_bytes(b"changed")
    screen = LocalScreen(default, path=folder)
    with caplog.at_level(logging.ERROR, "sheath.screen"):
        with pytest.raises(ScreenUnavailable, match="SHA-256") as e:
            screen.load()
    assert "Replace the file" in str(e.value)
    assert f"sheath-prefetch-screen --path {folder}" in str(e.value)
    assert name in caplog.text       # the gate tells the host only the kind of the error
    with pytest.raises(ScreenUnavailable):
        screen.screen(["fine"])
    assert packages.sessions == []


def test_a_relative_folder_is_the_one_it_was_at_first(packages, folder, monkeypatch, tmp_path):
    monkeypatch.chdir(folder.parent)
    screen = LocalScreen(make_model(), path=Path(folder.name))
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    screen.load()
    assert len(packages.sessions) == 1


# --- the cache and downloads ------------------------------------------------------------------

class Hub:
    """``hf_hub_download`` with a cache folder and files that can be downloaded. Like the real one
    it gives what is in the cache, damaged or not, unless ``force_download`` is set."""

    def __init__(self, cache, remote):
        self.cache, self.remote, self.calls = cache, remote, []

    def __call__(self, *, repo_id, filename, revision, local_files_only=False,
                 force_download=False):
        assert (repo_id, revision) == ("acme/guard", REVISION)
        self.calls.append((filename, "local" if local_files_only else
                           "again" if force_download else "download"))
        path = self.cache / filename
        if force_download or not path.exists():
            if local_files_only:
                raise FileNotFoundError("not in the cache")     # what the library's error is
            if filename not in self.remote:
                raise OSError("404")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.remote[filename])
        return str(path)


REMOTE = {"onnx/model.onnx": WEIGHTS, "tokenizer.json": TOKENIZER}


@pytest.fixture
def hub(packages, tmp_path):
    packages.hub.hf_hub_download = Hub(tmp_path / "cache", dict(REMOTE))
    return packages.hub.hf_hub_download


def test_files_in_the_cache_are_used(packages, hub):
    make_folder(hub.cache)
    LocalScreen(make_model()).load()
    assert hub.calls == [("onnx/model.onnx", "local"), ("tokenizer.json", "local")]
    assert len(packages.sessions) == 1


def test_a_screen_never_downloads(hub, default):
    make_folder(hub.cache)
    (hub.cache / "tokenizer.json").unlink()
    with pytest.raises(ScreenUnavailable) as e:
        LocalScreen(default)
    for part in ("tokenizer.json", "acme/guard", "sheath-prefetch-screen", "140 MB", "path="):
        assert part in str(e.value)
    assert "onnx/model.onnx" not in str(e.value)     # that one is there
    assert {how for _, how in hub.calls} == {"local"}


def test_the_script_is_not_the_advice_for_another_model(hub, default):
    with pytest.raises(ScreenUnavailable) as e:
        LocalScreen(make_model(window=10))
    assert "sheath-prefetch-screen" not in str(e.value) and "140 MB" not in str(e.value)
    assert "sheath.screen_local.prefetch(" in str(e.value)


def test_a_new_screen_reads_no_file(hub, folder, monkeypatch):
    def no_read(self):
        raise AssertionError("a file was read")

    make_folder(hub.cache)
    monkeypatch.setattr(Path, "read_bytes", no_read)
    LocalScreen(make_model())
    LocalScreen(make_model(), path=folder)


def test_a_damaged_file_in_the_cache_is_fetched_again(packages, hub, default):
    make_folder(hub.cache, tokenizer=b"damaged")
    screen = LocalScreen(default)
    with pytest.raises(ScreenUnavailable, match="Run sheath-prefetch-screen") as e:
        screen.load()
    assert "elete" not in str(e.value)      # the library would link the damaged file again
    hub.calls.clear()
    files = prefetch(default)
    assert hub.calls == [("onnx/model.onnx", "download"), ("tokenizer.json", "download"),
                         ("tokenizer.json", "again")]
    assert files["tokenizer.json"].read_bytes() == TOKENIZER
    screen.load()
    assert len(packages.sessions) == 1


def test_a_file_that_is_wrong_at_the_source_is_fetched_only_once_more(hub):
    hub.remote["tokenizer.json"] = b"other"
    with pytest.raises(ScreenUnavailable, match="SHA-256"):
        prefetch(make_model())
    assert [how for name, how in hub.calls if name == "tokenizer.json"] == ["download", "again"]


def test_a_download_that_fails_says_what_to_do(hub):
    hub.remote.clear()
    with pytest.raises(ScreenUnavailable, match="acme/guard.*path="):
        prefetch(make_model())


# --- load() -----------------------------------------------------------------------------------

def test_one_session_for_a_process(packages, folder):
    screens = [LocalScreen(make_model(), path=folder) for _ in range(8)]
    screens.append(LocalScreen(make_model(window=8, threshold=0.9), path=folder))
    threads = [threading.Thread(target=screen.load) for screen in screens for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    screens[0].screen(["a"])
    assert len(packages.sessions) == 1


def test_another_folder_or_number_of_threads_is_another_session(packages, folder, tmp_path):
    LocalScreen(make_model(), path=folder).load()
    LocalScreen(make_model(), path=make_folder(tmp_path / "copy")).load()
    LocalScreen(make_model(), path=folder, threads=3).load()
    options = [vars(session.options) for session in packages.sessions]
    assert [o.get("intra_op_num_threads") for o in options] == [None, None, 3]


def test_a_load_that_failed_is_tried_again(packages, folder):
    (folder / "tokenizer.json").write_bytes(b"changed")
    screen = LocalScreen(make_model(), path=folder)
    with pytest.raises(ScreenUnavailable):
        screen.load()
    (folder / "tokenizer.json").write_bytes(TOKENIZER)
    screen.load()
    assert len(packages.sessions) == 1


@pytest.mark.parametrize("inputs", [("input_ids",), ("attention_mask",),
                                    ("input_ids", "attention_mask", "pixel_values")])
def test_a_model_with_other_inputs_is_refused(packages, folder, inputs):
    packages.session = type("Other", (FakeSession,), {"inputs": inputs})
    with pytest.raises(ValueError, match="inputs"):
        LocalScreen(make_model(), path=folder).load()


@pytest.mark.parametrize("window", [5, 6])
def test_a_window_without_room_beside_the_special_tokens(packages, folder, window):
    with pytest.raises(ValueError, match="2 special tokens"):
        LocalScreen(make_model(window=window), path=folder).load()
    LocalScreen(make_model(window=7), path=folder).load()     # each window has one new token


# --- screen() ---------------------------------------------------------------------------------

def probability(bad):
    return 1 / (1 + np.exp(2.0 - 2.0 * bad))


def test_the_highest_window_decides(packages, folder):
    # A window has room for 10 characters and shares 4: they start at 0, 6 and 12.
    screen = LocalScreen(make_model(), path=folder)
    late, clean, both = screen.screen(["a" * 18 + "!!", "a" * 20, "!" + "a" * 13 + "!!!aaa"])
    assert (late.flagged, clean.flagged, both.flagged) == (True, False, True)
    assert late.score == pytest.approx(probability(2))
    assert clean.score == pytest.approx(probability(0))
    assert both.score == pytest.approx(probability(3))
    assert type(late.flagged) is bool and type(late.score) is float
    assert late.tokens == 12 + 12 + 10     # what the model read, with special tokens


def test_a_score_on_the_threshold_is_clean(packages, folder):
    screen = LocalScreen(make_model(), path=folder)
    assert screen.screen(["!"])[0] == (False, 0.5, 3)
    assert LocalScreen(make_model(threshold=0.4), path=folder).screen(["!"])[0].flagged


def test_every_window_is_wrapped_padded_and_masked(packages, folder):
    LocalScreen(make_model(), path=folder).screen(["abcdefghijkl", "z"])
    [feed] = packages.sessions[0].feeds
    assert set(feed) == {"input_ids", "attention_mask"}
    rows = [[i for i, m in zip(ids, mask) if m] for ids, mask in
            zip(feed["input_ids"].tolist(), feed["attention_mask"].tolist())]
    assert rows == [[BOS, *map(ord, w), EOS] for w in ("abcdefghij", "ghijkl", "z")]
    assert feed["input_ids"].dtype == feed["attention_mask"].dtype == np.int64


def test_windows_run_in_batches_of_eight_in_order(packages, folder):
    texts = [chr(ord("a") + i) * 25 for i in range(5)]      # four windows each
    LocalScreen(make_model(), path=folder).screen(texts)
    feeds = packages.sessions[0].feeds
    assert [len(feed["input_ids"]) for feed in feeds] == [8, 8, 4]
    firsts = [chr(row[1]) for feed in feeds for row in feed["input_ids"]]
    assert "".join(firsts) == "aaaabbbbccccddddeeee"


def test_token_types_are_given_to_a_model_that_wants_them(packages, folder):
    packages.session = type("Bert", (FakeSession,),
                            {"inputs": ("input_ids", "attention_mask", "token_type_ids")})
    LocalScreen(make_model(), path=folder).screen(["ab"])
    assert packages.sessions[0].feeds[0]["token_type_ids"].tolist() == [[0, 0, 0, 0]]


def test_no_texts_and_an_empty_text(packages, folder):
    screen = LocalScreen(make_model(), path=folder)
    assert screen.screen([]) == []
    assert [v.tokens for v in screen.screen([""])] == [2]


def test_half_a_surrogate_pair_is_scanned(packages, folder):
    [verdict] = LocalScreen(make_model(), path=folder).screen(["a\ud800!!"])
    assert verdict.flagged
    assert "\ud800" not in map(chr, packages.sessions[0].feeds[0]["input_ids"][0])


@pytest.mark.parametrize("logits", [
    [[0.0, float("nan")]], [[float("inf"), 0.0]], [[0.0]], [[0.0], [1.0]], [0.0, 1.0],
    [[0.0, 1.0], [0.0, 1.0]], [[[0.0, 1.0]]],
])
def test_an_answer_that_makes_no_sense_is_an_error(packages, folder, logits):
    packages.session = type("Broken", (FakeSession,),
                            {"run": lambda self, outputs, feed: [np.array(logits)]})
    with pytest.raises(ValueError) as e:
        LocalScreen(make_model(), path=folder).screen(["secret"])
    assert "secret" not in str(e.value)


def test_the_name_says_which_model_it_is(packages, folder):
    assert LocalScreen(make_model(), path=folder).name == "acme/guard@0123456789ab/onnx/model.onnx"


# --- the script -------------------------------------------------------------------------------

@pytest.fixture
def script(hub, default, monkeypatch):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["sheath-prefetch-screen", *args])
        screen_local._prefetch_main()

    return run


def test_prefetch_says_where_the_files_are(script, tmp_path, capsys):
    script()
    out = capsys.readouterr().out
    assert str(tmp_path / "cache" / "onnx" / "model.onnx") in out
    assert str(tmp_path / "cache" / "tokenizer.json") in out


def test_prefetch_makes_a_folder_that_the_screen_accepts(script, tmp_path, capsys):
    target = tmp_path / "new" / "copy"
    script("--path", str(target))
    assert str(target / "tokenizer.json") in capsys.readouterr().out
    assert sorted(p.name for p in target.rglob("*") if p.is_file()) == ["model.onnx",
                                                                        "tokenizer.json"]
    LocalScreen(make_model(), path=target).load()


@pytest.mark.parametrize("remote", [{}, {"onnx/model.onnx": WEIGHTS, "tokenizer.json": b"other"}])
def test_prefetch_that_fails_says_so(script, hub, tmp_path, remote):
    hub.remote = remote
    with pytest.raises(SystemExit) as e:
        script("--path", str(tmp_path / "copy"))
    assert isinstance(e.value.code, str) and "sheath-prefetch-screen" in e.value.code
    assert not (tmp_path / "copy" / "tokenizer.json").exists()


# --- ONNX files -------------------------------------------------------------------------------
# Written by hand, so that the tests do not need the ``onnx`` package.

def varint(n):
    out = b""
    while n > 127:
        out, n = out + bytes([n & 127 | 128]), n >> 7
    return out + bytes([n])


def field(number, value):
    if isinstance(value, int):
        return varint(number << 3) + varint(value)
    value = value.encode() if isinstance(value, str) else value
    return varint(number << 3 | 2) + varint(len(value)) + value


def tensor(external=False):
    """The weights that turn the highest id ``m`` of a window into the logits ``0, m``."""
    head = field(1, 1) + field(1, 2) + field(2, 1) + field(8, "w")
    if external:
        return head + field(13, field(1, "location") + field(2, "w.bin")) + field(14, 1)
    return head + field(9, struct.pack("<2f", 0, 1))


def onnx_file(external=False):
    def value(name, kind, *shape):
        dims = b"".join(field(1, field(1 if isinstance(d, int) else 2, d)) for d in shape)
        return field(1, name) + field(2, field(1, field(1, kind) + field(2, dims)))

    def node(op, inputs, output, *attributes):
        return field(1, b"".join(field(1, name) for name in inputs) + field(2, output)
                     + field(4, op) + b"".join(field(5, a) for a in attributes))

    graph = (node("Cast", ["input_ids"], "x", field(1, "to") + field(3, 1) + field(20, 2))
             + node("ReduceMax", ["x"], "m", field(1, "axes") + field(8, 1) + field(20, 7))
             + node("MatMul", ["m", "w"], "logits")
             + field(2, "tiny") + field(5, tensor(external))
             + field(11, value("input_ids", 7, "batch", "ids"))
             + field(11, value("attention_mask", 7, "batch", "ids"))
             + field(12, value("logits", 1, "batch", 2)))
    return field(1, 8) + field(7, graph) + field(8, field(2, 13))


EXTERNAL = tensor(external=True)
NODE = {"tensor": field(5, EXTERNAL), "tensors": field(10, EXTERNAL),
        "graph": field(6, field(5, EXTERNAL)), "graphs": field(11, field(5, EXTERNAL)),
        "sparse": field(22, field(1, EXTERNAL)), "sparses": field(23, field(2, EXTERNAL))}
TOO_LONG = "a tag that is too long"
PLACES = {
    "initializer": field(7, field(5, EXTERNAL)),
    "sparse initializer": field(7, field(15, field(1, EXTERNAL))),
    **{f"attribute {name}": field(7, field(1, field(5, attribute)))
       for name, attribute in NODE.items()},
    "function": field(25, field(7, field(5, NODE["tensor"]))),
    "function default": field(25, field(11, NODE["tensor"])),
    "training": field(20, field(1, field(5, EXTERNAL))),
    "only the location": field(7, field(5, field(14, 1))),
    "only the file name": field(7, field(5, field(13, field(1, "location")))),
    # Readers keep 32 bits of a tag, and so see field 13 here.
    TOO_LONG: field(7, field(5, field(13 | 1 << 29, field(1, "location")))),
}


@pytest.mark.parametrize("place", PLACES)
def test_a_model_with_weights_in_other_files_is_refused(packages, tmp_path, place):
    weights = PLACES[place]
    folder = make_folder(tmp_path / "model", weights)
    message = "not an ONNX model" if place == TOO_LONG else "weights in other files"
    with pytest.raises(ScreenUnavailable, match=message):
        LocalScreen(make_model(weights), path=folder).load()
    assert packages.sessions == []


def test_the_weights_are_checked_whatever_the_file_is_called(packages, tmp_path):
    weights = PLACES["initializer"]
    blobs = {"onnx/model.onnx": tmp_path / "0a1b", "tokenizer.json": tmp_path / "2c3d"}
    blobs["onnx/model.onnx"].write_bytes(weights)
    blobs["tokenizer.json"].write_bytes(TOKENIZER)
    packages.hub.hf_hub_download = lambda filename, **which: str(blobs[filename])
    with pytest.raises(ScreenUnavailable, match="other files"):
        LocalScreen(make_model(weights)).load()


@pytest.mark.parametrize("weights", [b"\x3a\x7f", b"\x3a", b"\xff" * 12, b"\x0b", b"\x0d\x00"])
def test_a_file_that_is_no_onnx_model_is_refused(packages, tmp_path, weights):
    folder = make_folder(tmp_path / "model", weights)
    with pytest.raises(ScreenUnavailable, match="ONNX"):
        LocalScreen(make_model(weights), path=folder).load()
    assert packages.sessions == []


@pytest.fixture
def real(tmp_path):
    """A tiny model and tokenizer, opened by the real packages. ``bad`` has the highest id."""
    pytest.importorskip("onnxruntime", reason="needs the screen extra")
    pytest.importorskip("tokenizers", reason="needs the screen extra")
    vocab = {"<bos>": 0, "<eos>": 1, "<": 2, ">": 3, "bos": 4, "eos": 5, "word": 6, "?": 7,
             "bad": 20}
    tokenizer = json.dumps({
        "version": "1.0", "normalizer": None, "decoder": None,
        "truncation": {"direction": "Right", "max_length": 4, "strategy": "LongestFirst",
                       "stride": 0},
        "padding": {"strategy": {"Fixed": 64}, "direction": "Right", "pad_to_multiple_of": None,
                    "pad_id": 20, "pad_type_id": 0, "pad_token": "bad"},
        "added_tokens": [{"id": vocab[name], "content": name, "single_word": False, "lstrip": False,
                          "rstrip": False, "normalized": False, "special": True}
                         for name in ("<bos>", "<eos>")],
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}},
                       {"SpecialToken": {"id": "<eos>", "type_id": 0}}],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}},
                     {"Sequence": {"id": "B", "type_id": 0}}],
            "special_tokens": {name: {"id": name, "ids": [vocab[name]], "tokens": [name]}
                               for name in ("<bos>", "<eos>")}},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "?"},
    }).encode()
    weights = onnx_file()
    folder = make_folder(tmp_path / "real", weights, tokenizer)
    return LocalScreen(make_model(weights, tokenizer, threshold=0.999), path=folder)


def test_with_the_real_packages(real):
    clean, late = real.screen(["word " * 30, "word " * 30 + "bad"])
    assert (clean.flagged, late.flagged) == (False, True)     # the file's truncation is off
    assert clean.score == pytest.approx(1 / (1 + np.exp(-6.0)))
    assert clean.tokens == 30 + 4 * 4 + 5 * 2     # five windows, and no padding


def test_special_tokens_in_a_text_are_words(real):
    [ids] = real._open().encode(["word <eos> bad"])
    assert ids == [6, 2, 5, 3, 20]
