"""The default content screen: a small classifier that runs in this process, on the CPU.

It needs the ``screen`` extra and a model from Hugging Face, which sheath does not bundle. Only
two files of a model are used, the weights as ONNX and the tokenizer. Both are pinned by revision
and SHA-256, and no code of the model's repository runs. Only ``prefetch`` downloads them, which is
what the script ``sheath-prefetch-screen`` calls: a screen looks in the local Hugging Face cache, or
in a folder that the host names, and raises if they are not there.

Like every content screen it is a filter that guesses, not a security boundary. No exception and
no log line here quotes the text that is scanned.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import re
import shlex
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from .screen import ScreenUnavailable, Verdict

_log = logging.getLogger("sheath.screen")

_BATCH = 8     # windows that the model reads at once


@dataclass(frozen=True)
class ScreenModel:
    """A sequence classifier in a Hugging Face repository, and how to use it."""

    repo: str
    revision: str               # a commit, as a branch can change
    # Path in the repository to SHA-256: one ``.onnx`` file, which must hold all of its weights,
    # and one ``tokenizer.json``.
    files: Mapping[str, str] = field(hash=False)
    flagged_label: int          # the label that means planted instructions
    window: int                 # tokens the model reads at once, special tokens included
    overlap: int                # tokens that consecutive windows share
    threshold: float            # a text is flagged if a window scores more than this

    def __post_init__(self) -> None:
        object.__setattr__(self, "files", dict(self.files))
        for name, digest in self.files.items():
            parts = PurePosixPath(name).parts
            # The l2/ folder of some repositories is under another licence than the rest.
            if "\\" in name or name.startswith("/") or {"..", "l2"} & {p.lower() for p in parts}:
                raise ValueError(f"ScreenModel.files: {name!r} may not be used")
            if not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"ScreenModel.files: {name!r} needs its SHA-256")
        names = [PurePosixPath(name).name for name in self.files]
        if len(names) != 2 or "tokenizer.json" not in names or not self.weights:
            raise ValueError("ScreenModel.files must be one .onnx file and one tokenizer.json")
        if not re.fullmatch("[0-9a-f]{40}", self.revision):
            raise ValueError("ScreenModel.revision must be a full commit hash")
        if self.flagged_label < 0 or not 0 <= self.overlap < self.window:
            raise ValueError("ScreenModel needs flagged_label >= 0 and 0 <= overlap < window")
        if not 0 <= self.threshold < 1:     # also refuses NaN
            raise ValueError("ScreenModel.threshold must be from 0 to less than 1")

    @property
    def weights(self) -> str | None:
        """The name of the ONNX file."""
        return next((name for name in self.files if name.endswith(".onnx")), None)

    @property
    def tokenizer(self) -> str:
        """The name of the tokenizer's file."""
        return next(name for name in self.files if name != self.weights)


# The default is provisional until the project's owner confirms it. Measured on 2026-12-31 with
# 400 planted instructions and 400 harmless texts (evals/README-screen.md): Wolf small found the
# most and stayed under 5% false alarms, and this compressed file did as well as full precision,
# for a quarter of the download and less than half of the memory. Windows of 2,048 tokens gave
# nothing that the data can tell from chance, for 1.6 times the time at the 95th percentile and four
# times the memory. The default misses the target of 300 ms for 8 KiB (95th percentile). Wolf edge in
# the file onnx/int8_int4_embeddings_x86_weight_only/model.onnx with a threshold of 0.1 meets it with
# the default threads, but not with 4. On the half of the texts that the threshold was not chosen on,
# the data cannot tell the two apart; on all texts it has about twice the false alarms.
WOLF_SMALL = ScreenModel(
    repo="patronus-studio/wolf-defender-prompt-injection-small",
    revision="abe07c1cb4a50eee451db8a931f36b14ca3e3787",
    files={
        # Not onnx/int8_int4_embeddings: its authors say that it can return scores near random on
        # an x86 processor without VNNI, and that this one does not, from a small pilot. Under
        # emulation (AVX2, no VNNI) this one changed no verdict in 63 short texts, and the other 9
        # in 57. Neither was run on real x86 hardware.
        "onnx/int8_int4_embeddings_x86/model.onnx":
            "a524ecf800e45c5492e310c09375605d900cee98075e8ddbdc96464d61b7d06e",
        "tokenizer.json":
            "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
    },
    flagged_label=1, window=512, overlap=64, threshold=0.5)
HORIZON_SMALL = ScreenModel(
    repo="Horizon-Labs/prompt-injection-guard-small",
    revision="e06f9626dc214338093993e1ac7a6bc687b1a555",
    files={
        "onnx/model.onnx":
            "cc4293bc49a75e56deb59fab728a5584328249c705885b55c5fbc63a305295e4",
        "tokenizer.json":
            "d7b0f29200689f4cfd05500ca27aefde6b640efed487b8d9f8f7005beeac61b1",
    },
    flagged_label=1, window=512, overlap=64, threshold=0.5)
DEFAULT_MODEL = WOLF_SMALL
_DEFAULT_SIZE = "about 140 MB"


def windows(ids: Sequence[int], size: int, overlap: int) -> list[Sequence[int]]:
    """``ids`` in pieces of at most ``size``, each of which starts with the last ``overlap`` ids of
    the one before. At least one piece, which may be empty."""
    if not 0 <= overlap < size:
        raise ValueError("windows need 0 <= overlap < size")
    return [ids[start:start + size]
            for start in range(0, max(len(ids) - overlap, 1), size - overlap)]


# --- the files ----------------------------------------------------------------------------------

def _package(name: str) -> Any:
    """One of the extra's packages, imported only when there is a use for it."""
    try:
        return importlib.import_module(name)
    except ImportError as e:
        raise ScreenUnavailable(
            f"The local classifier of the content screen needs the package {name}. Install the "
            "extra sheath[screen], or give a screen of your own (screen=...).") from e


def _from_hub(model: ScreenModel, name: str, **how: bool) -> Path:
    download = _package("huggingface_hub").hf_hub_download
    return Path(download(repo_id=model.repo, filename=name, revision=model.revision, **how))


def _command(model: ScreenModel, folder: Path | None) -> str:
    """What to run to get the files of ``model``, for an error message."""
    if model == DEFAULT_MODEL:
        copy = f" --path {shlex.quote(str(folder))}" if folder else ""
        return f"sheath-prefetch-screen{copy} (it downloads {_DEFAULT_SIZE})"
    return f"sheath.screen_local.prefetch(model{', path=...' if folder else ''})"


def _locate(model: ScreenModel, folder: Path | None) -> dict[str, Path]:
    """The files of ``model`` in ``folder``, or else in the local Hugging Face cache. Nothing is
    downloaded or read."""
    found = {}
    for name in model.files:
        if folder is None:
            try:
                found[name] = _from_hub(model, name, local_files_only=True)
            except FileNotFoundError:     # not in the cache
                pass
        elif (folder / name).is_file():
            found[name] = folder / name
    missing = ", ".join(name for name in model.files if name not in found)
    if missing and folder is None:
        raise ScreenUnavailable(
            f"The content screen needs {missing} of {model.repo}, not found in the local Hugging "
            f"Face cache. Run {_command(model, None)}, or pass LocalScreen(path=...) a folder with the "
            "files.")
    if missing:
        raise ScreenUnavailable(
            f"The content screen needs {missing} of {model.repo}, not found in {folder}. Put the "
            f"files there, or run {_command(model, folder)}.")
    return found


def _read(model: ScreenModel, name: str, path: Path) -> bytes | None:
    """What is in the file ``name`` of ``model``, or ``None`` if its checksum differs. The caller
    uses these bytes and does not open the file again, as it could be another one by then."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != model.files[name]:
        return None
    if name == model.weights:
        _check_self_contained(path, data)
    return data


def prefetch(model: ScreenModel = DEFAULT_MODEL, path: Path | None = None) -> dict[str, Path]:
    """Download the files of ``model`` that are not in the local Hugging Face cache, check them all
    and say where they are. With ``path`` also put a copy in that folder. A ``LocalScreen`` never
    downloads anything itself."""
    files, checked = {}, {}
    for name in model.files:
        try:
            files[name] = _from_hub(model, name)
            data = _read(model, name, files[name])
            if data is None:     # a damaged file stays in the cache unless it is forced out
                files[name] = _from_hub(model, name, force_download=True)
                data = _read(model, name, files[name])
        except ScreenUnavailable:
            raise
        except Exception as e:
            raise ScreenUnavailable(
                f"Could not download {name} of {model.repo} ({type(e).__name__}). Try again with "
                "a connection, or copy the files from elsewhere to a folder and pass "
                "LocalScreen(path=...).") from e
        if data is None:
            raise ScreenUnavailable(
                f"{name} of {model.repo} is not the file that the content screen expects: its "
                "SHA-256 differs, also after another download.")
        checked[name] = data
    if path is None:
        return files
    for name, data in checked.items():
        files[name] = target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.write_bytes(data)
        os.replace(part, target)
    return files


# The parts of an ONNX file that can hold weights: for each kind of message the fields to look
# into, by number, and what they are. From onnx.proto; the numbers cannot change.
_PARTS = {
    "model": {7: "graph", 20: "training", 25: "function"},
    "training": {1: "graph", 2: "graph"},
    "function": {7: "node", 11: "attribute"},
    "graph": {1: "node", 5: "tensor", 15: "sparse tensor"},
    "node": {5: "attribute"},
    "attribute": {5: "tensor", 6: "graph", 10: "tensor", 11: "graph", 22: "sparse tensor",
                  23: "sparse tensor"},
    "sparse tensor": {1: "tensor", 2: "tensor"},
    "tensor": {},
}
_EXTERNAL = {13, 14}     # of a tensor: the file that has the data, and that it is in a file


def _check_self_contained(path: Path, data: bytes) -> None:
    """Refuse a model that keeps weights in other files, as no checksum covers those."""
    todo = [("model", memoryview(data))]
    try:
        while todo:
            kind, message = todo.pop()
            for number, value in _fields(message):
                if kind == "tensor" and number in _EXTERNAL and value:
                    raise ScreenUnavailable(
                        f"{path} keeps weights in other files, which the content screen does not "
                        "check. Export the model as one file.")
                if number in _PARTS[kind]:
                    todo.append((_PARTS[kind][number], memoryview(value)))
    except (ValueError, IndexError, TypeError) as e:
        raise ScreenUnavailable(f"{path} is not an ONNX model.") from e


def _fields(message: memoryview) -> Iterator[tuple[int, int | memoryview]]:
    """Number and value of each field of a protobuf message."""
    at = 0

    def varint() -> int:
        nonlocal at
        value = shift = 0
        while True:
            byte = message[at]
            at += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value
            shift += 7

    while at < len(message):
        tag = varint()
        if tag >= 1 << 32:     # other readers drop the upper bits, and see another field than we do
            raise ValueError("not a protobuf message")
        if tag & 7 == 0:
            yield tag >> 3, varint()
            continue
        size = {1: 8, 5: 4}.get(tag & 7)
        if tag & 7 == 2:
            size = varint()
        if size is None or at + size > len(message):
            raise ValueError("not a protobuf message")
        at += size
        yield tag >> 3, message[at - size:at]


# --- the model ----------------------------------------------------------------------------------

class _Classifier:
    """An open model and its tokenizer. Several threads may use one at once."""

    def __init__(self, weights: bytes, tokenizer: bytes, threads: int | None) -> None:
        self._tokenizer = _package("tokenizers").Tokenizer.from_buffer(tokenizer)
        # Some files say to cut a text after so many tokens: the rest would not be scanned.
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        # So that "<eos>" in a text is read as those characters, and does not end the text.
        self._tokenizer.encode_special_tokens = True
        probe = self._tokenizer.encode("a")
        added = list(probe.special_tokens_mask)
        self._before = probe.ids[:added.index(0)]
        self._after = probe.ids[len(added) - added[::-1].index(0):]
        self.special = len(self._before) + len(self._after)

        ort = _package("onnxruntime")
        options = ort.SessionOptions()
        if threads is not None:
            options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}
        needed = {"input_ids", "attention_mask"}
        if not needed <= self._inputs <= needed | {"token_type_ids"}:
            raise ValueError("the content screen cannot use a model with these inputs: "
                             + ", ".join(sorted(self._inputs)))

    def encode(self, texts: Sequence[str]) -> list[list[int]]:
        """The token ids of each text, without special tokens."""
        # Half a surrogate pair cannot be encoded, and must not keep a text from being scanned.
        clean = [text.encode("utf-8", "replace").decode("utf-8") for text in texts]
        # Unlike ``encode`` this lets other threads run meanwhile.
        return [e.ids for e in self._tokenizer.encode_batch_fast(clean, add_special_tokens=False)]

    def scores(self, batch: Sequence[Sequence[int]], label: int) -> list[float]:
        """How likely ``label`` is for each window of ``batch``, from 0 to 1."""
        import numpy as np

        rows = [[*self._before, *ids, *self._after] for ids in batch]
        ids = np.zeros((len(rows), max(map(len, rows))), dtype=np.int64)
        mask = np.zeros_like(ids)     # what is left 0 is padding, and the model ignores it
        for i, row in enumerate(rows):
            ids[i, :len(row)] = row
            mask[i, :len(row)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        logits = np.asarray(self._session.run(None, feed)[0], dtype=np.float64)
        if logits.ndim != 2 or len(logits) != len(rows) or logits.shape[1] <= max(label, 1):
            raise ValueError(f"the classifier returned an array of shape {logits.shape}")
        if not np.isfinite(logits).all():
            raise ValueError("the classifier returned a score that is not a number")
        odds = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (odds[:, label] / odds.sum(axis=1)).tolist()


_lock = threading.Lock()
# By the files, their checksums and the number of threads. Kept until the process ends.
_open_models: dict[tuple[Any, ...], _Classifier] = {}


class LocalScreen:
    """A ``ContentScreen`` that runs ``model`` in this process.

    ``path`` is a folder with the model's files under the same names as in its repository; without
    it they must be in the local Hugging Face cache. Raises ``ScreenUnavailable`` if they are not
    there: a new screen does not download them (``prefetch`` does), and does not read them yet.
    ``threads`` is for one scan; ``None`` leaves it to ONNX Runtime. Screens with the same files
    share one open model."""

    def __init__(self, model: ScreenModel = DEFAULT_MODEL, *, path: Path | None = None,
                 threads: int | None = None) -> None:
        self._model = model
        self.name = f"{model.repo}@{model.revision[:12]}/{model.weights}"
        self._threads = threads
        self._classifier: _Classifier | None = None
        for package in ("onnxruntime", "tokenizers"):
            _package(package)
        self._folder = None if path is None else Path(path).absolute()
        self._files = _locate(model, self._folder)

    def load(self) -> None:
        """Check the files and open the model, unless another screen did."""
        try:
            self._open()
        except Exception as e:
            # The gate tells the host only the kind of an error. No text was read yet, so this one
            # can say what is wrong.
            _log.error("the model of the content screen did not load: %s", e)
            raise

    def screen(self, texts: Sequence[str]) -> list[Verdict]:
        """One verdict for each text. Its score is that of the window that scored highest."""
        model, classifier = self._model, self._open()
        size = model.window - classifier.special
        todo = [(i, window) for i, ids in enumerate(classifier.encode(texts))
                for window in windows(ids, size, model.overlap)]
        best, tokens = [0.0] * len(texts), [0] * len(texts)
        for start in range(0, len(todo), _BATCH):
            batch = todo[start:start + _BATCH]
            scores = classifier.scores([window for _, window in batch], model.flagged_label)
            for (i, window), score in zip(batch, scores, strict=True):
                best[i] = max(best[i], score)
                tokens[i] += len(window) + classifier.special
        return [Verdict(score > model.threshold, score, count)
                for score, count in zip(best, tokens)]

    def _open(self) -> _Classifier:
        if self._classifier is None:
            model, names = self._model, (self._model.weights, self._model.tokenizer)
            key = (*((self._files[name], model.files[name]) for name in names), self._threads)
            with _lock:
                if key not in _open_models:
                    _open_models[key] = _Classifier(*map(self._bytes, names), self._threads)
                classifier = _open_models[key]
            if model.window - classifier.special <= model.overlap:
                raise ValueError(
                    f"a window of {model.window} tokens is too short for an overlap of "
                    f"{model.overlap}: {classifier.special} special tokens are part of it")
            self._classifier = classifier
        return self._classifier

    def _bytes(self, name: str) -> bytes:
        data = _read(self._model, name, self._files[name])
        if data is None:
            fix = "Run" if self._folder is None else "Replace the file, or run"
            raise ScreenUnavailable(
                f"{self._files[name]} is not the file that the content screen expects: its SHA-256 "
                f"differs. {fix} {_command(self._model, self._folder)}.")
        return data


def _prefetch_main() -> None:
    """Console-script entry (``sheath-prefetch-screen``): download the model ahead of time."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="sheath-prefetch-screen",
        description="Download the content screen's default classifier and check its files. The "
                    "content screen does not download it by itself.",
    )
    parser.add_argument("--path", type=Path, metavar="DIR",
                        help="also put a copy in this folder, for LocalScreen(path=DIR)")
    args = parser.parse_args()
    model = DEFAULT_MODEL
    try:
        files = prefetch(model, args.path)
    except (ScreenUnavailable, OSError) as e:
        raise SystemExit(f"sheath-prefetch-screen: {e}") from None
    print(f"{model.repo} at {model.revision} is ready:")
    for file in files.values():
        print(f"  {file}")
