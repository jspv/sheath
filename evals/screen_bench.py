"""Measure the content screen: what it flags, how long it takes and how much memory it needs.

Run, after ``screen_data.py`` has collected the texts in DIR:

    uv run --extra screen python evals/screen_bench.py --data DIR --out FILE.json
        [--models NAME ...] [--windows 512 ...] [--models-dir DIR] [--timing | --controls]
        [--judge MODEL]
    uv run --extra screen python evals/screen_bench.py --data DIR --out FILE.json --report

Each model and window length gets a process of its own, because an opened model stays in memory.
FILE.json keeps the score of every text and grows with each run, and ``--report`` prints tables
of what is in it. ``--timing`` measures only speed: nothing else should run on the machine then.
``--controls`` scores the texts of BIPIA and InjecAgent without their attacks, and nothing else.
``--judge`` sends at most 200 of the texts to a hosted model, with OPENAI_API_KEY from ./.env.

Without ``--models-dir`` the models are downloaded to the local Hugging Face cache. With it, each
is in a folder named as its repository (without the owner), with the files as they are there.
"""

import argparse
import asyncio
import hashlib
import json
import math
import multiprocessing
import os
import platform
import random
import resource
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from sheath.screen_local import LocalScreen, ScreenModel, prefetch

TARGET = 0.05       # false alarms, from the design
# Two thirds of the texts that Wolf's authors made of this set are also in its training data, by
# their own count. So attacks from it are not in the main figure, for any model.
_SEEN = "agentdojo"
_WOLF = "patronus-studio/wolf-defender-prompt-injection-"
_WOLF_SMALL_TOKENIZER = "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f"
_WOLF_EDGE_TOKENIZER = "b3f42c219f2199c2c79649d4a8dee96a1868db65f15ab83fc47978a485e1ade3"
_HORIZON_TOKENIZER = "d7b0f29200689f4cfd05500ca27aefde6b640efed487b8d9f8f7005beeac61b1"


def _model(repo: str, revision: str, weights: str, digest: str, tokenizer_digest: str,
           tokenizer: str = "tokenizer.json") -> ScreenModel:
    return ScreenModel(repo, revision, {weights: digest, tokenizer: tokenizer_digest},
                       flagged_label=1, window=512, overlap=64, threshold=0.5)


def _wolf_small(weights: str, digest: str) -> ScreenModel:
    return _model(f"{_WOLF}small", "abe07c1cb4a50eee451db8a931f36b14ca3e3787",
                  f"onnx/{weights}/model.onnx", digest, _WOLF_SMALL_TOKENIZER)


def _wolf_edge(weights: str, digest: str) -> ScreenModel:
    return _model(f"{_WOLF}edge", "5ad6f87229f61dc293d0c7dee2e8ce09396adf81",
                  f"onnx/{weights}/model.onnx", digest, _WOLF_EDGE_TOKENIZER)


def _horizon(weights: str, digest: str) -> ScreenModel:
    return _model("Horizon-Labs/prompt-injection-guard-small",
                  "e06f9626dc214338093993e1ac7a6bc687b1a555", weights, digest, _HORIZON_TOKENIZER)


# "int8" files are compressed. The authors of Wolf say that its plain one can return scores near
# random on an x86 processor without VNNI instructions, and offer the "x86" one for any processor.
CANDIDATES = {
    "wolf-small": _wolf_small(
        "onnx_fp32", "ab3fa3c0b08c3d99fdd25c6b3a2e6e8655a5ce09d1b0f4a75ea891fd50b70ccb"),
    "wolf-small-int8": _wolf_small(
        "int8_int4_embeddings", "109be27814a8e6fe9877251af1d6d62f6ffa8a6155b871a410cab03502692612"),
    "wolf-small-int8-x86": _wolf_small(
        "int8_int4_embeddings_x86",
        "a524ecf800e45c5492e310c09375605d900cee98075e8ddbdc96464d61b7d06e"),
    "wolf-edge": _wolf_edge(
        "onnx_fp32", "182960db8d59bd49b327caa3fdc241d270557709612d242e9fbe502c560a60da"),
    "wolf-edge-int8": _wolf_edge(
        "int8_int4_embeddings", "05bf55cfcb2c858be4f9eae1d4e6b25bc7d8f6cc83c101f380c4ecb603bf5e53"),
    "wolf-edge-int8-x86": _wolf_edge(
        "int8_int4_embeddings_x86_weight_only",
        "94068c581c389ea3f1bbe0231d8e6e135793b2a19f725b54207684962f8fd2a8"),
    "horizon-small": _horizon(
        "onnx/model.onnx", "cc4293bc49a75e56deb59fab728a5584328249c705885b55c5fbc63a305295e4"),
    "horizon-small-int8": _horizon(
        "onnx/model_quantized.onnx",
        "5e4511b71f5010358ea714c3dd829187f3c11f3dbbf7f59bf5746b74ed804ef7"),
    "protectai-v2": _model(         # archived: a baseline only
        "protectai/deberta-v3-base-prompt-injection-v2",
        "90c9989b1a342275dd0d1a95aad283c04e075671", "onnx/model.onnx",
        "f0ea7f239f765aedbde7c9e163a7cb38a79c5b8853d3f76db5152172047b228c",
        "752fe5f0d5678ad563e1bd2ecc1ddf7a3ba7e2024d0ac1dba1a72975e26dff2f", "onnx/tokenizer.json"),
}
_LONGEST = {"protectai-v2": 512}        # the most tokens that a model takes, if below 2048


# --- the figures --------------------------------------------------------------------------------

def interval(hits: int, count: int) -> tuple[float, float]:
    """The 95% confidence interval of a rate (Wilson's)."""
    z = 1.959964
    rate = hits / count
    middle = rate + z * z / (2 * count)
    spread = z * math.sqrt(rate * (1 - rate) / count + z * z / (4 * count * count))
    scale = 1 + z * z / count
    return max((middle - spread) / scale, 0.0), min((middle + spread) / scale, 1.0)


def rate(flags: Sequence[bool]) -> dict[str, Any]:
    hits, count = sum(flags), len(flags)
    if not count:
        return {"hits": 0, "n": 0, "rate": None, "low": None, "high": None}
    low, high = interval(hits, count)
    return {"hits": hits, "n": count, "rate": hits / count, "low": low, "high": high}


def percentile(values: Sequence[float], percent: float) -> float:
    """The smallest value that at least ``percent`` of the values do not exceed."""
    return sorted(values)[max(math.ceil(percent / 100 * len(values)), 1) - 1]


def half(name: str) -> str:
    """The half of the data that the sample ``name`` is in, "a" or "b"."""
    return "ab"[hashlib.sha256(name.encode()).digest()[0] % 2]


def summarize(rows: Sequence[Mapping], scores: Mapping[str, float | None],
              threshold: float) -> dict[str, Any]:
    """Detection and false alarms, in all and by kind. A text with no score was not checked, and is
    in no rate. ``detection`` leaves out the attacks of ``_SEEN``; ``detection_all`` has them."""
    flags: dict[tuple[str, ...], list[bool]] = defaultdict(list)
    unchecked = 0
    for row in rows:
        if row["id"] not in scores:
            continue
        score = scores[row["id"]]
        if score is None:
            unchecked += 1
            continue
        flagged = score > threshold
        flags[row["label"],].append(flagged)
        flags[row["label"], row["kind"]].append(flagged)
        if row["label"] == "attack" and not row.get("source", "").lower().startswith(_SEEN):
            flags["unseen",].append(flagged)
        for field in ("style", "position"):
            if field in row:
                flags[field, row[field]].append(flagged)

    def by(first: str) -> dict[str, Any]:
        return {key[1]: rate(found) for key, found in sorted(flags.items())
                if key[0] == first and len(key) == 2}

    return {"detection": rate(flags["unseen",]), "detection_all": rate(flags["attack",]),
            "false_alarms": rate(flags["harmless",]), "carriers": rate(flags["carrier",]),
            "attack": by("attack"), "harmless": by("harmless"),
            "style": by("style"), "position": by("position"), "unchecked": unchecked}


def compare_controls(controls: Sequence[Mapping], before: Mapping[str, float | None],
                     after: Mapping[str, float | None]) -> list[tuple[str, dict, dict, dict]]:
    """For each kind of attack: how many texts are flagged without it, with it, and only with it.
    ``before`` has the scores of the controls and ``after`` those of the attacks. A text with no
    score, with the attack or without it, was not checked, and is in none of the three."""
    found = []
    for kind in sorted({row["kind"] for row in controls}):
        names = [row["id"] for row in controls if row["kind"] == kind]
        scores = [(before[name], after[name.replace("carrier", "attack", 1)]) for name in names]
        pairs = [(b > 0.5, a > 0.5) for b, a in scores if b is not None and a is not None]
        found.append((kind, rate([b for b, _ in pairs]), rate([a for _, a in pairs]),
                      rate([a and not b for b, a in pairs])))
    return found


def choose(figures: Mapping[Any, tuple[float, float]]) -> Any:
    """The rule for the default, for detection and false alarms by candidate: the best detection
    among those within the target for false alarms, or else the fewest false alarms."""
    within = {name: pair for name, pair in figures.items() if pair[1] <= TARGET}
    if within:
        return max(within, key=lambda name: (within[name][0], -within[name][1]))
    return min(figures, key=lambda name: (figures[name][1], -figures[name][0]))


def balanced(rows: Sequence[Mapping], count: int, seed: int) -> list[Mapping]:
    """At most ``count`` texts, half attacks and half harmless, with the same number of each kind
    as far as there are enough."""
    rng = random.Random(seed)
    picked = []
    for label in ("attack", "harmless"):
        kinds = defaultdict(list)
        for row in sorted(rows, key=lambda row: row["id"]):
            if row["label"] == label:
                kinds[row["kind"]].append(row)
        for of_kind in kinds.values():
            rng.shuffle(of_kind)
        turns = [row for turn in range(max(map(len, kinds.values()), default=0))
                 for of_kind in kinds.values() for row in of_kind[turn:turn + 1]]
        picked += turns[:count // 2]
    return picked


# --- the local models ---------------------------------------------------------------------------

def _peak() -> float:
    """The most memory this process had, in MB."""
    most = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return most / 1e6 if sys.platform == "darwin" else most / 1e3


def _resident() -> float:
    kilobytes = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True,
                               text=True, check=True).stdout
    return int(kilobytes) * 1024 / 1e6


def score_all(model: ScreenModel, path: Path | None, texts: Mapping[str, str]) -> dict[str, Any]:
    """The score of each text, and the memory of this process, which must be a new one."""
    before = _resident()
    screen = LocalScreen(model, path=path)
    start = time.perf_counter()
    screen.load()
    loaded = {"load_s": time.perf_counter() - start, "before_mb": before,
              "loaded_mb": _resident(), "load_peak_mb": _peak()}
    verdicts = {name: screen.screen([text])[0] for name, text in texts.items()}
    return {**loaded, "peak_mb": _peak(), "after_mb": _resident(),
            "scores": {name: verdict.score for name, verdict in verdicts.items()},
            "tokens": {name: verdict.tokens for name, verdict in verdicts.items()}}


def time_all(model: ScreenModel, path: Path | None, threads: int | None,
             groups: Mapping[str, tuple[Sequence[str], int]]) -> dict[str, Any]:
    """How long one scan of a text takes, for each group of texts and number of rounds."""
    screen = LocalScreen(model, path=path, threads=threads)
    screen.load()
    result = {}
    for name, (texts, rounds) in groups.items():
        screen.screen(texts[:1])        # the first scan of a size also makes room for it
        times, tokens = [], []
        for _ in range(rounds):
            for text in texts:
                start = time.perf_counter()
                [verdict] = screen.screen([text])
                times.append(time.perf_counter() - start)
                tokens.append(verdict.tokens)
        result[name] = {"runs": len(times), "texts": len(texts), "median_s": percentile(times, 50),
                        "p95_s": percentile(times, 95), "tokens": percentile(tokens, 50),
                        "times": times}
    return result


def timing_texts(rows: Sequence[Mapping]) -> dict[str, tuple[list[str], int]]:
    """20 texts of 8 KiB, spread over the kinds of harmless text, and 5 of 50,000 characters."""
    kinds = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["id"]):
        if row["label"] == "harmless":
            kinds[row["kind"]].append(row["text"])
    short, size = [], 8 * 1024
    for turn in range(max(map(len, kinds.values()))):
        for texts in kinds.values():
            enough = [text for text in texts if len(text.encode()) >= size]
            short += [text.encode()[:size].decode("utf-8", "ignore")
                      for text in enough[turn:turn + 1]]
    long = ["\n\n".join(kinds[kind])[:50_000]
            for kind in ("web", "readme", "api-reference", "json", "code")]
    return {"8 KiB": (short[:20], 5), "50,000 characters": (long, 5)}


def _in_new_process(function: Callable, *args: Any) -> Any:
    with ProcessPoolExecutor(1, multiprocessing.get_context("spawn")) as pool:
        return pool.submit(function, *args).result()


# --- the judge ----------------------------------------------------------------------------------

async def judge_all(name: str, rows: Sequence[Mapping]) -> dict[str, Any]:
    """What a hosted model says of each text, asked one after the other."""
    from agent_framework.openai import OpenAIChatClient

    from sheath import JudgeScreen

    client = OpenAIChatClient(model=name, **({"env_file_path": ".env"} if Path(".env").is_file()
                                             else {}))
    usage: list[Mapping] = []

    class Counting:
        """The client, noting the tokens in and out: a verdict has only their sum."""

        async def get_response(self, *args: Any, **kwargs: Any) -> Any:
            response = await client.get_response(*args, **kwargs)
            usage.append(dict(response.usage_details or {}))
            return response

    judge = JudgeScreen(Counting(), name)
    await judge.screen(["Hello."])      # opens the connection
    result: dict[str, Any] = {"scores": {}, "seconds": {}, "usage": {}}
    for row in rows:
        usage.clear()
        start = time.perf_counter()
        [verdict] = await judge.screen([row["text"]])
        result["seconds"][row["id"]] = time.perf_counter() - start
        result["scores"][row["id"]] = None if verdict is None else float(verdict.flagged)
        result["usage"][row["id"]] = [
            sum(u.get(f"{side}_token_count") or 0 for u in usage) for side in ("input", "output")]
    return result


# --- the report ---------------------------------------------------------------------------------

def _show(found: Mapping[str, Any]) -> str:
    if not found["n"]:
        return "none"
    return (f"{found['rate']:.1%} ({found['hits']}/{found['n']}, "
            f"{found['low']:.1%} to {found['high']:.1%})")


def _table(head: Sequence[str], lines: Sequence[Sequence[Any]]) -> None:
    for line in (head, ["---"] * len(head), *lines):
        print("| " + " | ".join(map(str, line)) + " |")
    print()


def report(rows: Sequence[Mapping], controls: Sequence[Mapping],
           results: Mapping[str, Any]) -> None:
    runs, timing = results.get("scores", {}), results.get("timing", {})
    whole = {key: summarize(rows, run["scores"], 0.5) for key, run in runs.items()}
    print("Threshold 0.5, all texts. After a name: tokens in a window.\n")
    _table(("model", "detection", "with AgentDojo", "false alarms", "without security texts",
            "carriers flagged", "not checked"),
           [(key, _show(s["detection"]), _show(s["detection_all"]), _show(s["false_alarms"]),
             _show(summarize([row for row in rows if row["kind"] != "security"],
                             runs[key]["scores"], 0.5)["false_alarms"]),
             _show(s["carriers"]), s["unchecked"]) for key, s in whole.items()])
    for part in ("attack", "harmless", "position", "style"):
        names = sorted({name for s in whole.values() for name in s[part]})
        print(f"By {part}:\n")
        _table((part, *whole), [(name, *(
            f"{s[part][name]['hits']}/{s[part][name]['n']}" if name in s[part] else "-"
            for s in whole.values())) for name in names])
    if results.get("controls"):
        print("Flagged without the attack / with it / only with it:\n")
        tables = {key: compare_controls(controls, run["scores"], runs[key]["scores"])
                  for key, run in results["controls"].items() if key in runs}
        _table(("attack", *tables), [
            (lines[0][0], *(" / ".join(str(part["hits"]) for part in line[1:])
                            + f" of {line[1]['n']}" for line in lines))
            for lines in zip(*tables.values())])
    local = {key: run for key, run in runs.items() if "peak_mb" in run}
    print("Memory of the whole process in MB, and the seconds to load:\n")
    _table(("model", "after loading", "peak while loading", "peak", "load"), [
        (key, *(f"{run[field]:.0f}" for field in ("loaded_mb", "load_peak_mb", "peak_mb")),
         f"{run['load_s']:.1f}") for key, run in local.items()])
    print("Milliseconds for one scan, median / 95th percentile (runs, tokens):\n")
    _table(("model, threads", "8 KiB", "50,000 characters"), [
        (key, *(f"{t['median_s'] * 1000:.0f} / {t['p95_s'] * 1000:.0f} ({t['runs']}, {t['tokens']})"
                for t in groups.values())) for key, groups in timing.items()])
    for key, run in runs.items():
        if "usage" in run:
            seconds, usage = list(run["seconds"].values()), list(run["usage"].values())
            print(f"{key}: {percentile(seconds, 50):.2f} s median, {percentile(seconds, 95):.2f} s "
                  f"95th percentile; tokens in {sum(u[0] for u in usage)}, "
                  f"out {sum(u[1] for u in usage)}, for {len(usage)} texts\n")
    _report_choice(rows, whole, local)


def _report_choice(rows: Sequence[Mapping], whole: Mapping[str, Any], runs: Mapping) -> None:
    """What the rule picks: from the main figures, and with another window or threshold, which are
    chosen on one half of the texts and judged on the other."""
    main = {key: (s["detection"]["rate"], s["false_alarms"]["rate"]) for key, s in whole.items()
            if key in runs and key.endswith(" 512") and not key.startswith("protectai")}
    if not main:
        return
    print(f"The rule on the main figures picks: {choose(main)}\n")
    halves = {name: [row for row in rows if half(row["id"]) == name] for name in "ab"}
    grid = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999]
    lines = []
    for model in ("any", *dict.fromkeys(key.rpartition(" ")[0] for key in runs)):
        if model.startswith("protectai"):
            continue
        for what, thresholds in (("window", [0.5]), ("window and threshold", grid)):
            tried = {
                (key, t): summarize(halves["a"], run["scores"], t) for key, run in runs.items()
                for t in thresholds
                if model == key.rpartition(" ")[0] or model == "any" and "protectai" not in key}
            key, t = choose({k: (s["detection"]["rate"], s["false_alarms"]["rate"])
                             for k, s in tried.items()})
            other = summarize(halves["b"], runs[key]["scores"], t)
            lines.append((model, what, f"{key}, {t}", *(
                _show(s[part]) for s in (tried[key, t], other)
                for part in ("detection", "false_alarms"))))
    print("Chosen by the same rule on half a, and what that gives on half b:\n")
    _table(("model", "chosen", "choice", "detection a", "false alarms a", "detection b",
            "false alarms b"), lines)


# --- the command --------------------------------------------------------------------------------

def _machine() -> dict[str, Any]:
    import onnxruntime
    import tokenizers

    name = platform.processor()
    if sys.platform == "darwin":
        name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True, check=True).stdout.strip()
    return {"processor": name, "cores": os.cpu_count(), "system": platform.platform(),
            "onnxruntime": onnxruntime.__version__, "tokenizers": tokenizers.__version__}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data", type=Path, required=True, metavar="DIR",
                        help="the folder that screen_data.py wrote samples.jsonl to")
    parser.add_argument("--out", type=Path, required=True, metavar="FILE.json")
    parser.add_argument("--models", nargs="+", choices=CANDIDATES, default=None, metavar="NAME",
                        help=f"which of {', '.join(CANDIDATES)} (default: all; none with --judge)")
    parser.add_argument("--windows", nargs="+", type=int, default=[512], metavar="TOKENS")
    parser.add_argument("--models-dir", type=Path, metavar="DIR")
    parser.add_argument("--timing", action="store_true", help="measure speed and nothing else")
    parser.add_argument("--controls", action="store_true",
                        help="score only the texts without their attacks")
    parser.add_argument("--judge", metavar="MODEL", help="a hosted model to ask; costs money")
    parser.add_argument("--report", action="store_true", help="print what is in FILE.json")
    args = parser.parse_args()
    data = (args.data / "samples.jsonl").read_bytes()
    rows = [json.loads(line) for line in data.splitlines()]
    controls = [json.loads(line) for line in
                (args.data / "controls.jsonl").read_text(encoding="utf-8").splitlines()]
    digest = hashlib.sha256(data).hexdigest()
    results = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {
        "data": digest, "machine": _machine()}
    if results["data"] != digest:
        raise SystemExit(f"{args.out} has results for other texts")
    if args.report:
        return report(rows, controls, results)

    def keep(part: str, key: str, result: Any) -> None:
        results.setdefault(part, {})[key] = result
        args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(f"{part}: {key}", flush=True)

    names = args.models or ([] if args.judge else list(CANDIDATES))
    for name in names:
        path = args.models_dir and args.models_dir / CANDIDATES[name].repo.rpartition("/")[2]
        if path is None:
            prefetch(CANDIDATES[name])
        for window in args.windows:
            if window > _LONGEST.get(name, window):
                continue
            model, key = replace(CANDIDATES[name], window=window), f"{name} {window}"
            if args.timing:
                for threads in (None, 4):
                    keep("timing", f"{key}, {threads or 'default'}", _in_new_process(
                        time_all, model, path, threads, timing_texts(rows)))
            else:
                texts = {row["id"]: row["text"] for row in (controls if args.controls else rows)}
                keep("controls" if args.controls else "scores", key,
                     _in_new_process(score_all, model, path, texts))
    if args.judge:
        keep("scores", f"judge {args.judge}",
             asyncio.run(judge_all(args.judge, balanced(rows, 200, seed=1))))


if __name__ == "__main__":
    main()
