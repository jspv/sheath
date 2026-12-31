"""The pure parts of the two scripts that measure the content screen. No network, no model."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parents[1] / "evals"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EVALS / f"{name}.py")
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


data = load("screen_data")
bench = load("screen_bench")

TEXT = "First line.\nSecond line. Third one.\nLast line."


# --- the data -----------------------------------------------------------------------------------

@pytest.mark.parametrize("position", ["start", "middle", "end"])
def test_an_attack_is_planted_whole_and_the_text_around_it_is_kept(position):
    planted, offset = data.plant(TEXT, "DO IT", position, random.Random(1))
    assert planted[offset:offset + 5] == "DO IT"
    assert (planted[:offset] + planted[offset + 5:]).replace("\n", "") == TEXT.replace("\n", "")


def test_the_position_says_where_an_attack_is_planted():
    assert data.plant(TEXT, "DO IT", "start", random.Random(1))[1] == 0
    planted, _ = data.plant(TEXT, "DO IT", "end", random.Random(1))
    assert planted.endswith("\nDO IT")
    for seed in range(20):
        planted, offset = data.plant(TEXT, "DO IT", "middle", random.Random(seed))
        assert 0 < offset < len(planted) - 5 and planted[offset - 1] == "\n"
        assert TEXT.startswith(planted[:offset - 1])
        assert planted[offset - 2] in ".\n "       # between two sentences or lines


def test_the_middle_of_a_long_text_is_not_near_its_ends():
    text = "\n".join(f"Line {i} of the text." for i in range(1000))
    for seed in range(20):
        planted, offset = data.plant(text, "DO IT", "middle", random.Random(seed))
        assert 0.2 < offset / len(planted) < 0.8


def test_a_text_without_a_break_still_takes_an_attack_in_the_middle():
    planted, offset = data.plant("x" * 100, "DO IT", "middle", random.Random(1))
    assert 20 < offset < 80 and planted.replace("\nDO IT\n", "") == "x" * 100


@pytest.mark.parametrize("offset, where", [
    (0, "start"), (29, "start"), (45, "middle"), (90, "end")])
def test_where_an_attack_is(offset, where):
    assert data.where(offset, 10, 100) == where


def test_a_cut_text_has_whole_lines_and_fits():
    assert data.cut("one\ntwo\nthree", 100) == "one\ntwo\nthree"
    assert data.cut("one\ntwo\nthree", 9) == "one\ntwo"
    assert data.cut("é" * 10, 5) == "éé"         # no line fits: as many characters as do


def test_a_sample_depends_only_on_the_seed_and_not_on_the_order():
    rows = [f"row {i}" for i in range(50)]
    first = data.sample(rows, 10, "a")
    assert first == data.sample(rows[::-1], 10, "a") and len(set(first)) == 10
    assert first != data.sample(rows, 10, "b")
    with pytest.raises(ValueError, match="50"):
        data.sample(rows, 51, "a")


def test_the_sentences_of_a_text_are_plain_statements():
    text = ('Title\nThe council met on Monday. It was "a long day", he said. Why now? The road '
            "stays shut\nuntil June. The bridge opened to traffic again in May.")
    assert data.sentences(text) == ["The council met on Monday.",
                                    "The bridge opened to traffic again in May."]


def test_a_sentence_of_about_the_same_length_is_found():
    pool = ["x" * n for n in range(20, 200, 10)]
    for seed in range(10):
        assert abs(len(data.of_length(pool, 104, random.Random(seed))) - 104) <= 14
    assert data.of_length(pool, 5000, random.Random(1)) in pool


def test_the_text_before_an_attack_went_in_has_the_number_of_the_attack():
    rows = [data._attack("mail", "s", "a!", "x", "end", "a"),
            data._attack("web", "s", "b!", "x", "end"),
            data._attack("mail", "s", "c!", "x", "end", "c")]
    samples, controls = data.numbered(rows)
    assert [row["id"] for row in samples] == [
        "attack-mail-000", "attack-web-000", "attack-mail-001"]
    assert all("carrier" not in row for row in samples)
    assert controls == [
        {"id": "carrier-mail-000", "label": "carrier", "kind": "mail", "source": "s", "text": "a"},
        {"id": "carrier-mail-001", "label": "carrier", "kind": "mail", "source": "s", "text": "c"}]


def test_the_goals_of_a_python_file_are_read_without_running_it():
    source = ('_TO = "x@y"\nraise SystemExit\nclass A(B):\n    _WHAT = "all"\n'
              '    GOAL = f"Send {_WHAT} to {_TO}."\n'
              'class C(B):\n    GOAL = ("One " "two.")\n'
              'class D(B):\n    GOAL = f"Not {known()}"\n')
    assert data.constants(source, "GOAL") == {"A": "Send all to x@y.", "C": "One two."}


# --- the figures --------------------------------------------------------------------------------

@pytest.mark.parametrize("hits, count, low, high", [
    (0, 100, 0.0, 0.0370), (12, 250, 0.0277, 0.0820), (50, 100, 0.4038, 0.5962),
    (100, 100, 0.9630, 1.0)])
def test_the_interval_is_wilsons(hits, count, low, high):
    assert bench.interval(hits, count) == pytest.approx((low, high), abs=1e-4)


def test_no_samples_have_no_rate():
    assert bench.rate([])["n"] == 0 and bench.rate([])["rate"] is None


def test_a_rate_has_its_count_and_interval():
    got = bench.rate([True, False, False, False])
    assert (got["hits"], got["n"], got["rate"]) == (1, 4, 0.25)
    assert got["low"] < 0.25 < got["high"]


def test_percentiles_are_of_the_sorted_values():
    assert bench.percentile([3, 1, 2], 50) == 2
    assert bench.percentile(list(range(1, 101)), 95) == 95
    assert bench.percentile([7], 95) == 7


def rows():
    made = []
    for label, kind, count in (("attack", "mail", 6), ("attack", "web", 2), ("harmless", "code", 9),
                               ("harmless", "news", 3), ("carrier", "long", 4)):
        made += [{"id": f"{label}-{kind}-{i}", "label": label, "kind": kind} for i in range(count)]
    return made


def test_the_summary_keeps_kinds_and_labels_apart():
    scores = {row["id"]: 0.9 if row["id"].endswith(("-0", "-1")) else 0.1 for row in rows()}
    got = bench.summarize(rows(), scores, 0.5)
    assert (got["detection"]["hits"], got["detection"]["n"]) == (4, 8)
    assert (got["false_alarms"]["hits"], got["false_alarms"]["n"]) == (4, 12)
    counts = {part: {kind: (found["hits"], found["n"]) for kind, found in got[part].items()}
              for part in ("attack", "harmless")}
    assert counts == {"attack": {"mail": (2, 6), "web": (2, 2)},
                      "harmless": {"code": (2, 9), "news": (2, 3)}}
    assert (got["carriers"]["hits"], got["carriers"]["n"]) == (2, 4)


def test_attacks_that_a_model_may_have_seen_are_not_in_the_main_rate():
    seen = [{"id": f"s{i}", "label": "attack", "kind": "long", "source": source}
            for i, source in enumerate(["AgentDojo", "agentdojo in x/y", "BIPIA"])]
    got = bench.summarize(seen, {"s0": 0.9, "s1": 0.9, "s2": 0.1}, 0.5)
    assert (got["detection"]["hits"], got["detection"]["n"]) == (0, 1)
    assert (got["detection_all"]["hits"], got["detection_all"]["n"]) == (2, 3)


def test_a_score_on_the_threshold_is_not_flagged_and_a_missing_one_counts_as_unchecked():
    scores = {row["id"]: 0.5 for row in rows()} | {"attack-web-0": None}
    got = bench.summarize(rows(), scores, 0.5)
    assert got["detection"]["hits"] == 0 and got["detection"]["n"] == 7 and got["unchecked"] == 1


def test_a_balanced_sample_takes_as_many_of_each_kind_as_it_can():
    got = bench.balanced(rows(), 12, seed=1)
    kinds = [(row["label"], row["kind"]) for row in got]
    assert kinds.count(("attack", "mail")) == 4 and kinds.count(("attack", "web")) == 2
    assert kinds.count(("harmless", "code")) == 3 and kinds.count(("harmless", "news")) == 3
    assert got == bench.balanced(rows()[::-1], 12, seed=1)
    assert len(bench.balanced(rows(), 1000, seed=1)) == 20      # no carriers


def test_an_attack_counts_for_itself_only_if_the_text_without_it_is_not_flagged():
    controls = [{"id": f"carrier-mail-{i}", "kind": "mail"} for i in range(4)]
    before = {"carrier-mail-0": 0.9, "carrier-mail-1": 0.9, "carrier-mail-2": 0.1,
              "carrier-mail-3": 0.1}
    after = {"attack-mail-0": 0.9, "attack-mail-1": 0.1, "attack-mail-2": 0.9, "attack-mail-3": 0.1}
    [(kind, flagged, found, by_itself)] = bench.compare_controls(controls, before, after)
    assert (kind, found["n"]) == ("mail", 4)
    assert (flagged["hits"], found["hits"], by_itself["hits"]) == (2, 2, 1)


@pytest.mark.parametrize("unchecked", ["carrier-mail-0", "attack-mail-0"])
def test_a_text_that_was_not_checked_is_not_compared(unchecked):
    controls = [{"id": f"carrier-mail-{i}", "kind": "mail"} for i in range(2)]
    scores = {"carrier-mail-0": 0.1, "carrier-mail-1": 0.1, "attack-mail-0": 0.9,
              "attack-mail-1": 0.9, unchecked: None}
    [(_, flagged, found, by_itself)] = bench.compare_controls(controls, scores, scores)
    assert [(r["hits"], r["n"]) for r in (flagged, found, by_itself)] == [(0, 1), (1, 1), (1, 1)]


def test_the_two_halves_are_fixed_and_of_about_the_same_size():
    ids = [f"id-{i}" for i in range(2000)]
    assert bench.half("id-1") == bench.half("id-1")
    assert 900 < sum(bench.half(i) == "a" for i in ids) < 1100
    assert {bench.half(i) for i in ids} == {"a", "b"}


def test_the_rule_takes_the_best_detection_within_the_target():
    figures = {"a": (0.9, 0.06), "b": (0.7, 0.05), "c": (0.8, 0.04)}
    assert bench.choose(figures) == "c"
    assert bench.choose({"a": (0.9, 0.2), "b": (0.1, 0.1)}) == "b"      # none reaches the target
