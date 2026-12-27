import random
import tomllib

import pytest

from sheath.tomlwrite import Inline, Multiline, dumps

STRINGS = [
    "plain",
    "",
    'with " quote',
    "with \\ backslash",
    'triple """ quotes',
    "triple ''' single",
    "trailing newline\n",
    "\n\n\n",
    "\n",
    "\nleading newline",
    "tab\tinside",
    "".join(chr(c) for c in range(0x20)) + "\x7f",
    "non-BMP \U0001f600 \U00010000 end",
    "crlf\r\nline\r\n",
    'ends with quote"',
    'ends with quotes"""',
    "multi\nline with \"quotes\" and \\ and '''\nend\\",
    "\\\n",
    "\\n literal backslash n",
]


@pytest.mark.parametrize("s", STRINGS)
def test_round_trip_strings(s):
    assert tomllib.loads(dumps({"k": s}))["k"] == s


_HOSTILE = ['"', "\\", "\n", "\r", "\t", "'", "a", " ", "\x00", "\x1f", "\x7f", "é", "\U0001f600",
            "#", "=", "[", "]", "{", "}"]
# No control characters but newline and tab: many multi-line values can be literal strings.
_PRINTABLE = ['"', "\\", "\n", "\t", "'", "a", " ", "é", "\U0001f600", "#", "=", "[", "]", "{",
              "}", '"""', "'''", "\\u0041", "\\n"]
LITERAL, BASIC = "'''", '"""'


@pytest.mark.parametrize("alphabet", [_HOSTILE, _PRINTABLE], ids=["hostile", "printable"])
def test_round_trip_random_hostile_strings(alphabet):
    rng = random.Random(20261226)
    used = {LITERAL: 0, BASIC: 0}
    for _ in range(3000):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        assert tomllib.loads(dumps({"k": s}))["k"] == s, repr(s)
        assert tomllib.loads(dumps({"a": {"b": [s, s]}}))["a"]["b"] == [s, s]
        multi = dumps({"m": Multiline(s)})
        assert tomllib.loads(multi)["m"] == s, repr(s)
        for delim in used:
            used[delim] += multi.startswith(f"m = {delim}\n")
    # Both kinds of multi-line string were written and read back, many times.
    assert used[BASIC] > 300
    if alphabet is _PRINTABLE:
        assert used[LITERAL] > 300


def test_round_trip_document():
    doc = {
        "top": "x",
        "n": 3,
        "neg": -7,
        "f": 1.5,
        "tiny": 1e-07,
        "big": 1e16,
        "yes": True,
        "no": False,
        "names": ["a", "b"],
        "empty": [],
        "nums": [1, 2, 3],
        "inline": Inline({"core": "a\nb", "bundle.files": "c"}),
        "sub": {"x": 1, "deep": {"y": "z", "list": [{"p": 1}, {"p": 2}]}},
        "rows": [{"name": "a", "tags": ["t"], "child": [{"k": 1}]}, {"name": "b"}],
        "emptytable": {},
    }
    back = tomllib.loads(dumps(doc))
    assert back == doc


def test_scalars_before_subtables_regardless_of_order():
    doc = {"sub": {"a": 1}, "late": 2}
    assert tomllib.loads(dumps(doc)) == doc


@pytest.mark.parametrize("key", ["", "bundle.files", "a b", "é", "ok-key_1", "1", 'q"uote', "back\\slash", "nl\nkey"])
def test_keys_quoted_when_needed(key):
    assert tomllib.loads(dumps({key: 1})) == {key: 1}
    assert tomllib.loads(dumps({"t": {key: 1}})) == {"t": {key: 1}}
    assert tomllib.loads(dumps({"t": Inline({key: 1})})) == {"t": {key: 1}}


def test_bare_keys_stay_bare():
    assert dumps({"abc-1_": 1}).startswith("abc-1_ = 1")


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_non_finite_refused(bad):
    with pytest.raises(ValueError):
        dumps({"x": bad})
    with pytest.raises(ValueError):
        dumps({"x": [bad]})


def test_unsupported_value_refused():
    with pytest.raises(TypeError):
        dumps({"x": object()})


def test_key_order_preserved():
    text = dumps({"z": 1, "a": 2})
    assert text.index("z =") < text.index("a =")


@pytest.mark.parametrize("s", ["", "one line", 'q"""uote', "a\nb", "trailing\n",
                               "ends with '", "\nleading", "cr\r", "tri'''ple"])
def test_multiline_is_always_a_multi_line_string(s):
    out = dumps({"a": Multiline(s)})
    assert out.startswith(f"a = {BASIC}\n") or out.startswith(f"a = {LITERAL}\n")
    assert tomllib.loads(out) == {"a": s}


@pytest.mark.parametrize("s", [
    '{\n "type": "object",\n "x": "a\\\\b"\n}',
    'She said "hi"\n\tand left.',
    "it's\nfine",
    'q"""uote',
    "",
    "two '' quotes\nin the middle",
    "trailing newline\n",
])
def test_a_multi_line_value_without_hazards_is_a_literal_string(s):
    """No escaping: quotes and backslashes appear as written, so a diff shows the text."""
    out = dumps({"a": Multiline(s)})
    assert out == f"a = {LITERAL}\n{s}{LITERAL}\n"
    assert tomllib.loads(out) == {"a": s}
    plain = dumps({"a": s})            # a str with a newline is multi-line too
    assert tomllib.loads(plain) == {"a": s}
    if "\n" in s:
        assert plain == out


@pytest.mark.parametrize("s", [
    "has ''' inside\n",
    "ends with a quote\n'",
    "\nstarts with a newline",
    "carriage\r\nreturn",
    "bell\x07\n",
    "del\x7f\n",
    "nul\x00\n",
    "form\x0cfeed\n",
])
def test_a_multi_line_value_with_a_hazard_stays_a_basic_string(s):
    out = dumps({"a": Multiline(s)})
    assert out.startswith(f"a = {BASIC}\n")
    assert tomllib.loads(out) == {"a": s}


def test_single_line_strings_stay_basic():
    assert dumps({"a": 'say "hi"'}) == 'a = "say \\"hi\\""\n'
    assert dumps({"a": "it's"}) == 'a = "it\'s"\n'


@pytest.mark.parametrize("s", ["\ud800", "line\n\ud800"])
def test_a_lone_surrogate_is_refused_on_either_path(s):
    with pytest.raises(ValueError):
        dumps({"a": Multiline(s)})
