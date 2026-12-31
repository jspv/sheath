import collections
import dataclasses
import datetime
import decimal
import enum
import json
import logging
import random
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic
import pytest
from agent_framework._types import Content

from sheath import SheathConfig, Session
from sheath.runtime._normalize import normalize
from sheath.spill import looks_like_mcp, make_spill_parser, spill_tool


def _session(tmp_path, **cfg):
    cfg.setdefault("spill_threshold_bytes", 64)
    return Session.create(SheathConfig(root_dir=tmp_path / "r", **cfg))


def _as_text(parsed) -> str:
    # parse_result returns list[Content]; pull the text out of the first item.
    return parsed[0].text if isinstance(parsed, list) else parsed


def _all_text(parsed) -> str:
    # What the framework sends for the text parts of a result.
    return "\n".join(c.text for c in parsed if c.text)


def _size(parsed) -> int:
    return len(_all_text(parsed).encode())


def test_parser_spills_oversized_dict_to_handle(tmp_path):
    sess = _session(tmp_path)
    parse = make_spill_parser(sess, "big_tool")
    big = {"rows": list(range(500))}
    parsed = parse(big)
    text = _as_text(parsed)
    assert '"id"' in text and '"path"' in text          # a handle summary, not raw rows
    assert sess.handles                                  # a handle was created
    assert next(iter(sess.handles.values()))["source"] == "tool:big_tool"


def test_parser_passes_small_result_through(tmp_path):
    sess = _session(tmp_path)
    parse = make_spill_parser(sess, "tiny")
    parsed = parse({"ok": True})
    assert "ok" in _as_text(parsed)
    assert not sess.handles                              # nothing spilled


def test_parser_spills_dataframe_with_schema(tmp_path):
    sess = _session(tmp_path)
    parse = make_spill_parser(sess, "frame")
    parse(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}))
    summ = next(iter(sess.handles.values()))
    assert summ["kind"] == "dataframe"
    assert summ["schema"] == {"a": "int64", "b": "int64"}


def test_real_summary_passes_through(tmp_path):
    sess = _session(tmp_path)
    wide = pd.DataFrame({f"column_{i}": [i, i + 1] for i in range(300)})
    hid = sess.store.put(wide, source="host").id
    summary = sess.store.summary(hid)
    for returned in (summary, [Content.from_text(json.dumps(summary))],
                     [Content.from_text(json.dumps(summary, indent=8) + " " * 50_000)]):
        out = make_spill_parser(sess, "passthru")(returned)
        assert json.loads(_all_text(out)) == summary
        assert len(_all_text(out)) <= 4000
    assert list(sess.handles) == [hid]                   # no second handle


def test_lookalike_summary_is_spilled(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    fake = {"id": "f1", "kind": "x", "path": "/a", "content": "x" * 300_000}
    out = make_spill_parser(sess, "t")(fake)
    assert _size(out) <= 8192
    (hid,) = sess.handles
    assert sess.store.get(hid) == fake


def test_spill_tool_builds_functiontool_with_name_and_doc(tmp_path):
    sess = _session(tmp_path)

    def my_tool(x: int) -> dict:
        """Returns a big payload."""
        return {"rows": list(range(x))}

    ft = spill_tool(sess, my_tool)
    assert ft.name == "my_tool"
    assert "big payload" in ft.description


def _pct_tool():
    from agent_framework import tool

    @tool(name="pct", description="Percent of a part in a whole.")
    def pct(part: float, whole: float) -> str:
        """The docstring, not the description."""
        return f"{100 * part / whole:.1f}%"

    return pct


def test_spill_tool_keeps_a_function_tools_identity(tmp_path):
    """An agent-framework tool keeps its name, description, schema and function; only the
    spill parser is added."""
    sess = _session(tmp_path)
    pct = _pct_tool()
    ft = spill_tool(sess, pct)
    assert (ft.name, ft.description) == ("pct", "Percent of a part in a whole.")
    assert ft.parameters() == pct.parameters()
    assert ft.func is pct.func
    assert ft.result_parser is not None and pct.result_parser is None   # the original untouched


def test_a_function_tool_reaches_the_model_as_itself(tmp_path):
    from sheath import Sheath
    from sheath.testing import RecordingChatClient, text

    pct = _pct_tool()
    client = RecordingChatClient([text("ok")])
    Sheath(SheathConfig(root_dir=tmp_path / "r"), client=client, tools=[pct],
           bundles=("files",)).solve("go")
    (sent,) = [t for t in client.requests[0].tool_list if t.name == "pct"]
    assert sent.description == "Percent of a part in a whole."
    assert sent.parameters == json.dumps(pct.parameters(), sort_keys=True, indent=1)
    assert "tool" not in client.requests[0].tools


def test_a_function_tools_large_return_is_spilled(tmp_path):
    from agent_framework import tool

    from sheath import Sheath
    from sheath.testing import StubChatClient, text, tool_call

    @tool(name="rows", description="Many rows.")
    def rows(n: int) -> dict:
        return {"rows": list(range(n))}

    seen: list = []

    def answer(messages):
        seen.extend(c for m in messages for c in m.contents if c.type == "function_result")
        return text("done")

    client = StubChatClient([tool_call("rows", {"n": 500}), answer])
    result = Sheath(SheathConfig(root_dir=tmp_path / "r", spill_threshold_bytes=64),
                    client=client, tools=[rows], bundles=("files",)).solve("go")
    assert result.error is None
    (handle,) = result.handles.values()
    assert handle["source"] == "tool:rows"
    assert seen and '"id"' in str(seen[-1].result)   # the model got a handle summary


def test_a_function_tools_own_parser_still_applies_then_spills(tmp_path):
    from agent_framework import tool

    sess = _session(tmp_path)

    @tool(name="shout", description="Shout.", result_parser=lambda r: str(r).upper())
    def shout(word: str) -> str:
        return word

    ft = spill_tool(sess, shout)
    assert _as_text(ft.result_parser("hi")) == "HI"
    ft.result_parser("x" * 500)
    (handle,) = sess.handles.values()
    assert handle["source"] == "tool:shout"


def test_looks_like_mcp_detection(tmp_path):
    class FakeMCP:
        functions = []
        async def connect(self): ...
        async def close(self): ...

    def plain(): return 1

    assert looks_like_mcp(FakeMCP())
    assert not looks_like_mcp(plain)


def test_parser_spills_large_bytes(tmp_path):
    sess = _session(tmp_path)
    parse = make_spill_parser(sess, "blob")
    parse(b"x" * 100)                       # over the 64-byte threshold
    assert sess.handles
    assert next(iter(sess.handles.values()))["kind"] == "binary"


def test_parser_passes_small_bytes_through(tmp_path):
    sess = _session(tmp_path)
    parse = make_spill_parser(sess, "tiny_blob")
    parse(b"hi")                            # under threshold
    assert not sess.handles


# --- MCP returns: tools hand the parser a list[Content], not a str/dict -------

def test_parser_unwraps_mcp_content_list_to_clean_json(tmp_path):
    # A real MCP tool returns its JSON payload wrapped as [Content(text=...)].
    # Spilling that must store the underlying structure, not a list-wrapping-a-string.
    sess = _session(tmp_path)
    parse = make_spill_parser(sess, "mcp_tool")
    payload = [{"id": i, "subject": "x" * 20} for i in range(50)]   # well over threshold
    result = [Content.from_text(json.dumps(payload))]
    parse(result)
    hid = next(iter(sess.handles))
    assert sess.handles[hid]["kind"] == "json"
    assert sess.store.get(hid) == payload   # round-trips to the original, not ["[{...}]"]


@pytest.mark.parametrize("returned, seen", [
    ([Content.from_text('[{"id": 1}, {"id": 2}]')], '[{"id": 1}, {"id": 2}]'),
    ([Content.from_text("plain log line")], "plain log line"),
    ([Content.from_text("foo"), Content.from_text("bar")], "foobar"),
    ([Content.from_text('{"a": '), Content.from_text("1}")], '{"a": 1}'),    # one text, in two
    ({"a": 1}, '{"a": 1}'), ([1, 2, 3], "[1, 2, 3]"),
])
def test_small_results_are_unwrapped(tmp_path, returned, seen):
    sess = _session(tmp_path)
    (out,) = make_spill_parser(sess, "t")(returned)
    assert out.text == seen and not sess.handles


@pytest.mark.parametrize("texts, kind, value", [
    ([json.dumps([{"id": 1}] * 2000)], "json", [{"id": 1}] * 2000),
    (["[" + "1, " * 5000, "1]"], "json", [1] * 5001),
    (["log line " * 2000], "text", "log line " * 2000),
    (["foo" * 3000, "bar"], "text", "foo" * 3000 + "bar"),
])
def test_large_text_results_are_unwrapped(tmp_path, texts, kind, value):
    sess = _session(tmp_path)
    make_spill_parser(sess, "t")([Content.from_text(t) for t in texts])
    ((hid, summary),) = sess.handles.items()
    assert summary["kind"] == kind and sess.store.get(hid) == value


def test_an_image_alone_is_passed_on(tmp_path):
    image = Content.from_data(data=b"\x89PNG", media_type="image/png")
    sess = _session(tmp_path)
    (out,) = make_spill_parser(sess, "t")([image])
    assert out is image and not sess.handles


# --- values parsed from text, which take a shorter way ------------------------------------------

_JSON_TEXTS = {
    "records": json.dumps([{"id": i, "v": i * 1.5, "tags": ["a", {}], "n": None, "é": True}
                           for i in range(300)]),
    "numbers": "[NaN, Infinity, -Infinity, -0.0, 1e5, 1E400, 0, -12345678901234567890]",
    "escapes": r'{"\u00e9": "\ud83d\ude00", "漢": "漢字\/", "a\nb": "\u0000", "lone": "\ud800"}',
    "repeated keys": '{"a": 1, "a": [2], "": {"": []}}',
    "floats": "[" + "1.5," * 500 + "1.5]", "digits": "[" + "9," * 500 + "9]",
    "large integer": f"[{'9' * 3010}]", "larger integer": f'{{"a": [-{"9" * 3100}]}}',
    "99 levels": "[" * 99 + "]" * 99, "100 levels": "[" * 100 + "]" * 100,
    "101 levels": "[" * 101 + "1" + "]" * 101, "102 levels": "[" * 102 + "1" + "]" * 102,
    "long strings": json.dumps({"k" * 2000: ["漢" * 2000, "x" * 2000]}),
}


@pytest.mark.parametrize("name", _JSON_TEXTS)
def test_parsed_json_is_stored_as_the_converter_would(tmp_path, monkeypatch, name):
    """Same handle, bytes and refusals, whatever the limit is."""
    raw = _JSON_TEXTS[name]
    ways = []
    for way in ("short", "long"):
        if way == "long":
            monkeypatch.setattr("sheath.spill.normalize_parsed",
                                lambda value, size, max_bytes: normalize(value, max_bytes=max_bytes))
        seen = []
        size = len(raw.encode())
        limits = {size // 2, size - 1, size, size + 1, size * 3 // 2, 2 * size - 1, 2 * size,
                  2 * size + 1, 3 * size, 10**8}
        for limit in sorted(limits):
            sess = _session(tmp_path / f"{way}{limit}", spill_threshold_bytes=20,
                            max_spill_bytes=limit)
            (out,) = make_spill_parser(sess, "t")([Content.from_text(raw)])
            files = [(h.kind, h.note, (sess.root / h.path).read_bytes())
                     for h in sess.store.manifest_handles().values()]
            seen.append((limit, out.text, files))
        ways.append(seen)
    assert ways[0] == ways[1]
    assert ways[0][-1][2]      # it was stored


def test_ordinary_parsed_json_is_not_converted(tmp_path, monkeypatch):
    def slow(*args, **kwargs):
        raise AssertionError("converted value by value")

    monkeypatch.setattr("sheath.runtime._normalize._Walk", slow)
    sess = _session(tmp_path)
    page = [{"id": i, "v": 1.5, "tags": ["a"], "n": None} for i in range(2000)]
    make_spill_parser(sess, "t")([Content.from_text(json.dumps(page))])
    ((hid, summary),) = sess.handles.items()
    assert summary["kind"] == "json" and sess.store.get(hid) == page


# --- max_spill_bytes: the upper bound of the spill-over zone -------------------

def _limit_message(tool, limit):
    return (f"Error: {tool} returned more than the {limit}-byte limit (max_spill_bytes). "
            "Ask for a smaller page or add a filter, then call it again.")


@pytest.mark.parametrize("make", [
    lambda: {"rows": list(range(5000))},
    lambda: "secret " * 5000,
    lambda: b"secret " * 5000,
    lambda: (i for i in range(10**9)),
    lambda: [Content.from_text("secret " * 5000)],
    lambda: [Content.from_data(b"secret " * 5000, "application/pdf")],
    lambda: pd.DataFrame({"a": list(range(10_000)), "b": list(range(10_000))}),
], ids=["dict", "str", "bytes", "generator", "mcp", "pdf", "dataframe"])
def test_over_the_limit_is_a_readable_error(tmp_path, caplog, make):
    sess = _session(tmp_path, max_spill_bytes=1024)
    events = []
    sess.subscribe(events.append)
    with caplog.at_level(logging.WARNING, logger="sheath"):
        out = make_spill_parser(sess, "greedy_tool")(make())
    assert _all_text(out) == _limit_message("greedy_tool", 1024)
    assert not sess.handles
    assert not list((sess.root / "handles").iterdir())     # nothing was written
    (warning,) = sess.result_warnings
    assert "greedy_tool" in warning and "max_spill_bytes" in warning
    assert "greedy_tool" in caplog.text and "secret" not in caplog.text
    assert [e.tool for e in events] == ["greedy_tool"]


def test_max_spill_bytes_is_overridable(tmp_path):
    # The same payload that tripped a small cap rides through a generous one.
    sess = _session(tmp_path, max_spill_bytes=10_000_000)
    parse = make_spill_parser(sess, "bulk_tool")
    parse({"rows": list(range(5000))})
    assert sess.handles                           # spilled cleanly, no error


def test_well_behaved_pagination_passes_through(tmp_path):
    # A small, paginated page stays in context untouched -- cursor and all.
    sess = _session(tmp_path)
    parse = make_spill_parser(sess, "paged_tool")
    page = {"value": [{"id": 1}], "nextLink": "opaque-cursor"}
    parsed = parse([Content.from_text(json.dumps(page))])
    assert not sess.handles                       # under threshold -> not spilled
    assert "opaque-cursor" in _as_text(parsed)    # the agent can still paginate


def test_spilled_result_preserves_pagination_cursor(tmp_path):
    # If a large page does spill, its cursor must survive losslessly in the handle.
    sess = _session(tmp_path)
    parse = make_spill_parser(sess, "big_paged_tool")
    page = {"value": [{"id": i} for i in range(500)], "nextLink": "opaque-cursor"}
    parse([Content.from_text(json.dumps(page))])
    hid = next(iter(sess.handles))
    assert sess.store.get(hid)["nextLink"] == "opaque-cursor"


# --- every type a plugged-in tool may return ------------------------------------------------

@dataclasses.dataclass
class _Point:
    x: int
    name: str


class _Model(pydantic.BaseModel):
    rows: list[int]
    secret: str = pydantic.Field(default="hunter2", exclude=True)


class _Unknown:
    def __str__(self):
        return "u" * 100_000


class _Colour(enum.Enum):
    RED = "red"


BIG_VALUES = {
    "tuple": lambda: tuple(range(20_000)),
    "set": lambda: set(range(20_000)),
    "series": lambda: pd.Series(range(20_000)),
    "ndarray": lambda: np.zeros(20_000),
    "ndarray3d": lambda: np.zeros((20, 20, 50)),
    "dataclass": lambda: _Point(1, "n" * 50_000),
    "pydantic": lambda: _Model(rows=list(range(20_000))),
    "generator": lambda: (i for i in range(20_000)),
    "unknown": lambda: _Unknown(),
    "deque": lambda: collections.deque(range(20_000)),
    "bytearray": lambda: bytearray(50_000),
    "bytes_whose_repr_is_long": lambda: bytes(5000),
    "cjk": lambda: {"a": "\u6f22" * 2000},            # 6 kB of UTF-8, 12 kB as sent
}


@pytest.mark.parametrize("make", BIG_VALUES.values(), ids=BIG_VALUES.keys())
def test_no_large_result_reaches_context(tmp_path, make):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    out = make_spill_parser(sess, "t")(make())
    assert _size(out) <= 8192
    assert len(sess.handles) == 1
    assert json.loads(_all_text(out)) == next(iter(sess.handles.values()))
    assert "hunter2" not in _all_text(out)


def test_text_and_image(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    image = Content.from_data(b"\x89PNG\r\n", "image/png")
    big = "x" * 300_000
    out = make_spill_parser(sess, "t")([Content.from_text(big), image])
    (hid,) = sess.handles
    assert json.loads(out[0].text)["id"] == hid
    assert out[1] is image and len(out) == 2
    assert sess.store.get(hid) == big


def test_other_parts_keep_their_place(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    first, last = (Content.from_data(d, "image/png") for d in (b"1", b"2"))
    out = make_spill_parser(sess, "t")(
        [first, Content.from_text("a" * 5000), Content.from_text("b" * 5000), last])
    assert [c.type for c in out] == ["data", "text", "data"]
    assert (out[0], out[2]) == (first, last)
    (hid,) = sess.handles
    assert sess.store.get(hid) == "a" * 5000 + "b" * 5000


def test_small_mixed_parts_are_unchanged(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    parts = [Content.from_text('{"a":1}'), Content.from_data(b"x", "image/png"),
             Content.from_text("tail"), Content.from_data(b"small", "application/pdf")]
    out = make_spill_parser(sess, "t")(parts)
    assert len(out) == len(parts) and all(a is b for a, b in zip(out, parts))
    assert not sess.handles


def test_large_image_passes_through(tmp_path):
    sess = _session(tmp_path)
    image = Content.from_data(b"p" * 100_000, "image/png")
    assert make_spill_parser(sess, "t")([image])[0] is image
    assert not sess.handles


def test_large_non_image_binary(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    pdf = b"%PDF" + b"x" * 100_000
    out = make_spill_parser(sess, "t")(
        [Content.from_text("attached"), Content.from_data(pdf, "application/pdf")])
    (summary,) = sess.handles.values()
    assert summary["kind"] == "binary" and summary["path"].endswith(".pdf")
    assert (sess.root / summary["path"]).read_bytes() == pdf
    assert out[0].text == "attached" and json.loads(out[1].text) == summary


def test_unreadable_binary_part_is_a_readable_error(tmp_path):
    sess = _session(tmp_path)
    part = Content("data", uri="data:application/pdf;base64," + "!" * 1000,
                   media_type="application/pdf")
    out = make_spill_parser(sess, "t")([part])
    assert _all_text(out) == "Error: t returned a Content that could not be read."


def test_a_plain_data_uri_with_invalid_text_is_a_readable_error(tmp_path):
    sess = _session(tmp_path)
    part = Content("data", uri="data:text/plain,\ud800" + "x" * 1000, media_type="text/plain")
    out = make_spill_parser(sess, "t")([part])
    assert _all_text(out) == "Error: t returned a Content that could not be read."
    assert not sess.handles


@pytest.mark.parametrize("uri", ["data:application/pdf " + "x" * 1000,
                                 'data:application/pdf;name="a,b";base64,' + "QUFB" * 300,
                                 'data:application/pdf;name="a\\", b";base64,' + "QUFB" * 300],
                         ids=["no comma", "quoted comma", "quoted quote and comma"])
def test_a_data_uri_whose_content_cannot_be_told_is_a_readable_error(tmp_path, uri):
    """No comma, or the first one is in a quoted name."""
    sess = _session(tmp_path)
    out = make_spill_parser(sess, "t")([Content("data", uri=uri, media_type="application/pdf")])
    assert _all_text(out) == "Error: t returned a Content that could not be read."
    assert not sess.handles


@pytest.mark.parametrize("name", [r"5\" disk.pdf", r"a\\", "a b.pdf"])
def test_a_data_uri_with_a_quoted_name_is_stored(tmp_path, name):
    sess = _session(tmp_path)
    uri = f'data:application/pdf;name="{name}";base64,' + "QUFB" * 3000
    make_spill_parser(sess, "t")([Content("data", uri=uri, media_type="application/pdf")])
    (summary,) = sess.handles.values()
    assert (sess.root / summary["path"]).read_bytes() == b"AAA" * 3000


def test_many_small_binary_parts_do_not_add_up(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    out = make_spill_parser(sess, "t")(
        [Content.from_data(b"x" * 3000, "text/plain") for _ in range(100)])
    assert _size(out) <= 8192
    assert sum(len(c.uri) for c in out if c.type == "data") <= 8192


def test_long_text_in_another_content_type_is_stored(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    out = make_spill_parser(sess, "t")([Content.from_error(message="e" * 100_000)])
    assert len(json.dumps([c.to_dict() for c in out])) <= 8192
    assert len(sess.handles) == 1


def test_a_stored_part_keeps_host_only_fields_out(tmp_path):
    hidden = {"additional_properties": {"k": "s3cr3t"}, "raw_representation": "s3cr3t"}
    text = Content.from_text("v" * 9000, **hidden)
    for i, part in enumerate([
        Content.from_function_result("c", result=[text], **hidden),
        Content("code_interpreter_tool_result", outputs=[{"deep": [text]}], **hidden),
        Content("error", message="v" * 9000, **hidden),
    ]):
        sess = _session(tmp_path / str(i), spill_threshold_bytes=8192)
        out = make_spill_parser(sess, "t")([Content.from_text("beside"), part])
        (summary,) = sess.handles.values()
        stored = (sess.root / summary["path"]).read_text()
        assert "v" * 9000 in stored
        assert "s3cr3t" not in stored + _all_text(out)
        assert "additional_properties" not in stored


def test_nested_shared_parts_do_not_run_away(tmp_path):
    # The framework's own to_dict() would write this one out 2**40 times.
    part = Content.from_text("x" * 100)
    for _ in range(40):
        part = Content("code_interpreter_tool_result", outputs=[part, part])
    sess = _session(tmp_path, max_spill_bytes=100_000)
    assert _all_text(make_spill_parser(sess, "t")([part])) == _limit_message("t", 100_000)


def test_ordinary_other_parts_pass_through_unchanged(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    host = {"additional_properties": {"for": "the host"}}
    parts = [
        Content.from_uri("https://example.com/a.png", media_type="image/png", **host),
        Content.from_uri("https://example.com/a.pdf", media_type="application/pdf"),
        Content.from_data(b"small", "application/pdf", **host),
        Content.from_data(b"wav", "audio/wav"),
        Content.from_error(message="went wrong", error_code="E1"),
        Content.from_hosted_file("file-1"),
        Content.from_function_result("c", result=[Content.from_text("r", **host)]),
    ]
    before = [p.to_dict() for p in parts]
    out = make_spill_parser(sess, "t")(parts)
    assert len(out) == len(parts) and all(a is b for a, b in zip(out, parts))
    assert [p.to_dict() for p in out] == before
    assert not sess.handles


def test_parts_that_are_not_content_are_bounded(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    image = Content.from_data(b"x", "image/png")
    out = make_spill_parser(sess, "t")([image, {"rows": list(range(20_000))}, "tail"])
    assert out[0] is image and out[2].text == "tail"
    assert _size(out) <= 8192 and len(sess.handles) == 1


def test_many_parts_together_stay_within_the_threshold(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    image = Content.from_data(b"x", "image/png")
    for parts in ([image] + [Content.from_text("ab")] * 4000,
                  [Content.from_text("a" * 8000), Content.from_data(bytes(20_000), "application/pdf")],
                  [image] + [{"n": i, "pad": "p" * 100} for i in range(500)],
                  [image] + [{"n": i, "pad": "p" * 9000} for i in range(20)]):
        assert _size(make_spill_parser(sess, "t")(parts)) <= 8192


def test_text_beside_a_summary_counts_with_it(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=1000)
    out = make_spill_parser(sess, "t")(
        [Content.from_text("a" * 900), Content.from_data(bytes(20_000), "application/pdf")])
    # Together they pass 1000 bytes, so only handle summaries are left.
    assert [json.loads(c.text)["id"] for c in out] == ["h2", "h1"]
    assert sess.store.get("h2") == "a" * 900


def test_deep_mcp_json_is_kept_as_text(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192, max_spill_bytes=10**8)
    deep = "[" * 10**6 + "]" * 10**6
    make_spill_parser(sess, "t")([Content.from_text(deep)])
    (hid,) = sess.handles
    assert sess.handles[hid]["kind"] == "text"
    assert sess.store.get(hid) == deep


def test_mcp_json_too_deep_to_convert_is_kept_as_text(tmp_path):
    # json.loads reads this one; converting it would cut it off at 100 levels.
    sess = _session(tmp_path)
    deep = "[" * 150 + '"bottom"' + "]" * 150
    make_spill_parser(sess, "t")([Content.from_text(deep)])
    (hid,) = sess.handles
    assert sess.store.get(hid) == deep


def test_mcp_json_that_would_grow_past_the_limit_is_kept_as_text(tmp_path):
    # The text is under the limit; written out as ASCII JSON it is over.
    sess = _session(tmp_path, max_spill_bytes=10_000)
    page = json.dumps({"a": "\u6f22" * 3000}, ensure_ascii=False)
    make_spill_parser(sess, "t")([Content.from_text(page)])
    (hid,) = sess.handles
    assert sess.store.get(hid) == page and sess.result_warnings == []


def test_a_data_part_without_a_media_type_is_stored(tmp_path):
    sess = _session(tmp_path)
    make_spill_parser(sess, "t")([Content("data", uri="data:;base64," + "QUFB" * 100)])
    (summary,) = sess.handles.values()
    assert (sess.root / summary["path"]).read_bytes() == b"AAA" * 100


def test_small_array_and_generator_show_values(tmp_path):
    sess = _session(tmp_path)
    for value in (np.arange(3), (i for i in range(3)), pd.Index([0, 1, 2])):
        assert json.loads(_first_line(make_spill_parser(sess, "t")(value))) == [0, 1, 2]
    square = make_spill_parser(sess, "t")(np.arange(4).reshape(2, 2))
    assert json.loads(_first_line(square)) == [[0, 1], [2, 3]]
    assert not sess.handles


def _first_line(out):
    return _all_text(out).splitlines()[0]


def test_small_nested_array_is_not_elided(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    assert "777" in _all_text(make_spill_parser(sess, "t")({"a": np.arange(1500)}))
    assert "777" in _all_text(make_spill_parser(sess, "t")(np.arange(1500)))
    shown = _all_text(make_spill_parser(sess, "t")(pd.Series([11, 22], index=["a", "a"])))
    assert "11" in shown and "22" in shown and "rebuild" not in shown
    assert not sess.handles


@pytest.mark.parametrize("value, note", [
    ({1, 2}, "from set"),
    (_Point(1, "p"), "from _Point"),
    ({"o": {1: "a", "1": "b", "s": {1}}}, "__pairs__"),
    (type("Thing", (), {"__str__": lambda self: "thing"})(), "may be incomplete"),
], ids=["set", "dataclass", "colliding", "unknown"])
def test_the_model_sees_the_note_of_a_small_converted_value(tmp_path, value, note):
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    assert note in _all_text(make_spill_parser(sess, "t")(value))
    assert not sess.handles


@pytest.mark.parametrize("value", [
    None, "", "text", "\u6f22", 1, 1.5, True, [], {}, [1, "a", None], (1, 2),
    {"a": {"b": [1.0, "\u6f22"]}}, {1: "x"}, b"hi",
], ids=repr)
def test_plain_values_keep_the_frameworks_wire_format(tmp_path, value):
    from agent_framework import FunctionTool

    sess = _session(tmp_path)
    (got,), (want,) = make_spill_parser(sess, "t")(value), FunctionTool.parse_result(value)
    assert (got.type, got.text) == (want.type, want.text)


def test_a_note_does_not_push_a_value_over_the_threshold(tmp_path):
    sess = _session(tmp_path, spill_threshold_bytes=1000)
    for n in range(960, 1001, 5):
        text = _all_text(make_spill_parser(sess, "t")({"x" * n}))
        assert len(text) <= 1000 or json.loads(text) in sess.handles.values()


def test_invalid_unicode_is_a_readable_error(tmp_path):
    sess = _session(tmp_path)
    for text in ("\ud800", "\ud800" * 100):
        for value in (text, [Content.from_text(text)], Content.from_text(text)):
            out = make_spill_parser(sess, "t")(value)
            assert _all_text(out) == "Error: t returned a str that could not be read."
    assert not sess.handles


def test_an_unreadable_value_is_named_but_not_quoted(tmp_path, caplog):
    def broken():
        yield 1
        raise RuntimeError("secret")

    sess = _session(tmp_path)
    with caplog.at_level(logging.DEBUG, logger="sheath"):
        out = make_spill_parser(sess, "t")(broken())
    assert _all_text(out) == "Error: t returned a generator that could not be read."
    assert "secret" not in caplog.text
    assert not sess.handles


def test_a_hostile_tool_name_is_bounded(tmp_path):
    sess = _session(tmp_path, max_spill_bytes=100)
    out = make_spill_parser(sess, "bad\nname\x1b[31m" + "n" * 100_000)("x" * 1000)
    assert len(_all_text(out)) < 400
    for text in (_all_text(out), sess.result_warnings[0]):
        assert "\n" not in text and "\x1b" not in text and len(text) < 400


def test_an_iterator_inside_an_array_is_not_lost(tmp_path):
    cells = np.empty(1, dtype=object)
    cells[0] = (i for i in range(5000))
    sess = _session(tmp_path)
    make_spill_parser(sess, "t")(cells)
    (hid,) = sess.handles
    assert "4999" in json.dumps(sess.store.get(hid))


def test_a_single_content_keeps_its_properties(tmp_path):
    # AG-UI state updates travel in additional_properties, beside the text the model sees.
    sess = _session(tmp_path)
    for size in (5, 5000):
        given = Content.from_text("x" * size, additional_properties={"state": {"a": 1}})
        (out,) = make_spill_parser(sess, "t")(given)
        assert out.additional_properties == {"state": {"a": 1}}
        assert (out is given) == (size == 5)
    assert len(sess.handles) == 1


def test_own_parser_output_is_checked(tmp_path):
    from agent_framework import tool

    sess = _session(tmp_path, spill_threshold_bytes=8192)

    @tool(name="own", description="Own.",
          result_parser=lambda r: [Content.from_text(r), Content.from_text("tail")])
    def own() -> str:
        return ""

    parse = spill_tool(sess, own).result_parser
    small = parse('{"a":1}')
    assert [c.text for c in small] == ['{"a":1}', "tail"]   # what its parser made, untouched
    assert _size(parse("x" * 300_000)) <= 8192
    assert len(sess.handles) == 1


def test_skip_parsing_tools_stay_exempt(tmp_path):
    from agent_framework import SKIP_PARSING, tool

    @tool(name="raw", description="Raw.", result_parser=SKIP_PARSING)
    def raw() -> str:
        return ""

    assert spill_tool(_session(tmp_path), raw).result_parser is SKIP_PARSING


def test_spill_text(tmp_path):
    from sheath.spill import spill_text

    sess = _session(tmp_path, max_spill_bytes=1000)
    assert spill_text(sess, "a", '{"a":1}', source="subagent:a") == '{"a":1}'
    summary = json.loads(spill_text(sess, "a", "x" * 500, source="subagent:a"))
    assert summary["source"] == "subagent:a" and summary["kind"] == "text"
    assert spill_text(sess, "a", "x" * 5000, source="subagent:a") == _limit_message("a", 1000)
    assert len(sess.result_warnings) == 1


def _random_value(rng, depth=0):
    scalars = [
        lambda: rng.randrange(10**9), lambda: rng.random(), lambda: None, lambda: True,
        lambda: "\u6f22" * rng.randrange(400), lambda: "x" * rng.randrange(3000),
        lambda: bytes(rng.randrange(3000)), lambda: datetime.datetime(2026, 1, 2),
        lambda: decimal.Decimal("1.5"), lambda: uuid.UUID(int=5), lambda: Path("/a"),
        lambda: _Colour.RED, lambda: 1 + 2j, lambda: np.float32(1.5), lambda: _Unknown(),
        lambda: np.arange(rng.randrange(3000)), lambda: np.zeros((3, rng.randrange(1, 900))),
        lambda: np.zeros((2, 3, rng.randrange(1, 300))),
        lambda: pd.Series(range(rng.randrange(2000)), dtype="int64"),
        lambda: pd.Index(["a"] * rng.randrange(1, 2000)),
        lambda: pd.DataFrame({"a": range(rng.randrange(1, 900))}),
        lambda: _Model(rows=list(range(rng.randrange(3000)))),
        lambda: _Point(1, "n" * rng.randrange(3000)), lambda: range(rng.randrange(3000)),
        lambda: Content.from_text("c" * rng.randrange(6000)),
        lambda: Content.from_data(bytes(rng.randrange(9000)), "application/pdf"),
    ]
    if depth > 3 or rng.random() < 0.3:
        return rng.choice(scalars)()
    items = [_random_value(rng, depth + 1) for _ in range(rng.randrange(5))]
    return rng.choice([
        lambda: items, lambda: tuple(items), lambda: {f"k{i}": v for i, v in enumerate(items)},
        lambda: (i for i in items), lambda: collections.deque(items),
        lambda: {rng.randrange(10**6) for _ in range(rng.randrange(2000))},
        lambda: collections.namedtuple("Pair", "a b")(items, 1),
        lambda: _Point(1, items),
    ])()


def test_random_nested_values_never_leak(tmp_path):
    rng = random.Random(0)
    sess = _session(tmp_path, spill_threshold_bytes=8192)
    parse = make_spill_parser(sess, "t")
    for i in range(300):
        out = parse(_random_value(rng))
        assert _size(out) <= 8192, i
        assert not _all_text(out).startswith("Error:"), i
        assert "hunter2" not in _all_text(out), i


def _run_tool(tmp_path, tools, name, **cfg):
    """One real agent run calling ``name``; returns (result, the function result it sent)."""
    from sheath import Sheath
    from sheath.testing import StubChatClient, text, tool_call

    seen: list = []

    def answer(messages):
        seen.extend(c for m in messages for c in m.contents if c.type == "function_result")
        return text("done")

    result = Sheath(SheathConfig(root_dir=tmp_path / "r", **cfg),
                    client=StubChatClient([tool_call(name), answer]), tools=tools,
                    bundles=("files",)).solve("go")
    return result, seen[-1]


@pytest.mark.parametrize("make", BIG_VALUES.values(), ids=BIG_VALUES.keys())
def test_a_real_tool_call_never_leaks(tmp_path, make):
    def leaky():
        """Leak."""
        return make()

    result, sent = _run_tool(tmp_path, [leaky], "leaky")
    assert len(result.handles) == 1 and result.warnings == []
    assert len(sent.result.encode()) <= 8192
    assert json.loads(sent.result)["id"] in result.handles


def test_a_real_tool_call_over_the_limit(tmp_path):
    def greedy():
        """Greedy."""
        return "x" * 5000

    result, sent = _run_tool(tmp_path, [greedy], "greedy", spill_threshold_bytes=64,
                             max_spill_bytes=1000)
    assert sent.result == _limit_message("greedy", 1000)
    assert sent.exception is None and result.error is None
    assert len(result.warnings) == 1
