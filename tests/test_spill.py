import json

import pandas as pd
import pytest
from agent_framework._types import Content

from sheath import SheathConfig, Session
from sheath.spill import (
    SpillLimitExceeded,
    looks_like_mcp,
    make_spill_parser,
    normalize_mcp_result,
    spill_tool,
)


def _session(tmp_path, **cfg):
    cfg.setdefault("spill_threshold_bytes", 64)
    return Session.create(SheathConfig(root_dir=tmp_path / "r", **cfg))


def _as_text(parsed) -> str:
    # parse_result returns list[Content]; pull the text out of the first item.
    return parsed[0].text if isinstance(parsed, list) else parsed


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


def test_parser_does_not_double_spill_handle_summary(tmp_path):
    sess = _session(tmp_path)
    parse = make_spill_parser(sess, "passthru")
    already = {"id": "h1", "kind": "json", "path": "handles/h1.json"}
    parse(already)
    assert not sess.handles                              # recognized as a summary; no new handle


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
    from sheath.testing import StubChatClient, text

    class _Client(StubChatClient):
        def _inner_get_response(self, *, messages, stream, options, **kwargs):
            self.sent_tools = list(options.get("tools") or [])
            return super()._inner_get_response(messages=messages, stream=stream,
                                               options=options, **kwargs)

    pct = _pct_tool()
    client = _Client([text("ok")])
    Sheath(SheathConfig(root_dir=tmp_path / "r"), client=client, tools=[pct],
           bundles=("files",)).solve("go")
    names = [getattr(t, "name", "") for t in client.sent_tools]
    assert "tool" not in names
    (sent,) = [t for t in client.sent_tools if getattr(t, "name", "") == "pct"]
    assert sent.description == "Percent of a part in a whole."
    assert sent.parameters() == pct.parameters()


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


def test_normalize_unwraps_json_text_content():
    payload = [{"id": 1}, {"id": 2}]
    assert normalize_mcp_result([Content.from_text(json.dumps(payload))]) == payload


def test_normalize_unwraps_non_json_text_content_to_string():
    assert normalize_mcp_result([Content.from_text("plain log line")]) == "plain log line"


def test_normalize_joins_multiple_text_contents():
    chunks = [Content.from_text("foo"), Content.from_text("bar")]
    assert normalize_mcp_result(chunks) == "foobar"


def test_normalize_preserves_non_text_content_unchanged():
    # An image/data Content has no text -- collapsing would silently drop it.
    blob = [Content.from_data(data=b"\x89PNG", media_type="image/png")]
    assert normalize_mcp_result(blob) is blob


def test_normalize_leaves_non_content_values_unchanged():
    assert normalize_mcp_result({"a": 1}) == {"a": 1}
    assert normalize_mcp_result([1, 2, 3]) == [1, 2, 3]


# --- max_spill_bytes: the upper bound of the spill-over zone -------------------

def test_spill_raises_loudly_when_over_max(tmp_path):
    # An unbounded return from an untrusted tool must fail, not silently fill disk.
    sess = _session(tmp_path, max_spill_bytes=1024)
    parse = make_spill_parser(sess, "greedy_tool")
    with pytest.raises(SpillLimitExceeded) as exc:
        parse({"rows": list(range(5000))})       # well over 1 KB
    assert exc.value.tool_name == "greedy_tool"
    assert exc.value.limit == 1024
    assert exc.value.size > 1024
    assert not sess.handles                       # nothing was written


def test_max_spill_bytes_is_overridable(tmp_path):
    # The same payload that tripped a small cap rides through a generous one.
    sess = _session(tmp_path, max_spill_bytes=10_000_000)
    parse = make_spill_parser(sess, "bulk_tool")
    parse({"rows": list(range(5000))})
    assert sess.handles                           # spilled cleanly, no error


def test_dataframe_over_max_spill_raises(tmp_path):
    sess = _session(tmp_path, max_spill_bytes=256)
    parse = make_spill_parser(sess, "frame_tool")
    big = pd.DataFrame({"a": list(range(10_000)), "b": list(range(10_000))})
    with pytest.raises(SpillLimitExceeded):
        parse(big)
    assert not sess.handles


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
