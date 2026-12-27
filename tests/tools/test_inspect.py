import pandas as pd
import pytest

from sheath import SheathConfig, Session
from sheath.tools.inspect import inspect_handle


def _session(tmp_path):
    return Session.create(SheathConfig(root_dir=tmp_path / "r"))


def test_inspect_text_handle_returns_more_preview(tmp_path):
    sess = _session(tmp_path)
    h = sess.store.put("line\n" * 100, source="s")
    out = inspect_handle(sess, h.id, rows=10)
    assert out["kind"] == "text"
    assert out["preview"].count("line") == 10  # cut to the requested number of lines


def test_inspect_shows_more_columns(tmp_path):
    sess = _session(tmp_path)
    h = sess.store.put(pd.DataFrame({f"{i:03d}{'c' * 125}": [1] for i in range(200)}),
                       source="s")
    out = inspect_handle(sess, h.id)
    assert len(out["schema"]) > len(h.summary()["schema"])


def test_inspect_dataframe_returns_head_rows(tmp_path):
    sess = _session(tmp_path)
    h = sess.store.put(pd.DataFrame({"a": range(50)}), source="s")
    out = inspect_handle(sess, h.id, rows=7)
    assert out["kind"] == "dataframe"
    assert out["n_rows"] == 50
    assert len(out["head"]) == 7


def test_inspect_dataframe_with_stats(tmp_path):
    sess = _session(tmp_path)
    h = sess.store.put(pd.DataFrame({"a": [1, 2, 3, 4]}), source="s")
    out = inspect_handle(sess, h.id, stats=True)
    assert set(out["stats"]["a"]) == {"min", "max", "null_count"}
    assert out["stats"]["a"]["max"] == 4


def test_inspect_unknown_handle_raises(tmp_path):
    sess = _session(tmp_path)
    with pytest.raises(KeyError):
        inspect_handle(sess, "nope")


def test_inspect_text_preview_is_capped_for_one_huge_line(tmp_path):
    sess = _session(tmp_path)
    h = sess.store.put("B" * 3_000_000, source="s")
    out = inspect_handle(sess, h.id, rows=10**9)
    assert len(out["preview"]) <= 20_000


def test_inspect_rows_are_clamped(tmp_path):
    sess = _session(tmp_path)
    h = sess.store.put(pd.DataFrame({"a": range(1000)}), source="s")
    assert len(inspect_handle(sess, h.id, rows=10**9)["head"]) == 100
    assert len(inspect_handle(sess, h.id, rows=-5)["head"]) == 1


def test_inspect_head_is_capped_by_size(tmp_path):
    import json
    sess = _session(tmp_path)
    h = sess.store.put(pd.DataFrame({"a": ["v" * 5000] * 100}), source="s")
    out = inspect_handle(sess, h.id, rows=100)
    assert len(json.dumps(out["head"])) <= 20_000 and len(out["head"]) >= 1
    assert out["head_truncated"] is True


def test_inspect_never_materializes_the_dataframe(tmp_path, monkeypatch):
    sess = _session(tmp_path)
    h = sess.store.put(pd.DataFrame({"a": [3, 1, None], "s": ["x", "z", "y"]}), source="s")

    def boom(*a, **k):
        raise AssertionError("the parent must not load a dataframe handle")

    monkeypatch.setattr(pd, "read_parquet", boom)
    out = inspect_handle(sess, h.id, rows=2, stats=True)
    assert len(out["head"]) == 2
    assert out["stats"]["a"] == {"min": 1.0, "max": 3.0, "null_count": 1}
    assert out["stats"]["s"] == {"min": "x", "max": "z", "null_count": 0}


def test_inspect_json_preview_is_bounded_raw_text(tmp_path):
    sess = _session(tmp_path)
    h = sess.store.put({"k": ["v"] * 100_000}, source="s")
    out = inspect_handle(sess, h.id)
    assert out["preview"].startswith('{"k": ["v", "v"') and len(out["preview"]) <= 20_000


def test_inspect_checks_the_digest(tmp_path):
    from sheath.handles import HandleTamperedError
    sess = _session(tmp_path)
    h = sess.store.put("abc", source="s")
    (sess.root / h.path).write_text("tampered!")
    with pytest.raises(HandleTamperedError):
        inspect_handle(sess, h.id)


def test_inspect_skips_head_when_first_row_group_is_too_large(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    import sheath.handles as handles
    sess = _session(tmp_path)
    monkeypatch.setattr(handles, "_MAX_PREVIEW_GROUP_BYTES", 10)
    h = sess.store.put(pd.DataFrame({"a": list(range(100))}), source="s")

    def boom(*a, **k):
        raise AssertionError("must not decode the first row group")

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", boom)
    out = inspect_handle(sess, h.id, rows=5, stats=True)
    assert out["head"] == []
    assert "first row group is" in out["head_omitted"]
    assert out["stats"]["a"]["max"] == 99


def _adopt(sess, tmp_path, table, **kw):
    import pyarrow.parquet as pq
    src = sess.root / "mg_src.parquet"
    pq.write_table(table, src, **kw)
    return sess.store.adopt_file(id="mg", kind="dataframe", src=src, source="t")


def test_footer_stats_aggregate_across_row_groups(tmp_path):
    import pyarrow as pa
    sess = _session(tmp_path)
    h = _adopt(sess, tmp_path, pa.table({"a": [5, 1, 9, 3]}), row_group_size=2)
    out = inspect_handle(sess, h.id, stats=True)
    assert out["stats"]["a"] == {"min": 1, "max": 9, "null_count": 0}


def test_footer_stats_missing_for_a_column_report_none(tmp_path):
    import pyarrow as pa
    sess = _session(tmp_path)
    h = _adopt(sess, tmp_path, pa.table({"a": [5, 1, 9, 3], "b": [1, 2, 3, 4]}),
               row_group_size=2, write_statistics=["a"])
    st = inspect_handle(sess, h.id, stats=True)["stats"]
    assert st["a"] == {"min": 1, "max": 9, "null_count": 0}
    assert st["b"]["min"] is None and st["b"]["max"] is None


def test_footer_stats_partial_missing_group_is_not_reported():
    from sheath.handles import ColumnStatistics
    from sheath.tools.inspect import _combine

    def group(lo, hi):
        return 2, ColumnStatistics(lo, hi, 0)

    def same(value):
        return value

    assert _combine([group(1, 5), (2, None), group(0, 9)], same)["min"] is None
    assert _combine([group(1, 5), (0, None), group(0, 9)], same) == {
        "min": 0, "max": 9, "null_count": 0}
    # An all-null group has no min or max, and takes nothing away.
    assert _combine([group(1, 5), (2, ColumnStatistics(None, None, 2))], same) == {
        "min": 1, "max": 5, "null_count": 2}
    # mixed types: the TypeError is sticky even though a later group is comparable
    out = _combine([group(1, 5), group("x", "y"), group("p", "q")], same)
    assert out["min"] is None and out["max"] is None


def test_footer_stats_agree_with_pyarrow(tmp_path):
    # Read by sheath itself, since pyarrow can abort on them; these files are well formed.
    import datetime as dt
    from decimal import Decimal

    import pyarrow as pa
    import pyarrow.parquet as pq

    from sheath.tools.inspect import _scalar
    day = dt.datetime(2026, 1, 2, 3, 4, 5, 678000)
    table = pa.table({
        "bool": [True, False, None, True], "i8": pa.array([-1, 2, 3, 4], pa.int8()),
        "u8": pa.array([1, 255, 3, 4], pa.uint8()), "u32": pa.array([1, 2**32 - 1] * 2, pa.uint32()),
        "u64": pa.array([1, 2**64 - 1] * 2, pa.uint64()), "i64": [-2**63, 2**63 - 1, 0, None],
        "f32": pa.array([1.5, -2.5] * 2, pa.float32()), "f64": [0.1, 0.2, -0.3, None],
        "s": ["é", "z", "a", None], "long": ["x" * 3000, "y" * 3000] * 2, "bin": [b"a", b"\xff"] * 2,
        "fixed": pa.array([b"abcd", b"\xff\0ab"] * 2, pa.binary(4)),
        "d32": pa.array([Decimal("-1.1"), Decimal("2.5")] * 2, pa.decimal128(5, 1)),
        "d128": pa.array([Decimal("-1.10"), Decimal("123456789012345678.99")] * 2,
                         pa.decimal128(20, 2)),
        "d256": pa.array([Decimal("1" * 48 + ".5"), Decimal("-3.0")] * 2, pa.decimal256(50, 1)),
        "date": [day.date(), dt.date(1960, 1, 1)] * 2,
        "ms": pa.array([day, None] * 2, pa.timestamp("ms")),
        "us": pa.array([day, dt.datetime(1960, 1, 1)] * 2, pa.timestamp("us", "UTC")),
        "ns": pa.array([1000, 1_700_000_000_123_456_000] * 2, pa.timestamp("ns")),
        "t32": pa.array([1, 2] * 2, pa.time32("ms")), "t64": pa.array([1, 2] * 2, pa.time64("us")),
        "f16": pa.array([1.5, 2.5] * 2, pa.float16()), "null": pa.nulls(4),
        "cat": pa.array(["p", "q"] * 2).dictionary_encode(),
        "list": [[1, 2], [3], [], None], "struct": [{"a": 1, "b": "x"}] * 4,
    })
    for n, options in enumerate(({}, {"row_group_size": 2}, {"store_schema": False},
                                 {"store_decimal_as_integer": True}, {"version": "1.0"},
                                 {"use_deprecated_int96_timestamps": True},
                                 {"data_page_version": "2.0"}, {"write_statistics": ["i64"]})):
        sess = _session(tmp_path / str(n))
        out = inspect_handle(sess, _adopt(sess, tmp_path, table, **options).id, stats=True)
        md = pq.ParquetFile(sess.root / "handles" / "mg.parquet").metadata
        assert len(out["stats"]) == md.num_columns
        for j in range(md.num_columns):
            name = md.schema.column(j).path
            found = [md.row_group(i).column(j).statistics for i in range(md.num_row_groups)]
            rows = [md.row_group(i).num_rows for i in range(md.num_row_groups)]
            if any(st is None for st in found):
                expected = {"min": None, "max": None, "null_count": None}
            else:
                known = all(st.has_min_max or st.null_count == r for st, r in zip(found, rows))
                held = [st for st in found if st.has_min_max] if known else []
                expected = {"min": _scalar(min((st.min for st in held), default=None)),
                            "max": _scalar(max((st.max for st in held), default=None)),
                            "null_count": sum(st.null_count for st in found)}
            assert out["stats"][name] == expected, (options, name)


def test_statistics_that_cannot_be_read_are_left_out(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    sess = _session(tmp_path)
    src = sess.root / "src"
    pq.write_table(pa.table({"s": ["ab", "cd"], "n": [1, 2]}), src, store_schema=False)
    data = src.read_bytes()
    at = data.rindex(b"\x28\x02cd")
    src.write_bytes(data[:at + 2] + b"\xff\xff" + data[at + 4:])            # not UTF-8
    h = sess.store.adopt_file(id="x", kind="dataframe", src=src, source="t")
    stats = inspect_handle(sess, h.id, stats=True)["stats"]
    assert stats["s"] == {"min": None, "max": None, "null_count": 0}
    assert stats["n"] == {"min": 1, "max": 2, "null_count": 0}
