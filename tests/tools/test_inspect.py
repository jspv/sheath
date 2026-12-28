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


def test_inspect_skips_head_when_first_row_group_is_too_large(tmp_path):
    import numpy as np
    sess = _session(tmp_path)
    values = np.random.default_rng(0).random(1_000_000)              # 8 MB, incompressible
    h = sess.store.put(pd.DataFrame({"a": values, "b": values, "c": values}), source="s")
    out = inspect_handle(sess, h.id, rows=5, stats=True)
    assert out["head"] == []
    assert "first row group is" in out["head_omitted"]
    assert out["stats"]["a"]["max"] == values.max()


@pytest.mark.parametrize("columns, names", [
    (pd.date_range("2026-01-01", periods=2), ["2026-01-01 00:00:00", "2026-01-02 00:00:00"]),
    (pd.MultiIndex.from_tuples([("a", 1), ("a", 2)]), ["('a', 1)", "('a', 2)"]),
    (pd.Index([2020, 2021]), ["2020", "2021"]),
])
def test_inspect_names_columns_of_any_type(tmp_path, columns, names):
    sess = _session(tmp_path)
    h = sess.store.put(pd.DataFrame([[1, 2]], columns=columns), source="s")
    assert h.kind == "dataframe"
    assert inspect_handle(sess, h.id)["head"] == [dict(zip(names, [1, 2]))]


def test_inspect_head_is_plain_data(tmp_path):
    import json
    sess = _session(tmp_path)
    df = pd.DataFrame({"t": [pd.Timestamp("2026-01-02")], "l": [[1, 2]], "d": [{"k": [1.5]}],
                       "n": [None], "b": [b"x"]})
    head = inspect_handle(sess, sess.store.put(df, source="s").id)["head"]
    assert head == [{"t": "2026-01-02 00:00:00", "l": [1, 2], "d": {"k": [1.5]}, "n": None,
                     "b": "b'x'"}]
    json.dumps(head)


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
    from sheath.parquet_worker import _footer_stats
    S = type("S", (), {})

    def stat(lo, hi):
        s = S()
        s.min, s.max, s.has_min_max, s.null_count = lo, hi, True, 0
        return s

    def fake(stats_per_group):
        class RG:
            num_rows = 2
            def __init__(self, st): self._st = st
            def column(self, j): return type("C", (), {"statistics": self._st})()
        class MD:
            num_columns = 1
            num_row_groups = len(stats_per_group)
            schema = type("Sc", (), {"column": lambda self, j: type("P", (), {"path": "a"})()})()
            def row_group(self, i): return RG(stats_per_group[i])
        return type("PF", (), {"metadata": MD()})()

    assert _footer_stats(fake([stat(1, 5), None, stat(0, 9)]))["a"]["min"] is None
    # mixed types: the TypeError is sticky even though a later group is comparable
    out = _footer_stats(fake([stat(1, 5), stat("x", "y"), stat("p", "q")]))
    assert out["a"]["min"] is None and out["a"]["max"] is None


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
