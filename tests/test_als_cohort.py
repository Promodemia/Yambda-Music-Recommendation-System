import duckdb
import pytest

from evaluate_als import prepare_cohort


def test_cohort_keeps_full_histories_and_is_repeatable(tmp_path):
    source = tmp_path / "source.parquet"
    subset = tmp_path / "sample.parquet"
    with duckdb.connect() as db:
        db.sql("""
            SELECT u AS uid, t AS item_id, t AS timestamp, 'like' AS event_type,
                   100 AS played_ratio_pct
            FROM range(10) AS users(u) CROSS JOIN range(3) AS times(t)
        """).write_parquet(str(source))
        prepare_cohort(source, subset, 3)
        first = db.read_parquet(str(subset)).order("uid, timestamp").fetchall()
        assert len({row[0] for row in first}) == 3
        assert [row[2] for row in first] == [0, 1, 2] * 3
        prepare_cohort(source, subset, 3)
        assert first == db.read_parquet(str(subset)).order("uid, timestamp").fetchall()
        with pytest.raises(ValueError, match="more users"):
            prepare_cohort(source, subset, 11)
