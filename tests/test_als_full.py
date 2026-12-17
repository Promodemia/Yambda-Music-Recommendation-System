"""Contract shared by the full Spark pipeline and the isolated ALS comparison."""

import json
from unittest.mock import Mock

import pytest

import evaluate_als
import main as pipeline
from src.config import CUTOFF, K
from src.evaluate import check_predictions
from src.spark_session import create


@pytest.fixture(scope="module")
def spark():
    session = create()
    session.conf.set("spark.sql.shuffle.partitions", "2")
    yield session
    session.stop()


def test_both_entry_points_use_the_shared_validator():
    assert evaluate_als.check_predictions is check_predictions
    assert pipeline.check_predictions is check_predictions


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        ("(NULL,12,1),(1,12,1)", "NULL"),
        ("(1,NULL,1),(1,12,2)", "NULL"),
        ("(1,12,NULL),(1,13,1)", "NULL"),
        ("(1,12,1),(1,13,1)", "ranks"),
        ("(1,12,0)", "ranks"),
        ("(1,12,1),(1,13,1.5),(1,14,3)", "ranks"),
    ],
)
def test_invalid_fields_and_ranks(spark, values, reason):
    train = spark.sql("SELECT 1 AS uid, 10 AS item_id")
    pred = spark.sql(f"SELECT * FROM VALUES {values} AS t(uid,item_id,rank)")
    with pytest.raises(ValueError, match=reason):
        check_predictions(pred, train)


def test_list_size_limit_and_missing_users(spark):
    train = spark.sql("SELECT * FROM VALUES (1,50),(2,51),(3,52) AS t(uid,item_id)")
    full = spark.sql(
        f"SELECT 1 AS uid, id AS item_id, id AS rank FROM range(1,{K + 1})"
    )
    # Track 1 can be recommended to both users. User 3 receives nothing.
    short = spark.sql("SELECT 2 AS uid, 1 AS item_id, 1 AS rank")
    check_predictions(full.union(short), train)
    check_predictions(full.limit(0), train)
    extra = spark.sql(f"SELECT 1 AS uid, 30 AS item_id, {K + 1} AS rank")
    with pytest.raises(ValueError, match=f"More than {K}"):
        check_predictions(full.union(extra), train)


@pytest.mark.parametrize("invalid_model", ["Popularity", "ALS", None])
def test_main_checks_lists_before_scoring_or_writing(
    spark, tmp_path, monkeypatch, invalid_model
):
    # Exercise the actual entry point, split and validator without training ALS.
    session = spark.newSession()
    session.conf.set("spark.sql.shuffle.partitions", "2")
    monkeypatch.setattr(session, "stop", session.catalog.clearCache)
    monkeypatch.setattr(pipeline, "create", lambda: session)
    monkeypatch.setattr(pipeline, "WORK", tmp_path / "work")
    out = tmp_path / "artifacts"
    monkeypatch.setattr(pipeline, "BASE_OUT", out)
    monkeypatch.setattr(pipeline, "download", Mock(return_value=None))
    monkeypatch.setattr(pipeline, "render", Mock())
    events = session.sql(f"""
        SELECT * FROM VALUES
            (1,10,1,'like',NULL), (1,10,2,'listen',51), (1,10,3,'listen',80),
            (2,20,1,'like',NULL), (2,10,{CUTOFF},'listen',50),
            (1,20,{CUTOFF},'listen',51)
        AS t(uid,item_id,timestamp,event_type,played_ratio_pct)
    """)
    monkeypatch.setattr(pipeline, "etl", Mock(return_value=(events, {})))

    def fake_fit(train):
        assert sorted((r.uid, r.item_id, r.rating) for r in train.collect()) == [
            (1, 10, 5.0),
            (2, 20, 3.0),
        ]
        return Mock()

    monkeypatch.setattr(pipeline, "fit", fake_fit)
    score = Mock(wraps=pipeline.evaluate)
    monkeypatch.setattr(pipeline, "evaluate", score)
    if invalid_model is None:
        valid = session.sql("SELECT 1 AS uid, 20 AS item_id, 1 AS rank")
        monkeypatch.setattr(pipeline, "recommend", Mock(return_value=valid))
        pipeline.main()
        assert not valid.is_cached
        results = json.loads((out / "results.json").read_text(encoding="utf-8"))
        assert results["stats"]["test_pairs"] == 1
        for name in ("Popularity", "ALS"):
            assert (out / name).is_dir()
            metrics = results["metrics"][name]
            assert metrics["total_hits"] == 1
            assert metrics["precision"] == pytest.approx(1 / K)
            assert metrics["mean_length"] == 1
            assert metrics["full_list_rate"] == 0
        return

    invalid = session.sql("SELECT 1 AS uid, 10 AS item_id, 1 AS rank")
    target = "baseline" if invalid_model == "Popularity" else "recommend"
    monkeypatch.setattr(pipeline, target, Mock(return_value=invalid))
    with pytest.raises(ValueError, match="overlap"):
        pipeline.main()
    assert not invalid.is_cached
    assert not (out / invalid_model).exists()
    assert not (out / "results.json").exists()
    if invalid_model == "ALS":
        score.assert_called_once()
        assert (out / "Popularity").is_dir()
        truth = score.call_args.args[1]
        assert [(r.uid, r.item_id) for r in truth.collect()] == [(1, 20)]
    else:
        score.assert_not_called()
