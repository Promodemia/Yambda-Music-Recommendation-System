from math import log2

import pytest

from evaluate_als import check_predictions
from src.evaluate import evaluate
from src.features import split
from src.spark_session import create
from src.train import top_unseen


@pytest.fixture(scope="module")
def spark():
    s = create()
    yield s
    s.stop()


def test_known_ranking(spark):
    truth = spark.sql("SELECT * FROM VALUES (1,10),(1,20),(2,30) AS t(uid,item_id)")
    pred = spark.sql("SELECT * FROM VALUES (1,10,1),(1,99,2) AS t(uid,item_id,rank)")
    m = evaluate(pred, truth, 4)
    assert m["precision"] == pytest.approx(0.025)
    assert m["recall"] == pytest.approx(0.25)
    assert m["hit_rate"] == pytest.approx(0.5)
    assert m["coverage"] == pytest.approx(0.5)
    assert m["ndcg"] == pytest.approx(0.5 / (1 + 1 / log2(3)))
    assert m["total_hits"] == 1
    assert m["mean_length"] == 1
    assert m["full_list_rate"] == 0


def test_cutoff_and_test_audience(spark):
    truth = spark.sql("SELECT * FROM VALUES (1,20),(2,30) AS t(uid,item_id)")
    pred = spark.sql("""
        SELECT * FROM VALUES (1,10,1),(1,20,2),(2,30,1),(3,40,1)
        AS t(uid,item_id,rank)
    """)
    first = evaluate(pred, truth, 4, k=1)
    assert first["precision"] == first["recall"] == first["ndcg"] == 0.5
    assert first["coverage"] == 0.5
    assert first["full_list_rate"] == 1
    two = evaluate(pred, truth, 4, k=2)
    assert two["total_hits"] == 2
    assert two["ndcg"] == pytest.approx((1 + 1 / log2(3)) / 2)
    assert two["full_list_rate"] == 0.5
    assert two["coverage"] == 0.75


def test_rank_after_filtering_known_items_and_ties(spark):
    candidates = spark.sql("""
        SELECT * FROM VALUES (1,1,100),(1,5,50),(1,2,50),(2,1,10)
        AS t(uid,item_id,score)
    """)
    train = spark.sql("SELECT * FROM VALUES (1,1) AS t(uid,item_id)")
    rows = top_unseen(candidates, train).orderBy("uid", "rank").collect()
    assert [(r.uid, r.item_id, r.rank) for r in rows] == [
        (1, 2, 1),
        (1, 5, 2),
        (2, 1, 1),
    ]


@pytest.mark.parametrize("k", [0, -1, 21, 1.5])
def test_invalid_cutoff(k):
    with pytest.raises(ValueError, match="k must"):
        evaluate(None, None, 4, k=k)


def test_invalid_lists_are_rejected(spark):
    train = spark.sql("SELECT * FROM VALUES (1,1) AS t(uid,item_id)")
    for rows, reason in [
        ("(1,1,1)", "overlap"),
        ("(1,2,1),(1,2,2)", "Duplicate"),
        ("(1,2,1),(1,3,3)", "ranks"),
    ]:
        pred = spark.sql(f"SELECT * FROM VALUES {rows} AS t(uid,item_id,rank)")
        with pytest.raises(ValueError, match=reason):
            check_predictions(pred, train)


def test_empty_predictions_keep_test_users(spark):
    truth = spark.sql("SELECT * FROM VALUES (1,10),(2,30) AS t(uid,item_id)")
    pred = spark.sql("SELECT 1 AS uid, 10 AS item_id, 1 AS rank WHERE false")
    result = evaluate(pred, truth, 2)
    assert result.pop("users") == 2
    assert all(value == 0 for value in result.values())


def test_time_boundary_repeat_positives_and_cold_start(spark):
    events = spark.sql("""
        SELECT * FROM VALUES
            (1,10,1,'like',0), (1,10,2,'listen',51), (2,20,2,'like',0),
            (1,20,3,'listen',50), (1,20,4,'like',0), (1,20,5,'like',0),
            (1,10,4,'like',0), (3,10,4,'like',0), (2,30,4,'like',0)
        AS t(uid,item_id,timestamp,event_type,played_ratio_pct)
    """)
    train, truth, _ = split(events, cut=4)
    try:
        assert sorted(tuple(r) for r in train.collect()) == [(1, 10, 4.0), (2, 20, 3.0)]
        assert [(r.uid, r.item_id) for r in truth.collect()] == [(1, 20)]
    finally:
        train.unpersist()
