import pytest

from src.evaluate import evaluate
from src.spark_session import create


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
