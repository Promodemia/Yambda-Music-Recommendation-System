from pyspark.ml.recommendation import ALS
from pyspark.sql import Window
from pyspark.sql import functions as F

from src.config import ALS_CANDIDATE_MULTIPLIER, ALS_MIN_CANDIDATES, SEED, K


def fit(train, *, rank=32):
    return ALS(
        userCol="uid",
        itemCol="item_id",
        ratingCol="rating",
        implicitPrefs=True,
        rank=rank,
        maxIter=10,
        regParam=0.1,
        alpha=10,
        seed=SEED,
        numUserBlocks=12,
        numItemBlocks=24,
        coldStartStrategy="drop",
    ).fit(train)


def _candidate_count(train, catalog):
    if catalog is None:
        catalog = train.select("item_id").distinct().count()
    return min(catalog, max(K * ALS_CANDIDATE_MULTIPLIER, ALS_MIN_CANDIDATES))


def recommend(model, train, users, *, catalog=None):
    candidate_count = _candidate_count(train, catalog)
    candidates = (
        model.recommendForUserSubset(users, candidate_count)
        .select("uid", F.explode("recommendations").alias("r"))
        .select(
            "uid", F.col("r.item_id").alias("item_id"), F.col("r.rating").alias("score")
        )
    )
    return top_unseen(candidates, train)


def top_unseen(candidates, train):
    w = Window.partitionBy("uid").orderBy(F.desc("score"), F.asc("item_id"))
    return (
        candidates.join(train.select("uid", "item_id"), ["uid", "item_id"], "left_anti")
        .withColumn("rank", F.row_number().over(w))
        .filter(F.col("rank") <= K)
    )


def baseline(train, users, *, catalog=None):
    candidate_count = _candidate_count(train, catalog)
    popular = (
        train.groupBy("item_id")
        .agg(F.count("*").alias("score"))
        .orderBy(F.desc("score"), F.asc("item_id"))
        .limit(candidate_count)
    )
    return top_unseen(users.crossJoin(F.broadcast(popular)), train)
