from pyspark.sql import functions as F

from src.config import K


def evaluate(pred, truth, catalog, k=K):
    """Score ranks 1..k on the test audience, including users with no predictions.

    Both inputs contain unique (uid, item_id) pairs, as produced by split
    and top_unseen. Missing positions count as misses for Precision@k.
    """
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= K:
        raise ValueError(f"k must be between 1 and {K}")
    if catalog <= 0:
        raise ValueError("Expected a non-empty training catalog")
    relevant = truth.groupBy("uid").count().withColumnRenamed("count", "relevant")
    top = pred.filter(F.col("rank").between(1, k))
    hits = (
        top.join(truth.withColumn("hit", F.lit(1)), ["uid", "item_id"], "left")
        .fillna(0, subset=["hit"])
        .groupBy("uid")
        .agg(
            F.count("*").alias("length"),
            F.sum("hit").alias("hits"),
            F.sum(F.col("hit") / F.log2(F.col("rank") + 1)).alias("dcg"),
        )
    )
    rows = (
        relevant.join(hits, "uid", "left")
        .fillna(0, subset=["hits", "dcg", "length"])
        .withColumn(
            "idcg",
            F.aggregate(
                F.sequence(F.lit(1), F.least(F.col("relevant").cast("int"), F.lit(k))),
                F.lit(0.0),
                lambda acc, x: acc + 1 / F.log2(x + 1),
            ),
        )
    )
    result = (
        rows.agg(
            F.avg(F.col("hits") / k).alias("precision"),
            F.avg(F.col("hits") / F.col("relevant")).alias("recall"),
            F.avg(F.col("dcg") / F.col("idcg")).alias("ndcg"),
            F.avg((F.col("hits") > 0).cast("double")).alias("hit_rate"),
            F.sum("hits").alias("total_hits"),
            F.avg("length").alias("mean_length"),
            F.avg((F.col("length") == k).cast("double")).alias("full_list_rate"),
            F.count("*").alias("users"),
        )
        .first()
        .asDict()
    )
    if not result["users"]:
        raise ValueError("Empty evaluation set")
    covered = top.join(relevant, "uid", "left_semi").select("item_id").distinct()
    result["coverage"] = covered.count() / catalog
    return result
