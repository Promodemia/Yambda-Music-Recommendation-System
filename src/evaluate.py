from pyspark.sql import functions as F

from src.config import K


def check_predictions(pred, train):
    """Validate all lists once, before scoring any cutoff or saving predictions.

    Both callers persist pred. Users with zero recommendations have no group
    here and are still counted by evaluate's left join from the test audience.
    """
    known = train.select("uid", "item_id").withColumn("_seen", F.lit(1))
    lists = (
        pred.select("uid", "item_id", "rank")
        .join(known, ["uid", "item_id"], "left")
        .groupBy("uid")
        .agg(
            F.max("_seen").alias("seen"),
            F.count("*").alias("n"),
            F.count("item_id").alias("items"),
            F.count("rank").alias("ranked"),
            F.size(F.collect_set("item_id")).alias("distinct_items"),
            F.sort_array(F.collect_set("rank")).alias("ranks"),
        )
    )
    n = F.col("n")
    # Each valid list is bounded by K. Comparing the complete rank set with
    # 1..n also catches duplicates and fractional ranks with valid endpoints.
    reason = (
        F.when(
            F.col("uid").isNull() | (F.col("items") != n) | (F.col("ranked") != n),
            "NULL in uid, item_id or rank",
        )
        .when(F.col("seen") == 1, "Recommendations overlap with training positives")
        .when(n > K, f"More than {K} recommendations for one user")
        .when(F.col("distinct_items") != n, "Duplicate recommended items")
        .when(F.col("ranks") != F.sequence(F.lit(1), n.cast("int")), "Invalid ranks")
    )
    error = lists.select(reason.alias("reason")).where("reason IS NOT NULL").first()
    if error is not None:
        raise ValueError(error.reason)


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
