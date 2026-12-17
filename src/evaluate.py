from pyspark.sql import functions as F

from src.config import K


def evaluate(pred, truth, catalog):
    relevant = truth.groupBy("uid").count().withColumnRenamed("count", "relevant")
    hits = (
        pred.join(truth.withColumn("hit", F.lit(1)), ["uid", "item_id"], "left")
        .fillna(0, subset=["hit"])
        .groupBy("uid")
        .agg(
            F.sum("hit").alias("hits"),
            F.sum(F.col("hit") / F.log2(F.col("rank") + 1)).alias("dcg"),
        )
    )
    rows = (
        relevant.join(hits, "uid", "left")
        .fillna(0, subset=["hits", "dcg"])
        .withColumn(
            "idcg",
            F.aggregate(
                F.sequence(F.lit(1), F.least(F.col("relevant").cast("int"), F.lit(K))),
                F.lit(0.0),
                lambda acc, x: acc + 1 / F.log2(x + 1),
            ),
        )
    )
    result = (
        rows.agg(
            F.avg(F.col("hits") / K).alias("precision"),
            F.avg(F.col("hits") / F.col("relevant")).alias("recall"),
            F.avg(F.col("dcg") / F.col("idcg")).alias("ndcg"),
            F.avg((F.col("hits") > 0).cast("double")).alias("hit_rate"),
            F.count("*").alias("users"),
        )
        .first()
        .asDict()
    )
    result["coverage"] = pred.select("item_id").distinct().count() / catalog
    return result
