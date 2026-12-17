from pyspark import StorageLevel
from pyspark.sql import functions as F


def split(events, cut=None):
    if cut is None:
        cut = events.approxQuantile("timestamp", [0.8], 0.001)[0]
    positive = events.filter(
        (F.col("event_type") == "like")
        | ((F.col("event_type") == "listen") & (F.col("played_ratio_pct") > 50))
    )
    train = (
        positive.filter(F.col("timestamp") < cut)
        .groupBy("uid", "item_id")
        .agg(
            F.sum(F.when(F.col("event_type") == "like", 3).otherwise(1))
            .cast("float")
            .alias("rating")
        )
        .persist(StorageLevel.MEMORY_AND_DISK)
    )
    seen = train.select("uid", "item_id")
    truth = (
        positive.filter(F.col("timestamp") >= cut)
        .select("uid", "item_id")
        .distinct()
        .join(seen, ["uid", "item_id"], "left_anti")
        .join(train.select("uid").distinct(), "uid", "left_semi")
        .join(train.select("item_id").distinct(), "item_id", "left_semi")
    )
    return train, truth, cut
