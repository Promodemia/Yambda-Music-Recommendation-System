"""Reproduce the local Popularity / ALS comparison without overwriting full runs."""

import argparse
import json
from time import perf_counter

import duckdb
from pyspark import StorageLevel
from pyspark.sql import functions as F

from src.config import CUTOFF, SEED, WORK, K
from src.download import download
from src.evaluate import evaluate
from src.features import split
from src.spark_session import create
from src.train import baseline, fit, recommend


def prepare_cohort(source, target, n_users):
    """Choose users independently of activity; keep every event for each one."""
    if n_users < 1:
        raise ValueError("Expected a positive number of users")
    with duckdb.connect(config={"threads": 3, "memory_limit": "1GB"}) as db:
        db.read_parquet(str(source)).create_view("events")
        db.execute(
            """
            CREATE TEMP TABLE cohort AS
            SELECT uid FROM (SELECT DISTINCT uid FROM events)
            ORDER BY md5(CAST(uid AS VARCHAR)), uid LIMIT ?
            """,
            [n_users],
        )
        if db.sql("SELECT count(*) FROM cohort").fetchall()[0][0] != n_users:
            raise ValueError("Requested more users than the source contains")
        # Spark 3.5 cannot read all unsigned Parquet types used by Yambda.
        db.sql("""
            SELECT uid::INTEGER AS uid, item_id::INTEGER AS item_id,
                   timestamp::BIGINT AS timestamp, event_type::VARCHAR AS event_type,
                   played_ratio_pct::INTEGER AS played_ratio_pct
            FROM events SEMI JOIN cohort USING (uid)
        """).write_parquet(str(target))


def check_predictions(pred, train):
    """Fail before scoring if a user sees a known item or an invalid list."""
    repeats = pred.join(train, ["uid", "item_id"], "left_semi").limit(1)
    if repeats.count():
        raise ValueError("Recommendations overlap with training positives")
    invalid = (
        pred.groupBy("uid")
        .agg(
            F.count("*").alias("n"),
            F.countDistinct("item_id").alias("items"),
            F.countDistinct("rank").alias("ranks"),
            F.min("rank").alias("first_rank"),
            F.max("rank").alias("last_rank"),
        )
        .filter(
            f"n != items OR n != ranks OR first_rank != 1 OR last_rank != n OR n > {K}"
        )
    )
    if invalid.limit(1).count():
        raise ValueError("Duplicate items or invalid recommendation ranks")


def compare(events):
    train, truth, cut = split(events, CUTOFF)
    truth.persist(StorageLevel.MEMORY_AND_DISK)
    users = truth.select("uid").distinct().cache()
    try:
        catalog = train.select("item_id").distinct().count()
        stats = {
            "cutoff": cut,
            "events": events.count(),
            "train_pairs": train.count(),
            "test_pairs": truth.count(),
            "test_users": users.count(),
            "catalog": catalog,
            "seed": SEED,
        }
        if not stats["test_users"]:
            raise ValueError("No warm-start test pairs in cohort")
        results = {}
        for rank in (None, 16, 32):
            name = "Popularity" if rank is None else f"ALS-{rank}"
            print(f"Evaluating {name}", flush=True)
            if rank is None:
                pred = baseline(train, users, catalog=catalog)
                fit_seconds = None
            else:
                start = perf_counter()
                model = fit(train, rank=rank)
                fit_seconds = round(perf_counter() - start, 3)
                pred = recommend(model, train, users, catalog=catalog)
            pred.persist(StorageLevel.MEMORY_AND_DISK)
            try:
                check_predictions(pred, train)
                results[name] = {
                    "fit_seconds": fit_seconds,
                    "at_k": {
                        str(k): evaluate(pred, truth, catalog, k) for k in (5, 10, K)
                    },
                }
            finally:
                pred.unpersist()
        return {"stats": stats, "models": results}
    finally:
        users.unpersist()
        truth.unpersist()
        train.unpersist()


def main(n_users):
    out = WORK / "als_eval" / str(n_users)
    out.mkdir(parents=True, exist_ok=True)
    source = download(None, out)
    path = out / "cohort.parquet"
    prepare_cohort(source, path, n_users)
    spark = create(driver_memory="4g")
    try:
        result = compare(spark.read.parquet(str(path)))
    finally:
        spark.stop()
    result["source"] = json.loads((out / "source.json").read_text(encoding="utf-8"))
    result["cohort"] = {"users": n_users, "order": "md5(CAST(uid AS VARCHAR)), uid"}
    report = out / "metrics.json"
    report.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--users", default=500, type=int, help="Number of complete histories"
    )
    args = parser.parse_args()
    if args.users < 1:
        parser.error("--users must be positive")
    main(args.users)
