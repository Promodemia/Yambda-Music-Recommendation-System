import argparse
import json
import time

from pyspark import StorageLevel

from src.config import CUTOFF, DATASET_CONFIG, DATASET_FILE, WORK
from src.config import OUT as BASE_OUT
from src.download import download
from src.evaluate import check_predictions, evaluate
from src.features import split
from src.preprocessing import etl
from src.spark_session import create
from src.storage import client, upload_tree
from src.train import baseline, fit, recommend
from src.visualization import render


def main(smoke_rows=None, skip_upload=True):
    OUT = BASE_OUT.parent / "smoke-artifacts" if smoke_rows else BASE_OUT
    start = time.perf_counter()
    for p in [WORK, OUT]:
        p.mkdir(parents=True, exist_ok=True)
    s3 = None if skip_upload else client()
    source = download(s3, OUT)
    spark = create()
    try:
        print("Preparing events...", flush=True)
        t = time.perf_counter()
        events, stats = etl(spark, source, smoke_rows, OUT)
        stats["etl_seconds"] = time.perf_counter() - t
        if smoke_rows:
            stats["smoke_rows"] = smoke_rows
            stats["smoke_actual_rows"] = events.count()
        if not skip_upload:
            upload_tree(
                s3,
                WORK / ("smoke" if smoke_rows else ".") / "processed",
                "smoke/processed" if smoke_rows else "processed",
            )
        distribution = {
            r.event_type: r["count"]
            for r in events.groupBy("event_type").count().collect()
        }
        train, truth, cut = split(events, None if smoke_rows else CUTOFF)
        truth.persist(StorageLevel.MEMORY_AND_DISK)
        users = truth.select("uid").distinct()
        catalog = train.select("item_id").distinct().count()
        stats.update(
            {
                "dataset_file": DATASET_FILE,
                "dataset_config": DATASET_CONFIG,
                "cutoff": cut,
                "train_pairs": train.count(),
                "test_pairs": truth.count(),
                "catalog": catalog,
                "events": distribution,
            }
        )
        if not stats["test_pairs"]:
            raise ValueError("Empty evaluation set")
        print("Training ALS:", stats["train_pairs"], "pairs", flush=True)
        t = time.perf_counter()
        model = fit(train)
        stats["fit_seconds"] = time.perf_counter() - t
        model.write().overwrite().save(str(OUT / "als_model"))
        metrics = {}
        for name, fn in [
            ("Popularity", lambda: baseline(train, users, catalog=catalog)),
            ("ALS", lambda: recommend(model, train, users, catalog=catalog)),
        ]:
            t = time.perf_counter()
            pred = fn().persist(StorageLevel.DISK_ONLY)
            try:
                check_predictions(pred, train)
                metrics[name] = evaluate(pred, truth, catalog)
                metrics[name]["seconds"] = time.perf_counter() - t
                pred.write.mode("overwrite").parquet(str(OUT / name))
            finally:
                pred.unpersist()
        stats["total_seconds"] = time.perf_counter() - start
        (OUT / "results.json").write_text(
            json.dumps({"stats": stats, "metrics": metrics}, indent=2), encoding="utf-8"
        )
        render(metrics, distribution, OUT)
        train.unpersist()
        truth.unpersist()
    finally:
        spark.stop()
    if not skip_upload:
        upload_tree(s3, OUT, OUT.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Yambda 50M recommendations")
    parser.add_argument("--smoke-rows", type=int, help="Limit rows before ETL")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--skip-upload", action="store_true", default=True)
    storage.add_argument("--minio", dest="skip_upload", action="store_false")
    args = parser.parse_args()
    if args.smoke_rows is not None and args.smoke_rows < 1:
        parser.error("Expected a positive row count")
    main(smoke_rows=args.smoke_rows, skip_upload=args.skip_upload)
