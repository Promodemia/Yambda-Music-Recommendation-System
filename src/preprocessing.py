import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.sql import types as T

from src.config import OUT, WORK

FIELDS = [
    ("uid", pa.int64(), T.LongType()),
    ("item_id", pa.int64(), T.LongType()),
    ("timestamp", pa.int64(), T.LongType()),
    ("is_organic", pa.int32(), T.IntegerType()),
    ("event_type", pa.string(), T.StringType()),
    ("played_ratio_pct", pa.int32(), T.IntegerType()),
    ("track_length_seconds", pa.int64(), T.LongType()),
]


def etl(spark, source, limit=None, out=OUT):
    # Explicit Arrow schema normalizes unsigned and dictionary source types to
    # signed integers and strings before Spark reads the Parquet file.
    arrow_schema = pa.schema([(n, a) for n, a, _ in FIELDS])
    source_schema = pq.ParquetFile(source).schema_arrow
    missing = sorted(set(arrow_schema.names) - set(source_schema.names))
    if missing:
        raise ValueError(f"50M source is missing required columns: {missing}")
    base = WORK / "smoke" if limit else WORK
    base.mkdir(exist_ok=True)
    # Snappy is fast for this temporary normalized copy; the final processed
    # Parquet below uses ZSTD for smaller storage.
    normalized = base / "normalized.parquet"
    with pq.ParquetWriter(normalized, arrow_schema, compression="snappy") as writer:
        for batch in pq.ParquetFile(source).iter_batches(
            batch_size=250000, columns=arrow_schema.names
        ):
            if limit:
                batch = batch.slice(0, limit)
                limit -= batch.num_rows
            writer.write_batch(
                pa.RecordBatch.from_arrays(
                    [pc.cast(batch.column(n), a) for n, a, _ in FIELDS],
                    schema=arrow_schema,
                )
            )
            if limit == 0:
                break
    schema = T.StructType([T.StructField(n, t, True) for n, _, t in FIELDS])
    raw = spark.read.schema(schema).parquet(str(normalized))
    clean = (
        raw.filter(
            "uid >= 0 AND uid <= 2147483647 AND item_id >= 0 AND item_id <= 2147483647 AND timestamp >= 0 AND is_organic IN (0,1)"
        )
        .filter(
            F.col("event_type").isin("listen", "like", "dislike", "unlike", "undislike")
        )
        .withColumn("uid", F.col("uid").cast("int"))
        .withColumn("item_id", F.col("item_id").cast("int"))
        .withColumn("time_bucket", F.floor(F.col("timestamp") / 120960).cast("long"))
    )
    # clean is counted, inspected in the plan and written to CSV; caching avoids
    # rebuilding its filter/cast plan and spills to disk if memory is tight.
    clean.persist(StorageLevel.MEMORY_AND_DISK)
    try:
        counts = {
            "raw": raw.count(),
            "clean": clean.count(),
            "source_schema": {field.name: str(field.type) for field in source_schema},
            "normalized_schema": {field.name: str(field.type) for field in arrow_schema},
        }
        (out / "etl_plan.txt").write_text(
            clean._jdf.queryExecution().toString(), encoding="utf-8"
        )
        # Format conversion is explicit: gzip CSV is a demonstration staging
        # format; the model reads the final ZSTD Parquet, not this CSV.
        csv = base / "csv_stage"
        clean.write.mode("overwrite").option("header", True).option(
            "compression", "gzip"
        ).csv(str(csv))
    finally:
        clean.unpersist()
    clean_schema = clean.schema
    stage = spark.read.schema(clean_schema).option("header", True).csv(str(csv))
    dest = base / "processed"
    # 96 is the number of shuffle partitions in repartition. partitionBy writes
    # one directory per distinct time_bucket value, not 96 directories. A
    # filter on timestamp alone does not prune these time_bucket directories.
    stage.repartition(96, "time_bucket").write.mode("overwrite").option(
        "compression", "zstd"
    ).partitionBy("time_bucket").parquet(str(dest))
    counts["bytes"] = {
        str(p.name): sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        if p.is_dir()
        else p.stat().st_size
        for p in [normalized, csv, dest]
    }
    return spark.read.parquet(str(dest)), counts
