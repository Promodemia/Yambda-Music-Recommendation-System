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
    # Arrow batches normalize unsigned and dictionary types before Spark reads them.
    arrow_schema = pa.schema([(n, a) for n, a, _ in FIELDS])
    source_schema = pq.ParquetFile(source).schema_arrow
    missing = sorted(set(arrow_schema.names) - set(source_schema.names))
    if missing:
        raise ValueError(f"50M source is missing required columns: {missing}")
    base = WORK / "smoke" if limit else WORK
    base.mkdir(exist_ok=True)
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
    clean.persist(StorageLevel.MEMORY_AND_DISK)
    counts = {
        "raw": raw.count(),
        "clean": clean.count(),
        "source_schema": {field.name: str(field.type) for field in source_schema},
        "normalized_schema": {field.name: str(field.type) for field in arrow_schema},
    }
    (out / "etl_plan.txt").write_text(
        clean._jdf.queryExecution().toString(), encoding="utf-8"
    )
    # Format conversion is explicit: compressed CSV staging, then partitioned Parquet.
    csv = base / "csv_stage"
    clean.write.mode("overwrite").option("header", True).option(
        "compression", "gzip"
    ).csv(str(csv))
    clean.unpersist()
    stage = spark.read.schema(clean.schema).option("header", True).csv(str(csv))
    dest = base / "processed"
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
