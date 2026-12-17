import hashlib
import json
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import src.download as download_module
import src.preprocessing as preprocessing
from src.preprocessing import etl
from src.spark_session import create

SOURCE_SCHEMA = pa.schema(
    [
        ("uid", pa.int64()),
        ("item_id", pa.int64()),
        ("timestamp", pa.int64()),
        ("is_organic", pa.int32()),
        ("event_type", pa.string()),
        ("played_ratio_pct", pa.int32()),
        ("track_length_seconds", pa.int64()),
    ]
)
COLUMNS = SOURCE_SCHEMA.names + ["time_bucket"]
VALID_EVENTS = {"listen", "like", "dislike", "unlike", "undislike"}
PAYLOAD = b"offline test source bytes"


@pytest.fixture(scope="module")
def spark():
    session = create(driver_memory="2g")
    yield session
    session.stop()


def _write_source(path, rows, schema=SOURCE_SCHEMA):
    arrays = {name: [row.get(name) for row in rows] for name in schema.names}
    pq.write_table(pa.table(arrays, schema=schema), path)
    return path


def _expected(rows):
    result = []
    for row in rows:
        if not (
            0 <= row["uid"] <= 2_147_483_647
            and 0 <= row["item_id"] <= 2_147_483_647
            and row["timestamp"] >= 0
            and row["is_organic"] in (0, 1)
            and row["event_type"] in VALID_EVENTS
        ):
            continue
        result.append(
            (
                row["uid"],
                row["item_id"],
                row["timestamp"],
                row["is_organic"],
                row["event_type"],
                row["played_ratio_pct"],
                row["track_length_seconds"],
                row["timestamp"] // 120960,
            )
        )
    return Counter(result)


def _rows(df):
    return Counter(tuple(row[name] for name in COLUMNS) for row in df.collect())


def _row(uid, item_id, timestamp, organic, event, ratio, length):
    return {
        "uid": uid,
        "item_id": item_id,
        "timestamp": timestamp,
        "is_organic": organic,
        "event_type": event,
        "played_ratio_pct": ratio,
        "track_length_seconds": length,
    }


def test_etl_filters_roundtrips_and_time_buckets(spark, tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(preprocessing, "WORK", work)
    out = tmp_path / "out"
    out.mkdir()
    rows = [
        # Valid listens, including the documented 159% value and bucket boundary.
        _row(0, 0, 120959, 1, "listen", 159, 100),
        _row(2_147_483_647, 2_147_483_647, 120960, 0, "listen", 101, 0),
        # Reactions may have no played_ratio_pct; NULL must survive both writes.
        _row(1, 2, 120960, 1, "like", None, None),
        _row(1, 3, 120961, 1, "dislike", None, None),
        _row(1, 4, 120962, 0, "unlike", None, None),
        _row(1, 5, 120963, 0, "undislike", None, None),
        # Invalid ids/timestamps/flag/type must be filtered out.
        _row(2_147_483_648, 1, 1, 1, "listen", 10, 10),
        _row(-1, 1, 1, 1, "listen", 10, 10),
        _row(1, 2_147_483_648, 1, 1, "listen", 10, 10),
        _row(1, -1, 1, 1, "listen", 10, 10),
        _row(1, 1, -1, 1, "listen", 10, 10),
        _row(1, 1, 1, 2, "listen", 10, 10),
        _row(1, 1, 1, 1, "play", 10, 10),
    ]
    source = _write_source(tmp_path / "source.parquet", rows)

    events, counts = etl(spark, source, out=out)
    expected = _expected(rows)

    assert counts["raw"] == len(rows)
    assert counts["clean"] == sum(expected.values()) == 6
    assert _rows(events) == expected
    assert dict(events.dtypes) == {
        "uid": "int",
        "item_id": "int",
        "timestamp": "bigint",
        "is_organic": "int",
        "event_type": "string",
        "played_ratio_pct": "int",
        "track_length_seconds": "bigint",
        "time_bucket": "int",
    }
    assert (0, 0, 120959, 1, "listen", 159, 100, 0) in expected
    assert (2_147_483_647, 2_147_483_647, 120960, 0, "listen", 101, 0, 1) in expected
    reactions = [row for row in expected if row[4] != "listen"]
    assert len(reactions) == 4
    assert all(row[5] is None and row[6] is None for row in reactions)

    csv_stage = spark.read.option("header", True).option(
        "inferSchema", True
    ).csv(str(work / "csv_stage"))
    assert _rows(csv_stage) == expected
    assert _rows(spark.read.parquet(str(work / "processed"))) == expected
    assert counts["bytes"].keys() == {"normalized.parquet", "csv_stage", "processed"}
    assert all(size > 0 for size in counts["bytes"].values())
    assert (out / "etl_plan.txt").is_file()


def test_etl_rejects_missing_required_column(spark, tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(preprocessing, "WORK", work)
    out = tmp_path / "out"
    out.mkdir()
    schema = pa.schema(
        [
            (field.name, field.type)
            for field in SOURCE_SCHEMA
            if field.name != "played_ratio_pct"
        ]
    )
    row = _row(1, 1, 1, 1, "listen", None, 10)
    arrays = {name: [row[name]] for name in schema.names}
    source = tmp_path / "source.parquet"
    pq.write_table(pa.table(arrays, schema=schema), source)

    with pytest.raises(ValueError, match="missing required columns"):
        etl(spark, source, out=out)


def test_etl_limit_uses_smoke_directory(spark, tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(preprocessing, "WORK", work)
    out = tmp_path / "out"
    out.mkdir()
    rows = [_row(i, i, 100 + i, 1, "listen", 60, 10) for i in range(5)]
    source = _write_source(tmp_path / "source.parquet", rows)

    events, counts = etl(spark, source, limit=3, out=out)

    assert counts["raw"] == counts["clean"] == 3
    assert sorted((r.uid, r.item_id, r.timestamp) for r in events.collect()) == [
        (0, 0, 100),
        (1, 1, 101),
        (2, 2, 102),
    ]
    assert (work / "smoke" / "processed").is_dir()
    assert not (work / "processed").exists()


def test_etl_unpersists_clean_when_csv_write_fails(spark, tmp_path, monkeypatch):
    from pyspark.sql.readwriter import DataFrameWriter

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(preprocessing, "WORK", work)
    out = tmp_path / "out"
    out.mkdir()
    source = _write_source(
        tmp_path / "source.parquet", [_row(1, 1, 1, 1, "listen", 50, 10)]
    )
    clean_during_write = []

    def fail_csv(self, *args, **kwargs):
        clean_during_write.append(self._df)
        assert self._df.is_cached is True
        raise OSError("simulated write failure")

    monkeypatch.setattr(DataFrameWriter, "csv", fail_csv)
    with pytest.raises(OSError, match="simulated write failure"):
        etl(spark, source, out=out)

    assert len(clean_during_write) == 1
    assert clean_during_write[0].is_cached is False


def _hash_monkeypatch(monkeypatch):
    monkeypatch.setattr(
        download_module, "SHA256", hashlib.sha256(PAYLOAD).hexdigest()
    )


def test_download_uses_flat_copy_without_network(
    tmp_path, monkeypatch
):
    raw = tmp_path / "work" / "raw"
    raw.mkdir(parents=True)
    flat = raw / "yambda.parquet"
    flat.write_bytes(PAYLOAD)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(download_module, "WORK", tmp_path / "work")
    _hash_monkeypatch(monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("network download must not be called")

    monkeypatch.setattr(download_module, "hf_hub_download", forbidden)
    uploaded = []

    class S3:
        def upload_file(self, path, bucket, key):
            uploaded.append((path, bucket, key))

    result = download_module.download(S3(), out)

    assert result == flat
    assert uploaded == [(str(flat), "yambda-50m", "raw/multi_event.parquet")]
    assert json.loads((out / "source.json").read_text(encoding="utf-8")) == {
        "repo": "yandex/yambda",
        "revision": "4dcfdd370180347ac75f6ece07d76cac196e3da4",
        "file": "flat/50m/multi_event.parquet",
        "size_bytes": len(PAYLOAD),
    }


def test_download_uses_nested_hf_copy_without_network(tmp_path, monkeypatch):
    raw = tmp_path / "work" / "raw"
    nested = raw / "flat" / "50m" / "multi_event.parquet"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(PAYLOAD)
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(download_module, "WORK", tmp_path / "work")
    _hash_monkeypatch(monkeypatch)
    monkeypatch.setattr(
        download_module,
        "hf_hub_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("network download must not be called")
        ),
    )

    assert download_module.download(None, out) == nested
    assert (out / "source.json").is_file()


def test_download_checksum_error_is_not_hidden_by_nested_copy(
    tmp_path, monkeypatch
):
    raw = tmp_path / "work" / "raw"
    nested = raw / "flat" / "50m" / "multi_event.parquet"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(PAYLOAD)
    flat = raw / "yambda.parquet"
    flat.write_bytes(b"corrupted")
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(download_module, "WORK", tmp_path / "work")
    _hash_monkeypatch(monkeypatch)
    monkeypatch.setattr(
        download_module,
        "hf_hub_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("network download must not be called")
        ),
    )

    with pytest.raises(ValueError, match="Invalid Yambda 50M checksum"):
        download_module.download(None, out)
    assert flat.read_bytes() == b"corrupted"


def test_download_simulates_nested_hf_download_offline(tmp_path, monkeypatch):
    raw = tmp_path / "work" / "raw"
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(download_module, "WORK", tmp_path / "work")
    _hash_monkeypatch(monkeypatch)
    calls = []

    def fake_download(repo, filename, **kwargs):
        calls.append((repo, filename, kwargs))
        nested = raw / filename
        nested.parent.mkdir(parents=True, exist_ok=True)
        nested.write_bytes(PAYLOAD)
        return str(nested)

    monkeypatch.setattr(download_module, "hf_hub_download", fake_download)

    result = download_module.download(None, out)

    assert result == raw / "flat" / "50m" / "multi_event.parquet"
    assert calls == [
        (
            "yandex/yambda",
            "flat/50m/multi_event.parquet",
            {
                "repo_type": "dataset",
                "revision": "4dcfdd370180347ac75f6ece07d76cac196e3da4",
                "local_dir": raw,
            },
        )
    ]
