"""Verify summary.py against small, isolated inputs without Spark or training."""

import json

import pytest

import summary
from src.config import CUTOFF


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def make_project(tmp_path, *, cutoff=CUTOFF, users=10):
    root = tmp_path
    out = root / "artifacts"
    write_json(
        out / "results.json",
        {
            "stats": {"raw": 1000, "cutoff": cutoff},
            "metrics": {
                "Popularity": {"precision": 0.05, "ndcg": 0.06, "users": users},
                "ALS": {"precision": 0.08, "ndcg": 0.09, "users": users},
            },
        },
    )
    write_json(
        root / "ranking/metrics.json",
        {"test": [{"precision": 0.12, "ndcg": 0.13, "users": users}]},
    )
    write_json(
        root / "hybrid/metrics.json",
        {"precision": 0.15, "ndcg": 0.16, "users": users},
    )
    (root / "work/spark-events").mkdir(parents=True, exist_ok=True)
    return root, out


def write_journal(events_dir):
    journal = events_dir / "local-1"
    journal.write_text(
        json.dumps(
            {
                "Event": "SparkListenerJobStart",
                "Job ID": 23,
                "Stage Infos": [
                    {"Stage ID": 0, "Number of Tasks": 9, "Parent IDs": []},
                    {"Stage ID": 1, "Number of Tasks": 4, "Parent IDs": [0]},
                    {"Stage ID": 2, "Number of Tasks": 4, "Parent IDs": [0]},
                    {"Stage ID": 3, "Number of Tasks": 2, "Parent IDs": [1, 2]},
                ],
            }
        ),
        encoding="utf-8",
    )
    return journal


def test_report_without_journal(tmp_path):
    root, out = make_project(tmp_path)
    summary.report(root=root, out=out)
    assert (out / "comparison.png").is_file()
    html = (out / "dashboard.html").read_text(encoding="utf-8")
    # Four models are rendered from the input files, not hard-coded.
    for value in ("Popularity", "ALS", "User-KNN", "Hybrid"):
        assert value in html
    # Without a Spark journal there is no DAG and no dag.png reference.
    assert "Пример графа стадий Spark" not in html
    assert "dag.png" not in html


def test_spark_graph_caption_with_journal(tmp_path):
    root, out = make_project(tmp_path)
    events_dir = root / "work/spark-events"
    write_journal(events_dir)
    caption = summary.spark_graph(events_dir=events_dir, out=out)
    assert "Пример графа стадий Spark" in caption
    assert "dag.png" in caption
    assert (out / "dag.png").is_file()


def test_report_includes_caption_when_journal_present(tmp_path):
    root, out = make_project(tmp_path)
    write_journal(root / "work/spark-events")
    summary.report(root=root, out=out)
    html = (out / "dashboard.html").read_text(encoding="utf-8")
    assert "Пример графа стадий Spark" in html


def test_cutoff_mismatch_raises(tmp_path):
    root, out = make_project(tmp_path, cutoff=CUTOFF + 1)
    with pytest.raises(ValueError, match="populations"):
        summary.report(root=root, out=out)


def test_user_count_mismatch_raises(tmp_path):
    root, out = make_project(tmp_path)
    data = summary.read(out / "results.json")
    data["metrics"]["ALS"]["users"] = 999
    write_json(out / "results.json", data)
    with pytest.raises(ValueError, match="populations"):
        summary.report(root=root, out=out)


def test_no_silent_metric_substitution(tmp_path):
    root, out = make_project(tmp_path)
    summary.report(root=root, out=out)
    html = (out / "dashboard.html").read_text(encoding="utf-8")
    # Each value is formatted from its own source file and must match exactly.
    assert "5.00%" in html and "0.0600" in html  # Popularity
    assert "8.00%" in html and "0.0900" in html  # ALS
    assert "12.00%" in html and "0.1300" in html  # User-KNN
    assert "15.00%" in html and "0.1600" in html  # Hybrid


def test_stale_files_are_overwritten(tmp_path):
    root, out = make_project(tmp_path)
    (out / "dashboard.html").write_text("stale", encoding="utf-8")
    (out / "comparison.png").write_bytes(b"stale-png")
    summary.report(root=root, out=out)
    html = (out / "dashboard.html").read_text(encoding="utf-8")
    assert "Yambda 50M" in html
    assert (out / "comparison.png").stat().st_size > len(b"stale-png")
