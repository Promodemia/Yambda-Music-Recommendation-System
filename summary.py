"""Compare completed full runs. Keep the original Spark metrics intact."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import CUTOFF, OUT, ROOT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def spark_graph(events_dir=ROOT / "work/spark-events", out=OUT):
    # Show one branched job from the latest completed full Spark run.
    logs = events_dir.glob("local-*")
    for path in sorted(logs, key=lambda p: p.stat().st_mtime, reverse=True):
        if path.suffix or not path.is_file():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if "SparkListenerJobStart" not in line[:60]:
                    continue
                job = json.loads(line)
                stages = job["Stage Infos"]
                if not 4 <= len(stages) <= 8 or not any(
                    len(s["Parent IDs"]) > 1 for s in stages
                ):
                    continue
                levels = {}
                points = {}
                for stage in sorted(stages, key=lambda s: s["Stage ID"]):
                    level = 1 + max(
                        (points[p][0] for p in stage["Parent IDs"]), default=-1
                    )
                    points[stage["Stage ID"]] = (level, levels.get(level, 0))
                    levels[level] = levels.get(level, 0) + 1
                fig, ax = plt.subplots(figsize=(11, 3), layout="constrained")
                for stage in stages:
                    sid = stage["Stage ID"]
                    xy = points[sid]
                    ax.text(
                        *xy,
                        f"Stage {sid}\n{stage['Number of Tasks']} задач",
                        ha="center",
                        va="center",
                        bbox={"boxstyle": "round", "fc": "#d5efef"},
                    )
                    for parent in stage["Parent IDs"]:
                        ax.annotate(
                            "",
                            xy,
                            xytext=points[parent],
                            arrowprops={
                                "arrowstyle": "->",
                                "shrinkA": 34,
                                "shrinkB": 34,
                            },
                        )
                ax.set(
                    xlim=(-0.5, max(levels) + 0.5),
                    ylim=(-0.5, max(levels.values()) - 0.5),
                    title=f"Spark DAG · {path.name} · Job {job['Job ID']}",
                )
                ax.axis("off")
                fig.savefig(out / "dag.png", dpi=150)
                plt.close(fig)
                return '<h2>Пример графа стадий Spark</h2><img src="dag.png" alt="DAG">'
    return ""


def report(root=ROOT, out=OUT):
    base = read(out / "results.json")
    models = base["metrics"]
    models["User-KNN"] = read(root / "ranking/metrics.json")["test"][0]
    models["Hybrid"] = read(root / "hybrid/metrics.json")
    if (
        base["stats"]["cutoff"] != CUTOFF
        or len({m["users"] for m in models.values()}) != 1
    ):
        raise ValueError("Incompatible evaluation populations")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, key in zip(axes, ("precision", "ndcg")):
        bars = ax.barh(
            list(models),
            [m[key] for m in models.values()],
            color=["#9caec1", "#5083bd", "#307782", "#10834d"],
        )
        ax.bar_label(bars, fmt="%.4f", padding=4)
        ax.margins(x=0.28)
        ax.set_title(key.upper() + "@20")
    fig.savefig(out / "comparison.png", dpi=150)
    plt.close(fig)
    rows = "".join(
        f"<tr><td>{name}</td><td>{m['precision']:.2%}</td><td>{m['ndcg']:.4f}</td></tr>"
        for name, m in models.items()
    )
    (out / "dashboard.html").write_text(
        f"""<!doctype html><meta charset="utf-8">
    <title>Yambda 50M</title><style>body{{font:18px system-ui;max-width:1000px;margin:auto}}
    img{{max-width:100%}}td,th{{padding:8px 18px;text-align:left}}</style>
    <h1>Yambda 50M · новые треки</h1>
    <p>Событий: {base["stats"]["raw"]:,}. Пользователей в тесте: {models["ALS"]["users"]:,}.</p>
    <img src="comparison.png" alt="Сравнение моделей">
    <table><tr><th>Модель</th><th>Precision@20</th><th>NDCG@20</th></tr>{rows}</table>
    <h2>События</h2><img src="events.png" alt="Распределение событий">{spark_graph(events_dir=root / "work/spark-events", out=out)}""",
        encoding="utf-8",
    )
    print(out / "dashboard.html")


if __name__ == "__main__":
    report()
