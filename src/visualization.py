import matplotlib

matplotlib.use("Agg")
import html

import matplotlib.pyplot as plt

from src.config import OUT


def render(metrics, events, OUT=OUT):
    keys = ["precision", "recall", "ndcg", "hit_rate", "coverage"]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = range(len(keys))
    for i, (name, m) in enumerate(metrics.items()):
        ax.bar(
            [j + (i - 0.5) * 0.35 for j in x],
            [m[k] for k in keys],
            width=0.35,
            label=name,
        )
    ax.set_xticks(list(x), keys)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "metrics.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(list(events), list(events.values()))
    ax.set_ylabel("Events")
    fig.tight_layout()
    fig.savefig(OUT / "events.png")
    plt.close(fig)
    (OUT / "dashboard.html").write_text(
        '<meta charset="utf-8"><h1>Yambda 50M</h1><img width="800" src="metrics.png"><img width="800" src="events.png"><pre>'
        + html.escape(str(metrics))
        + "</pre>",
        encoding="utf-8",
    )
