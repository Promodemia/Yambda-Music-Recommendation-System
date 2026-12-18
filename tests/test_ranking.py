import json

import tune


def test_validation_only():
    saved = json.loads((tune.SAVE / "metrics.json").read_text())
    trials = saved["validation"]
    best = tune.select_best(trials)
    assert best["params"] == saved["test"][0]["params"] == [0.25, 6, 2, 1.8, 1.5]
    assert tune.select_best([
        dict(best, precision=p, ndcg=n)
        for p, n in [(0.3, 0), (0, 0.3), (0.2, 0.2), (0, 0)]
    ])["precision"] == 0.2
