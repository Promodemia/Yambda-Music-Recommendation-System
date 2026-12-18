"""Temporal validation and final user-neighbour ranking on Yambda 50M."""

import json
import time

import duckdb
import numpy as np
from scipy.sparse import csr_matrix

from src.config import CUTOFF as TEST
from src.config import ROOT, K
from src.download import download

SAVE = ROOT / "ranking"
VALID = 18_200_000
db = duckdb.connect(config={"threads": 6, "memory_limit": "8GB"})


def prepare(cut, end):
    SAVE.mkdir(exist_ok=True)
    db.read_parquet(str(download(None, SAVE))).create_view("events", replace=True)
    print("Preparing", cut, flush=True)
    # Index known users and items using only historic positives.
    db.execute(f"""
    create or replace temp table pairs as
    with data as (
      select uid,item_id,event_type e,played_ratio_pct p,timestamp t,
             event_type='like' or (event_type='listen' and played_ratio_pct>50) pos
      from events where timestamp < {end}
    )
    select uid,item_id,
      count(*) filter(pos and t<{cut})::int n,
      bool_or(pos and t>={cut}) future,
      max(t) filter(pos and t<{cut}) last_pos,
      min(t) filter(pos and t<{cut}) first_pos,
      count(*) filter(t<{cut} and e='listen' and p<=15)::int skips,
      sum(case when t>={cut} or e!='listen' then 0
               when p<=15 then -1 when p<=35 then -0.3 when p<=50 then 0
               when p<=75 then 0.6 when p<95 then 1 else 1.5 end)::float plays,
      max(t) filter(t<{cut} and e='like') > coalesce(max(t) filter(t<{cut} and e='unlike'),-1) liked,
      max(t) filter(t<{cut} and e='dislike') >= coalesce(max(t) filter(t<{cut} and e='undislike'),-1) banned
    from data group by uid,item_id
    """)
    db.execute("""
    create or replace temp table users as select uid,(row_number() over(order by uid)-1)::int u
    from (select distinct uid from pairs where n>0);
    create or replace temp table tracks as select item_id,(row_number() over(order by pop desc,item_id)-1)::int i
    from (select item_id,count(*) pop from pairs where n>0 group by item_id)
    """)
    a = db.sql("""select u,i,n,future,plays,skips,coalesce(first_pos,0)::int first_t,coalesce(liked,false) liked,
      coalesce(banned,false) banned,coalesce(last_pos,0)::int t
      from pairs join users using(uid) join tracks using(item_id)""").fetchnumpy()
    ids = [
        db.sql(f"select {name} from {table} order by {key}").fetchnumpy()[name]
        for name, table, key in [("uid", "users", "u"), ("item_id", "tracks", "i")]
    ]
    return a, ids


def experiment(cut, end, choices, final=False):
    a, (uids, items) = prepare(cut, end)
    u, i, n = a["u"], a["i"], a["n"]
    size = len(uids), len(items)

    def matrix(values):
        x = csr_matrix((values.astype("f"), (u, i)), shape=size)
        x.eliminate_zeros()
        return x

    truth = matrix((n == 0) & a["future"])
    rows = np.flatnonzero(truth.getnnz(axis=1))
    print(size, len(rows), truth.nnz, flush=True)
    if final:
        assert (len(rows), truth.nnz, size[1], int((n > 0).sum())) == (
            8998,
            1336690,
            570027,
            7495635,
        )
    width = min(30000, size[1])
    excluded = matrix((n > 0) | a["banned"])[:, :width]
    penalty = matrix(np.clip(-a["plays"], 0, 3) * (n == 0))[:, :width]
    age = (cut - a["t"]).astype("f") / 1e6
    results = []
    first_age = (cut - a["first_t"]).astype("f") / 1e6
    for skip, decay, power, window, short in choices:
        play = a["plays"] + (1 - short) * a["skips"].astype("f")
        rating = np.where(n > 0, np.maximum(0.15, play + 4 * a["liked"]), 0)
        rating[a["banned"]] = 0
        weight = np.log1p(rating) * np.exp2(-age / decay)
        x = matrix(weight)
        # Inverse frequency weighting reduces similarity due to global hits.
        freq = x.getnnz(axis=0)
        z = x.multiply((1 + freq.astype("f")) ** (-0.25)).tocsr()
        norm = np.sqrt(z.multiply(z).sum(axis=1).A1)
        z = z.multiply((1 / np.maximum(norm, 0.01))[:, None]).tocsr()
        votes = matrix(
            (rating > 0)
            * np.exp2(-(age if not window else first_age) / (window or 1.2))
        )[:, :width]
        predictions = []
        scores = []
        for batch in np.array_split(rows, 40):
            sim = (z[batch] @ z.T).toarray()
            sim[np.arange(len(batch)), batch] = 0
            near = np.argpartition(-sim, 200)[:, :200]
            idx = np.arange(len(batch))[:, None]
            neighbors = csr_matrix(
                (
                    (sim[idx, near] ** power).ravel(),
                    (np.repeat(idx.ravel(), 200), near.ravel()),
                ),
                shape=sim.shape,
            )
            score = (neighbors @ votes).toarray()
            score /= 1 + skip * penalty[batch].toarray()
            score[excluded[batch].nonzero()] = -np.inf
            top = np.argpartition(-score, K)[:, :K]
            top = top[idx, np.argsort(-score[idx, top])]
            predictions.append(top)
            scores.append(score[idx, top])
        pred = np.vstack(predictions)
        hits = np.asarray(truth[np.repeat(rows, K), pred.ravel()]).reshape(-1, K)
        discount = 1 / np.log2(np.arange(K) + 2)
        count = truth.getnnz(axis=1)[rows]
        metrics = {
            "params": [skip, decay, power, window, short],
            "precision": float(hits.mean()),
            "ndcg": float(
                np.mean((hits @ discount) / discount.cumsum()[np.minimum(count, K) - 1])
            ),
            "users": len(rows),
            "hits": float(hits.sum(axis=1).mean()),
        }
        print(metrics, flush=True)
        results.append(metrics)
        if final:
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq.write_table(
                pa.table(
                    {
                        "uid": np.repeat(uids[rows], K),
                        "item_id": items[pred.ravel()],
                        "rank": np.tile(np.arange(1, K + 1), len(rows)),
                        "score": np.vstack(scores).ravel(),
                    }
                ),
                SAVE / "top20.parquet",
            )
    return results


def select_best(trials):
    assert len(trials) == 4 and all(m["users"] == 7645 for m in trials)
    return max(trials, key=lambda m: m["precision"] + m["ndcg"])


if __name__ == "__main__":
    started = time.perf_counter()
    trials = experiment(
        VALID,
        TEST,
        [
            (0.5, 4, 2, 0, 1),
            (0.1, 4, 2, 0.75, 0.5),
            (0.05, 3, 1.5, 0.35, 0.25),
            (0.25, 6, 2, 1.8, 1.5),
        ],
    )
    best = select_best(trials)
    test = experiment(TEST, 26000001, [best["params"]], True)
    db.read_parquet(str(SAVE / "top20.parquet")).create_view("pred")
    check = db.sql("""
      select count(*),count(distinct (uid,item_id)),count(distinct uid),
             count(*) filter(n>0 or banned),count(*) filter(future)
      from pred left join pairs using(uid,item_id)
    """).fetchall()[0]
    assert check[:4] == (8998 * K, 8998 * K, 8998, 0), check
    assert np.isclose(check[4] / check[0], test[0]["precision"])
    elapsed = time.perf_counter() - started
    (SAVE / "metrics.json").write_text(
        json.dumps({"validation": trials, "test": test, "user_knn_seconds": elapsed}, indent=2)
    )
