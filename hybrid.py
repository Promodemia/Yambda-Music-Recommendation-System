"""Hybrid retrieval and chronological CatBoost ranking."""

import os
import time
import tempfile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
import urllib.request

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostRanker
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

from tune import ROOT, TEST, VALID, K, db, prepare

OUT = ROOT / "hybrid"
ART = ROOT / "work/raw/artist.parquet"


LIMITS = (100, 40, 40, 30, 30)


def candidate_indices(sources, mask):
    r = np.arange(len(sources[0]))[:, None]
    candidates = []
    for source, k in zip(sources, LIMITS, strict=True):
        s = source.copy()
        s[mask] = -np.inf
        candidates.append(np.argpartition(-s, min(k, s.shape[1] - 1))[:, :k])
    cols = np.hstack(candidates)
    rr, cc = np.unique(
        np.stack((np.broadcast_to(r, cols.shape).ravel(), cols.ravel())), axis=1
    )
    allowed = np.ones(sources[0].shape, dtype=bool)
    allowed[mask] = False
    keep = allowed[rr, cc]
    return rr[keep], cc[keep]


def features(cut, end):
    a, (users, items) = prepare(cut, end)
    u, i = a["u"], a["i"]
    pos = a["n"] > 0
    size = len(users), len(items)

    def mat(data):
        result = csr_matrix((data.astype("f"), (u, i)), shape=size)
        result.eliminate_zeros()
        return result

    truth = mat(~pos & a["future"])
    rows = np.flatnonzero(truth.getnnz(axis=1))
    seen = mat(pos | a["banned"])
    skip = mat(a["skips"])
    age = (cut - a["t"]).astype("f") / 1e6
    first = (cut - a["first_t"]).astype("f") / 1e6
    rating = np.maximum(0.15, a["plays"] - 0.5 * a["skips"] + 4 * a["liked"])
    weight = np.log1p(rating) * (pos & ~a["banned"])
    x = mat(weight * np.exp2(-age / 6))
    recent = mat(weight * np.exp2(-age / 0.45))
    fresh = mat((weight > 0) * np.exp2(-first / 1.8))
    # Combine popular and emerging titles, without using future popularity.
    trend = mat(pos * np.exp2(-first / 0.3)).sum(0).A1
    pool = np.union1d(np.arange(min(20000, len(items))), np.argsort(-trend)[:16000])
    db.read_parquet(str(ART)).create_view("artists", replace=True)
    links = db.sql(
        """select i,artist_id from tracks join artists using(item_id)"""
    ).fetchnumpy()
    artist = np.unique(links["artist_id"], return_inverse=True)[1]
    mapping = csr_matrix((np.ones(len(artist), "f"), (links["i"], artist)),
                         shape=(len(items), int(artist.max()) + 1))
    affinity = x @ mapping
    current = recent @ mapping
    to_artist = mapping[pool].T.tocsr()
    print("ALS", size, len(rows), truth.nnz, flush=True)
    als = AlternatingLeastSquares(
        factors=48,
        iterations=8,
        alpha=8,
        regularization=0.15,
        num_threads=6,
        random_state=42,
        use_gpu=False,
    )
    als.fit(x, show_progress=False)
    factors = als.item_factors[pool].T.copy()
    freq = x.getnnz(axis=0).astype("f") + 1
    z = x.multiply(freq ** (-0.25)).tocsr()
    norm = np.sqrt(z.multiply(z).sum(1).A1)
    z = z.multiply((1 / np.maximum(norm, 0.01))[:, None]).tocsr()
    # Item cosine vote: recent profile times the normalized item Gram matrix.
    unit = x.multiply(1 / np.maximum(0.01, np.sqrt(x.multiply(x).sum(0).A1))).tocsr()
    targets = unit[:, pool]
    votes = fresh[:, pool]
    popularity = fresh.sum(0).A1
    parts = []
    print("Candidates", len(pool), flush=True)
    for b in np.array_split(rows, min(64, len(rows))):
        r = np.arange(len(b))[:, None]
        sim = (z[b] @ z.T).toarray()
        sim[r, b[:, None]] = 0
        k = min(200, len(users) - 1)
        near = np.argpartition(-sim, k)[:, :k]
        neighbors = csr_matrix(
            ((sim[r, near] ** 2).ravel(), (np.repeat(r.ravel(), k), near.ravel())),
            shape=sim.shape,
        )
        knn = (neighbors @ votes).toarray()
        latent = als.user_factors[b] @ factors
        cosine = ((recent[b] @ unit.T) @ targets).toarray()
        fans = (affinity[b] @ to_artist).toarray()
        fans_now = (current[b] @ to_artist).toarray()
        hot = np.broadcast_to(trend[pool], knn.shape)
        artist_score = (fans_now + 0.1 * fans) * np.sqrt(hot + 0.01)
        mask = seen[b][:, pool].nonzero()
        rr, cc = candidate_indices((knn, latent, cosine, artist_score, hot), mask)
        user, item = b[rr], pool[cc]
        values = [m[rr, cc] for m in (knn, latent, cosine, fans, fans_now, hot)]
        values.extend(
            [
                freq[item],
                popularity[item],
                trend[item] / (1 + popularity[item]),
                np.asarray(skip[user, item]).ravel(),
                norm[user],
            ]
        )
        parts.append(
            (user, item, np.column_stack(values), np.asarray(truth[user, item]).ravel())
        )
    return (
        *[np.concatenate(v) for v in zip(*parts)],
        users,
        items,
        truth.getnnz(axis=1),
    )


def validate_artists(path):
    with path.open("rb") as stream, pq.ParquetFile(stream) as file:
        columns = ["item_id", "artist_id"]
        if not set(columns).issubset(file.schema_arrow.names) or not file.metadata.num_rows:
            raise ValueError("Invalid artist mapping")
        for _ in file.iter_batches(columns=columns):
            pass  # Decode all row groups, not just the footer.


def ensure_artists():
    ART.parent.mkdir(parents=True, exist_ok=True)
    try:
        validate_artists(ART)
        return
    except (OSError, ValueError, pa.ArrowInvalid):
        pass
    with tempfile.NamedTemporaryFile(dir=ART.parent, delete=False) as tmp:
        path = ART.parent / tmp.name
    try:
        urllib.request.urlretrieve(
            "https://huggingface.co/datasets/yandex/yambda/resolve/"
            "4dcfdd370180347ac75f6ece07d76cac196e3da4/artist_item_mapping.parquet",
            path,
        )
        validate_artists(path)
        path.replace(ART)
    finally:
        path.unlink(missing_ok=True)


def run():
    started = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    ensure_artists()
    group, _, x, y, *_ = features(VALID, TEST)
    print("Training CatBoost", x.shape, flush=True)
    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        depth=6,
        iterations=120,
        learning_rate=0.13,
        thread_count=6,
        random_seed=42,
        allow_writing_files=False,
        verbose=30,
    )
    start = time.perf_counter()
    model.fit(x, y, group_id=group)
    elapsed = time.perf_counter() - start
    model.save_model(str(OUT / "ranker.cbm"))
    del x, y
    evaluate(model, elapsed, started)


def evaluate(model, elapsed, started):
    u, i, x, y, users, items, count = features(TEST, 26000001)
    score = model.predict(x)
    order = np.lexsort((i, -score, u))
    ids, start, length = np.unique(u[order], return_index=True, return_counts=True)
    assert len(ids) == 8998 and count.sum() == 1336690 and length.min() >= K
    top = order[start[:, None] + np.arange(K)]
    hits = y[top]
    d = 1 / np.log2(2 + np.arange(K))
    metrics = {
        "ranker_fit_seconds": elapsed,
        "users": len(ids),
        "precision": float(hits.mean()),
        "hits": int(hits.sum()),
        "mean_hits": float(hits.sum() / len(ids)),
        "hit_rate": float(hits.any(1).mean()),
        "recall": float(np.mean(hits.sum(1) / count[ids])),
        "ndcg": float(np.mean((hits @ d) / d.cumsum()[np.minimum(count[ids], K) - 1])),
        "coverage": len(np.unique(i[top])) / len(items),
        "oracle_precision": float(
            np.minimum(K, np.add.reduceat(y[order], start)).mean() / K
        ),
    }
    idx = top.ravel()
    result = pa.table(
        {
            "uid": users[u[idx]],
            "item_id": items[i[idx]],
            "rank": np.tile(np.arange(1, K + 1), len(ids)),
            "score": score[idx],
        }
    )
    db.register("predictions", result)
    check = db.sql("""select count(distinct (uid,item_id)),count(*) filter(n>0 or banned),
                    count(*) filter(future) from predictions left join pairs using(uid,item_id)""").fetchall()[
        0
    ]
    assert check == (len(idx), 0, metrics["hits"]), check
    pq.write_table(result, OUT / "top20.parquet")
    metrics["hybrid_seconds"] = time.perf_counter() - started
    print(metrics)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    run()
