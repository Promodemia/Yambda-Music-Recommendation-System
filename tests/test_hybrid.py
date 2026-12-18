import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import hybrid
import tune


@pytest.mark.parametrize("failure", ["interrupt", "schema", "broken"])
def test_mapping(tmp_path, monkeypatch, failure):
    target = tmp_path / "work/raw/artist.parquet"
    monkeypatch.setattr(hybrid, "ART", target)
    calls = []

    def fetch(url, path):
        calls.append(url)
        assert path.parent == target.parent and path != target
        path.write_bytes(b"partial")
        if len(calls) == 1:
            if failure == "interrupt":
                raise OSError("offline")
            if failure == "schema":
                pq.write_table(pa.table({"item_id": [1]}), path)
            return
        pq.write_table(pa.table({"item_id": [1], "artist_id": [2]}), path)

    monkeypatch.setattr(hybrid.urllib.request, "urlretrieve", fetch)
    with pytest.raises((OSError, ValueError)):
        hybrid.ensure_artists()
    assert not list(target.parent.iterdir())
    target.write_bytes(b"bad cache")
    hybrid.ensure_artists()
    hybrid.ensure_artists()
    assert len(calls) == 2 and pq.read_table(target).num_rows == 1


def test_union():
    sources = []
    for start in [0, 100, 140, 180, 210]:
        s = np.zeros((2, 241))
        s[:, start:] = np.arange(241 - start, 0, -1)
        sources.append(s)
    r, c = hybrid.candidate_indices(sources, ([], []))
    for row in range(2):
        np.testing.assert_array_equal(c[r == row], np.arange(240))
    r, c = hybrid.candidate_indices([sources[0]] * 5, ([0], [0]))
    assert len(c) == 200 and 0 not in c[r == 0] and 0 in c[r == 1]


@pytest.mark.parametrize("cut,end", [(18200000, 22102085), (22102085, 26000001)])
def test_history(tmp_path, monkeypatch, cut, end):
    events = tmp_path / "events.parquet"
    monkeypatch.setattr(tune, "SAVE", tmp_path)
    monkeypatch.setattr(tune, "download", lambda *_: events)
    monkeypatch.setattr(hybrid, "ART", tmp_path / "artists.parquet")
    pq.write_table(pa.table({"item_id": range(6), "artist_id": range(6)}), hybrid.ART)

    def sample(extra):
        data = [(j, j, "like", 0, cut - 5) for j in range(6)] + [
            (0, 1, "dislike", 0, cut - 2),
            (0, 1, "undislike", 0, cut - 2),
            (0, 2, "dislike", 0, cut - 2),
            (0, 2, "undislike", 0, cut - 1),
            (0, 0, "like", 0, cut),
            (0, 3, "listen", 51, cut),
            (0, 4, "listen", 50, cut),
            (0, 5, "like", 0, end),
            (8, 3, "like", 0, cut),
            (0, 8, "like", 0, cut),
        ] + extra
        names = ["uid", "item_id", "event_type", "played_ratio_pct", "timestamp"]
        pq.write_table(pa.table(dict(zip(names, map(list, zip(*data))))), events)
        u, i, x, y, users, items, counts = hybrid.features(cut, end)
        assert x.shape[1] == 11
        return {(users[a], items[b]): (v, label) for a,b,v,label in zip(u,i,x,y)}, counts

    before, counts = sample([])
    assert counts.sum() == 1 and before[0, 3][1] == 1
    assert set(before) == {(0, j) for j in (2, 3, 4, 5)}
    after, counts = sample([(0, 2, "like", 0, end - 1), (1, 2, "like", 0, cut),
                            (0, 3, "dislike", 0, cut)])
    assert counts.sum() == 3 and (1, 2) in after
    assert before[0, 2][1] == 0 and after[0, 2][1] == 1
    for key in before:
        np.testing.assert_allclose(before[key][0], after[key][0], atol=1e-5)
