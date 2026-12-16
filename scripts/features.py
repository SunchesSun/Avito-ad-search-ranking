"""Семантическая близость и общая матрица ранжировщиков."""

import language
import market
import numpy as np
import pandas as pd
import ranking as r
from threadpoolctl import threadpool_limits


def embeddings(d):
    split = "train" if "target" in d else "test"
    with np.load(r.CACHE / f"frida_{split}.npz") as archive:
        assert np.array_equal(archive["keys"], pd.util.hash_pandas_object(d[r.KEY]))
        return archive["emb"], *archive["ids"]


def semantic_features(d):
    emb, queries, titles = embeddings(d)
    cols = ["cos","central","near","best5",
        "near_price","near_age","near_pctr","cheap_share","cos_resid","top_price"]
    
    out = np.empty((len(d), len(cols)), "f")
    attrs = np.column_stack(
        [np.log1p(d.price), np.log1p(d.item_age_days), d.pctr]
    ).astype("f")
    start = 0
    with threadpool_limits(1, "blas"):
        for n in d.groupby("search_id", sort=False).size():
            rows = slice(start, start + n)
            t = emb[titles[rows]].astype("f")
            q = emb[queries[rows]].astype("f")
            cos = (q * t).sum(1)
            sim = t @ t.T
            a = attrs[rows]
            if n > 1:
                np.fill_diagonal(sim, -10)
            weights = np.exp(18 * (sim - sim.max(1, keepdims=True)))
            weights /= weights.sum(1, keepdims=True)
            k = min(n - 1 if n > 1 else 1, 5)
            top = np.partition(sim, -k, axis=1)[:, -k:]
            ref = np.exp(14 * (cos - cos.max()))
            out[rows] = np.column_stack(
                [
                    cos,
                    t @ t.mean(0),
                    top.max(1),
                    top.mean(1),
                    a - weights @ a,
                    (weights * (a[:, None, 0] < a[None, :, 0])).sum(1),
                    cos - weights @ cos,
                    a[:, 0] - ref @ a[:, 0] / ref.sum(),
                ]
            )
            start += n
    x = pd.DataFrame(out, index=d.index, columns=cols)
    for name in ["cos", "central", "best5"]:
        g = x[name].groupby(d.search_id, sort=False)
        x[name + "_rank"] = g.rank(pct=True)
        x[name + "_gap"] = x[name] - g.transform("max")
        x[name + "_delta"] = x[name] - g.transform("mean")
        x[name + "_std"] = g.transform("std")
        x[name + "_z"] = x[name + "_delta"] / (x[name + "_std"] + 0.001)
    return x.astype("f")


def semantic(d):
    return r.cached(d, semantic_features, "semantic")


def matrix(d):
    """Одна и та же таблица для CatBoost и RankSet."""
    semantic_x = semantic(d)
    more = r.cached(
        d, lambda frame: market.competition(frame, semantic_x), "competition"
    )
    repeats = r.cached(d, market.repeats, "repeats")
    blocks = [
        r.features(d).drop(columns=["location_id_share", "location_id_best"]),
        r.cached(d, language.fuzzy, "fuzzy"),
        semantic_x,
        market.market(d),
        more,
        repeats,
        language.features(d),
    ]
    x = pd.concat(blocks, axis=1)
    return x
