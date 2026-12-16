import re
from functools import lru_cache

import numpy as np
import pandas as pd
from prepare import CACHE, KEY, ROOT, data  # noqa: F401

CAT = ["category", "location_id"]
BASE = CAT + [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
MODELS = ROOT / "artifacts/models"
OUT = ROOT / "artifacts/submissions"


def dcg(df, score):
    # data() сортирует строки по строковому item_id. При равенстве сохраняем порядок.
    order = pd.DataFrame({"g": df.search_id, "s": np.asarray(score)}).sort_values(
        ["g", "s"], ascending=[True, False], kind="stable"
    )
    pos = order.groupby("g", sort=False).cumcount()
    gain = df.target.loc[order.index].where(pos < 10, 0) / np.log2(pos + 2)
    return gain.groupby(order.g, sort=False).sum()


def ndcg(df, score):
    ideal = dcg(df, df.target)
    return dcg(df, score) / ideal[ideal > 0]


def context(d):
    x = d[BASE].astype("float32").copy()
    g = d.groupby("search_id", sort=False)
    x["n"] = g.pctr.transform("size")
    for c in ["pctr", "price", "item_age_days"]:
        x[c + "_rank"] = g[c].rank(pct=True)
        med = g[c].transform("median")
        x[c + "_med"] = med
        x[c + "_delta"] = (
            d[c] - med
            if c == "pctr"
            else np.log1p(d[c].clip(lower=0)) - np.log1p(med.clip(lower=0))
        )
    x["pctr_gap"] = g.pctr.transform("max") - d.pctr
    x["pctr_std"] = g.pctr.transform("std")
    x["pctr_pos"] = g.pctr.rank(ascending=False)
    for c in ["location_id", "price", "title"]:
        cnt = d.groupby(["search_id", c], sort=False).pctr.transform("size")
        x[c + "_share"] = cnt / x.n
        x[c + "_best"] = cnt / cnt.groupby(d.search_id).transform("max")
    x["budget_gap"] = d.price_vs_user_logcat_median_7d.abs()
    x["budget_rank"] = x.budget_gap.groupby(d.search_id).rank(pct=True)
    return x.astype("float32")


@lru_cache(maxsize=16384)
def tokens(s):
    return re.findall(r"[а-яa-z]+|\d+", s.lower().replace("ё", "е"))


def match(q, t):
    a, b = tokens(q), tokens(t)
    qa, tb = set(a), set(b)
    qs, ts = "".join(a), "".join(b)
    num = {w for w in qa if w.isdigit()}
    grams = {qs[i : i + 3] for i in range(len(qs) - 2)}
    common = len(qa & tb)
    return (
        len(t),
        len(b),
        len(qs),
        len(a),
        common,
        common / max(len(qa), 1),
        common / max(len(tb), 1),
        len(qa - tb),
        len(tb - qa),
        len(num),
        len(num - tb),
        sum(w.isdigit() for w in b),
        qs == ts,
        ts.startswith(qs),
        qs in ts,
        ts.find(qs),
        sum(w in ts for w in qa) / max(len(qa), 1),
        sum(w[:4] in ts for w in qa) / max(len(qa), 1),
        sum(w in ts for w in grams) / max(len(grams), 1),
        sum(c.isupper() for c in t) / max(len(t), 1),
        len(t) - len(ts),
    )


def text_features(d):
    cols = ["title_len","words","qlen","qwords","common",
        "recall","precision","missing","extra","numbers","missed_num",
        "t_numbers","exact","prefix","contains","offset","substr",
        "stem","trigrams","caps","punctuation"]
    
    vals = np.empty((len(d), len(cols)), np.float32)
    for i, (q, t) in enumerate(zip(d["query"].fillna(""), d.title.fillna(""))):
        vals[i] = match(q, t)
    x = pd.DataFrame(vals, index=d.index, columns=cols)
    for c in ["trigrams", "recall", "title_len", "precision"]:
        g = x[c].groupby(d.search_id, sort=False)
        x[c + "_rel"] = x[c] - g.transform("mean")
    return x.astype("float32")


def enriched(d, x):
    x = x.copy()
    for c in ["price", "item_age_days", "pctr", "title_len"]:
        g = d.search_id
        a = x[c] if c == "pctr" else np.log1p(x[c].clip(lower=0))
        avg = a.groupby(g).transform("mean")
        std = a.groupby(g).transform("std")
        x[c + "_z"] = (a - avg) / (std + 1e-5)
        x[c + "_spread"] = std
        x[c + "_dist"] = (a - avg).abs()
    x["age_round_count"] = d.groupby(
        ["search_id", d.item_age_days.round(2)]
    ).pctr.transform("size")
    x["age_rank"] = d.groupby("search_id").item_age_days.rank()
    x["price_pos"] = d.groupby("search_id").price.rank()
    x["pctr_ratio"] = d.pctr / (x.pctr_med + 0.0001)
    x["price_diff_rank"] = (
        d.price.fillna(0).groupby(d.search_id).rank(pct=True) - x.pctr_rank
    )
    x["budget_rel"] = x.budget_gap - x.budget_gap.groupby(d.search_id).transform("min")
    x["logcat_rel"] = d.user_logcat_views_7d - d.groupby(
        "search_id"
    ).user_logcat_views_7d.transform("mean")
    return x.astype("float32")


def catfit(d, x, n):
    from catboost import CatBoostRegressor

    y = d.target / d.search_id.map(dcg(d, d.target))
    m = CatBoostRegressor(
        loss_function="Poisson",
        iterations=n,
        learning_rate=0.09,
        depth=7,
        random_seed=42,
        thread_count=8,
        allow_writing_files=False,
        verbose=100,
        boost_from_average=False,
    )
    m.fit(x, y)
    return m


def cached(d, fn, name):
    split = "train" if "target" in d else "test"
    path = CACHE / f"{name}_{split}.parquet"
    if not path.exists():
        fn(d).to_parquet(path)
    x = pd.read_parquet(path)
    assert x.index.equals(d.index)
    return x


def features(d):
    x = pd.concat([context(d), cached(d, text_features, "text")], axis=1)
    return enriched(d, x)


def predict(model, x):
    return model.predict(x, prediction_type="Exponent", thread_count=6)


def submit(test, score, name):
    from pack_submission import align_predictions, pack_submission

    OUT.mkdir(exist_ok=True, parents=True)
    sample = pd.read_csv(
        ROOT / "data/raw/sample_submission.csv", usecols=KEY, dtype=str
    )
    result = align_predictions(sample, test[KEY].assign(score=score))
    path = OUT / (name + ".csv")
    result.to_csv(path, index=False)
    saved = pd.read_csv(
        path, dtype=dict.fromkeys(KEY, str), float_precision="round_trip"
    )
    compact = pack_submission(align_predictions(test[KEY], saved))
    reference = (
        (ROOT / "data/raw/packed_sample_submission.csv").read_text().splitlines()
    )
    assert compact.splitlines()[:2] == reference[:2]
    packed = OUT / (name + "-top10.txt")
    packed.write_text(compact, encoding="ascii")
    print(
        len(result),
        "пар,",
        test.search_id.nunique(),
        "выдач,",
        packed.relative_to(ROOT),
    )


def evaluate(d, p, name):
    scores = ndcg(d, p)
    scores.to_frame("ndcg").to_parquet(CACHE / (name + "_val.parquet"))
    print("NDCG@10", round(scores.mean(), 8))
    return scores.groupby(d.groupby("search_id").day.first()).agg(["size", "mean"])
