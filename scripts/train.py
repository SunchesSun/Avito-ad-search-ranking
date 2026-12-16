"""Два временных среза и обучение на всех пяти днях."""

from time import perf_counter

import features
import numpy as np
import ranking as r
import rankset
from catboost import CatBoostRanker

NAME = "ranking"
FOLDER = r.MODELS / NAME


def fit_tree(train, x):
    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        leaf_estimation_method="Newton",
        leaf_estimation_iterations=3,
        iterations=220,
        depth=7,
        learning_rate=0.08,
        l2_leaf_reg=3,
        random_seed=42,
        thread_count=6,
        allow_writing_files=False,
        verbose=False,
    )
    target = train.target / train.search_id.map(r.dcg(train, train.target))
    return model.fit(x, target, group_id=train.search_id)


def validate(d, x, vectors, cut):
    train = d[d.day < cut]
    valid = d[d.day == 2] if cut == 2 else d[d.day >= 3]
    tree = fit_tree(train, x.loc[train.index])
    scores = tree.predict(x.loc[valid.index])
    neural = rankset.fit(d, x, vectors, cut)
    values = r.ndcg(valid, 3 * scores + neural)
    if cut == 3:
        assert len(values) == 12335
    days = valid.groupby("search_id").day.first()
    print(values.groupby(days).agg(["size", "mean"]))
    print(f"NDCG@10 {values.mean():.8f}", flush=True)
    values.to_frame("ndcg").to_parquet(FOLDER / f"validation_{cut}.parquet")


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    d = r.data()
    start = perf_counter()
    x = features.matrix(d)
    vectors = features.embeddings(d)
    print(f"Признаки за {perf_counter() - start:.1f} с", flush=True)
    for cut in [2, 3]:
        start = perf_counter()
        validate(d, x, vectors, cut)
        print(f"Проверка с дня {cut} за {perf_counter() - start:.1f} с", flush=True)
    start = perf_counter()
    print("Обучение на днях 0–4", x.shape, flush=True)
    tree = fit_tree(d, x)
    tree.save_model(str(FOLDER / "catboost.cbm"))
    rankset.fit(d, x, vectors, 5)
    print(f"Финальное обучение за {perf_counter() - start:.1f} с", flush=True)


if __name__ == "__main__":
    main()
