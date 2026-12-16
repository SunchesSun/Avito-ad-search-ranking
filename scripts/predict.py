"""Загрузка ранжировщиков, прогноз и проверка упакованного ответа."""

import base64
import hashlib
import zlib

import features
import numpy as np
import pandas as pd
import ranking as r
import rankset
import torch
from catboost import CatBoostRanker
from pack_submission import INDEX_DTYPES, index_format
from train import FOLDER, NAME


def predict(test):
    tree = CatBoostRanker().load_model(str(FOLDER / "catboost.cbm"))
    x = features.matrix(test)
    assert list(x.columns) == tree.feature_names_
    scores = tree.predict(x)
    state = torch.load(FOLDER / "rankset.pt", map_location="cpu", weights_only=True)
    net = rankset.RankSet(len(state["thresholds"]))
    net.load_state_dict(state["weights"])
    z = rankset.encode(x, None, state["thresholds"])
    return 3 * scores + rankset.Batches(features.embeddings(test), test, z).predict(net)


def verify():
    keys = pd.read_csv(
        r.ROOT / "data/raw/test.csv.gz", usecols=r.KEY, dtype=str, keep_default_na=False
    ).sort_values(r.KEY, ignore_index=True)
    csv = r.OUT / f"{NAME}.csv"
    txt = r.OUT / f"{NAME}-top10.txt"
    saved = pd.read_csv(
        csv, dtype=dict.fromkeys(r.KEY, str), float_precision="round_trip"
    )
    saved.sort_values(r.KEY, ignore_index=True, inplace=True)
    assert len(saved) == 979632 and saved.search_id.nunique() == 29368
    assert keys.equals(saved[r.KEY]) and not keys.duplicated().any()
    assert np.isfinite(saved.score).all()
    # Внутри выдачи строки уже отсортированы по строковому item_id.
    sizes = saved.groupby("search_id", sort=False).size().to_numpy()
    header, fingerprint, payload = txt.read_text().splitlines()
    ref = (r.ROOT / "data/raw/packed_sample_submission.csv").read_text().splitlines()
    assert [header, fingerprint] == ref[:2]
    raw = zlib.decompress(base64.b64decode(payload, validate=True))
    positions = np.frombuffer(raw, dtype=INDEX_DTYPES[index_format(sizes.max())])
    assert len(positions) == sum(np.minimum(sizes, 10)) == 287393
    expected = np.concatenate(
        [
            np.argsort(-group, kind="stable")[:10]
            for group in np.split(saved.score.values, sizes.cumsum()[:-1])
        ]
    )
    np.testing.assert_array_equal(positions, expected)
    print(len(saved), "пар,", len(sizes), "выдач,", len(positions), "позиций")
    for path in (csv, txt):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    torch.set_num_threads(4)
    test = r.data(test=True)
    scores = predict(test)
    r.submit(test, scores, NAME)
    verify()


if __name__ == "__main__":
    main()
