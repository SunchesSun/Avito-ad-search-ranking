"""Чтение данных и замороженные эмбеддинги mini-FRIDA."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/processed/ranking"
KEY = ["search_id", "item_id"]


def prepare():
    CACHE.mkdir(exist_ok=True, parents=True)
    for name in ["train", "test"]:
        path = CACHE / f"{name}.parquet"
        if path.exists():
            continue
        df = pd.read_csv(
            ROOT / f"data/raw/{name}.csv.gz", dtype={"item_id": str, "search_id": str}
        )
        print(name, len(df), "пар,", df.search_id.nunique(), "выдач")
        df.to_parquet(path, index=False)
        del df


def data(test=False):
    df = pd.read_parquet(CACHE / ("test.parquet" if test else "train.parquet"))
    if not test:
        df = df[df.groupby("search_id", sort=False).target.transform("max") > 0]
    return df.sort_values(KEY).reset_index(drop=True)


REPO = "sergeyzh/rubert-mini-frida"
REVISION = "bca23f9a824edac256234f60193345cf299356e1"


def encode(texts, model, tokenizer):
    import torch

    # Соседние по длине тексты требуют меньше дополнений до общей длины.
    order = np.argsort([len(s) for s in texts], kind="stable")
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float16)
    for start in range(0, len(order), 512):
        ids = order[start : start + 512]
        batch = tokenizer(
            texts[ids].tolist(),
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).to(model.device)
        states = model(**batch).last_hidden_state.float()
        mask = batch.attention_mask.unsqueeze(2)
        mean = (states * mask).sum(1) / mask.sum(1)
        vectors[ids] = torch.nn.functional.normalize(mean).half().cpu().numpy()
    assert np.isfinite(vectors).all()
    return vectors


def main():
    prepare()
    if all((CACHE / f"frida_{split}.npz").is_file() for split in ("train", "test")):
        return
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    folder = ROOT / "artifacts/models/frida"
    files = [
        "model.safetensors",
        "config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "vocab.txt",
    ]
    if not all((folder / f).exists() for f in files):
        snapshot_download(
            REPO, revision=REVISION, local_dir=folder, allow_patterns=files
        )
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModel.from_pretrained(folder).eval()
    if torch.cuda.is_available():
        model.cuda().half()
    print("mini-FRIDA", model.device, flush=True)
    for split in ["train", "test"]:
        path = CACHE / f"frida_{split}.npz"
        if path.exists():
            continue
        d = data(test=split == "test")
        keys = pd.util.hash_pandas_object(d[KEY]).values
        ids, unique = pd.factorize(
            pd.concat([d["query"], d.title]).fillna("").str.lower()
        )
        del d
        with torch.inference_mode():
            vectors = encode(("categorize: " + unique).to_numpy(), model, tokenizer)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, emb=vectors, ids=ids.astype("i").reshape(2, -1), keys=keys)
        tmp.replace(path)
        print(split, vectors.shape, flush=True)
        del vectors


if __name__ == "__main__":
    main()
