"""Цена, возраст, свойства заголовка и сравнение с конкурентами."""

import numpy as np
import pandas as pd
import ranking as r


def market_features(d):
    x = pd.DataFrame(index=d.index)
    price, age = d.price, d.item_age_days
    s = d.search_id
    for m in [10, 100, 500, 1000]:
        x[f"round{m}"] = (price % m == 0).astype("f")
    x["charm"] = (price % 100).isin([90, 95, 99]).astype("f")
    x["significant"] = price.astype(str).str.rstrip("0").str.len()
    x["rounded_share"] = x.round100.groupby(s).transform("mean")
    x["price_age_rank"] = price.groupby(s).rank(pct=True) - age.groupby(s).rank(
        pct=True
    )
    for name, b in [("hour", 24), ("week", 1 / 7)]:
        x[f"age_{name}"] = age.groupby([s, (age * b).astype(int)]).transform("size")
    title = d.title.fillna("")
    patterns = {
        "new": "нов(ая|ый|ое|ые|о[ге]|ень)|с бирк|не вскры|запечат",
        "used": "б[/ .]?у\\b|состоян|идеал|отличн|как нов|продам",
        "auth": "оригинал|original|люкс|бренд",
        "promo": "гарант|достав|рассроч|магазин|наличи|выбор|опт|скидк|заказ",
        "parts": "ремонт|части|запчаст|разбор|нерабоч|разбит|аренд|прокат|обмен",
        "contact": "скрыто",
        "currency": "руб|₽|\\$",
        "punct": "[!?+*|]",
        "comma": "[,/]",
        "latin": "[a-z]",
        "cyr": "[а-я]",
    }
    for name, pat in patterns.items():
        x[name] = title.str.contains(pat.replace("(", "(?:"), case=False).astype("f")
    x["title_lower"] = title.str.islower()
    x["title_upper"] = title.str.isupper()
    x["history_share"] = d.user_item_views_7d / (d.user_logcat_views_7d + 1)
    x["last_seen"] = d.user_item_hours_since_view - d.user_logcat_hours_since_view
    x["cat_count"] = d.groupby(
        ["search_id", "user_logcat_views_7d"], sort=False
    ).pctr.transform("size")
    return x.astype("f")


def competition(d, a):
    """Сравнение с остальными кандидатами в текущей выдаче."""
    cols = [
        "age_neighbor","price_neighbor","age_close","cheaper_fresher","newer_pctr",
        "better_price_pctr","dominated","beats","near_cost","best_value","price_vs_top",
        "score_gap","local_pctr","cos_vs_cheap","price_min","age_min"]
    
    out = np.empty((len(d), len(cols)), dtype="f")
    data = np.column_stack([np.log1p(d.price), d.item_age_days, d.pctr, a.cos]).astype(
        "f"
    )
    k = 0
    for n in d.groupby("search_id", sort=False).size():
        rows = slice(k, k + n)
        price, age, p, sim = data[rows].T
        cost, delta, gap, match = (z[:, None] - z for z in (price, age, p, sim))
        near = np.abs(cost) < 0.18
        relevant = match < 0.05
        high = gap < 0
        mask = np.eye(n, dtype=bool)

        def closest(x, mask=mask):
            return np.where(mask, 1e6, np.abs(x)).min(1)

        def lead(x, valid):
            return x - np.where(valid, x, -1e6).max(1)

        out[rows] = np.column_stack(
            [
                np.log1p(closest(delta) * 1440),
                closest(cost),
                (np.abs(delta) < 0.01).sum(1),
                ((cost > 0) & (delta > 0)).mean(1),
                ((delta > 0) & high).mean(1),
                ((cost > 0) & high).mean(1),
                ((cost > 0) & high & relevant).mean(1),
                ((cost < 0) & (gap > 0) & (match > -0.05)).mean(1),
                near.mean(1),
                lead(p, (cost >= 0) & relevant),
                price - np.median(price[np.argsort(-p)[:5]]),
                closest(gap),
                lead(p, near),
                lead(sim, cost >= 0),
                price - price.min(),
                np.log1p(age - age.min()),
            ]
        )
        k += n
    return pd.DataFrame(out, index=d.index, columns=cols)


def market(d):
    return r.cached(d, market_features, "market").rename(
        columns={"latin": "has_latin"}
    )


def repeats(d):
    """Более ранние показы того же объявления в этот день, включая неактивные выдачи."""
    split = "train" if "target" in d else "test"
    cols = ["day","item_id","user_views_7d","user_logcat_views_7d","user_logcat_median_view_price_7d",
        "query","pctr","item_age_days","search_id"]
    
    raw = pd.read_parquet(r.CACHE / f"{split}.parquet", columns=cols)
    raw = raw.sort_values("item_age_days", kind="stable")
    result = pd.DataFrame(index=raw.index)
    for count, tag in [(2, "item"), (5, "profile"), (6, "request")]:
        group = raw.groupby(cols[:count], sort=False)
        prev = group.item_age_days.shift()
        gap = raw.item_age_days - prev
        result[tag + "_gap"] = np.log1p(gap * 1440).where(gap > 0)
        result[tag + "_change"] = (raw.pctr - group.pctr.shift()).where(gap > 0)
        result[tag + "_seen"] = gap.gt(0).astype(float)
    result = result.astype("float32")
    result["search_id"] = raw.search_id
    result["item_id"] = raw.item_id
    return (
        d[r.KEY].merge(result, on=r.KEY, how="left", validate="1:1").drop(columns=r.KEY)
    )
