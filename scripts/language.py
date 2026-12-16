"""Сопоставление отдельных слов и чисел с поправкой на состав выдачи."""

import itertools
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
import ranking as r
from rapidfuzz import fuzz

CYRILLIC = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
LATIN = "a b v g d e e zh z i y k l m n o p r s t u f h c ch sh sch _ y _ e yu ya"
TRANSLIT = str.maketrans(dict(zip(CYRILLIC, LATIN.split(), strict=True)))


STOP = {"в","с","из","к","на","от","для","и","или","а","по","во","до","за","купить","цена",
    "продается","продаже","продажа","продам","авито","б","у","бу"}

ALIASES = {
    "айфон": "iphone", "айфона": "iphone", "айфоны": "iphone",
    "айпад": "ipad", "самсунг": "samsung", "эппл": "apple",
    "макбук": "macbook", "ксиаоми": "xiaomi", "сяоми": "xiaomi",
    "редми": "redmi", "плейстейшен": "playstation", "пс": "ps",
    "про": "pro","макс": "max","гб": "gb","тб": "tb","см": "cm","мм": "mm",
    "кг": "kg","найк": "nike","адидас": "adidas","пума": "puma",
    "зара": "zara","хонда": "honda","тойота": "toyota","форд": "ford","киа": "kia",
    "ниссан": "nissan","бмв": "bmw","лада": "lada","ваз": "vaz",
    "ауди": "audi","мерседес": "mercedes","фольксваген": "volkswagen","ренo": "renault","рено": "renault",
    "шевроле": "chevrolet","шкода": "skoda","мазда": "mazda","хендай": "hyundai","хундай": "hyundai",
    "солярис": "solaris","приора": "priora","калина": "kalina","столик": "стол","диванчик": "диван",
    "муж": "мужской","жен": "женский","дет": "детский","черн": "черный","черная": "черный",
    "белая": "белый","женская": "женский","женские": "женский","детские": "детский","детская": "детский",
    "мужские": "мужской","мужская": "мужской"}

GENDER = {"женский": 1, "мужской": 2, "детский": 3, "мальчика": 4, "девочки": 5}


@lru_cache(maxsize=16384)
def query_forms(s):
    a = " ".join(r.tokens(s))
    b = a.replace(" ", "")
    return a, b, b.translate(TRANSLIT).replace("_", "")


def fuzzy(d):
    """Сходство запроса и заголовка относительно других объявлений выдачи."""
    cols = ["ratio","partial","ordered","set_sim",
        "latin","latin_part", "balance","short_title"]
    
    values = np.empty((len(d), len(cols)), dtype=np.float32)
    for i, (query, title) in enumerate(zip(d["query"].fillna(""), d.title.fillna(""))):
        query_words, query_compact, query_latin = query_forms(query)
        title_words, title_compact, title_latin = query_forms(title)
        values[i] = (
            fuzz.ratio(query_compact, title_compact),
            fuzz.partial_ratio(query_compact, title_compact),
            fuzz.token_sort_ratio(query_words, title_words),
            fuzz.token_set_ratio(query_words, title_words),
            fuzz.ratio(query_latin, title_latin),
            fuzz.partial_ratio(query_latin, title_latin),
            len(title_compact) / (len(query_compact) + 1),
            len(title_compact) < len(query_compact))
        
    x = pd.DataFrame(values, index=d.index, columns=cols)
    for col in cols[:6]:
        group = x[col].groupby(d.search_id, sort=False)
        x[col + "_rel"] = x[col] - group.transform("mean")
        x[col + "_lead"] = x[col] - group.transform("max")
    return x


def norm(t):
    return ALIASES.get(t, t).translate(TRANSLIT).replace("_", "")


@lru_cache(maxsize=16384)
def words(text):
    tokens = r.tokens(text)
    lex = tuple(norm(t) for t in tokens if t not in STOP and not t.isdigit())
    numbers = frozenset(int(t) for t in tokens if t.isdigit() and len(t) < 10)
    gender = next(
        (GENDER[ALIASES.get(t, t)] for t in tokens if ALIASES.get(t, t) in GENDER), 0
    )
    return lex, numbers, gender


@lru_cache(maxsize=200000)
def sim(a, b):
    if a == b:
        return 1.0
    s = fuzz.ratio(a, b) / 100
    if len(a) > 3 and len(b) > 3 and a[:4] == b[:4]:
        s = max(s, 0.8 + 0.15 * s)
    return s


NAMES = [
    "first", "last", "mean", "worst","exact","partial","residual","query_idf","title_idf",
    "cover","unmatched","rare_title","outside","entropy","n_same","n_miss","n_extra",
    "n_close","n_log","n_rare","gender_conflict","gender_match","best_position","run",
]


def group(q, titles):
    """Вычислить текстовые признаки кандидатов одной поисковой выдачи."""
    query_words, query_numbers, query_gender = words(q)
    word_counts = Counter(word for title, _, _ in titles for word in set(title))
    number_counts = Counter(number for _, numbers, _ in titles for number in numbers)
    count = len(titles)
    idf = {word: np.log((count + 1) / (freq + 1)) for word, freq in word_counts.items()}
    query_idf = [idf.get(word, np.log(count + 1)) for word in query_words]

    for title, title_numbers, title_gender in titles:
        pairs = []
        if title:
            for word in query_words:
                similarities = [sim(word, candidate) for candidate in title]
                best = max(similarities)
                pairs.append((best, similarities.index(best)))
        scores = [p[0] for p in pairs] or [0]
        idx = [p[1] for p in pairs if p[0] >= 0.8]
        covered = sum(weight * score for weight, score in zip(query_idf, scores))
        title_idf = [idf[word] for word in title]
        gaps = [min((abs(a - b) / (a + 1) for b in title_numbers), default=2)for a in query_numbers]

        yield (
            scores[0], scores[-1],
            sum(scores) / max(len(query_words), 1), min(scores),
            scores.count(1), sum(s >= 0.8 for s in scores),
            sum(1 - s for s in scores), covered,
            sum(idf[title[j]] for j in set(idx)),
            covered / (sum(query_idf) + 0.01),
            len(title) - len(set(idx)),
            max(title_idf, default=0),
            sum(weight for j, weight in enumerate(title_idf) if j not in idx),
            sum(title_idf) / max(len(title), 1), len(query_numbers & title_numbers),
            len(query_numbers - title_numbers), len(title_numbers - query_numbers),
            sum(gap < 0.05 for gap in gaps), min(sum(gaps), 5),
            sum(1 - number_counts[number] / count for number in query_numbers & title_numbers),
            int(title_gender and query_gender and title_gender != query_gender),
            int(title_gender and title_gender == query_gender),
            min(idx, default=20),
            sum(a + 1 == b for a, b in itertools.pairwise(idx)),
        )


def build(d):
    out = np.empty((len(d), len(NAMES)), "f")
    title = d.title.fillna("").values
    query = d["query"].fillna("").values
    start = 0
    for n in d.groupby("search_id", sort=False).size():
        out[start : start + n] = list(
            group(query[start], [words(t) for t in title[start : start + n]])
        )
        start += n
    x = pd.DataFrame(out, index=d.index, columns=["lex_" + c for c in NAMES])
    for c in ["mean","worst","first","last","query_idf","outside","entropy","n_same","n_miss","unmatched"]:
        z = x["lex_" + c]
        g = z.groupby(d.search_id, sort=False)
        x["lex_" + c + "_delta"] = z - g.transform("mean")
        x["lex_" + c + "_rank"] = g.rank(pct=True)
    return x.astype("f")


def features(d):
    tag = "train" if "target" in d else "test"
    path = r.CACHE / f"lexical_{tag}.parquet"
    if not path.exists():
        a = build(d)
        a["keys"] = pd.util.hash_pandas_object(d[r.KEY])
        a.to_parquet(path)
    x = pd.read_parquet(path)
    np.testing.assert_array_equal(x.pop("keys"), pd.util.hash_pandas_object(d[r.KEY]))
    return x
