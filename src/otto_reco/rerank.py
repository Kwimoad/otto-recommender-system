"""Re-ranking des candidats : historique de la session + co-visitations + produits populaires."""
from __future__ import annotations

import itertools
from collections import Counter

import numpy as np
import polars as pl

TYPE_W = {0: 1, 1: 6, 2: 3}


def _dedup_recent(seq):
    return list(dict.fromkeys(seq[::-1]))  # uniques, plus récent en premier


def _fill(result, popular, k):
    seen = set(result)
    return (result + [a for a in popular if a not in seen])[:k]


def suggest_clicks(aids, types, cv_clicks, top_clicks, k=20):
    uniq = _dedup_recent(aids)
    if len(uniq) >= k:
        w = np.logspace(0.1, 1, len(aids), base=2) - 1
        c = Counter()
        for a, wi, t in zip(aids, w, types):
            c[a] += wi * TYPE_W[t]
        return [a for a, _ in c.most_common(k)]
    seen = set(uniq)
    cand = Counter(itertools.chain.from_iterable(cv_clicks.get(a, []) for a in uniq))
    extra = [a for a, _ in cand.most_common(k + len(uniq)) if a not in seen]
    return _fill(uniq + extra, top_clicks, k)


def suggest_buys(aids, types, cv_buys, cv_b2b, top_orders, k=20):
    uniq = _dedup_recent(aids)
    uniq_buys = _dedup_recent([a for a, t in zip(aids, types) if t > 0])
    if len(uniq) >= k:
        w = np.logspace(0.5, 1, len(aids), base=2) - 1
        c = Counter()
        for a, wi, t in zip(aids, w, types):
            c[a] += wi * TYPE_W[t]
        for a in itertools.chain.from_iterable(cv_b2b.get(b, []) for b in uniq_buys):
            c[a] += 0.1
        return [a for a, _ in c.most_common(k)]
    seen = set(uniq)
    cand = Counter(itertools.chain.from_iterable(cv_buys.get(a, []) for a in uniq))
    cand.update(itertools.chain.from_iterable(cv_b2b.get(b, []) for b in uniq_buys))
    extra = [a for a, _ in cand.most_common(k + len(uniq)) if a not in seen]
    return _fill(uniq + extra, top_orders, k)


def predict(hist: pl.DataFrame, covis: dict, top_clicks: list, top_orders: list, k: int = 20) -> dict:
    """Retourne {'clicks': {session: [aids]}, 'carts': {...}, 'orders': {...}}.

    `covis` = {'clicks': ..., 'carts_orders': ..., 'buy2buy': ...} ; passer des dicts vides donne la baseline.
    """
    g = (
        hist.with_columns(pl.int_range(pl.len()).over("session").alias("pos"))
        .sort(["session", "pos"])
        .group_by("session", maintain_order=True)
        .agg("aid", "type")
    )
    cv_c, cv_b, cv_bb = covis.get("clicks", {}), covis.get("carts_orders", {}), covis.get("buy2buy", {})
    preds = {"clicks": {}, "carts": {}, "orders": {}}
    for s, aids, types in zip(g["session"].to_list(), g["aid"].to_list(), g["type"].to_list()):
        preds["clicks"][s] = suggest_clicks(aids, types, cv_c, top_clicks, k)
        buys = suggest_buys(aids, types, cv_b, cv_bb, top_orders, k)
        preds["carts"][s] = buys
        preds["orders"][s] = buys
    return preds
