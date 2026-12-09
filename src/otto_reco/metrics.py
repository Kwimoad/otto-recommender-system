"""Métrique officielle OTTO : 0.10·R@20(clicks) + 0.30·R@20(carts) + 0.60·R@20(orders)."""
from __future__ import annotations

WEIGHTS = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}


def recall_at(preds: dict, labels: dict, event_type: str, k: int = 20, sessions=None) -> float:
    hits = total = 0
    for s, gt in labels[event_type].items():
        if sessions is not None and s not in sessions:
            continue
        hits += len(set(preds[event_type].get(s, [])[:k]) & gt)
        total += min(k, len(gt))
    return hits / max(total, 1)


def evaluate(preds: dict, labels: dict, k: int = 20) -> dict:
    res = {t: recall_at(preds, labels, t, k) for t in WEIGHTS}
    res["score"] = sum(WEIGHTS[t] * res[t] for t in WEIGHTS)
    return res
