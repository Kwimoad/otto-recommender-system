"""Matrices de co-visitation calculées avec Polars, par paquets de sessions."""
from __future__ import annotations

import numpy as np
import polars as pl

MODES = ("clicks", "carts_orders", "buy2buy")


def covisitation(
    df: pl.DataFrame,
    mode: str,
    topk: int = 20,
    max_events: int = 30,
    chunk_size: int = 100_000,
) -> dict[int, list[int]]:
    """Retourne {aid: [aid voisins triés par poids décroissant]}.

    - clicks       : paires à moins de 24h, poids croissant avec le temps (récence)
    - carts_orders : paires à moins de 24h, poids selon le type du 2e produit (click=1, cart=6, order=3)
    - buy2buy      : carts/orders uniquement, paires à moins de 14 jours, poids 1
    """
    if mode not in MODES:
        raise ValueError(f"mode doit être dans {MODES}")
    ts_min, ts_max = df["ts"].min(), df["ts"].max()
    if mode == "buy2buy":
        df = df.filter(pl.col("type") > 0)
    max_dt = 14 * 24 * 3600 if mode == "buy2buy" else 24 * 3600

    df = (
        df.sort(["session", "ts"], descending=[False, True])
        .group_by("session", maintain_order=True)
        .head(max_events)
    )

    sessions = df["session"].unique().sort().to_numpy()
    parts = []
    for chunk in np.array_split(sessions, max(1, len(sessions) // chunk_size)):
        if len(chunk) == 0:
            continue
        c = df.filter(pl.col("session").is_between(int(chunk[0]), int(chunk[-1])))
        c = c.join(c, on="session", suffix="_y")
        c = c.filter((pl.col("aid") != pl.col("aid_y")) & ((pl.col("ts") - pl.col("ts_y")).abs() < max_dt))
        if mode == "clicks":
            c = c.unique(["session", "aid", "aid_y"]).with_columns(
                (1 + 3 * (pl.col("ts") - ts_min) / max(ts_max - ts_min, 1)).alias("w")
            )
        elif mode == "carts_orders":
            c = c.unique(["session", "aid", "aid_y", "type_y"]).with_columns(
                pl.when(pl.col("type_y") == 0).then(1.0)
                .when(pl.col("type_y") == 1).then(6.0)
                .otherwise(3.0).alias("w")
            )
        else:
            c = c.unique(["session", "aid", "aid_y"]).with_columns(pl.lit(1.0).alias("w"))
        parts.append(c.group_by(["aid", "aid_y"]).agg(pl.col("w").sum().cast(pl.Float32)))

    if not parts:
        return {}
    top = (
        pl.concat(parts)
        .group_by(["aid", "aid_y"]).agg(pl.col("w").sum())
        .sort(["aid", "w"], descending=[False, True])
        .group_by("aid", maintain_order=True).head(topk)
        .group_by("aid", maintain_order=True).agg("aid_y")
    )
    return dict(zip(top["aid"].to_list(), top["aid_y"].to_list()))


def popular_items(df: pl.DataFrame, event_type: int, k: int = 20) -> list[int]:
    """Les k produits les plus fréquents pour un type d'événement (complément de candidats)."""
    return df.filter(pl.col("type") == event_type)["aid"].value_counts(sort=True)["aid"][:k].to_list()
