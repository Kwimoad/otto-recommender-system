"""Chargement rapide des fichiers JSONL OTTO et construction du jeu d'évaluation."""
from __future__ import annotations

import glob
import io
import itertools
import os

import numpy as np
import polars as pl

SCHEMA = {
    "session": pl.Int64,
    "events": pl.List(
        pl.Struct([pl.Field("aid", pl.Int64), pl.Field("ts", pl.Int64), pl.Field("type", pl.Utf8)])
    ),
}


def find_file(root: str, keyword: str) -> str | None:
    """Premier fichier *.jsonl sous `root` dont le nom contient `keyword` (hors fichiers de labels)."""
    files = sorted(glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True))
    files = [f for f in files if keyword in os.path.basename(f).lower() and "label" not in f.lower()]
    return files[0] if files else None


def read_head_lines(path: str, n: int) -> list[bytes]:
    """Les n premières lignes du fichier."""
    with open(path, "rb") as f:
        return list(itertools.islice(f, n))


def read_tail_lines(path: str, n: int) -> list[bytes]:
    """Les n dernières lignes, en sautant directement vers la fin du fichier (pas de lecture complète)."""
    size = os.path.getsize(path)
    sample = read_head_lines(path, 20_000)
    est = int(sum(map(len, sample)) / len(sample) * n * 1.2) + 1
    while True:
        start = max(0, size - est)
        with open(path, "rb") as f:
            f.seek(start)
            if start > 0:
                f.readline()  # ligne partielle
            lines = f.readlines()
        if len(lines) >= n or start == 0:
            return lines[-n:]
        est *= 2


def lines_to_df(lines: list[bytes]) -> pl.DataFrame:
    """Lignes JSONL -> DataFrame (session, aid, ts [secondes], type [0=click, 1=cart, 2=order])."""
    df = pl.read_ndjson(io.BytesIO(b"".join(lines)), schema=SCHEMA)
    df = df.explode("events").drop_nulls().unnest("events")
    if df["ts"].max() > 10**11:  # millisecondes -> secondes
        df = df.with_columns(pl.col("ts") // 1000)
    return df.select(
        pl.col("session").cast(pl.Int32),
        pl.col("aid").cast(pl.Int32),
        pl.col("ts").cast(pl.Int32),
        pl.when(pl.col("type") == "clicks").then(0)
        .when(pl.col("type") == "carts").then(1)
        .otherwise(2).cast(pl.Int8).alias("type"),
    )


def load_train(path: str, n_sessions: int, from_end: bool = True) -> pl.DataFrame:
    lines = read_tail_lines(path, n_sessions) if from_end else read_head_lines(path, n_sessions)
    return lines_to_df(lines)


def make_eval_split(path: str, n_sessions: int, seed: int = 42):
    """Coupe des sessions de test à un point aléatoire.

    Retourne (historique, labels) où labels = {'clicks': {session: {aid}}, 'carts': {...}, 'orders': {...}}.
    """
    rng = np.random.default_rng(seed)
    raw = lines_to_df(read_head_lines(path, n_sessions * 5))

    lens = raw.group_by("session").len().filter(pl.col("len") >= 2)
    sess = lens.sample(n=min(n_sessions, len(lens)), seed=seed)
    sess = sess.with_columns(pl.Series("cut", rng.integers(1, sess["len"].to_numpy()), dtype=pl.Int32))

    ev = raw.join(sess.select("session", "cut"), on="session").with_columns(
        pl.int_range(pl.len()).over("session").cast(pl.Int32).alias("pos")
    )
    hist = ev.filter(pl.col("pos") < pl.col("cut")).drop("cut", "pos")
    future = ev.filter(pl.col("pos") >= pl.col("cut"))

    labels = {}
    first_click = future.filter(pl.col("type") == 0).sort("pos").group_by("session").agg(pl.col("aid").first())
    labels["clicks"] = {s: {a} for s, a in zip(first_click["session"].to_list(), first_click["aid"].to_list())}
    for name, t in [("carts", 1), ("orders", 2)]:
        g = future.filter(pl.col("type") == t).group_by("session").agg(pl.col("aid").unique())
        labels[name] = {s: set(a) for s, a in zip(g["session"].to_list(), g["aid"].to_list())}
    return hist, labels
