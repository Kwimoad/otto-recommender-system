"""Les 4 figures du projet, enregistrées en PNG."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import polars as pl

from .metrics import recall_at

TYPES = ["clicks", "carts", "orders"]
COL = {"clicks": "#257de0", "carts": "#f47230", "orders": "#00b894"}
MODEL, BASE = "#257de0", "#b3b3b3"
TEXT, TEXT2 = "#191919", "#666666"
PCT = mtick.PercentFormatter(1.0, decimals=0)

STYLE = {
    "figure.dpi": 110, "font.size": 10, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
    "axes.grid": True, "grid.color": "#ebebeb", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlecolor": TEXT,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
}


def _save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_vs_baseline(results: dict, out_dir: str):
    """results = {nom: {'clicks':..,'carts':..,'orders':..,'score':..}} (baseline d'abord)."""
    cols = TYPES + ["score"]
    x, w = np.arange(len(cols)), 0.36
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, (name, c) in enumerate(zip(results, [BASE, MODEL])):
        vals = [results[name][k] for k in cols]
        bars = ax.bar(x + (i - 0.5) * w, vals, w * 0.92, color=c, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, ["Recall@20\nclicks", "Recall@20\ncarts", "Recall@20\norders", "SCORE OTTO\n(0.1·0.3·0.6)"])
    ax.yaxis.set_major_formatter(PCT)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, min(1, max(max(r.values()) for r in results.values()) * 1.18))
    ax.set_title("Co-visitation vs baseline")
    ax.legend(loc="upper left", ncols=2, bbox_to_anchor=(0, -0.18))
    _save(fig, out_dir, "01_modele_vs_baseline.png")


def plot_recall_at_k(preds, labels, out_dir, topk=20):
    ks = np.arange(1, topk + 1)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for t in TYPES:
        r = [recall_at(preds, labels, t, k) for k in ks]
        ax.plot(ks, r, color=COL[t], lw=2, marker="o", ms=4, label=f"{t}  (R@{topk} = {r[-1]:.3f})")
    ax.set_xlim(0.5, topk + 0.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("k (nombre de produits recommandés)")
    ax.set_ylabel("Recall@k")
    ax.set_title("Recall@k : vrais produits retrouvés dans les k premières propositions")
    ax.legend(loc="lower right")
    _save(fig, out_dir, "02_recall_at_k.png")


def plot_recall_by_history(preds, labels, hist: pl.DataFrame, out_dir, topk=20):
    hl = hist.group_by("session").len()
    df = pd.DataFrame({"session": hl["session"].to_list(), "len": hl["len"].to_list()})
    blabel = ["1", "2-3", "4-5", "6-10", "11-20", "21+"]
    df["bucket"] = pd.cut(df["len"], bins=[0, 1, 3, 5, 10, 20, np.inf], labels=blabel)
    groups = {b: set(g["session"]) for b, g in df.groupby("bucket", observed=True)}
    buckets = [b for b in blabel if b in groups]

    x, w = np.arange(len(buckets)), 0.26
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, t in enumerate(TYPES):
        vals = [recall_at(preds, labels, t, topk, groups[b]) for b in buckets]
        ax.bar(x + (i - 1) * w, vals, w * 0.9, color=COL[t], label=t)
    ax.set_xticks(x, [f"{b}\n(n={len(groups[b]):,})" for b in buckets])
    ax.yaxis.set_major_formatter(PCT)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("nombre d'événements dans l'historique de la session")
    ax.set_ylabel(f"Recall@{topk}")
    ax.set_title(f"Recall@{topk} selon la longueur de l'historique")
    ax.legend(loc="upper left", ncols=3, bbox_to_anchor=(0, -0.22))
    _save(fig, out_dir, "03_recall_par_longueur_historique.png")


def plot_data_exploration(train: pl.DataFrame, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    tc = train["type"].value_counts().sort("type")
    share = (tc["count"] / tc["count"].sum()).to_list()
    ax = axes[0]
    ax.barh(TYPES[::-1], share[::-1], color=[COL[t] for t in TYPES[::-1]], height=0.55)
    for i, v in enumerate(share[::-1]):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=9, color=TEXT)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlim(0, 1.1)
    ax.grid(axis="y", visible=False)
    ax.set_title("(a) Types d'événements")

    sl = train.group_by("session").len()["len"].to_numpy()
    ax = axes[1]
    ax.hist(np.clip(sl, 1, 100), bins=np.arange(1, 102, 2), color=MODEL, edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_xlabel("événements par session (plafonné à 100)")
    ax.set_ylabel("sessions (log)")
    ax.axvline(np.median(sl), color=TEXT2, lw=1, ls="--")
    ax.text(np.median(sl) + 2, ax.get_ylim()[1] * 0.5, f"médiane = {np.median(sl):.0f}", fontsize=9, color=TEXT2)
    ax.set_title("(b) Longueur des sessions")

    pop = np.sort(train["aid"].value_counts()["count"].to_numpy())[::-1]
    ax = axes[2]
    ax.loglog(np.arange(1, len(pop) + 1), pop, color=MODEL, lw=2)
    top1 = pop[: max(1, len(pop) // 100)].sum() / pop.sum()
    ax.set_xlabel("rang du produit (log)")
    ax.set_ylabel("nb d'événements (log)")
    ax.set_title(f"(c) Popularité : top 1% = {top1:.0%} des événements")

    fig.suptitle(
        f"Données d'entraînement : {train['session'].n_unique():,} sessions, "
        f"{len(train):,} événements, {train['aid'].n_unique():,} produits",
        x=0.01, ha="left", fontsize=12, color=TEXT2,
    )
    _save(fig, out_dir, "04_exploration_donnees.png")


def make_all_plots(results, preds, labels, hist, train, out_dir, topk=20):
    os.makedirs(out_dir, exist_ok=True)
    with plt.rc_context(STYLE):
        plot_model_vs_baseline(results, out_dir)
        plot_recall_at_k(preds, labels, out_dir, topk)
        plot_recall_by_history(preds, labels, hist, out_dir, topk)
        plot_data_exploration(train, out_dir)
