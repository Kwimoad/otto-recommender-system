"""Pipeline complet en ligne de commande.

Exemple :
    python run.py --data-dir data/ --n-train 1000000 --n-test 10000
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from otto_reco import covisitation, evaluate, find_file, load_train, make_eval_split, popular_items, predict  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="OTTO – co-visitation + re-ranking")
    p.add_argument("--data-dir", default=os.environ.get("OTTO_DIR", "data"), help="dossier contenant train/test .jsonl")
    p.add_argument("--n-train", type=int, default=1_000_000, help="nb de sessions d'entraînement")
    p.add_argument("--n-test", type=int, default=10_000, help="nb de sessions d'évaluation")
    p.add_argument("--from-start", action="store_true", help="prendre le début du train (par défaut : les sessions les plus récentes)")
    p.add_argument("--topk", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--figures-dir", default="figures")
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    train_path, test_path = find_file(args.data_dir, "train"), find_file(args.data_dir, "test")
    if not train_path or not test_path:
        sys.exit(f"Fichiers train/test .jsonl introuvables dans '{args.data_dir}' (voir data/README.md)")
    timings = {}

    t = time.time()
    train = load_train(train_path, args.n_train, from_end=not args.from_start)
    timings["chargement_train"] = round(time.time() - t, 1)
    print(f"train : {train['session'].n_unique():,} sessions | {len(train):,} events | {timings['chargement_train']}s")

    t = time.time()
    hist, labels = make_eval_split(test_path, args.n_test, args.seed)
    print(f"éval  : {hist['session'].n_unique():,} sessions | {len(hist):,} events d'historique | {time.time() - t:.1f}s")

    all_events = pl.concat([train, hist])
    covis = {}
    for mode in ("clicks", "carts_orders", "buy2buy"):
        t = time.time()
        covis[mode] = covisitation(all_events, mode, topk=args.topk)
        timings[f"covis_{mode}"] = round(time.time() - t, 1)
        print(f"{mode:13s}: {len(covis[mode]):,} produits | {timings[f'covis_{mode}']}s")
    top_clicks = popular_items(all_events, 0, args.topk)
    top_orders = popular_items(all_events, 2, args.topk)
    del all_events
    gc.collect()

    t = time.time()
    base_preds = predict(hist, {}, top_clicks, top_orders, args.topk)
    preds = predict(hist, covis, top_clicks, top_orders, args.topk)
    results = {
        "Baseline (historique + populaires)": evaluate(base_preds, labels, args.topk),
        "Co-visitation + re-ranking": evaluate(preds, labels, args.topk),
    }
    timings["prediction_evaluation"] = round(time.time() - t, 1)

    print(f"\n{'':38s}{'clicks':>8s}{'carts':>8s}{'orders':>8s}{'SCORE':>8s}")
    for name, r in results.items():
        print(f"{name:38s}" + "".join(f"{r[k]:8.4f}" for k in ("clicks", "carts", "orders", "score")))

    os.makedirs(args.results_dir, exist_ok=True)
    out = {
        "config": {"n_train_sessions": train["session"].n_unique(), "n_train_events": len(train),
                   "n_eval_sessions": hist["session"].n_unique(), "train_from_end": not args.from_start,
                   "topk": args.topk, "seed": args.seed},
        "results": {k: {m: round(v, 4) for m, v in r.items()} for k, r in results.items()},
        "timings_seconds": timings,
    }
    path = os.path.join(args.results_dir, "metrics_run.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nRésultats -> {path}")

    if not args.no_plots:
        from otto_reco.plots import make_all_plots

        make_all_plots(results, preds, labels, hist, train, args.figures_dir, args.topk)
        print(f"Figures   -> {args.figures_dir}/")


if __name__ == "__main__":
    main()
