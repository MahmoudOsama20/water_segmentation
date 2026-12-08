"""Classical baseline on the same overlap-aware folds as the deep models (CPU only, ~5-10 min).

A per-pixel gradient-boosting classifier on the v2 channels plus local means of NDWI and MNDWI.
Any deep model must beat this to justify its cost. It also measures how much a random (leaky)
split inflates scores compared with overlap-aware folds.

Usage:
    python scripts/gbdt_baseline.py --data "<dir with images/ and labels/>" --out results/gbdt_cv.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aquavision import data as D, groups as G, metrics as M  # noqa: E402

SEED = 42


def context(F: np.ndarray, names: list[str]) -> np.ndarray:
    """Local means of NDWI and MNDWI over 5 and 15 pixels: the spatial context a CNN learns itself."""
    out = []
    for name in ("ndwi", "mndwi"):
        if name in names:
            c = F[..., names.index(name)]
            for k in (5, 15):
                out.append(uniform_filter(c, size=(1, k, k), mode="reflect"))
    return np.stack(out, -1) if out else np.zeros(F.shape[:3] + (0,), np.float32)


def run(X, Y, groups, folds, cfg: D.FeatureConfig, px_per_tile: int, label: str) -> dict:
    rng = np.random.default_rng(SEED)
    pred = np.zeros(Y.shape, dtype=bool)
    prob_all = np.zeros(Y.shape, dtype=np.float32)
    fold_iou = []
    for f, (tr, te) in enumerate(folds):
        inner_tr, inner_va = G.inner_split(tr, groups, frac=0.15, seed=f)
        stats = D.fit_stats(X[inner_tr], cfg)
        F = D.build_features(X, cfg, stats)
        F = np.concatenate([F, context(F, cfg.channel_names())], -1)
        sel = [rng.choice(128 * 128, px_per_tile, replace=False) for _ in inner_tr]
        Xtr = np.concatenate([F[i].reshape(-1, F.shape[-1])[s] for i, s in zip(inner_tr, sel)])
        ytr = np.concatenate([Y[i].reshape(-1)[s] for i, s in zip(inner_tr, sel)])
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=63,
                                             l2_regularization=1.0, random_state=SEED)
        clf.fit(Xtr, ytr)
        proba = lambda idx: clf.predict_proba(F[idx].reshape(-1, F.shape[-1]))[:, 1].reshape(len(idx), 128, 128)
        t, _ = M.best_threshold(proba(inner_va), Y[inner_va])          # threshold from inner validation
        p = proba(te)
        prob_all[te] = p
        pred[te] = p > t
        fold_iou.append(M.scores(p > t, Y[te])["iou"])
    res = {k: round(v, 4) for k, v in M.scores(pred, Y).items()}
    res["per_image_iou_mean"] = round(float(M.per_image_iou(pred, Y).mean()), 4)
    res["fold_iou_mean"] = round(float(np.mean(fold_iou)), 4)
    res["fold_iou_std"] = round(float(np.std(fold_iou)), 4)
    res["channels"] = cfg.channel_names()
    print(f"{label:46s} IoU {res['iou']:.4f} (folds {res['fold_iou_mean']:.3f} ± {res['fold_iou_std']:.3f})  "
          f"P {res['precision']:.3f} R {res['recall']:.3f} per-image {res['per_image_iou_mean']:.3f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", default=None, help="groups.json (computed if missing)")
    ap.add_argument("--px-per-tile", type=int, default=2000)
    a = ap.parse_args()
    t0 = time.time()
    stems, X, Y = D.load_dataset(a.data)
    if a.groups and os.path.exists(a.groups):
        groups = G.load_groups(a.groups, stems)
    else:
        groups = G.overlap_groups(len(stems), G.find_overlaps(X))
    folds = G.grouped_folds(groups, Y, n_folds=5, seed=SEED)
    strata = G.water_strata(Y)
    random_folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.arange(len(Y)), strata))
    v2 = D.FeatureConfig()
    configs = [
        ("grouped CV | v1 channels (14)", D.FeatureConfig(preset="v1"), folds),
        ("grouped CV | v2 channels, no priors", v2, folds),
        ("grouped CV | v2 + historical priors", D.FeatureConfig(priors=True), folds),
        ("grouped CV | v2 without Fmask water bit", D.FeatureConfig(fmask_water=False), folds),
        ("random CV  | v2 + historical priors (leaky)", D.FeatureConfig(priors=True), random_folds),
    ]
    results = {"n_tiles": len(stems), "n_groups": int(len(np.unique(groups)))}
    for label, cfg, fl in configs:
        results[label] = run(X, Y, groups, fl, cfg, a.px_per_tile, label)
    results["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
