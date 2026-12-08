"""Gradient boosting trained on v1's exact train split, scored on v1's 31 test tiles, split by whether
each test tile shares pixels with a training or validation tile.

Usage: python scripts/v1_split_overlap.py "<dir with images/ and labels/>" results/v1_split_overlap_check.json
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from aquavision import data as D, groups as G, metrics as M  # noqa: E402
from gbdt_baseline import context  # noqa: E402

stems, X, Y = D.load_dataset(sys.argv[1])
idx = np.arange(len(X))
tr, tmp = train_test_split(idx, test_size=0.2, random_state=42)
va, te = train_test_split(tmp, test_size=0.5, random_state=42)
te_set = set(te.tolist())
over = {i for (a, b) in G.find_overlaps(X) for i, j in ((a, b), (b, a)) if i in te_set and j not in te_set}
cfg = D.FeatureConfig(priors=True)
F = D.build_features(X, cfg, D.fit_stats(X[tr], cfg))
F = np.concatenate([F, context(F, cfg.channel_names())], -1)
rng = np.random.default_rng(42)
sel = [rng.choice(128 * 128, 2000, replace=False) for _ in tr]
clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=63,
                                     l2_regularization=1.0, random_state=42)
clf.fit(np.concatenate([F[i].reshape(-1, F.shape[-1])[s] for i, s in zip(tr, sel)]),
        np.concatenate([Y[i].reshape(-1)[s] for i, s in zip(tr, sel)]))
P = lambda ids: clf.predict_proba(F[ids].reshape(-1, F.shape[-1]))[:, 1].reshape(len(ids), 128, 128)
t, _ = M.best_threshold(P(va), Y[va])
o = np.array(sorted(over))
n = np.array(sorted(te_set - over))
res = {"threshold_from_validation": t,
       "iou_all_31_test_tiles": M.scores(P(te) > t, Y[te])["iou"],
       f"iou_{len(o)}_overlapping_test_tiles": M.scores(P(o) > t, Y[o])["iou"],
       f"iou_{len(n)}_non_overlapping_test_tiles": M.scores(P(n) > t, Y[n])["iou"],
       "water_fraction_overlapping": float(Y[o].mean()),
       "water_fraction_non_overlapping": float(Y[n].mean())}
res = {"what": "Gradient boosting trained on v1's exact train split (seed 42), scored on v1's 31 test tiles, "
               "split by whether each test tile shares pixels with a training or validation tile",
       **{k: round(v, 4) for k, v in res.items()}}
print(json.dumps(res, indent=1))
if len(sys.argv) > 2:
    with open(sys.argv[2], "w") as f:
        json.dump(res, f, indent=1)
