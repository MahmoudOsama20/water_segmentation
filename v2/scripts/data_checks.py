"""Data checks behind the v2 design (CPU, about 1 minute).

1. Tiles that share pixels (overlap groups) and how many of v1's test tiles overlap its training tiles.
2. How well the historical water maps and simple index thresholds match the labels on v1's test split.
3. What each QA (Fmask) bit means in practice: agreement of every bit with the water labels.

Usage:
    python scripts/data_checks.py --data "<dir with images/ and labels/>" --out results/data_checks.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aquavision import data as D, groups as G, metrics as M  # noqa: E402


def r4(d: dict) -> dict:
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    stems, X, Y = D.load_dataset(a.data)
    idx = np.arange(len(stems))
    tr, tmp = train_test_split(idx, test_size=0.2, random_state=42)       # v1's exact split
    va, te = train_test_split(tmp, test_size=0.5, random_state=42)
    out = {"n_tiles": len(stems), "v1_split": [len(tr), len(va), len(te)],
           "water_fraction": round(float(Y.mean()), 4),
           "tiles_without_water": int((Y.reshape(len(Y), -1).sum(1) == 0).sum())}

    pairs = G.find_overlaps(X)
    groups = G.overlap_groups(len(X), pairs)
    split = {int(i): s for s, ids in (("train", tr), ("val", va), ("test", te)) for i in ids}
    crossing = [(a_, b_) for (a_, b_) in pairs if split[a_] != split[b_]]
    test_leaky = {i for p in crossing for i in p if split[i] == "test" and
                  any(split[j] != "test" for j in p if j != i)}
    out["overlap"] = {"pairs": len(pairs), "groups": int(len(np.unique(groups))),
                      "tiles_overlapping_another": int(len({i for p in pairs for i in p})),
                      "v1_test_tiles_sharing_pixels_with_train_or_val": len(test_leaky)}

    wc = X[..., 10] == D.WORLDCOVER_WATER
    occ = np.clip(X[..., 11], 0, 100)
    out["v1_test_split"] = {
        "worldcover_water_class_alone": r4(M.scores(wc[te], Y[te])),
        "water_occurrence_over_0_alone": r4(M.scores(occ[te] > 0, Y[te])),
    }
    r = np.clip(X[..., :7], 0, 10000) * D.REFLECTANCE_SCALE
    g, n, s1 = r[..., 2], r[..., 4], r[..., 5]
    for name, ix in (("ndwi", (g - n) / (g + n + 1e-6)), ("mndwi", (g - s1) / (g + s1 + 1e-6))):
        ts = np.round(np.arange(-0.5, 0.501, 0.05), 2)
        best = ts[int(np.argmax([M.scores(ix[tr] > t, Y[tr])["iou"] for t in ts]))]
        out["v1_test_split"][f"{name}_threshold_from_train_{best}"] = r4(M.scores(ix[te] > best, Y[te]))

    qa = X[..., 7].astype(np.int64)
    out["qa_bits_vs_labels"] = {}
    for b, name in ((1, "cloud"), (2, "adjacent"), (3, "shadow"), (4, "snow_ice"), (5, "water")):
        m = ((qa >> b) & 1).astype(bool) & (qa != D.QA_FILL)
        s = M.scores(m, Y)
        out["qa_bits_vs_labels"][f"bit{b}_{name}"] = {"share_of_pixels": round(float(m.mean()), 4),
                                                      "iou_with_label": round(s["iou"], 4)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
