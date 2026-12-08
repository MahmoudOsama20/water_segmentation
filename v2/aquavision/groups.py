"""Overlap-aware cross-validation folds (NumPy + scikit-learn).

Many tiles in this dataset are crops of the same scene that share pixels (exactly equal values at one
offset). A random split puts copies of the same ground in training and test, which inflates scores
(Ploton et al., Nature Communications 2020). Tiles that share pixels are grouped, and whole groups are
assigned to folds.
"""
from __future__ import annotations

import json

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def find_overlaps(X_raw: np.ndarray, band: int = 2, window: int = 4, min_shared: int = 40,
                  min_std: float = 1.0) -> dict[tuple[int, int], int]:
    """Pairs of tiles that share at least `min_shared` identical, non-flat `window` x `window`
    patches of one band (default: green reflectance). Returns {(i, j): shared_count}, i < j."""
    keys, owner = [], []
    nbytes = window * window * X_raw.dtype.itemsize
    for i in range(len(X_raw)):
        img = np.ascontiguousarray(X_raw[i, ..., band])
        w = sliding_window_view(img, (window, window)).reshape(-1, window * window)
        w = w[w.std(1) > min_std]                       # flat patches (open water, fill) match by chance
        keys.append(np.ascontiguousarray(w).view(np.dtype((np.void, nbytes))).ravel())
        owner.append(np.full(len(w), i, dtype=np.int32))
    keys = np.concatenate(keys)
    owner = np.concatenate(owner)
    _, inv = np.unique(keys, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    inv_s, own_s = inv[order], owner[order]
    starts = np.flatnonzero(np.r_[True, inv_s[1:] != inv_s[:-1]])
    ends = np.r_[starts[1:], len(inv_s)]
    pairs: dict[tuple[int, int], int] = {}
    for a, b in zip(starts, ends):
        if b - a < 2:
            continue
        o = np.unique(own_s[a:b])
        for x in range(len(o)):
            for y in range(x + 1, len(o)):
                k = (int(o[x]), int(o[y]))
                pairs[k] = pairs.get(k, 0) + 1
    return {k: v for k, v in pairs.items() if v >= min_shared}


def overlap_groups(n_tiles: int, pairs: dict[tuple[int, int], int]) -> np.ndarray:
    """Connected components of the overlap graph: group id per tile."""
    parent = list(range(n_tiles))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([root(i) for i in range(n_tiles)])
    _, gid = np.unique(roots, return_inverse=True)
    return gid.astype(np.int32)


def water_strata(Y: np.ndarray) -> np.ndarray:
    """Stratum per tile by water fraction: none, <5 %, 5-25 %, 25-50 %, >50 %."""
    f = Y.reshape(len(Y), -1).mean(1)
    return np.digitize(f, [1e-9, 0.05, 0.25, 0.50]).astype(np.int32)


def grouped_folds(groups: np.ndarray, Y: np.ndarray, n_folds: int = 5, seed: int = 42
                  ) -> list[tuple[np.ndarray, np.ndarray]]:
    """K folds with no group split across folds, stratified by water fraction."""
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    idx = np.arange(len(groups))
    return [(tr, va) for tr, va in sgkf.split(idx, water_strata(Y), groups)]


def inner_split(train_idx: np.ndarray, groups: np.ndarray, frac: float = 0.12, seed: int = 0
                ) -> tuple[np.ndarray, np.ndarray]:
    """Hold out ~frac of a fold's training tiles (whole groups) for early stopping."""
    rng = np.random.default_rng(seed)
    g = np.unique(groups[train_idx])
    rng.shuffle(g)
    held, count, target = [], 0, frac * len(train_idx)
    for gg in g:
        if count >= target:
            break
        held.append(gg)
        count += int(np.sum(groups[train_idx] == gg))
    mask = np.isin(groups[train_idx], held)
    return train_idx[~mask], train_idx[mask]


def save_groups(path: str, stems: list[str], groups: np.ndarray, pairs: dict | None = None) -> None:
    data = {"stems": list(stems), "groups": [int(g) for g in groups]}
    if pairs is not None:
        data["overlapping_pairs"] = [[stems[a], stems[b], int(c)] for (a, b), c in sorted(pairs.items())]
    with open(path, "w") as f:
        json.dump(data, f)


def load_groups(path: str, stems: list[str]) -> np.ndarray:
    with open(path) as f:
        data = json.load(f)
    lookup = dict(zip(data["stems"], data["groups"]))
    missing = [s for s in stems if s not in lookup]
    if missing:
        raise KeyError(f"{len(missing)} tiles missing from {path}, e.g. {missing[:5]}; recompute groups")
    return np.array([lookup[s] for s in stems], dtype=np.int32)
