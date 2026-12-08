"""Water-class metrics: pooled over all pixels, per image, and threshold search (NumPy only)."""
from __future__ import annotations

import numpy as np


def scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Pooled water-class IoU, precision, recall, F1 and accuracy over every pixel."""
    p = np.asarray(pred).astype(bool).ravel()
    g = np.asarray(gt).astype(bool).ravel()
    tp = int(np.sum(p & g)); fp = int(np.sum(p & ~g)); fn = int(np.sum(~p & g)); tn = int(np.sum(~p & ~g))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1)}


def per_image_iou(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """IoU per tile. A tile with no water that is predicted with no water scores 1, not 0
    (v1 scored it 0, which pulled its per-image mean down to 0.43)."""
    p = np.asarray(pred).astype(bool).reshape(len(pred), -1)
    g = np.asarray(gt).astype(bool).reshape(len(gt), -1)
    inter = np.sum(p & g, 1)
    union = np.sum(p | g, 1)
    return np.where(union == 0, 1.0, inter / np.maximum(union, 1))


def iou_curve(prob: np.ndarray, gt: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Exact pooled IoU of (prob > t) at every threshold t, with one sort of the data."""
    p = np.asarray(prob, dtype=np.float64).ravel()
    g = np.asarray(gt).astype(bool).ravel()
    pos, neg = np.sort(p[g]), np.sort(p[~g])
    t = np.asarray(thresholds, dtype=np.float64)
    tp = len(pos) - np.searchsorted(pos, t, side="right")
    fp = len(neg) - np.searchsorted(neg, t, side="right")
    fn = len(pos) - tp
    return tp / np.maximum(tp + fp + fn, 1)


def best_threshold(prob: np.ndarray, gt: np.ndarray, lo: float = 0.05, hi: float = 0.95,
                   step: float = 0.025) -> tuple[float, float]:
    """Threshold that maximises pooled IoU. Use on VALIDATION or out-of-fold predictions only."""
    ts = np.round(np.arange(lo, hi + 1e-9, step), 4)
    curve = iou_curve(prob, gt, ts)
    i = int(np.argmax(curve))
    return float(ts[i]), float(curve[i])


def summarize(prob: np.ndarray, gt: np.ndarray, threshold: float) -> dict:
    """Pooled metrics, per-image IoU and the share of no-water tiles kept free of false water."""
    pred = np.asarray(prob) > threshold
    out = {k: round(v, 4) for k, v in scores(pred, gt).items()}
    pii = per_image_iou(pred, gt)
    empty = np.asarray(gt).reshape(len(gt), -1).sum(1) == 0
    out.update({
        "threshold": float(threshold),
        "per_image_iou_mean": round(float(pii.mean()), 4),
        "per_image_iou_median": round(float(np.median(pii)), 4),
        "no_water_tiles": int(empty.sum()),
        "no_water_tiles_clean": round(float((pred.reshape(len(pred), -1)[empty].sum(1) == 0).mean()), 4)
        if empty.any() else None,
    })
    return out
