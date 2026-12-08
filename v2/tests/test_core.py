"""Tests for the NumPy parts of AquaVision v2 (no GPU, no PyTorch needed).

Run from the v2 folder:  python -m pytest -q tests
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from aquavision import data as D, groups as G, metrics as M, tta as T  # noqa: E402
from aquavision.infer import Predictor  # noqa: E402

SAMPLES = os.path.join(HERE, "..", "..", "Samples to test")


def _synthetic_tiles(n=3, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 128, 128, 12), np.float32)
    X[..., :7] = rng.integers(0, 4000, (n, 128, 128, 7))
    X[..., 7] = 64
    X[..., 8] = rng.integers(0, 500, (n, 128, 128))
    X[..., 9] = X[..., 8]
    X[..., 10] = 40
    X[..., 11] = 0
    return X


def test_sample_tiles_load():
    tif_dir = os.path.join(SAMPLES, "satellite images")
    if not os.path.isdir(tif_dir):
        return                                            # samples not shipped with this checkout
    for f in sorted(os.listdir(tif_dir))[:5]:
        x = D.read_tile(os.path.join(tif_dir, f))
        y = D.read_mask(os.path.join(SAMPLES, "labels", os.path.splitext(f)[0] + ".png"))
        assert x.shape == (128, 128, 12) and y.shape == (128, 128)
        for cfg in (D.FeatureConfig(), D.FeatureConfig(preset="v1"), D.FeatureConfig(priors=True)):
            F = D.build_features(x, cfg, D.fit_stats(x[None], cfg))
            assert F.shape == (128, 128, cfg.n_channels) and np.isfinite(F).all()


def test_qa_bits_follow_hls_v2_table9():
    X = _synthetic_tiles(1)
    qa_values = {(0, 0): 1 << 5, (0, 1): 1 << 1, (0, 2): 1 << 2, (0, 3): 1 << 3, (0, 4): 1 << 4,
                 (0, 5): 255, (0, 6): 192}
    for (r, c), v in qa_values.items():
        X[0, r, c, 7] = v
    cfg = D.FeatureConfig()
    F = D.build_features(X, cfg, D.fit_stats(X, cfg))[0]
    n = cfg.channel_names()
    unreliable, snow, aerosol, water = (F[..., n.index(k)] for k in
                                        ("qa_unreliable", "qa_snow_ice", "qa_high_aerosol", "fmask_water"))
    assert water[0, 0] == 1 and unreliable[0, 0] == 0          # bit 5 = water, not "adjacent cloud"
    assert unreliable[0, 1] == unreliable[0, 2] == unreliable[0, 3] == 1   # cloud, adjacent, shadow
    assert snow[0, 4] == 1 and water[0, 4] == 0
    assert unreliable[0, 5] == 1 and water[0, 5] == 0 and snow[0, 5] == 0  # 255 = fill
    assert aerosol[0, 6] == 1


def test_v1_preset_keeps_v1_decoding():
    X = _synthetic_tiles(1)
    X[0, 0, 0, 7] = 1 << 5
    cfg = D.FeatureConfig(preset="v1")
    F = D.build_features(X, cfg, D.fit_stats(X, cfg))[0]
    assert F.shape[-1] == 14 and F[0, 0, cfg.channel_names().index("qa_v1_bad")] == 1


def test_overlap_groups_and_folds():
    X = _synthetic_tiles(4, seed=1)
    X[1, :, :64] = X[0, :, 64:]                           # tile 1 shares half its area with tile 0
    pairs = G.find_overlaps(X)
    assert (0, 1) in pairs and all(2 not in p and 3 not in p for p in pairs)
    groups = G.overlap_groups(len(X), pairs)
    assert groups[0] == groups[1] and len(set(groups)) == 3
    Y = np.zeros((40, 8, 8), np.uint8)
    Y[::2, :4] = 1
    gr = np.repeat(np.arange(20), 2)
    for tr, va in G.grouped_folds(gr, Y, n_folds=5):
        assert not set(gr[tr]) & set(gr[va])


def test_metrics_exact_threshold_and_empty_tiles():
    rng = np.random.default_rng(0)
    prob, gt = rng.random((10, 16, 16)), rng.random((10, 16, 16)) < 0.3
    ts = np.round(np.arange(0.05, 0.951, 0.025), 4)
    brute = [M.scores(prob > t, gt)["iou"] for t in ts]
    assert np.allclose(M.iou_curve(prob, gt, ts), brute)
    empty = np.zeros((2, 4, 4))
    assert list(M.per_image_iou(empty, empty)) == [1.0, 1.0]


def test_tta_round_trip_numpy():
    x = np.random.default_rng(0).random((2, 3, 8, 8))
    seen = set()
    for k, flip in T.D4:
        y = T.apply(x, k, flip, (2, 3))
        assert np.array_equal(T.invert(y, k, flip, (2, 3)), x)
        seen.add(y.tobytes())
    assert len(seen) == 8


class _StubSession:
    """Stands in for onnxruntime: logits = 20 * MNDWI channel (a per-pixel rule)."""
    def __init__(self, idx):
        self.idx = idx

    def run(self, _, feeds):
        x = feeds["features"]
        return [20.0 * x[:, self.idx:self.idx + 1]]


def test_predictor_end_to_end_with_stub(tmp_path=None):
    import tempfile
    cfg = D.FeatureConfig()
    X = _synthetic_tiles(2)
    X[0, :40, :, 2] = 3000                                 # bright green, dark SWIR1 = water
    X[0, :40, :, 5] = 100
    cfg_path = os.path.join(tempfile.mkdtemp(), "cfg.json")
    with open(cfg_path, "w") as f:
        json.dump({"features": cfg.to_dict(), "stats": D.fit_stats(X, cfg), "threshold": 0.5, "tta": True}, f)
    pred = Predictor("unused.onnx", cfg_path, session=_StubSession(cfg.channel_names().index("mndwi")))
    p, m = pred.predict(X[0])
    assert p.shape == (128, 128) and 0 <= p.min() and p.max() <= 1
    assert m[:40].mean() > 0.95 and m.dtype == np.uint8
    assert np.allclose(pred.predict_proba(X, tta=True), pred.predict_proba(X, tta=False), atol=1e-6)
