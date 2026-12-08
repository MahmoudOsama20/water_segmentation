"""CPU inference with ONNX Runtime (NumPy only, no PyTorch or TensorFlow needed).

    predictor = Predictor("models/v2/aquavision_v2.onnx", "models/v2/aquavision_v2.json")
    prob, mask = predictor.predict(raw_tile)        # raw_tile: (128, 128, 12) as read from the GeoTIFF
"""
from __future__ import annotations

import json

import numpy as np

from . import data as D
from . import tta as T


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class Predictor:
    def __init__(self, model_path: str, config_path: str, threads: int | None = None, session=None):
        with open(config_path) as f:
            self.cfg = json.load(f)
        self.fcfg = D.FeatureConfig.from_dict(self.cfg["features"])
        self.stats = self.cfg["stats"]
        self.threshold = float(self.cfg["threshold"])
        self.use_tta = bool(self.cfg.get("tta", True))
        self.input_name = self.cfg.get("input_name", "features")
        if session is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            if threads:
                so.intra_op_num_threads = threads
            session = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.session = session

    def _run(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(self.session.run(None, {self.input_name: np.ascontiguousarray(x, dtype=np.float32)})[0])

    def predict_proba(self, raw: np.ndarray, tta: bool | None = None) -> np.ndarray:
        """raw: (H, W, 12) or (N, H, W, 12) -> water probability (H, W) or (N, H, W)."""
        single = raw.ndim == 3
        F = D.build_features(raw[None] if single else raw, self.fcfg, self.stats)
        x = F.transpose(0, 3, 1, 2)
        use_tta = self.use_tta if tta is None else tta
        p = T.tta_predict(self._run, x, axes=(2, 3)) if use_tta else self._run(x)
        p = p[:, 0]
        return p[0] if single else p

    def predict(self, raw: np.ndarray, tta: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
        p = self.predict_proba(raw, tta)
        return p, (p > self.threshold).astype(np.uint8)
