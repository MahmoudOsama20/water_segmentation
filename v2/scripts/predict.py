"""Predict water in 12-band HLS GeoTIFF tiles with the exported v2 ONNX model (CPU, no PyTorch).

Usage:
    python scripts/predict.py --model ../models/v2/aquavision_v2.onnx --config ../models/v2/aquavision_v2.json \
        --out predictions "../Samples to test/satellite images/sample_1.tif"
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aquavision import data as D  # noqa: E402
from aquavision.infer import Predictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tiles", nargs="+")
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--no-tta", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pred = Predictor(a.model, a.config)
    for path in a.tiles:
        prob, mask = pred.predict(D.read_tile(path), tta=not a.no_tta)
        name = os.path.splitext(os.path.basename(path))[0]
        Image.fromarray(mask * 255).save(os.path.join(a.out, f"{name}_mask.png"))
        Image.fromarray((prob * 255).astype(np.uint8)).save(os.path.join(a.out, f"{name}_prob.png"))
        print(f"{name}: {mask.mean():.1%} water (threshold {pred.threshold:.3f})")


if __name__ == "__main__":
    main()
