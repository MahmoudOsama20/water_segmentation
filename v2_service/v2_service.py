"""AquaVision v2 inference service.

The v2 model (U-Net with a Landsat-pretrained ResNet-18 encoder) runs as ONNX on the CPU,
so this service needs no PyTorch or TensorFlow. Same API as the U-Net and DeepLab services:

    POST /predict  {"image": (N, 128, 128, 12) raw bands}  ->  {"probs": (N, 128, 128, 1), "threshold": t}
    GET  /health

Environment variables (all optional):
    V2_MODEL_DIR   folder with aquavision_v2.onnx, aquavision_v2_int8.onnx, aquavision_v2.json  (default ../models/v2)
    V2_MODEL_FILE  aquavision_v2.onnx (FP32, default) or aquavision_v2_int8.onnx (about 3x faster)
    V2_TTA         1 = average 8 flips/rotations (default), 0 = a single pass
    V2_CODE_DIR    folder that holds the aquavision package (default ../v2)
    PORT           default 5003
"""
import os
import sys

import numpy as np
from flask import Flask, jsonify, request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.getenv("V2_CODE_DIR", os.path.join(REPO, "v2")))
from aquavision.infer import Predictor  # noqa: E402

MODEL_DIR = os.getenv("V2_MODEL_DIR", os.path.join(REPO, "models", "v2"))
MODEL_FILE = os.getenv("V2_MODEL_FILE", "aquavision_v2.onnx")
TTA = os.getenv("V2_TTA", "1") != "0"

app = Flask(__name__)

print(f"Loading AquaVision v2 ({MODEL_FILE}, TTA {'on' if TTA else 'off'})...")
predictor = Predictor(os.path.join(MODEL_DIR, MODEL_FILE), os.path.join(MODEL_DIR, "aquavision_v2.json"))
print("AquaVision v2 ready ✓")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        x = np.asarray(request.get_json(force=True)["image"], dtype=np.float32)
        if x.ndim == 3:
            x = x[None]
        if x.ndim != 4 or x.shape[1:] != (128, 128, 12):
            return jsonify({"error": f"Expected shape (N, 128, 128, 12), got {x.shape}"}), 400
        prob = predictor.predict_proba(x, tta=TTA)            # (N, 128, 128)
        return jsonify({"probs": np.round(prob[..., None], 4).tolist(), "threshold": predictor.threshold})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_FILE, "tta": TTA, "threshold": predictor.threshold})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5003")), debug=False)
