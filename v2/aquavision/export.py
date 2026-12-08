"""Export the final model to ONNX, check it, quantize it to INT8 and benchmark it (CPU).

ONNX Runtime serves one model on CPU without TensorFlow or PyTorch in the container. Static INT8
quantization (QDQ, per-channel weights; Jacob et al., CVPR 2018) shrinks the file about 4x and usually
speeds up CPU inference; agreement with the FP32 model is measured, not assumed.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np


def export_onnx(model, n_channels: int, path: str, size: int = 128, opset: int = 17) -> str:
    import inspect

    import torch
    model = model.eval().cpu().float()
    dummy = torch.zeros(1, n_channels, size, size, dtype=torch.float32)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    kwargs = dict(input_names=["features"], output_names=["logits"],
                  dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
                  opset_version=opset, do_constant_folding=True)
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False            # the TorchScript exporter: stable, no onnxscript needed
    torch.onnx.export(model, dummy, path, **kwargs)
    return path


def onnx_session(path: str, threads: int | None = None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def max_abs_diff_vs_torch(model, path: str, F: np.ndarray) -> float:
    """F: (N, H, W, C). Largest absolute logit difference between PyTorch and ONNX Runtime."""
    import torch
    x = np.ascontiguousarray(F.transpose(0, 3, 1, 2)).astype(np.float32)
    with torch.no_grad():
        ref = model.eval().cpu().float()(torch.from_numpy(x)).numpy()
    out = onnx_session(path).run(None, {"features": x})[0]
    return float(np.abs(ref - out).max())


class _CalibrationReader:
    def __init__(self, F: np.ndarray, batch: int = 8):
        self.batches = [np.ascontiguousarray(F[i:i + batch].transpose(0, 3, 1, 2)).astype(np.float32)
                        for i in range(0, len(F), batch)]
        self.i = 0

    def get_next(self):
        if self.i >= len(self.batches):
            return None
        self.i += 1
        return {"features": self.batches[self.i - 1]}

    def rewind(self):
        self.i = 0


def quantize_int8(fp32_path: str, int8_path: str, F_calib: np.ndarray) -> str:
    """Static INT8 quantization with calibration tiles F_calib (N, H, W, C)."""
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(_CalibrationReader, CalibrationDataReader):
        pass

    pre = fp32_path.replace(".onnx", "_pre.onnx")
    quant_pre_process(fp32_path, pre, skip_symbolic_shape=True)
    quantize_static(pre, int8_path, Reader(F_calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    os.remove(pre)
    return int8_path


def benchmark(path: str, F: np.ndarray, threads: int = 1, runs: int = 30, tta: bool = False) -> dict:
    """Median CPU latency per tile (batch 1), optionally with the 8-view TTA."""
    sess = onnx_session(path, threads)
    x = np.ascontiguousarray(F[:1].transpose(0, 3, 1, 2)).astype(np.float32)
    views = 8 if tta else 1
    for _ in range(3):
        sess.run(None, {"features": x})
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        for _ in range(views):
            sess.run(None, {"features": x})
        times.append((time.perf_counter() - t) * 1000)
    return {"ms_per_tile": round(float(np.median(times)), 2), "threads": threads, "tta": tta,
            "file_mb": round(os.path.getsize(path) / 2 ** 20, 2)}


def write_serving_config(path: str, feature_config: dict, stats: dict, threshold: float,
                         tta: bool = True, extra: dict | None = None) -> None:
    """Everything the ONNX predictor needs besides the network itself."""
    cfg = {"features": feature_config, "stats": stats, "threshold": float(threshold), "tta": bool(tta),
           "input_name": "features", "output": "logits"}
    if extra:
        cfg.update(extra)
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
