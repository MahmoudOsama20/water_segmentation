"""Test-time augmentation over the 8 flips and 90-degree rotations of a square tile (the D4 group).

Works with NumPy arrays and PyTorch tensors. These transforms are exact on a 128 x 128 grid: no
resampling, so the original shape and resolution are kept.
"""
from __future__ import annotations

from typing import Callable, Sequence

D4: list[tuple[int, bool]] = [(k, flip) for flip in (False, True) for k in range(4)]


def _is_torch(x) -> bool:
    return hasattr(x, "detach") and hasattr(x, "device")


def _rot90(x, k: int, axes: tuple[int, int]):
    if k % 4 == 0:
        return x
    if _is_torch(x):
        import torch
        return torch.rot90(x, k, dims=list(axes))
    import numpy as np
    return np.rot90(x, k, axes=axes)


def _flip(x, axis: int):
    if _is_torch(x):
        import torch
        return torch.flip(x, dims=[axis])
    import numpy as np
    return np.flip(x, axis=axis)


def apply(x, k: int, flip: bool, axes: tuple[int, int]):
    """Forward transform: optional flip along the last spatial axis, then k quarter turns."""
    y = _flip(x, axes[1]) if flip else x
    return _rot90(y, k, axes)


def invert(y, k: int, flip: bool, axes: tuple[int, int]):
    """Undo `apply` (rotate back, then flip back)."""
    x = _rot90(y, -k, axes)
    return _flip(x, axes[1]) if flip else x


def tta_predict(predict_fn: Callable, x, axes: tuple[int, int],
                transforms: Sequence[tuple[int, bool]] = D4):
    """Mean of predict_fn over the transforms, each mapped back to the original orientation.
    predict_fn must return an array whose spatial axes are at the same positions as in x."""
    total = None
    for k, flip in transforms:
        out = invert(predict_fn(apply(x, k, flip, axes)), k, flip, axes)
        total = out if total is None else total + out
    return total / len(transforms)
