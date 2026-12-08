"""Training and overlap-aware cross-validation (PyTorch).

Protocol (one config):
  for each of 5 outer folds (whole overlap groups, stratified by water fraction):
      hold out ~12 % of the training groups as inner validation (early stopping + threshold)
      fit normalisation statistics on the inner-training tiles only
      train; keep the epoch with the best inner-validation IoU
      predict the outer fold with and without test-time augmentation (8 flips/rotations)
  report pooled out-of-fold (OOF) metrics: every tile is scored by a model that never saw
  any pixel of it.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from . import data as D
from . import groups as G
from . import metrics as M
from . import tta as T
from .model import build_model, count_parameters


# --------------------------------------------------------------------------- config

@dataclass
class TrainConfig:
    name: str = "v2"
    arch: str = "unet_resnet18"
    pretrained: str | None = "ssl4eo_oli_sr"
    attention: str | None = "scse"
    loss: str = "bce_lovasz"            # "bce_lovasz" (v2) | "wbce_dice" (v1)
    features: dict = field(default_factory=lambda: D.FeatureConfig().to_dict())
    optimizer: str = "adamw"            # "adamw" | "adam"
    lr: float = 3e-4
    weight_decay: float = 1e-4
    scheduler: str = "cosine"           # "cosine" (with warm-up) | "plateau" (v1)
    warmup_epochs: int = 3
    epochs: int = 80
    patience: int = 20
    batch_size: int = 16
    spectral_aug: bool = True
    amp: bool = True
    seed: int = 42
    num_workers: int = 2

    def replace(self, **kw) -> "TrainConfig":
        return dataclasses.replace(self, **kw)

    def feature_config(self) -> D.FeatureConfig:
        return D.FeatureConfig.from_dict(self.features)


def preset_v1(**kw) -> TrainConfig:
    """v1's recipe, ported to PyTorch: same U-Net, channels, loss, optimizer and schedule."""
    cfg = TrainConfig(name="v1_recipe", arch="v1_unet", pretrained=None, attention=None, loss="wbce_dice",
                      features=D.FeatureConfig(preset="v1").to_dict(), optimizer="adam", lr=1e-4,
                      weight_decay=0.0, scheduler="plateau", epochs=100, patience=20, spectral_aug=False)
    return cfg.replace(**kw)


def preset_v2(**kw) -> TrainConfig:
    """v2: SSL4EO-L ResNet-18 U-Net + scSE, BCE + Lovasz, cosine schedule, D4 + spectral augmentation."""
    return TrainConfig().replace(**kw)


def preset_v2_scratch(**kw) -> TrainConfig:
    """Ablation: same as v2 without the Landsat pretraining (z-scored inputs, higher LR)."""
    return TrainConfig(name="v2_scratch", pretrained=None, lr=1e-3,
                       features=D.FeatureConfig(spectral="zscore").to_dict()).replace(**kw)


def preset_v2_priors(**kw) -> TrainConfig:
    """Ablation: v2 plus the historical water maps (ESA WorldCover water, JRC occurrence)."""
    return TrainConfig(name="v2_priors", features=D.FeatureConfig(priors=True).to_dict()).replace(**kw)


# --------------------------------------------------------------------------- data

class TileDataset(torch.utils.data.Dataset):
    """Raw tiles in, features out. Augmentation (training only) is applied to the RAW bands, so the
    water indices and flags are always recomputed consistently from the augmented reflectance."""

    def __init__(self, X_raw, Y, idx, fcfg: D.FeatureConfig, stats: dict, train: bool, spectral_aug: bool):
        self.X, self.Y, self.idx = X_raw, Y, np.asarray(idx)
        self.fcfg, self.stats, self.train, self.spectral_aug = fcfg, stats, train, spectral_aug

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i):
        x = self.X[self.idx[i]]
        y = self.Y[self.idx[i]]
        if self.train:
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))
            if self.spectral_aug:
                x = D.spectral_jitter(x, rng)
            k, flip = T.D4[int(rng.integers(len(T.D4)))]
            x = T.apply(x, k, flip, (0, 1))
            y = T.apply(y, k, flip, (0, 1))
        f = D.build_features(np.ascontiguousarray(x), self.fcfg, self.stats)
        return (torch.from_numpy(np.ascontiguousarray(f.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(y[None]).astype(np.float32)))


# --------------------------------------------------------------------------- loss

class SegLoss(nn.Module):
    def __init__(self, kind: str, pos_weight: float | None = None):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.kind = kind
        if kind == "bce_lovasz":
            self.bce = nn.BCEWithLogitsLoss()
            self.second = smp.losses.LovaszLoss(mode="binary", per_image=False, from_logits=True)
        elif kind == "wbce_dice":
            self.register_buffer("pw", torch.tensor([pos_weight or 1.0], dtype=torch.float32))
            self.bce = None
            self.second = smp.losses.DiceLoss(mode="binary", from_logits=True)
        else:
            raise ValueError(f"unknown loss {kind!r}")

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        if self.kind == "wbce_dice":
            bce = nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pw)
        else:
            bce = self.bce(logits, target)
        return bce + self.second(logits, target)


# --------------------------------------------------------------------------- helpers

def _seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def predict_probs(model: nn.Module, F: np.ndarray, device: torch.device, tta: bool = True,
                  batch_size: int = 32, amp: bool = True) -> np.ndarray:
    """F: (N, H, W, C) features -> (N, H, W) water probabilities."""
    model.eval()
    out = []
    use_amp = amp and device.type == "cuda"
    for s in range(0, len(F), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(F[s:s + batch_size].transpose(0, 3, 1, 2))).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            run = lambda z: torch.sigmoid(model(z).float())
            p = T.tta_predict(run, x, axes=(2, 3)) if tta else run(x)
        out.append(p[:, 0].float().cpu().numpy())
    return np.concatenate(out, axis=0)


def _lr_lambda(cfg: TrainConfig):
    def f(epoch: int) -> float:
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / max(cfg.warmup_epochs, 1)
        progress = (epoch - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs, 1)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return f


# --------------------------------------------------------------------------- training

def fit(cfg: TrainConfig, X: np.ndarray, Y: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray | None,
        device: torch.device, epochs: int | None = None, verbose: bool = True) -> dict:
    """Train one model. With val_idx: early stopping on validation IoU (threshold 0.5).
    Without val_idx: train for `epochs` (used for the final all-data model)."""
    _seed_everything(cfg.seed)
    fcfg = cfg.feature_config()
    stats = D.fit_stats(X[train_idx], fcfg)
    model = build_model(cfg.arch, fcfg.n_channels, cfg.pretrained, cfg.attention).to(device)
    pos_weight = None
    if cfg.loss == "wbce_dice":
        w = float(Y[train_idx].mean())
        pos_weight = (1 - w) / max(w, 1e-6)
    criterion = SegLoss(cfg.loss, pos_weight).to(device)
    params = model.parameters()
    opt = (torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay) if cfg.optimizer == "adamw"
           else torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay))
    n_epochs = epochs or cfg.epochs
    if cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg.replace(epochs=n_epochs)))
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8, min_lr=1e-7)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = _grad_scaler(use_amp)
    loader = torch.utils.data.DataLoader(
        TileDataset(X, Y, train_idx, fcfg, stats, train=True, spectral_aug=cfg.spectral_aug),
        batch_size=cfg.batch_size, shuffle=True, drop_last=len(train_idx) > cfg.batch_size,
        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
        persistent_workers=cfg.num_workers > 0)
    Fv = D.build_features(X[val_idx], fcfg, stats) if val_idx is not None and len(val_idx) else None
    best = {"iou": -1.0, "epoch": 0, "state": None}
    history = []
    t0 = time.time()
    for epoch in range(n_epochs):
        model.train()
        tot, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
            loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item()) * len(xb)
            n += len(xb)
        row = {"epoch": epoch + 1, "train_loss": tot / max(n, 1), "lr": opt.param_groups[0]["lr"]}
        if Fv is not None:
            pv = predict_probs(model, Fv, device, tta=False, amp=cfg.amp)
            row["val_iou"] = M.scores(pv > 0.5, Y[val_idx])["iou"]
            if cfg.scheduler == "plateau":
                with torch.no_grad():
                    vl = criterion(torch.logit(torch.from_numpy(np.clip(pv, 1e-6, 1 - 1e-6))[:, None]).to(device),
                                   torch.from_numpy(Y[val_idx][:, None].astype(np.float32)).to(device))
                sched.step(float(vl))
            if row["val_iou"] > best["iou"]:
                best = {"iou": row["val_iou"], "epoch": epoch + 1,
                        "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})}
            elif epoch + 1 - best["epoch"] >= cfg.patience:
                history.append(row)
                break
        if cfg.scheduler == "cosine":
            sched.step()
        history.append(row)
        if verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
            msg = f"  epoch {epoch + 1:3d} loss {row['train_loss']:.4f}"
            if "val_iou" in row:
                msg += f" val IoU {row['val_iou']:.4f} (best {best['iou']:.4f} @ {best['epoch']})"
            print(msg + f"  [{time.time() - t0:.0f}s]", flush=True)
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return {"model": model, "stats": stats, "best_epoch": best["epoch"] or n_epochs,
            "best_val_iou": best["iou"], "history": history, "seconds": time.time() - t0,
            "n_params": count_parameters(model)}


def run_cv(cfg: TrainConfig, X: np.ndarray, Y: np.ndarray, groups: np.ndarray,
           folds: list[tuple[np.ndarray, np.ndarray]], device: torch.device,
           out_dir: str | None = None, save_models: bool = False, verbose: bool = True) -> dict:
    """Overlap-aware CV. Returns summary metrics plus OOF probabilities (with and without TTA)."""
    fcfg = cfg.feature_config()
    oof = np.full(Y.shape, np.nan, dtype=np.float32)
    oof_tta = np.full(Y.shape, np.nan, dtype=np.float32)
    oof_pred = np.zeros(Y.shape, dtype=bool)
    folds_out = []
    for f, (tr, te) in enumerate(folds):
        if verbose:
            print(f"[{cfg.name}] fold {f + 1}/{len(folds)}: train {len(tr)} tiles, test {len(te)} tiles", flush=True)
        itr, iva = G.inner_split(tr, groups, frac=0.12, seed=cfg.seed + f)
        r = fit(cfg, X, Y, itr, iva, device, verbose=verbose)
        Fva = D.build_features(X[iva], fcfg, r["stats"])
        thr, _ = M.best_threshold(predict_probs(r["model"], Fva, device, tta=True, amp=cfg.amp), Y[iva])
        Fte = D.build_features(X[te], fcfg, r["stats"])
        oof[te] = predict_probs(r["model"], Fte, device, tta=False, amp=cfg.amp)
        oof_tta[te] = predict_probs(r["model"], Fte, device, tta=True, amp=cfg.amp)
        oof_pred[te] = oof_tta[te] > thr
        fold_scores = M.scores(oof_pred[te], Y[te])
        folds_out.append({"fold": f, "best_epoch": r["best_epoch"], "inner_val_iou": r["best_val_iou"],
                          "threshold_from_inner_val": thr, "test_iou": fold_scores["iou"],
                          "seconds": round(r["seconds"], 1)})
        if verbose:
            print(f"  -> fold {f + 1} IoU {fold_scores['iou']:.4f} (threshold {thr:.3f} from inner validation)", flush=True)
        if out_dir and save_models:
            os.makedirs(out_dir, exist_ok=True)
            torch.save({"state_dict": r["model"].state_dict(), "stats": r["stats"], "config": dataclasses.asdict(cfg),
                        "threshold": thr}, os.path.join(out_dir, f"fold{f}.pt"))
        n_params = r["n_params"]
        del r
        if device.type == "cuda":
            torch.cuda.empty_cache()
    covered = ~np.isnan(oof_tta).any(axis=(1, 2))
    Yc = Y[covered]
    best_t, _ = M.best_threshold(oof_tta[covered], Yc)
    fold_ious = [x["test_iou"] for x in folds_out]
    summary = {
        "config": cfg.name,
        "n_params": n_params,
        "tiles_scored": int(covered.sum()),
        "oof_thresholds_from_inner_val": {k: round(v, 4) for k, v in M.scores(oof_pred[covered], Yc).items()},
        "oof_tta_at_0.5": M.summarize(oof_tta[covered], Yc, 0.5),
        "oof_no_tta_at_0.5": M.summarize(oof[covered], Yc, 0.5),
        "fold_iou_mean": round(float(np.mean(fold_ious)), 4),
        "fold_iou_std": round(float(np.std(fold_ious)), 4),
        "threshold_for_final_model": best_t,
        "median_best_epoch": int(np.median([x["best_epoch"] for x in folds_out])),
        "folds": folds_out,
    }
    result = {"summary": summary, "config": dataclasses.asdict(cfg), "oof": oof, "oof_tta": oof_tta}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "cv_summary.json"), "w") as fh:
            json.dump({"summary": summary, "config": dataclasses.asdict(cfg)}, fh, indent=1)
        np.save(os.path.join(out_dir, "oof_tta.npy"), oof_tta.astype(np.float16))
    return result


def fit_final(cfg: TrainConfig, X: np.ndarray, Y: np.ndarray, epochs: int, threshold: float,
              device: torch.device, out_path: str | None = None) -> dict:
    """Train on every tile for a fixed number of epochs (the CV median best epoch)."""
    r = fit(cfg, X, Y, np.arange(len(X)), None, device, epochs=epochs)
    bundle = {"state_dict": r["model"].state_dict(), "stats": r["stats"], "config": dataclasses.asdict(cfg),
              "threshold": float(threshold), "epochs": epochs}
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        torch.save(bundle, out_path)
    r["bundle"] = bundle
    return r
