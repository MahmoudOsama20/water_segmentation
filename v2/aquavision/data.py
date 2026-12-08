"""Loading HLS tiles and turning them into model inputs (NumPy only).

Each tile is 12 bands x 128 x 128 from Harmonized Landsat Sentinel-2 (HLS v2.0):

    0 coastal aerosol, 1 blue, 2 green, 3 red, 4 NIR, 5 SWIR1, 6 SWIR2   (int16, x 0.0001 = reflectance)
    7 QA (Fmask bit field, uint8, 255 = fill)
    8 MERIT DEM, 9 Copernicus DEM (metres)
    10 ESA WorldCover class (80 = permanent water)
    11 JRC water occurrence (0-100 %)

Everything here is per pixel or per tile, so the original 128 x 128 shape and resolution are kept,
as the Cellula brief requires.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

import numpy as np

BAND_NAMES = ("coastal", "blue", "green", "red", "nir", "swir1", "swir2", "qa",
              "merit_dem", "copernicus_dem", "esa_worldcover", "water_occurrence")
N_SPECTRAL = 7
REFLECTANCE_SCALE = 1e-4          # HLS v2.0 User Guide: reflectance = int16 * 0.0001
QA_FILL = 255                     # Fmask fill value
# HLS v2.0 Fmask bits (User Guide, Table 9). v1 decoded bits 3-5 as cloud / shadow / adjacent;
# bit 5 is in fact the per-scene WATER flag and bits 1-2 (cloud, adjacent) were never used.
QA_BIT = {"cloud": 1, "adjacent": 2, "shadow": 3, "snow_ice": 4, "water": 5}
WORLDCOVER_WATER = 80
PIXEL_SIZE_M = 30.0


# --------------------------------------------------------------------------- reading

def read_tile(path: str) -> np.ndarray:
    """Read one 12-band GeoTIFF as float32 (H, W, 12)."""
    try:
        import tifffile
        arr = tifffile.imread(path)
    except Exception:                                   # fall back to rasterio when installed
        import rasterio
        with rasterio.open(path) as src:
            arr = src.read()
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"{path}: expected 3 dimensions, got shape {arr.shape}")
    if arr.shape[0] == len(BAND_NAMES) and arr.shape[-1] != len(BAND_NAMES):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[-1] != len(BAND_NAMES):
        raise ValueError(f"{path}: expected {len(BAND_NAMES)} bands, got shape {arr.shape}")
    return arr


def read_mask(path: str) -> np.ndarray:
    """Read a label (PNG or TIFF) as uint8 0/1 (H, W)."""
    if path.lower().endswith((".tif", ".tiff")):
        import tifffile
        m = tifffile.imread(path)
    else:
        from PIL import Image
        m = np.array(Image.open(path))
    m = np.asarray(m)
    if m.ndim == 3:
        m = m[..., 0] if m.shape[-1] <= 4 else m[0]
    return (m > 0).astype(np.uint8)


def list_pairs(data_dir: str) -> list[str]:
    """Stems that have both an image and a label, in v1's order (string sort)."""
    img = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(data_dir, "images"))}
    lbl = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(data_dir, "labels"))}
    return sorted(img & lbl)


def _find(folder: str, stem: str, exts: tuple[str, ...]) -> str:
    for e in exts:
        p = os.path.join(folder, stem + e)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no file for {stem} in {folder}")


def load_dataset(data_dir: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (stems, X raw float32 (N,128,128,12), Y uint8 (N,128,128))."""
    stems = list_pairs(data_dir)
    X = np.stack([read_tile(_find(os.path.join(data_dir, "images"), s, (".tif", ".tiff"))) for s in stems])
    Y = np.stack([read_mask(_find(os.path.join(data_dir, "labels"), s, (".png", ".tif", ".tiff"))) for s in stems])
    return stems, X, Y


# --------------------------------------------------------------------------- features

@dataclass
class FeatureConfig:
    """Which channels to build and how to scale them.

    preset="v2" (default): physically scaled inputs that do not depend on dataset statistics.
    preset="v1": reproduces v1's 14 channels exactly (z-scored reflectance, v1's QA decoding,
    both DEMs min-max scaled, WorldCover + occurrence, NDWI, MNDWI), for like-for-like baselines.
    """
    preset: str = "v2"
    spectral: str = "ssl4eo"           # "ssl4eo": reflectance / 0.3 clipped to [0, 1]; "zscore"
    ssl4eo_max_reflectance: float = 0.3  # GEE display range used to build SSL4EO-L uint8 images
    indices: bool = True               # NDWI, MNDWI, AWEI
    qa_flags: bool = True              # unreliable (cloud | adjacent | shadow | fill), snow/ice, high aerosol
    fmask_water: bool = True           # Fmask per-scene water bit
    dem: bool = True                   # Copernicus DEM (km) + terrain slope
    priors: bool = False               # ESA WorldCover water + JRC water occurrence (historical maps)

    def channel_names(self) -> list[str]:
        if self.preset == "v1":
            return list(BAND_NAMES[:7]) + ["qa_v1_bad", "merit_dem", "copernicus_dem", "worldcover_water",
                                           "water_occurrence", "ndwi", "mndwi"]
        names = list(BAND_NAMES[:N_SPECTRAL])
        if self.indices:
            names += ["ndwi", "mndwi", "awei"]
        if self.qa_flags:
            names += ["qa_unreliable", "qa_snow_ice", "qa_high_aerosol"]
        if self.fmask_water:
            names += ["fmask_water"]
        if self.dem:
            names += ["dem_km", "slope"]
        if self.priors:
            names += ["worldcover_water", "water_occurrence"]
        return names

    @property
    def n_channels(self) -> int:
        return len(self.channel_names())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _reflectance(X: np.ndarray) -> np.ndarray:
    """Bands 0-6 as surface reflectance in [0, 1]; negatives and fill (-9999) become 0."""
    return np.clip(X[..., :N_SPECTRAL], 0.0, 10000.0) * REFLECTANCE_SCALE


def _qa_bits(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qa = np.nan_to_num(X[..., 7], nan=QA_FILL).astype(np.int32)
    return qa, qa == QA_FILL


def fit_stats(X_raw: np.ndarray, cfg: FeatureConfig) -> dict:
    """Statistics from TRAINING tiles only (never validation or test)."""
    stats: dict = {}
    dem = X_raw[..., 9]
    valid = dem[dem > -9000]
    stats["dem_fill"] = float(np.median(valid)) if valid.size else 0.0
    if cfg.preset == "v1" or cfg.spectral == "zscore":
        refl = np.clip(X_raw[..., :N_SPECTRAL], 0.0, 10000.0)
        stats["refl_mean"] = refl.reshape(-1, N_SPECTRAL).mean(0).astype(float).tolist()
        stats["refl_std"] = (refl.reshape(-1, N_SPECTRAL).std(0) + 1e-8).astype(float).tolist()
    if cfg.preset == "v1":
        for b in (8, 9):
            v = X_raw[..., b][X_raw[..., b] > -9000]
            stats[f"dem{b}_fill"] = float(np.median(v)) if v.size else 0.0
            stats[f"dem{b}_min"] = float(v.min()) if v.size else 0.0
            stats[f"dem{b}_max"] = float(v.max()) if v.size else 1.0
    return stats


def _slope(dem: np.ndarray) -> np.ndarray:
    """Terrain slope (rise over run), per tile, clipped to [0, 1]. Water surfaces are flat."""
    gy, gx = np.gradient(dem, PIXEL_SIZE_M, axis=(-2, -1))
    return np.clip(np.hypot(gx, gy), 0.0, 1.0)


def build_features(X_raw: np.ndarray, cfg: FeatureConfig, stats: dict) -> np.ndarray:
    """(N, H, W, 12) or (H, W, 12) raw tiles -> float32 features with cfg.channel_names() order."""
    single = X_raw.ndim == 3
    X = X_raw[None] if single else X_raw
    X = np.asarray(X, dtype=np.float32)
    out = _build_v1(X, stats) if cfg.preset == "v1" else _build_v2(X, cfg, stats)
    out = np.nan_to_num(out.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return out[0] if single else out


def _indices(r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g, n, s1, s2 = r[..., 2], r[..., 4], r[..., 5], r[..., 6]
    ndwi = np.clip((g - n) / (g + n + 1e-6), -1, 1)
    mndwi = np.clip((g - s1) / (g + s1 + 1e-6), -1, 1)
    awei = np.clip(4.0 * (g - s1) - (0.25 * n + 2.75 * s2), -2.0, 2.0)   # Feyisa et al. 2014, reflectance units
    return ndwi, mndwi, awei


def _build_v2(X: np.ndarray, cfg: FeatureConfig, stats: dict) -> np.ndarray:
    r = _reflectance(X)
    if cfg.spectral == "ssl4eo":
        spectral = np.clip(r / cfg.ssl4eo_max_reflectance, 0.0, 1.0)
    elif cfg.spectral == "zscore":
        raw = np.clip(X[..., :N_SPECTRAL], 0.0, 10000.0)
        spectral = (raw - np.asarray(stats["refl_mean"], np.float32)) / np.asarray(stats["refl_std"], np.float32)
    else:
        raise ValueError(f"unknown spectral scaling {cfg.spectral!r}")
    chans = [spectral]
    if cfg.indices:
        chans.append(np.stack(_indices(r), -1))
    qa, fill = _qa_bits(X)
    bit = lambda name: ((qa >> QA_BIT[name]) & 1).astype(bool) & ~fill
    if cfg.qa_flags:
        unreliable = bit("cloud") | bit("adjacent") | bit("shadow") | fill
        high_aerosol = (((qa >> 6) & 3) == 3) & ~fill
        chans.append(np.stack([unreliable, bit("snow_ice"), high_aerosol], -1).astype(np.float32))
    if cfg.fmask_water:
        chans.append(bit("water").astype(np.float32)[..., None])
    if cfg.dem:
        dem = np.where(X[..., 9] > -9000, X[..., 9], stats.get("dem_fill", 0.0))
        chans.append(np.stack([dem / 1000.0, _slope(dem)], -1))
    if cfg.priors:
        wc = (np.nan_to_num(X[..., 10]).astype(np.int32) == WORLDCOVER_WATER).astype(np.float32)
        occ = np.clip(np.nan_to_num(X[..., 11]), 0, 100) / 100.0
        chans.append(np.stack([wc, occ], -1))
    return np.concatenate(chans, axis=-1)


def _build_v1(X: np.ndarray, stats: dict) -> np.ndarray:
    """Exactly v1's preprocess(): 12 bands + NDWI + MNDWI (14 channels)."""
    out = X.copy()
    refl = np.clip(X[..., :N_SPECTRAL], 0.0, 10000.0)
    out[..., :N_SPECTRAL] = (refl - np.asarray(stats["refl_mean"], np.float32)) / np.asarray(stats["refl_std"], np.float32)
    qa = X[..., 7].astype(np.int32)
    out[..., 7] = np.clip(((qa >> 3) & 1) + ((qa >> 4) & 1) + ((qa >> 5) & 1), 0, 1)   # v1's decoding, kept as-is
    for b in (8, 9):
        d = np.where(X[..., b] < -9000, stats[f"dem{b}_fill"], X[..., b])
        out[..., b] = np.clip((d - stats[f"dem{b}_min"]) / (stats[f"dem{b}_max"] - stats[f"dem{b}_min"] + 1e-8), 0, 1)
    out[..., 10] = (X[..., 10].astype(np.int32) == WORLDCOVER_WATER)
    out[..., 11] = np.clip(X[..., 11] / 100.0, 0, 1)
    g, n, s1 = refl[..., 2], refl[..., 4], refl[..., 5]
    ndwi = np.clip((g - n) / (g + n + 1e-8), -1, 1)
    mndwi = np.clip((g - s1) / (g + s1 + 1e-8), -1, 1)
    return np.concatenate([out, ndwi[..., None], mndwi[..., None]], axis=-1)


def spectral_jitter(X_raw_tile: np.ndarray, rng: np.random.Generator, gain: float = 0.05,
                    offset: float = 50.0) -> np.ndarray:
    """Training-only augmentation: per-band gain and offset on the reflectance bands (raw DN units),
    mimicking residual calibration and atmospheric differences between sensors and dates."""
    x = X_raw_tile.copy()
    valid = x[..., :N_SPECTRAL] > -9000
    g = rng.uniform(1 - gain, 1 + gain, N_SPECTRAL).astype(np.float32)
    o = rng.normal(0.0, offset, N_SPECTRAL).astype(np.float32)
    x[..., :N_SPECTRAL] = np.where(valid, x[..., :N_SPECTRAL] * g + o, x[..., :N_SPECTRAL])
    return x


def water_fraction(Y: np.ndarray) -> np.ndarray:
    return Y.reshape(len(Y), -1).mean(1)
