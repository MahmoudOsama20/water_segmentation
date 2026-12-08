# AquaVision v2

v2 rebuilds how this project is evaluated and trained, using recent research. The data checks and the
classical baseline below were measured on the full 306-tile dataset with the CPU scripts in this folder.
The deep-learning comparison (v1 recipe vs v2 recipe on the same folds) ran in the Kaggle notebook on a T4 GPU.

## What the data checks found

| Check | Result | What it means |
| --- | --- | --- |
| Tiles that share pixels | 203 overlapping pairs, 161 groups; 215 of 306 tiles overlap another tile | A random split puts the same ground in training and test |
| v1's test split | 17 of 31 test tiles share pixels with training or validation tiles | A per-pixel model trained on v1's split scores 0.81 IoU on those 17 and 0.71 on the other 14 |
| QA band, bit 5 | Set on 19.4 % of pixels; matches the water labels at 0.65 IoU on its own | It is the HLS Fmask **water** flag (HLS v2.0 User Guide, Table 9), not "adjacent cloud" as v1 decoded it |
| QA band, bits 1 and 2 | Cloud and adjacent-to-cloud, 0.2 % and 0.6 % of pixels | v1 never used the real cloud bits |
| Historical water maps alone (v1 test split) | ESA WorldCover water 0.42 IoU; JRC occurrence > 0 0.57 IoU | Helpful hints, far from the answer |
| Index thresholds (v1 test split) | NDWI 0.59 IoU; MNDWI 0.61 IoU | The bar any learned model has to clear |

Sources: `results/data_checks.json`, `results/v1_split_overlap_check.json`.

## Results: overlap-aware 5-fold cross-validation

Every tile is scored by a model that never saw any of its pixels; thresholds come from an inner validation split.

| Model | Water IoU | Precision | Recall | Per-image IoU | Fold IoU (mean ± sd) |
| --- | --- | --- | --- | --- | --- |
| Gradient boosting, v1's 14 channels | 0.722 | 0.866 | 0.813 | 0.634 | 0.721 ± 0.025 |
| Gradient boosting, v2 channels + historical maps | 0.721 | 0.862 | 0.815 | 0.622 | 0.720 ± 0.027 |
| Gradient boosting, v2 channels | 0.710 | 0.853 | 0.809 | 0.576 | 0.709 ± 0.029 |
| Gradient boosting, v2 channels without the Fmask water bit | 0.712 | 0.857 | 0.808 | 0.572 | 0.711 ± 0.028 |
| v1 recipe (U-Net from scratch, PyTorch port, 7.8 M params) | 0.709 | 0.824 | 0.835 | 0.601 | 0.707 ± 0.042 |
| v1 recipe, random folds (leak check) | 0.714 | 0.831 | 0.835 | 0.603 | 0.714 ± 0.043 |
| v2 without Landsat pretraining | 0.659 | 0.785 | 0.804 | 0.553 | 0.661 ± 0.038 |
| v2 + historical maps | 0.740 | 0.823 | 0.880 | 0.620 | 0.746 ± 0.028 |
| **v2 (SSL4EO-L U-Net, 14.5 M params)** | **0.749** | **0.845** | **0.869** | **0.606** | **0.754 ± 0.023** |

Deep-learning rows: out-of-fold predictions with 8-view TTA, thresholds from each fold's inner validation split
(`results/cv_results.csv`). What they show:

- **v2 beats v1's recipe by +0.040 IoU on the same folds**, with higher precision and recall and half the
  fold-to-fold spread.
- **The Landsat pretraining is what makes it work:** the same network from scratch drops to 0.659.
- **TTA adds about +0.016 IoU** for v2 (0.753 vs 0.736 at threshold 0.5).
- **The historical maps do not help the U-Net** (0.740), so the final model leaves them out.
- **Overlap leakage flatters v1's recipe only slightly** (0.714 random vs 0.709 grouped).

The final model (v2, trained on all 306 tiles for 66 epochs, threshold 0.5) is in `../models/v2/`:
58 MB in FP32 and 15 MB in INT8. On the 5 sample tiles, INT8 masks agree with FP32 at 0.992 IoU, and with
8-view TTA one tile takes about 270 ms (FP32) or 90 ms (INT8) on a cloud CPU (a single rough measurement). The sample tiles were part of
the final model's training data, so those runs check the export, not accuracy.

Source: `results/gbdt_cv.json`. Three things these numbers show:

- **One 31-tile split is not enough to rank models.** The v2 + historical maps model scores 0.721 across all
  306 tiles but 0.764 on v1's 31 test tiles, so v1's 0.78 cannot be compared with a cross-validated number.
  The notebook trains v1's recipe on the same folds to give a fair comparison.
- **Overlap leakage barely moves this per-pixel model:** random 5-fold CV gives 0.719 against 0.721 grouped,
  but its fold-to-fold spread is three times larger (± 0.084 against ± 0.027). A U-Net sees whole tiles and
  can memorise shared ground, so the notebook also runs v1's recipe with random folds to measure the effect.
- **The historical maps help a little (about +0.01 IoU); the Fmask water bit adds nothing on top of the
  spectral bands.** v2 keeps the historical maps out of the main model, because a fixed land-cover map and a
  long-term occurrence map cannot see new or vanished water. The notebook tests them as an ablation and
  switches to them only if they add more than 0.01 IoU.

## What v2 changes

| Area | v1 | v2 |
| --- | --- | --- |
| Evaluation | One random 244 / 31 / 31 split; the comparison notebook searches thresholds on the test tiles | 5 folds over overlap groups (`groups.json`), stratified by water fraction; thresholds from inner validation; per-image IoU scores empty tiles correctly |
| QA band | Bits 3 to 5 merged into one "bad pixel" flag | Unreliable (cloud, adjacent, shadow, fill), snow or ice, high aerosol, and Fmask water as separate channels |
| Spectral input | Z-score with training statistics | Reflectance / 0.3, clipped to 0 to 1 (the range the SSL4EO-L weights were trained on) |
| Other channels | NDWI, MNDWI, two DEMs, WorldCover, occurrence | NDWI, MNDWI, AWEI, Copernicus DEM in km, terrain slope; historical maps only as an ablation |
| Model | U-Net from scratch + ImageNet DeepLabV3+ | U-Net with a ResNet-18 encoder pretrained on Landsat 8/9 OLI surface reflectance (SSL4EO-L), scSE attention |
| Loss and training | Weighted BCE + Dice, Adam 1e-4 | BCE + Lovász hinge, AdamW 3e-4 with warm-up and cosine decay, spectral gain and offset jitter, mixed precision |
| Inference | Two models in two frameworks, averaged | 8-view flip and rotation TTA; one ONNX model on CPU (FP32 or INT8) |

## How to run

**Train and compare (Kaggle, GPU T4; an estimated 5 to 10 minutes per configuration, and the log prints the elapsed time):**
1. Push this repository, then create a Kaggle notebook from `notebooks/aquavision_v2_kaggle.ipynb`.
2. Add the satellite dataset as an input, choose GPU T4, and turn Internet on (the Landsat weights download from Hugging Face).
3. Run all. Copy `final/aquavision_v2.onnx`, `final/aquavision_v2_int8.onnx` and `final/aquavision_v2.json` to `models/v2/` (`.onnx` files go through Git LFS, like the v1 models), and `cv_results.json` / `cv_results.csv` to `v2/results/`.

**Checks on CPU (from this folder):**
```bash
pip install -r requirements.txt
python -m pytest -q tests
python scripts/data_checks.py --data "<dataset>/data" --out results/data_checks.json
python scripts/gbdt_baseline.py --data "<dataset>/data" --groups groups.json --out results/gbdt_cv.json
python scripts/v1_split_overlap.py "<dataset>/data" results/v1_split_overlap_check.json
```

**Predict with the exported model (CPU, no PyTorch):**
```bash
python scripts/predict.py --model ../models/v2/aquavision_v2.onnx --config ../models/v2/aquavision_v2.json \
    "../Samples to test/satellite images/sample_1.tif"
```

## Files

| Path | Contents |
| --- | --- |
| `aquavision/data.py` | Tile reading, HLS QA decoding, v1 and v2 channel builders, spectral jitter |
| `aquavision/groups.py` | Overlap detection, overlap groups, grouped stratified folds |
| `aquavision/metrics.py` | Pooled and per-image metrics, exact threshold search |
| `aquavision/tta.py` | 8-view flip and rotation TTA (NumPy and PyTorch) |
| `aquavision/model.py` | SSL4EO-L ResNet-18 U-Net with scSE; PyTorch port of the v1 U-Net |
| `aquavision/train.py` | Training loop, cross-validation, final model; presets for v1 and v2 |
| `aquavision/export.py` | ONNX export, PyTorch-vs-ONNX check, INT8 quantization, CPU benchmark |
| `aquavision/infer.py` | ONNX Runtime predictor (NumPy only) |
| `notebooks/aquavision_v2_kaggle.ipynb` | End-to-end training and comparison on Kaggle |
| `scripts/` | Data checks, gradient-boosting baseline, v1-split overlap check, prediction CLI |
| `groups.json` | Overlap group of every tile, plus the overlapping pairs |
| `tests/test_core.py` | Tests for the NumPy parts (run on CPU) |

## References

- Ezz et al. (2026). Progressive Attention-Enhanced EfficientNet-UNet for Robust Water-Body Mapping from Satellite Imagery. *Sensors* 26, 963. https://doi.org/10.3390/s26030963
- Jonnala et al. (2025). AER U-Net for water body segmentation using Sentinel-2 images. *Scientific Reports*. https://doi.org/10.1038/s41598-025-99322-z
- Benali et al. (2025). Dual-Stream Convolutional Networks for Water Body Mapping. *IJCIS* 18:260. https://doi.org/10.1007/s44196-025-00985-3
- Dofitas Jr et al. (2025). A Hybrid Deep Learning Approach Using Vision Transformer and U-Net for Flood Segmentation. *CMC*. https://doi.org/10.32604/cmc.2025.069374
- Berka et al. (2025). Enhancing DeepLabV3+ to Fuse Aerial and Satellite Images for Semantic Segmentation. https://arxiv.org/abs/2503.22909
- Stewart et al. (2023). SSL4EO-L: Datasets and Foundation Models for Landsat Imagery. NeurIPS. https://arxiv.org/abs/2306.09424
- Szwarcman et al. (2024). Prithvi-EO-2.0. https://arxiv.org/abs/2412.02732
- Isensee et al. (2024). nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation. MICCAI. https://arxiv.org/abs/2404.09556
- Ploton et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications* 11, 4540. https://doi.org/10.1038/s41467-020-18321-y
- Berman et al. (2018). The Lovász-Softmax loss. CVPR. https://arxiv.org/abs/1705.08790
- Roy et al. (2018). Concurrent Spatial and Channel Squeeze & Excitation in Fully Convolutional Networks. MICCAI. https://arxiv.org/abs/1803.02579
- Woo et al. (2018). CBAM: Convolutional Block Attention Module. ECCV. https://arxiv.org/abs/1807.06521
- NASA (2021). HLS Product User Guide, v2.0 (QA bits: Table 9). https://lpdaac.usgs.gov/documents/1698/HLS_User_Guide_V2.pdf
