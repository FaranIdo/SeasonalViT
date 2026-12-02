# SeasonalViT and GloSeaN

[![Paper](https://img.shields.io/badge/Paper-IEEE%20JSTARS-00629B)](https://doi.org/10.1109/JSTARS.2026.3710845)
[![Dataset](https://img.shields.io/badge/Dataset-GloSeaN%20on%20Hugging%20Face-FFD21E)](https://huggingface.co/datasets/IdoFaran/GloSeaN)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue)](LICENSE)

Official code for **"SeasonalViT: A Dual-Scale Temporal Transformer for NDVI Forecasting"**
(IEEE JSTARS, 2026), and the **GloSeaN** (Global Seasonal NDVI Archive) dataset.

**Paper:** [IEEE Xplore](https://ieeexplore.ieee.org/document/11595919) ·
DOI [10.1109/JSTARS.2026.3710845](https://doi.org/10.1109/JSTARS.2026.3710845)<br>
**Dataset: [GloSeaN on Hugging Face](https://huggingface.co/datasets/IdoFaran/GloSeaN)**

SeasonalViT forecasts future NDVI from multi-decadal seasonal image sequences. A
Swin-T spatial encoder embeds each seasonal image, and a dual-scale temporal transformer
models both phenological cycles (within a year) and decadal trends (across years) in a
single forward pass.

## GloSeaN dataset

> **Download: [huggingface.co/datasets/IdoFaran/GloSeaN](https://huggingface.co/datasets/IdoFaran/GloSeaN)**
>
> The dataset card describes the shard format and shows how to load single samples.

| Attribute | Value |
|---|---|
| Locations | 200,000 tiles (250,000 sampled from [SSL4EO-L](https://arxiv.org/abs/2306.09424), filtered for completeness) |
| Time span | 1990 to 2024, 4 seasons per year (140 timesteps) |
| Tile size | 256 × 256 pixels at 30 m (Landsat), NDVI as float16 |
| Format | safetensors training shards with nodata masks (5.5 TB) |
| License | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |

| Hugging Face folder | Tiles | Paper split(s) |
|---|---|---|
| `train/` | 157,523 | `train` |
| `val_iid/` | 8,000 | `val_iid`; also part of `ood_t` |
| `ood_t_extra/` | 12,000 | `ood_t` (with `val_iid/`: 20,000 tiles, 2023 to 2024 targets) |
| `ood_spatial/` | 22,477 | `ood_s` (2022 targets) and `ood_st` (2023 to 2024 targets) |

The split manifests used in the paper (`data/splits_200k.json`, `data/shard_lists/`) and
the location index (`data/locations.json`, `data/locations_200k.json`) are in this
repository. Per-tile ESA WorldCover land-cover fractions (`landcover_stats.json`, used by
the baseline evaluation, figure, and geographic-strata scripts) are in the dataset; place
the file at `data/landcover_stats.json`.

The original per-location GeoTIFFs (264 × 264 pixels, 140 bands named `{year}_{season}`,
NoData -9999) are not hosted. They can be regenerated from Google Earth Engine with
`data/download/download_ndvi_35years.py` (see `data/download/DOWNLOAD_35YEARS.md`).
See `docs/specific/dataset_splits.md` for how the splits were built and
`docs/ndvi_dataset.md` for band naming and preprocessing.

## Installation

```bash
git clone https://github.com/FaranIdo/SeasonalViT.git
cd SeasonalViT
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run the tests to check the install:

```bash
python -m pytest tests/ -q
```

## Usage

### 1. Download the shards

```bash
pip install huggingface_hub
# One folder (val_iid/, about 220 GB); drop --include to download everything (5.5 TB)
hf download IdoFaran/GloSeaN --repo-type dataset --local-dir data/GloSeaN \
    --include "val_iid/*"
```

The training scripts read these shards directly. To build shards from regenerated
GeoTIFFs instead, use `scripts/convert_to_shards.py --splits data/splits_200k.json
--samples-per-shard 1024`, which gives the same shard contents.

### 2. Pre-train (masked reconstruction)

The commands below use the paper's training settings on 2 GPUs (batch sizes are per GPU).
Several code defaults differ, so pass these flags explicitly.

```bash
python scripts/pretrain.py --train-dir data/GloSeaN/train --val-dir data/GloSeaN/val_iid \
    --output-dir runs/pretrain --epochs 40 --lr 1e-4 --batch-size 32 \
    --temporal-subset-years 12 --multi-gpu
```

### 3. Fine-tune (forecasting)

```bash
python scripts/finetune.py --train-dir data/GloSeaN/train --val-dir data/GloSeaN/val_iid \
    --output-dir runs/finetune --pretrained runs/pretrain/best.pt \
    --epochs 20 --batch-size 14 --lr 5e-5 --predict-years 2022 --freeze-spatial \
    --temporal-subset-years 0 --corr-loss-weight 0.5 --delta-supervision-weight 0.2 --multi-gpu
```

Multi-GPU training: launch with `torchrun --nproc_per_node=N` when using `--multi-gpu`.
On Windows, use `--multi-gpu --spawn --num-gpus N` instead of `torchrun`.

### 4. Evaluate

```bash
python scripts/evaluate.py --checkpoint runs/finetune/best.pt --eval-dir data/GloSeaN/ood_spatial \
    --predict-years 2022 --per-season
```

This scores OOD-s. For OOD-st, use `--predict-years 2023 2024` on the same folder.

Forecast horizons (1 to 8 seasons ahead): `scripts/eval_horizons.py`.
Baselines (persistence, previous year, climatology, linear trend, Kalman filter, LightGBM, ConvLSTM,
PredRNN, Prithvi): `baselines/` and `eval/evaluate_baselines.py`.

### Visualize a tile

```bash
python visualize_sample.py --input /path/to/tile.tif --output tile.png
```

## Repository layout

```
model/       SeasonalViT architecture (spatial/temporal/location encoders, decoder)
train/       Pre-training and fine-tuning loops, masking, losses, metrics
datasets/    Shard I/O, data loaders, split utilities
baselines/   Statistical and deep-learning baselines
eval/        Evaluation and visualization
scripts/     Command-line entry points and paper figure scripts
data/        GloSeaN download/verification tools, locations, split manifests
figures/     Dataset figure scripts
docs/        Dataset, architecture, and training documentation
tests/       Unit tests
```

## Citation

```bibtex
@article{faran2026seasonalvit,
  title   = {SeasonalViT: A Dual-Scale Temporal Transformer for NDVI Forecasting},
  author  = {Faran, Ido and Netanyahu, Nathan S. and Shoshany, Maxim},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  volume  = {19},
  pages   = {25566--25588},
  year    = {2026},
  doi     = {10.1109/JSTARS.2026.3710845}
}
```

## License

Code: MIT (see `LICENSE`). GloSeaN dataset: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).

## Acknowledgments

This work was supported by the Israel Ministry of Innovation, Science and Technology
through the provision of computational resources under the "Tuning for Deserts" project.
GloSeaN locations are derived from SSL4EO-L ([Stewart et al., 2023](https://arxiv.org/abs/2306.09424)); imagery is from the
USGS Landsat program via Google Earth Engine.
