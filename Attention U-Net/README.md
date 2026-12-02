# Attention U-Net for GEDI L4A biomass mapping in North Carolina

This repository maps aboveground biomass density (AGBD, Mg/ha) across North Carolina at 10 m with an Attention U-Net. The model is trained on GEDI L4A footprints (2019), with Sentinel-2, Sentinel-1 and 3DEP terrain as predictors. It predicts AGBD for every pixel of a 256 × 256 tile, but the loss is computed only at the GEDI footprints (dense prediction, sparse loss). Accuracy is estimated with 5-fold spatial-block cross-validation, and the final map is the ensemble mean of the five fold models, with their standard deviation as an uncertainty layer.

An optional late-fusion branch adds summer-2019 PRISM climate layers to the network (`config_clim.yaml`). It was tested with the same folds and did not improve accuracy, so the final map uses the model without climate.

## Files

| File | Purpose |
|---|---|
| `00_prepare.py` | Step 0: inspects inputs, builds band-selected VRT mosaics, defines the 10 m grid, reads the GEDI footprints and assigns spatial-block folds |
| `00b_block_size.py` | Step 0b (optional): variograms and nearest-neighbour distances to choose the block size |
| `01_make_chips.py` | Step 1: writes 256 × 256 training chips (`.npz`) |
| `02_train.py` | Step 2: trains the Attention U-Net with early stopping on validation RMSE |
| `03_evaluate.py` | Step 3: predicts every test footprint and writes metrics |
| `04_plot_history.py` | Learning curves (training vs validation) for one or more runs |
| `05_ensemble_map.py` | Wall-to-wall map: mean and SD of the five fold models |
| `common.py` | Config, VRT mosaics, the common grid, spatial-block splits, raster reading, metrics |
| `features.py` | GPU feature building (VV/VH ratio, terrain), aspect-aware augmentation, normalisation |
| `model.py` | Attention U-Net, with the optional late-fusion branch |
| `inference.py` | Tile-wise prediction with overlap (used by steps 3 and 5) |
| `config.yaml` | Configuration for the final model (no climate) |
| `config_clim.yaml` | Same configuration plus late fusion of the climate layers |
| `environment.yml` | Conda environment |

## Data

| Source | Bands used | Derived on the GPU |
|---|---|---|
| Sentinel-2 L2A, summer 2019 composite | B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12 | – |
| Sentinel-1 GRD, summer 2019 composite | VV, VH (dB) | VV/VH ratio = VV_dB − VH_dB |
| USGS 3DEP DEM | elevation | slope, eastness, northness, TPI (300 m) |
| GEDI L4A, 2019 (`gedi_2019.gpkg`) | `agbd` (target), `agbd_se` | rasterised to the 10 m grid |
| PRISM, summer 2019 (climate model only) | ppt, solslope, soltotal, tdmean, tmax, tmin, vpdmax, vpdmin | resampled bilinearly to 10 m |

The rasters were exported from Google Earth Engine as tiles and are not included in this repository. All inputs are read on one 10 m grid in EPSG:5070 (CONUS Albers).

**Inputs to the network.** There are 18 features: 10 Sentinel-2 bands, 3 Sentinel-1 features, elevation and 4 terrain features. A 0/1 valid-data mask (1 where Sentinel-2 exists) is added as channel 19, so the network can tell the area outside North Carolina apart from average land.

**GEDI.** The geopackage is already quality-filtered. Footprints with AGBD outside 0–500 Mg/ha are removed (`gedi.agbd_range`).

**Nodata handling.**
- Sentinel-2 and Sentinel-1 pixels equal to 0 (the clipped area outside NC) are treated as nodata.
- DEM pixels equal to 0 *and* without Sentinel-2 are treated as outside NC. The nearest valid elevations are then extended outward, so slope and TPI are not distorted along the state border. Real 0 m elevations on the coast, which have Sentinel-2 data, are kept.
- Values outside each source's `valid_range` are set to missing.

**Terrain features.**
- Slope in degrees.
- Eastness and northness are sin/cos of aspect; they fade to 0 on flats below about 0.5°.
- TPI is elevation minus the mean elevation in a 300 m window.
- DEM

## Model

Attention U-Net, `model.py`:
- 4 encoder levels with 32, 64, 128 and 256 channels, and a 512-channel bottleneck at 16 × 16. Each level has two 3 × 3 conv–BatchNorm–ReLU layers.
- Decoder with transposed-convolution upsampling. An additive attention gate on every skip connection weights the encoder features pixel by pixel, using the upsampled decoder feature as the gating signal.
- Dropout 0.15 in the bottleneck.
- 1 × 1 output layer with softplus, so AGBD cannot be negative.
- 7.86 M parameters.

**Late fusion of climate (optional).** With `model.late_fusion: true`, the 8 climate layers are z-scored with training-fold statistics (stored in the checkpoint) and passed through two 1 × 1 convolutions (8 → 16 → 16). The result is concatenated with the last 32 decoder features and fused by a 1 × 1 convolution (48 → 32) before the output layer. This adds about 2,000 parameters.

**Loss and training.**
- MSE at footprint pixels only. Before the loss, the prediction is averaged over 3 × 3 pixels (about 30 m) to match the ~25 m footprint.
- The network predicts AGBD / 100. The output bias starts at the mean training AGBD.
- AdamW (learning rate 5 × 10⁻⁴, weight decay 10⁻⁴), batch size 16, 5 warm-up epochs then cosine decay, up to 100 epochs.
- Early stopping after 30 epochs without improvement in validation RMSE; the best epoch is kept.
- Augmentation with random flips and 90° rotations. Eastness and northness are rotated with the image so they keep pointing in the true compass direction.
- A tile becomes a training chip only if it contains at least 3 footprints (`chips.min_labels`).

**Learning curves.** After every epoch, the validation chips and a fixed set of 150 training chips are scored in the same way (evaluation mode), and both are written to `history.csv`.

## Spatial cross-validation

- The grid is divided into blocks of 16 × 16 tiles (40.96 km), randomly assigned to 5 folds (`splits`, seed 42).
- The folds rotate: in run *k*, fold *k* is the test set, fold *k*+1 (mod 5) is the validation set used for early stopping, and the other three folds are for training.
- Training and validation tiles within 1 tile (2.56 km) of a test block are dropped (buffer).
- The block size was chosen with `00b_block_size.py`. The residual autocorrelation range was about 1 km, so 41 km blocks keep test footprints well separated from training footprints while leaving enough blocks per fold.

## Running

### 1. Environment

```bash
conda env create -f environment.yml
conda activate gedi_agb
```

### 2. Configuration

Edit `paths` in `config.yaml`:
- `data_root`: folder with the raster tiles and `gedi_2019.gpkg`
- `work_dir`: where outputs go

The source globs (`sources.*.glob`) are relative to `data_root`. For the climate model, also set `context.layers.glob` in `config_clim.yaml` to the 8-band climate GeoTIFF.

### 3. Fold configs

Each fold needs its own config with a different test fold, validation fold, work directory and run name. Copy `config.yaml` to `config_f0.yaml` … `config_f4.yaml` and change:

```yaml
paths:
  work_dir: /path/to/results/f0      # f1, f2, ...
splits:
  test_fold: 0                       # k
  val_fold: 1                        # (k + 1) mod 5
train:
  run_name: aunet_f0                 # aunet_f1, ...
```

For the climate model, do the same with `config_clim.yaml` (`config_clim_f0.yaml` …, runs `aunet_clim_f0` …).

### 4. Pipeline (per fold)

```bash
python 00_prepare.py --config config_f0.yaml
python 00b_block_size.py --config config_f0.yaml       
python 01_make_chips.py --config config_f0.yaml --part 0 --nparts 1
python 02_train.py --config config_f0.yaml
python 03_evaluate.py --config config_f0.yaml
python 04_plot_history.py --config config_f0.yaml --run-name aunet_f0
```

- `01_make_chips.py` can be split across a Slurm array with `--part $SLURM_ARRAY_TASK_ID --nparts N`.
- `02_train.py` options: `--no-attention` (plain U-Net), `--se` (squeeze-and-excitation blocks), `--no-context` (ignore the climate layers), `--epochs`, `--batch-size`, `--run-name`.
- `03_evaluate.py --split val` scores the validation footprints instead of the test footprints.
- Steps 2, 3 and 5 need a GPU. Step 0b runs on the CPU.

### 5. Wall-to-wall map

After all five folds are trained:

```bash
# one strip per array task, e.g. sbatch --array=0-23
python 05_ensemble_map.py --part $SLURM_ARRAY_TASK_ID --nparts 24 --out-dir /path/to/ensemble_map
# after all strips are written
python 05_ensemble_map.py --nparts 24 --mosaic --out-dir /path/to/ensemble_map
```

- Each tile is read once and predicted by all five models.
- Output: `agbd_ens_part###.tif` strips and a mosaic `agbd_ensemble.vrt`. Band 1 is the mean AGBD and band 2 the SD across the five models (Mg/ha). Nodata = −9999.

## Outputs (in `work_dir`)

| File | Content |
|---|---|
| `grid.json`, `meta.json`, `vrt/` | Grid definition, feature names, band-selected mosaics |
| `tiles.csv` | Every tile with footprints: fold, split (train/val/test/buffer), footprint count, chip eligibility |
| `footprints_splits.csv` | Every footprint with `fp_id`, coordinates, AGBD, fold, split and `in_chip` |
| `chips/` | Training chips and their index |
| `block_size/` | Variograms, candidate block sizes and `block_size.png` (step 0b) |
| `runs/<run>/best.pt` | Model weights, normalisation statistics and config of the best epoch |
| `runs/<run>/history.csv` | Losses, RMSE and R² per epoch |
| `runs/<run>/eval_test_footprints.csv` | Observed and predicted AGBD for every test footprint |
| `runs/<run>/eval_test_metrics.csv` | n, RMSE, MAE, bias, R² and relative RMSE, overall and by AGBD range |
| `runs/<run>/figures/learning_curves.png` | Learning curves |

Bias is predicted − observed. Relative RMSE in `eval_test_metrics.csv` is a fraction of the mean observed AGBD.

## Notes

- **Large AGBD is underestimated.** Like most optical/radar models, predictions saturate at high biomass.
- **Training uses forest footprints only.** Apply a forest mask to the map so non-forest pixels are not given forest-like values.



