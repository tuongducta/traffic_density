# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

A vehicle-detection and traffic-density-classification pipeline for a single fixed camera location (`DiaChi1`). Two independent SVM models operate on raw camera frames:

1. **Vehicle/background classifier** (`vehicle_svm_<location>.joblib`) — sliding-window HOG+PCA+SVM over an image, detects individual vehicle boxes.
2. **Density classifier** (`density_svm_<location>.joblib`) — takes the binary occupancy mask built from a frame's vehicle boxes and classifies the whole frame as Bình thường (normal) / Đông xe (busy) / Kẹt xe (jammed).

The project currently only uses one location (`DiaChi1`); most file paths are fixed rather than templated per-location even though a `--location` CLI flag still exists everywhere (kept only so call sites don't need editing — it no longer affects filenames).

The README (`README.md`) is written in Vietnamese and is the most detailed source of truth for the data pipeline and directory layout — read it when working on labeling, dataset import, or training. `AGENTS.md` has an English-language quick summary of the same conventions.

## Commands

```bash
source .venv/bin/activate

# 1. Label vehicle boxes via Tkinter GUI (draw ROI/exclusion zones first)
python image_browser.py --location DiaChi1

# 2. (optional) Import labels from external "DataSet - <date>.csv" exports
python import_dataset.py --location DiaChi1

# 3. Train vehicle/background classifier
python train_svm.py --location DiaChi1
# Full pipeline: baseline -> 2 rounds hard-negative mining -> final retrain
python improve_vehicle_model.py --location DiaChi1 --rounds 2

# 4. Train density classifier (needs >=3 frames per density class)
python train_density.py --location DiaChi1

# 5. Run detection + density classification on test_images/<location>/
python detect.py --location DiaChi1

# 6. Wipe previous detect.py outputs for a location before re-running step 5
python clean_outputs.py --location DiaChi1

# Independent detection benchmark (precision/recall/F1/AP/count-MAE)
python evaluate_detection.py --location DiaChi1 \
  --images-dir benchmark_images/DiaChi1 \
  --annotations data/evaluation/benchmark.csv \
  --split validation --tune

# Syntax check (no formatter/linter configured)
python -m compileall src image_browser.py

# Tests (unittest-style, run via pytest)
python -m pytest
python -m pytest tests/test_geometry.py -k test_nested_box_is_suppressed_by_iom
```

Any of `train_svm.py`, `train_density.py`, `detect.py` accept `--gpu` to relaunch under RAPIDS cuML (`src/gpu_launcher.py`) on a Linux/Colab box with NVIDIA GPU + cuML installed; without it everything runs on the scikit-learn CPU backend. HOG feature extraction and OpenCV image I/O always run on CPU regardless of `--gpu`.

## Architecture

Every root-level script (`image_browser.py`, `detect.py`, `train_svm.py`, `train_density.py`, `import_dataset.py`, `clean_outputs.py`, `evaluate_detection.py`, `improve_vehicle_model.py`, `mine_hard_negatives.py`) is a thin launcher that calls `main()` in the same-named module under `src/`. Application logic lives in `src/`, never in the root scripts.

Central pieces in `src/`:
- `config.py` — single source of truth for every filesystem path and tunable (patch size, HOG params, PCA dims, negative-sampling ratios, sliding-window sizes, NMS thresholds, density mask grid). Change parameters here, not inline in call sites.
- `geometry.py` — box IoU / intersection-over-min-area / center-distance helpers used both for negative-patch exclusion and NMS.
- `roi.py` — loads/saves `data/area_/area_lane.json` (`{"include": [...], "exclude": [...]}`), builds ROI masks/bounding boxes, and checks whether a box falls inside the ROI. Shared by `image_browser.py`, `features.py`, `density_features.py`, and `detect.py` — the same ROI is applied at label time, train time, and detect time.
- `logger.py` — `setup_logger(name, location)` configures the *root* logger once; every `src` module just does `logger = logging.getLogger(__name__)` and log lines land in the single shared `outputs/logs/app.log.txt` (DEBUG in the file, INFO to console), tagged by `%(name)s` (e.g. `src.detect`).
- `features.py` — builds the vehicle/background training dataset: reads confirmed frames from `data/vehicle_boxes/label_xe.csv`, crops positive patches from labeled boxes, auto-generates negative patches (constrained to the ROI when one is drawn, excluded if IoU with any vehicle box exceeds `NEG_MAX_IOU`), always folds in hand-drawn hard-negative patches from `nen_cung.csv`, extracts HOG features, fits `StandardScaler`+PCA.
- `train_svm.py` — grouped train/holdout split *by frame* (`split_frames`, tested in `tests/test_train_split.py`) so patches from one frame never straddle both splits; hyperparameter search via `GridSearchCV` on a random subsample (`SVM_GRID_SEARCH_SUBSAMPLE`) for speed, then a final refit on the full dataset with the best params.
- `hard_negative_mining.py` / `mine_hard_negatives.py` / `improve_vehicle_model.py` — hard-negative mining loop: run the current model over unlabeled frames, harvest high-confidence false positives as new negative patches, retrain.
- `density_features.py` — for each frame with a density label, renders all vehicle boxes into a binary occupancy mask at full image resolution, crops to the ROI bounding box if a ROI exists, resizes to `DENSITY_MASK_GRID` (area-averaged), and appends the occupied-area ratio as a feature; reuses `features.py`'s scaler/PCA fit/transform helpers.
- `train_density.py` — trains the 3-class (Bình thường/Đông xe/Kẹt xe) RBF-SVM density classifier via `GridSearchCV`; fails loudly if any class has fewer than 3 frames.
- `detect.py` — the inference entry point: sliding-window scan restricted to the ROI (excluding any exclusion zones) using `WINDOW_SIZES`/`WINDOW_STRIDE_RATIO`, `SVM_SCORE_THRESHOLD` to accept a window, NMS (`NMS_IOU_THRESHOLD`/`NMS_IOM_THRESHOLD`/`NMS_CENTER_DISTANCE_RATIO`) to merge overlapping detections, then builds the same occupancy mask as `density_features.py` and classifies density if a density model exists. Writes three parallel image outputs (`outputs/detect_test/`, `outputs/density_masks/`, `outputs/detect_density/`) plus a per-frame summary CSV with an `occupancy_ratio` column.
- `evaluate_detection.py` — independent benchmark harness against hand-annotated ground truth (`data/evaluation/benchmark.csv`), computing precision/recall/F1/AP@IoU0.5/count-MAE and a day/night breakdown; `--tune` picks an F1-balanced score threshold on a validation split and stores it in the model bundle, `test` split does not retune.
- `clean_outputs.py` — `DetectOutputCleaner` wipes `detect.py`'s per-location outputs; deliberately never touches `outputs/logs/app.log.txt` since that log is shared across all CLI scripts.

### Data flow / directory layout

- `DataImages/<location>/` — raw, unlabeled camera frames.
- `data/vehicle_boxes/label_xe.json` + `.csv` — vehicle box annotations, written by `image_browser.py`, consumed by `features.py`/`train_svm.py`.
- `data/vehicle_boxes/nen_cung.json` + `.csv` — hand-drawn hard-negative patches (e.g. headlight reflections), always included in training, never randomly sampled.
- `data/images_status/images_check_done.json` — per-frame "confirmed" flag from the GUI; only confirmed frames feed training.
- `data/mat_do/mat_do_xe.json` — per-frame density label (0/1/2), populated via `import_dataset.py` or the GUI.
- `data/area_/area_lane.json` — ROI polygon (`include`) plus zero or more exclusion polygons (`exclude`), drawn once per location and reused everywhere.
- `models/` — trained `.joblib` bundles (`{scaler, pca, svm, ...}`), JSON training reports, and confusion-matrix PNGs for both classifiers.
- `outputs/` — all generated inference artifacts (detection images, density masks, combined images, summary CSVs, shared log file). Safe to delete/regenerate via `clean_outputs.py` (except the log).

### Testing conventions

Tests live in `tests/`, mirror `src/` module names, use `unittest.TestCase` (run through `pytest`), and stay small/synthetic — they exercise pure helpers (IoU/NMS geometry, detection matching/metrics, the frame-grouped train/test split) rather than touching the real camera dataset. When changing the detection or training pipeline, also run training on a labeled location and compare precision/recall/F1/sample counts against the previous `training_report_<location>.json` — accuracy alone is not sufficient evidence of improvement.
