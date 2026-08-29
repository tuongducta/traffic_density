# Repository Guidelines

## Project Structure & Module Organization

- `src/` contains the Python implementation. `image_browser.py` provides the Tkinter labeling UI, `features.py` builds HOG features and negative samples, `train_svm.py` trains and evaluates the PCA/SVM pipeline, and `config.py` centralizes paths and model parameters.
- The root `image_browser.py` is a convenience launcher; keep application logic under `src/`.
- `DataImages/<location>/` stores raw camera frames. `data/label_status/` and `data/vehicle_boxes/` contain labeling state and box annotations.
- `models/` contains generated model bundles, JSON reports, and confusion-matrix images.
- There is currently no automated `tests/` suite. Add tests under `tests/`, mirroring source names (for example, `tests/test_geometry.py`).

## Build, Test, and Development Commands

Use Python 3 from the project virtual environment when available:

```bash
source .venv/bin/activate
python image_browser.py --location DiaChi1
python -m src.train_svm --location DiaChi1
python -m compileall src image_browser.py
```

The GUI command labels vehicle boxes and exports CSV input. Training writes `vehicle_svm_<location>.joblib`, a report, and a confusion matrix to `models/`. `compileall` is the current lightweight syntax check. If adding pytest tests, run `python -m pytest`.

## Coding Style & Naming Conventions

Follow PEP 8 with four-space indentation. Use `snake_case` for functions and variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for configuration constants. Add type hints to public helpers and keep filesystem paths in `src/config.py`. Prefer small, deterministic data-processing functions; reuse `RANDOM_STATE` for randomized operations. No formatter is configured, so keep changes compatible with Black-style formatting and avoid unrelated reformatting.

## Testing Guidelines

Test pure helpers first, especially IoU edge cases, crop/resize behavior, confirmed-frame filtering, and deterministic negative sampling. Keep fixtures small and synthetic; do not duplicate the camera dataset. For pipeline changes, run training on a labeled location and inspect both `training_report_<location>.json` and the confusion matrix. Do not claim model improvement from accuracy alone; compare precision, recall, F1, sample counts, and the same data split.

## Commit & Pull Request Guidelines

Existing history uses short, imperative summaries (currently Vietnamese), such as `Thêm file readme`. Keep each commit focused and avoid committing `.venv/` or incidental generated data. Pull requests should explain the data or model behavior changed, list exact validation commands, identify the location/dataset used, and include before/after metrics or GUI screenshots when relevant. Link the related issue and call out changes to annotations or committed model artifacts explicitly.
