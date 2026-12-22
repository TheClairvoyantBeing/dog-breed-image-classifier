# Changelog

All notable changes to `dog-breed-image-classifier` are documented here.

## [1.1.0] - 2026-12-22
### Added
- `ClassifierEngine` in `classifier.py` with thread-safe lazy model/label caching, explicit `os.path.isfile` validation, and `PIL.UnidentifiedImageError` propagation.
- `wilson_confidence_interval()` and strict `ValueError` precondition guards in `calculates_results_stats.py`.
- Offline unit test suite `tests/test_stats_and_ci.py` covering Wilson 95% CIs, stats validation guards, invalid model `KeyError`, missing image `FileNotFoundError`, engine caching, and corrupt image handling.
- Wilson 95% confidence intervals and model parameter/checkpoint weight size table in `README.md`.
- `[build-system]` and expanded `[tool.ruff.lint]` (`["E", "F", "I", "UP", "B", "S110"]`) in `pyproject.toml`.

### Changed
- Replaced nested `if/try/except Exception` `pretrained=True` fallbacks in `classifier.py` with a flat `MODEL_SPECS`/`MODEL_BUILDERS` registry using explicit `weights=..._Weights.DEFAULT`.
- Split `check_calculating_results` and `check_classifying_labels_as_dogs` in `print_functions_for_lab_checks.py` into `<= 60`-line helpers with zero-division guards.
- Upgraded `.github/workflows/ci.yml` to run full `ruff check .`, `mypy --ignore-missing-imports .`, `py_compile`, and `unittest` across Python 3.10–3.12 (`permissions: contents: read`).
- Cleaned up imports and Python 3.10+ lint conventions across existing modules to satisfy the broadened ruff rule set.

## [1.0.0] - 2026-12-21
### Added
- Offline unit test suite (`tests/test_pipeline.py`) covering label extraction, dog-breed matching, statistics calculation, and mocked image classification.
- `.github/workflows/ci.yml` (`permissions: contents: read`, `ruff==0.17.7`, `py_compile`, offline unit tests).
- `.pre-commit-config.yaml` (`pre-commit 4.7.0`, `ruff 0.17.7`).

### Changed
- Resized oversized `pet_images/*.jpg` fixtures (>200 KB) to `<=512px` max edge (JPEG quality 82) while preserving aspect ratio.
- Added assertions to `test_classifier.py` and replaced deprecated `.data.numpy().argmax()` with `int(output.detach().cpu().argmax().item())` in `classifier.py`.
- Aligned VGG-16 runtime in `README.md` with `results/vgg_pet-images.txt` (`0:0:6`) and removed `.venv/` from the directory tree doc.

### Fixed
- Removed blanket `warnings.filterwarnings('ignore')` from `classifier.py`.
