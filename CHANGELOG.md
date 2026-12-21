# Changelog

All notable changes to `dog-breed-image-classifier` are documented here.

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
