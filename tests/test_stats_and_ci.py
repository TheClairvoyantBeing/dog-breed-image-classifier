"""Offline unit tests for Wilson CIs, validation guards, and ClassifierEngine."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from calculates_results_stats import (  # noqa: E402
    calculates_results_stats,
    wilson_confidence_interval,
)
from classifier import ClassifierEngine, classifier  # noqa: E402
from print_functions_for_lab_checks import (  # noqa: E402
    check_calculating_results,
    check_classifying_labels_as_dogs,
)


class TestWilsonConfidenceInterval(unittest.TestCase):
    def test_empty_denominator_returns_zero_interval(self) -> None:
        self.assertEqual(wilson_confidence_interval(0, 0), (0.0, 0.0))

    def test_benchmark_intervals_match_expected_bounds(self) -> None:
        lo_dogs, hi_dogs = wilson_confidence_interval(30, 30)
        self.assertAlmostEqual(lo_dogs, 88.6, places=1)
        self.assertAlmostEqual(hi_dogs, 100.0, places=1)

        lo_breed, hi_breed = wilson_confidence_interval(28, 30)
        self.assertAlmostEqual(lo_breed, 78.7, places=1)
        self.assertAlmostEqual(hi_breed, 98.2, places=1)

        lo_match, hi_match = wilson_confidence_interval(35, 40)
        self.assertAlmostEqual(lo_match, 73.9, places=1)
        self.assertAlmostEqual(hi_match, 94.5, places=1)

    def test_zero_successes_has_zero_lower_bound(self) -> None:
        lo, hi = wilson_confidence_interval(0, 30)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)
        self.assertLess(hi, 15.0)

    def test_invalid_arguments_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            wilson_confidence_interval(5, 4)
        with self.assertRaises(ValueError):
            wilson_confidence_interval(-1, 10)
        with self.assertRaises(ValueError):
            wilson_confidence_interval(0, -1)
        with self.assertRaises(ValueError):
            wilson_confidence_interval(1, 2, z=0.0)
        with self.assertRaises(ValueError):
            wilson_confidence_interval(True, 2)  # type: ignore[arg-type]


class TestStatsPreconditionGuards(unittest.TestCase):
    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be a mapping"):
            calculates_results_stats(["invalid"])  # type: ignore[arg-type]

    def test_rejects_short_entry(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 5 items"):
            calculates_results_stats({"dog.jpg": ["collie", "collie", 1, 1]})

    def test_rejects_string_entry(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be a sequence"):
            calculates_results_stats({"dog.jpg": "collie"})

    def test_rejects_non_binary_flag(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
            calculates_results_stats({"dog.jpg": ["collie", "collie", 2, 1, 1]})
        with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
            calculates_results_stats({"dog.jpg": ["collie", "collie", True, 1, 1]})


class TestClassifierEngineValidationAndCaching(unittest.TestCase):
    def test_invalid_model_name_raises_key_error(self) -> None:
        sample = os.path.join(REPO_ROOT, "pet_images", "Collie_03797.jpg")
        with self.assertRaisesRegex(KeyError, "Unsupported CNN architecture"):
            classifier(sample, "unknown_arch")
        engine = ClassifierEngine()
        with self.assertRaisesRegex(KeyError, "Unsupported CNN architecture"):
            engine.get_model("unknown_arch")

    def test_missing_image_raises_file_not_found(self) -> None:
        missing = os.path.join(REPO_ROOT, "pet_images", "does_not_exist.jpg")
        with self.assertRaisesRegex(FileNotFoundError, "Image file not found"):
            classifier(missing, "vgg")

    def test_engine_caches_model_instances(self) -> None:
        calls = 0

        class _FakeModel:
            def __init__(self) -> None:
                self.eval_called = False

            def eval(self) -> None:
                self.eval_called = True

        def _build() -> _FakeModel:
            nonlocal calls
            calls += 1
            return _FakeModel()

        engine = ClassifierEngine(model_builders={"vgg": _build})
        first = engine.get_model("vgg")
        second = engine.get_model("vgg")
        self.assertIs(first, second)
        self.assertTrue(first.eval_called)
        self.assertEqual(calls, 1)

    def test_unidentified_image_error_propagates_cleanly(self) -> None:
        class _FakeUnidentifiedImageError(OSError):
            pass

        class _FakeImageModule:
            @staticmethod
            def open(path: str) -> object:
                raise _FakeUnidentifiedImageError(f"bad image: {path}")

        fake_pil = SimpleNamespace(
            Image=_FakeImageModule,
            UnidentifiedImageError=_FakeUnidentifiedImageError,
        )
        engine = ClassifierEngine()
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(b"not-a-real-jpeg")
            tmp_path = tmp.name
        try:
            with (
                patch.dict(sys.modules, {"PIL": fake_pil}),
                self.assertRaisesRegex(_FakeUnidentifiedImageError, "Cannot identify image file"),
            ):
                engine.predict(tmp_path, "vgg")
        finally:
            Path(tmp_path).unlink(missing_ok=True)


class TestLabCheckHelpers(unittest.TestCase):
    def test_check_helpers_handle_valid_and_zero_dog_inputs(self) -> None:
        results = {"cat_01.jpg": ["cat", "tabby", 0, 0, 0]}
        stats = calculates_results_stats(results)
        check_classifying_labels_as_dogs(results)
        check_calculating_results(results, stats)


if __name__ == "__main__":
    unittest.main()
