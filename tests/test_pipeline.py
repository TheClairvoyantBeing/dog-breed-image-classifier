"""Offline unit tests for the dog-breed classification pipeline logic.

Validates label extraction, dog-breed matching, statistics calculation,
and result classification without downloading pretrained CNN weights.
"""

import os
import sys
import unittest
from unittest.mock import patch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from adjust_results4_isadog import adjust_results4_isadog  # noqa: E402
from calculates_results_stats import calculates_results_stats  # noqa: E402
from get_pet_labels import get_pet_labels  # noqa: E402


class TestDogBreedPipeline(unittest.TestCase):
    def test_get_pet_labels_parses_breeds_and_non_dogs(self):
        labels = get_pet_labels(os.path.join(REPO_ROOT, "pet_images"))
        self.assertEqual(len(labels), 40)
        self.assertEqual(labels["Collie_03797.jpg"], ["collie"])
        self.assertEqual(labels["Boston_terrier_02259.jpg"], ["boston terrier"])
        self.assertEqual(labels["cat_01.jpg"], ["cat"])

    def test_adjust_results_and_stats(self):
        results = {
            "Collie_03797.jpg": ["collie", "collie", 1],
            "Beagle_01125.jpg": ["beagle", "pug", 0],
            "cat_01.jpg": ["cat", "tabby cat", 0],
        }
        dogfile = os.path.join(REPO_ROOT, "dognames.txt")
        adjust_results4_isadog(results, dogfile)

        self.assertEqual(results["Collie_03797.jpg"][3:], [1, 1])
        self.assertEqual(results["Beagle_01125.jpg"][3:], [1, 1])
        self.assertEqual(results["cat_01.jpg"][3:], [0, 0])

        stats = calculates_results_stats(results)
        self.assertEqual(stats["n_images"], 3)
        self.assertEqual(stats["n_dogs_img"], 2)
        self.assertEqual(stats["n_notdogs_img"], 1)
        self.assertEqual(stats["n_correct_dogs"], 2)
        self.assertEqual(stats["n_correct_notdogs"], 1)
        self.assertEqual(stats["n_correct_breed"], 1)
        self.assertAlmostEqual(stats["pct_correct_dogs"], 100.0)
        self.assertAlmostEqual(stats["pct_correct_notdogs"], 100.0)
        self.assertAlmostEqual(stats["pct_correct_breed"], 50.0)

    def test_classify_images_with_mocked_model(self):
        mock_classifier_mod = type("MockClassifierMod", (), {"classifier": lambda path, arch: "Collie, rough"})
        with patch.dict(sys.modules, {"classifier": mock_classifier_mod}):
            import importlib

            import classify_images as ci_mod
            importlib.reload(ci_mod)
            results = {"Collie_03797.jpg": ["collie"]}
            ci_mod.classify_images(os.path.join(REPO_ROOT, "pet_images"), results, "vgg")
            self.assertEqual(results["Collie_03797.jpg"], ["collie", "collie, rough", 1])


if __name__ == "__main__":
    unittest.main()
