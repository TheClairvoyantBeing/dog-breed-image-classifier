#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Classifier Test Script

Quick verification script to test the classifier engine on a sample image.
Note: Running this script downloads pretrained VGG-16 weights (~528 MB) if not cached.
For offline CI checks without weight downloads, run:
    python -m unittest discover -s tests -v

Usage:
    python test_classifier.py
"""

from classifier import classifier


def main():
    test_image = "pet_images/Collie_03797.jpg"
    model = "vgg"

    print(f"Running classifier on '{test_image}' using architecture '{model}'...")
    prediction = classifier(test_image, model)
    print(f"Prediction: {prediction}")

    assert isinstance(prediction, str) and prediction.strip(), "Prediction must be a non-empty string"
    assert "collie" in prediction.lower(), f"Expected 'collie' in prediction, got: {prediction!r}"
    print("PASS: Classifier assertion verified.")


if __name__ == "__main__":
    main()
