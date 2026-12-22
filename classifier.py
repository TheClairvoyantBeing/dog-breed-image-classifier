#!/usr/bin/env python3
"""
Pretrained CNN Inference Engine

Encapsulates torchvision deep learning models (ResNet-18, AlexNet, VGG-16)
pre-trained on ImageNet-1k and handles image validation, preprocessing,
and class prediction with lazy model caching.
"""

from __future__ import annotations

import ast
import os
import threading
from collections.abc import Callable
from functools import lru_cache
from typing import Any

# Flat mapping of supported CLI architecture names to torchvision symbol names
MODEL_SPECS: dict[str, tuple[str, str]] = {
    "resnet": ("resnet18", "ResNet18_Weights"),
    "alexnet": ("alexnet", "AlexNet_Weights"),
    "vgg": ("vgg16", "VGG16_Weights"),
}

LABEL_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "imagenet1000_clsid_to_human.txt",
)


def _make_torchvision_builder(constructor_name: str, weights_attr: str) -> Callable[[], Any]:
    """Create a zero-argument builder that loads default pretrained weights."""

    def _build() -> Any:
        import torchvision.models as tv_models

        constructor = getattr(tv_models, constructor_name)
        weights = getattr(tv_models, weights_attr).DEFAULT
        return constructor(weights=weights)

    return _build


MODEL_BUILDERS: dict[str, Callable[[], Any]] = {
    name: _make_torchvision_builder(constructor_name, weights_attr)
    for name, (constructor_name, weights_attr) in MODEL_SPECS.items()
}


def _load_imagenet_labels(label_file: str) -> dict[int, str]:
    """Load ImageNet class ID to human-readable label mapping from disk."""
    with open(label_file, encoding="utf-8") as classes_file:
        labels = ast.literal_eval(classes_file.read())
    if not isinstance(labels, dict):
        raise ValueError(f"Expected dict in label file: {label_file}")
    return labels


def _build_preprocess() -> Any:
    """Build standard ImageNet resize, crop, tensor, and normalization pipeline."""
    import torchvision.transforms as transforms

    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


class ClassifierEngine:
    """Thread-safe lazy cache for pretrained CNN inference and label lookup."""

    def __init__(
        self,
        label_file: str = LABEL_FILE,
        model_builders: dict[str, Callable[[], Any]] | None = None,
        preprocess: Any | None = None,
    ) -> None:
        self._label_file = label_file
        self._builders = dict(MODEL_BUILDERS if model_builders is None else model_builders)
        self._preprocess = preprocess
        self._models: dict[str, Any] = {}
        self._labels: dict[int, str] | None = None
        self._lock = threading.Lock()

    def _validate_model_name(self, model_name: str) -> None:
        if model_name not in self._builders:
            supported = ", ".join(sorted(self._builders))
            raise KeyError(
                f"Unsupported CNN architecture: {model_name!r}. Choose one of: {supported}."
            )

    def get_model(self, model_name: str) -> Any:
        """Return a cached eval-mode model instance for ``model_name``."""
        self._validate_model_name(model_name)
        with self._lock:
            if model_name not in self._models:
                model = self._builders[model_name]()
                model.eval()
                self._models[model_name] = model
            return self._models[model_name]

    def get_labels(self) -> dict[int, str]:
        """Return cached ImageNet class index to human-readable label mapping."""
        with self._lock:
            if self._labels is None:
                self._labels = _load_imagenet_labels(self._label_file)
            return self._labels

    def _get_preprocess(self) -> Any:
        with self._lock:
            if self._preprocess is None:
                self._preprocess = _build_preprocess()
            return self._preprocess

    def predict(self, img_path: str, model_name: str) -> str:
        """Classify a single image file using the specified CNN architecture."""
        self._validate_model_name(model_name)
        if not os.path.isfile(img_path):
            raise FileNotFoundError(f"Image file not found: {img_path}")

        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(img_path) as img_pil:
                img_rgb = img_pil.convert("RGB")
                img_tensor = self._get_preprocess()(img_rgb)
        except UnidentifiedImageError as exc:
            raise UnidentifiedImageError(f"Cannot identify image file: {img_path}") from exc

        import torch

        img_tensor.unsqueeze_(0)
        model = self.get_model(model_name)
        with torch.no_grad():
            output = model(img_tensor)

        pred_idx = int(output.detach().cpu().argmax().item())
        return self.get_labels()[pred_idx]


@lru_cache(maxsize=1)
def _get_default_engine() -> ClassifierEngine:
    return ClassifierEngine()


def classifier(img_path: str, model_name: str) -> str:
    """
    Classifies a single image using the specified CNN model architecture.

    Parameters:
      img_path (str)   : Path to the target image file.
      model_name (str) : Architecture name ('resnet', 'alexnet', or 'vgg').

    Returns:
      str: Human-readable ImageNet class prediction label.
    """
    return _get_default_engine().predict(img_path, model_name)
