#!/usr/bin/env python3
"""
Statistical Results Calculator Module

Computes summary counts, percentage accuracies, and Wilson score confidence
intervals across dog detection, breed classification, and non-dog filtering.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

WILSON_Z_95 = 1.959963984540054


def _is_binary_flag(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value in (0, 1)


def _validate_results_dic(results_dic: Mapping[str, Sequence[Any]]) -> None:
    """Validate structure and binary flags of ``results_dic`` entries."""
    if not isinstance(results_dic, Mapping):
        raise ValueError(
            f"results_dic must be a mapping, got {type(results_dic).__name__}"
        )

    for key, entry in results_dic.items():
        if isinstance(entry, (str, bytes)) or not isinstance(entry, Sequence):
            raise ValueError(
                f"Entry for {key!r} must be a sequence, got {type(entry).__name__}"
            )
        if len(entry) < 5:
            raise ValueError(
                f"Entry for {key!r} must have at least 5 items, got {len(entry)}"
            )
        for idx in (2, 3, 4):
            if not _is_binary_flag(entry[idx]):
                raise ValueError(
                    f"Entry for {key!r} flag at index {idx} must be 0 or 1, got {entry[idx]!r}"
                )


def _tally_results(results_dic: Mapping[str, Sequence[Any]]) -> dict[str, int]:
    """Tally raw match and dog/non-dog classification counts."""
    counts = {
        "n_images": len(results_dic),
        "n_dogs_img": 0,
        "n_notdogs_img": 0,
        "n_match": 0,
        "n_correct_dogs": 0,
        "n_correct_notdogs": 0,
        "n_correct_breed": 0,
    }

    for entry in results_dic.values():
        is_match, pet_is_dog, classifier_is_dog = entry[2], entry[3], entry[4]
        if is_match == 1:
            counts["n_match"] += 1

        if pet_is_dog == 1:
            counts["n_dogs_img"] += 1
            if classifier_is_dog == 1:
                counts["n_correct_dogs"] += 1
            if is_match == 1:
                counts["n_correct_breed"] += 1
        else:
            counts["n_notdogs_img"] += 1
            if classifier_is_dog == 0:
                counts["n_correct_notdogs"] += 1

    return counts


def _compute_percentages(counts: Mapping[str, int]) -> dict[str, float]:
    """Compute percentage accuracy metrics with zero-division guards."""
    n_images = counts["n_images"]
    n_dogs = counts["n_dogs_img"]
    n_notdogs = counts["n_notdogs_img"]
    return {
        "pct_match": (counts["n_match"] / n_images * 100.0) if n_images > 0 else 0.0,
        "pct_correct_dogs": (counts["n_correct_dogs"] / n_dogs * 100.0) if n_dogs > 0 else 0.0,
        "pct_correct_breed": (counts["n_correct_breed"] / n_dogs * 100.0) if n_dogs > 0 else 0.0,
        "pct_correct_notdogs": (counts["n_correct_notdogs"] / n_notdogs * 100.0) if n_notdogs > 0 else 0.0,
    }


def wilson_confidence_interval(
    successes: int,
    total: int,
    z: float = WILSON_Z_95,
) -> tuple[float, float]:
    """Return the Wilson score confidence interval as ``(low, high)`` percentages."""
    if not isinstance(successes, int) or isinstance(successes, bool):
        raise ValueError(f"successes must be an integer, got {successes!r}")
    if not isinstance(total, int) or isinstance(total, bool):
        raise ValueError(f"total must be an integer, got {total!r}")
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total}")
    if successes < 0 or successes > total:
        raise ValueError(f"successes must be in [0, {total}], got {successes}")
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError(f"z must be a finite positive number, got {z!r}")
    if total == 0:
        return (0.0, 0.0)

    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = max(0.0, (center - half_width) * 100.0)
    high = min(100.0, (center + half_width) * 100.0)
    return (low, high)


def calculates_results_stats(results_dic: Mapping[str, Sequence[Any]]) -> dict[str, int | float]:
    """Compute summary count and percentage statistics from classification results."""
    _validate_results_dic(results_dic)
    counts = _tally_results(results_dic)
    stats_dic: dict[str, int | float] = dict(counts)
    stats_dic.update(_compute_percentages(counts))
    return stats_dic
