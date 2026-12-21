#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Statistical Results Calculator Module

Computes summary counts and percentage accuracies across dog detection,
breed classification, and non-dog filtering.
"""


def _tally_results(results_dic):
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


def _compute_percentages(counts):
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


def calculates_results_stats(results_dic):
    """Compute summary count and percentage statistics from classification results."""
    stats_dic = _tally_results(results_dic)
    stats_dic.update(_compute_percentages(stats_dic))
    return stats_dic
