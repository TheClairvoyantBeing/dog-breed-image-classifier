#!/usr/bin/env python3
# */AIPND/intropylab-classifying-images/print_functions_for_lab_checks.py
#
# PROGRAMMER: Jennifer S.
# DATE CREATED: 05/14/2018
# PURPOSE:  Helper functions used to check pipeline output after each lab stage.

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def check_command_line_arguments(in_arg: Any) -> None:
    """Print command-line arguments parsed by ``get_input_args``."""
    if in_arg is None:
        print("* Doesn't Check the Command Line Arguments because 'get_input_args' hasn't been defined.")
        return
    print(
        "Command Line Arguments:\n     dir =",
        in_arg.dir,
        "\n    arch =",
        in_arg.arch,
        "\n dogfile =",
        in_arg.dogfile,
    )


def check_creating_pet_image_labels(results_dic: Mapping[str, Sequence[Any]] | None) -> None:
    """Print up to the first 10 key-value pairs from ``results_dic``."""
    if results_dic is None:
        print("* Doesn't Check the Results Dictionary because 'get_pet_labels' hasn't been defined.")
        return

    stop_point = min(len(results_dic), 10)
    print(
        "\nPet Image Label Dictionary has",
        len(results_dic),
        "key-value pairs.\nBelow are",
        stop_point,
        "of them:",
    )

    for idx, key in enumerate(results_dic):
        if idx >= stop_point:
            break
        print(f"{idx + 1:2d} key: {key:>30}  label: {results_dic[key][0]:>26}")


def check_classifying_images(results_dic: Mapping[str, Sequence[Any]] | None) -> None:
    """Print matched and unmatched classifier predictions along with totals."""
    if results_dic is None or not results_dic or len(results_dic[next(iter(results_dic))]) < 2:
        print("* Doesn't Check the Results Dictionary because 'classify_images' hasn't been defined.")
        return

    n_match = _print_image_match_group(results_dic, match_flag=1, header="\n     MATCH:")
    n_notmatch = _print_image_match_group(results_dic, match_flag=0, header="\n NOT A MATCH:")
    print(
        "\n# Total Images",
        n_match + n_notmatch,
        "# Matches:",
        n_match,
        "# NOT Matches:",
        n_notmatch,
    )


def _print_image_match_group(
    results_dic: Mapping[str, Sequence[Any]],
    match_flag: int,
    header: str,
) -> int:
    """Print entries matching ``match_flag`` and return the number printed."""
    print(header)
    count = 0
    for key, values in results_dic.items():
        if values[2] == match_flag:
            count += 1
            print(f"\n{key:>30}: \nReal: {values[0]:>26}   Classifier: {values[1]:>30}")
    return count


def _print_dog_match_group(
    results_dic: Mapping[str, Sequence[Any]],
    match_flag: int,
    header: str,
) -> int:
    """Print dog/not-dog entries for a given ``match_flag`` and return count."""
    print(header)
    count = 0
    for key, values in results_dic.items():
        if values[2] == match_flag:
            count += 1
            print(
                f"\n{key:>30}: \nReal: {values[0]:>26}   Classifier: {values[1]:>30}  "
                f"\nPetLabelDog: {values[3]:1d}  ClassLabelDog: {values[4]:1d}"
            )
    return count


def check_classifying_labels_as_dogs(results_dic: Mapping[str, Sequence[Any]] | None) -> None:
    """Print matched and unmatched labels with pet/classifier dog flags."""
    if results_dic is None or not results_dic or len(results_dic[next(iter(results_dic))]) < 5:
        print("* Doesn't Check the Results Dictionary because 'adjust_results4_isadog' hasn't been defined.")
        return

    n_match = _print_dog_match_group(results_dic, match_flag=1, header="\n     MATCH:")
    n_notmatch = _print_dog_match_group(results_dic, match_flag=0, header="\n NOT A MATCH:")
    print(
        "\n# Total Images",
        n_match + n_notmatch,
        "# Matches:",
        n_match,
        "# NOT Matches:",
        n_notmatch,
    )


def _recompute_results_stats(results_dic: Mapping[str, Sequence[Any]]) -> dict[str, int | float]:
    """Independently recompute dog/breed accuracy metrics from ``results_dic``."""
    n_images = len(results_dic)
    n_pet_dog = 0
    n_class_cdog = 0
    n_class_cnotd = 0
    n_match_breed = 0

    for values in results_dic.values():
        is_match, pet_is_dog, class_is_dog = values[2], values[3], values[4]
        if pet_is_dog == 1:
            n_pet_dog += 1
            if class_is_dog == 1:
                n_class_cdog += 1
                if is_match == 1:
                    n_match_breed += 1
        elif class_is_dog == 0:
            n_class_cnotd += 1

    n_pet_notd = n_images - n_pet_dog
    return {
        "n_images": n_images,
        "n_dogs_img": n_pet_dog,
        "n_notdogs_img": n_pet_notd,
        "pct_correct_dogs": (n_class_cdog / n_pet_dog) * 100.0 if n_pet_dog > 0 else 0.0,
        "pct_correct_notdogs": (n_class_cnotd / n_pet_notd) * 100.0 if n_pet_notd > 0 else 0.0,
        "pct_correct_breed": (n_match_breed / n_pet_dog) * 100.0 if n_pet_dog > 0 else 0.0,
    }


def _print_stats_block(heading: str, stats: Mapping[str, int | float]) -> None:
    """Print one formatted summary statistics block."""
    print(f"\n {heading}")
    print(
        "N Images: {:2d}  N Dog Images: {:2d}  N NotDog Images: {:2d} \n"
        "Pct Corr dog: {:5.1f} Pct Corr NOTdog: {:5.1f}  Pct Corr Breed: {:5.1f}".format(
            int(stats["n_images"]),
            int(stats["n_dogs_img"]),
            int(stats["n_notdogs_img"]),
            float(stats["pct_correct_dogs"]),
            float(stats["pct_correct_notdogs"]),
            float(stats["pct_correct_breed"]),
        )
    )


def check_calculating_results(
    results_dic: Mapping[str, Sequence[Any]],
    results_stats_dic: Mapping[str, int | float] | None,
) -> None:
    """Print stats from ``calculates_results_stats`` alongside recomputed checks."""
    if results_stats_dic is None:
        print("* Doesn't Check the Results Dictionary because 'calculates_results_stats' hasn't been defined.")
        return

    recomputed = _recompute_results_stats(results_dic)
    _print_stats_block("** Statistics from calculates_results_stats() function:", results_stats_dic)
    _print_stats_block("** Check Statistics - calculated from this function as a check:", recomputed)
