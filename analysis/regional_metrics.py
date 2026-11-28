"""Summarize equal-hand finger and wrist metrics from the two-seed joint detail export."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import fmean
import sys

METHODS = ("uniform", "edge", "entropy")
BUDGETS = (64, 256)
REGIONS = ("finger", "wrist")


def summarize(rows):
    """Average joints within each hand and then hands within each region."""
    scores = {(method, budget, region): {}
              for method, budget, region in product(METHODS, BUDGETS, REGIONS)}
    patients = {}
    for row in rows:
        group = row["method"], int(row["budget"]), row["region"]
        if group not in scores:
            raise ValueError(f"Unexpected experimental condition: {group}")
        hand, joint, patient = row["hand"], row["joint"], row["patient"]
        if not all((hand, joint, patient)) or patients.setdefault(hand, patient) != patient:
            raise ValueError("Missing or inconsistent hand, joint or patient identifier")
        key = hand, joint
        if key in scores[group]:
            raise ValueError(f"Duplicate hand and joint in {group}")
        iou, distance = float(row["mean_iou"]), float(row["center_error_diagonal"])
        if not 0 <= iou <= 1 or not isfinite(distance) or distance < 0:
            raise ValueError(f"Invalid joint metric in {group}")
        scores[group][key] = iou, distance

    output = []
    for budget, region in product(BUDGETS, REGIONS):
        reference = scores["uniform", budget, region]
        if not reference:
            raise ValueError(f"Missing Uniform reference at {budget} tokens in {region}")
        for method in METHODS:
            current = scores[method, budget, region]
            if current.keys() != reference.keys():
                raise ValueError(f"Unmatched labeled joints for {method}, {budget}, {region}")
            by_hand = defaultdict(list)
            for key, (iou, distance) in current.items():
                uniform_iou, uniform_distance = reference[key]
                by_hand[key[0]].append((iou, distance, iou - uniform_iou, distance - uniform_distance))
            hand_means = [[fmean(column) for column in zip(*values)] for values in by_hand.values()]
            iou, distance, delta_iou, delta_distance = map(fmean, zip(*hand_means))
            output.append(dict(method=method, budget=budget, region=region,
                               patients=len({patients[hand] for hand in by_hand}), hands=len(by_hand),
                               joints=len(current), mean_iou=iou, center_error_diagonal=distance,
                               delta_mean_iou_vs_uniform=delta_iou,
                               delta_center_error_diagonal_vs_uniform=delta_distance))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("details", nargs="?", type=Path, default=Path("results/joint_details.csv"))
    args = parser.parse_args()
    with args.details.open(encoding="utf-8-sig", newline="") as source:
        result = summarize(csv.DictReader(source))
    writer = csv.DictWriter(sys.stdout, fieldnames=result[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
    main()
