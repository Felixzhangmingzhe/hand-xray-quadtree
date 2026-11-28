"""Check matched images against all same-side, other-patient validation images."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np


def laterality(row):
    stem = Path(row["id"]).stem.lower()
    match = re.search(r"(?:^|[_. -])(l|r|left|right)$", stem)
    if not match:
        raise ValueError(f"Unrecognized hand-side suffix for validation image: {stem}")
    return match.group(1)[0]


def analyze(root, n_boot, seed):
    sys.path.insert(0, str(root / "ram_nibi"))
    from results import METRICS, joint_targets, load_predictions, per_joint_scores, template

    manifest = json.loads((root / "work/manifest.json").read_text())
    rows = manifest["val"]
    truth, mask = joint_targets(rows)
    pred = load_predictions(root / "runs", "uniform", 256, 17, "val", rows)
    patients, groups = np.unique([r["patient"] for r in rows], return_inverse=True)
    sides = np.array([laterality(r) for r in rows])
    allowed = (sides[:, None] == sides) & (groups[:, None] != groups)
    if not allowed.any(axis=1).all():
        raise ValueError("At least one validation image has no same-side other-patient donor")
    matched = np.nanmean(per_joint_scores(pred, truth, mask), axis=1)
    median = np.nanmean(per_joint_scores(template(manifest["train"]), truth, mask), axis=1)

    # For fixed-grid inference every donor prediction is exactly the output that
    # would result if that donor image replaced the recipient image.
    donor_scores = []
    for target, valid, eligible in zip(truth, mask, allowed):
        all_truth = np.broadcast_to(target, pred.shape)
        all_mask = np.broadcast_to(valid, pred.shape[:2])
        scores = np.nanmean(per_joint_scores(pred, all_truth, all_mask), axis=1)
        donor_scores.append(scores * eligible[:, None])
    donor_scores = np.array(donor_scores)
    patient_map = np.eye(len(patients))[groups]
    by_patient = np.einsum("ijm,jp->ipm", donor_scores, patient_map)
    counts = allowed.astype(float) @ patient_map
    swapped = by_patient.sum(axis=1) / counts.sum(axis=1)[:, None]

    # Resample patients once per replicate for both recipients and donors.
    # Keep every hand and revisit from each sampled patient together.
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=n_boot)
    recipient_weights = draws[:, groups]
    eligible_counts = draws @ counts.T
    good = ~((recipient_weights > 0) & (eligible_counts == 0)).any(axis=1)
    if not good.any():
        raise ValueError("No patient bootstrap replicate has eligible donor images")
    draws = draws[good]
    recipient_weights = recipient_weights[good]
    eligible_counts = eligible_counts[good]
    swap_sum = np.einsum("bp,ipm->bim", draws, by_patient, optimize=True)
    swap_means = swap_sum / np.maximum(eligible_counts[:, :, None], 1)
    n_hands = recipient_weights.sum(axis=1)[:, None]
    boot_swapped = np.einsum("bi,bim->bm", recipient_weights, swap_means) / n_hands
    boot_matched = (recipient_weights @ matched) / n_hands
    boot_median = (recipient_weights @ median) / n_hands

    def metrics(array):
        return dict(zip(METRICS, map(float, array)))

    def contrast(reference, boot_reference):
        bounds = np.quantile(boot_matched - boot_reference, [0.025, 0.975], axis=0)
        return {"difference": metrics((matched - reference).mean(axis=0)),
                "lower_95": metrics(bounds[0]), "upper_95": metrics(bounds[1])}

    return {"condition": "uniform_256_s17", "split": "val", "hands": len(rows),
            "patients": len(patients), "right_hands": int((sides == "r").sum()),
            "left_hands": int((sides == "l").sum()), "eligible_donor_pairs": int(allowed.sum()),
            "donor_policy": "All other-patient same-side hands, equally weighted per target",
            "bootstrap": "Paired patient clusters, resampling both target and donor pools",
            "bootstrap_requested": n_boot, "bootstrap_valid": len(draws), "seed": seed,
            "matched": metrics(matched.mean(axis=0)), "wrong_image": metrics(swapped.mean(axis=0)),
            "training_median": metrics(median.mean(axis=0)),
            "matched_minus_wrong": contrast(swapped, boot_swapped),
            "matched_minus_median": contrast(median, boot_median)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least two")
    root = args.root.resolve()
    payload = json.dumps(analyze(root, args.bootstrap, args.seed), indent=2, allow_nan=False) + "\n"
    dest = root / "results/step2_image_check.json"
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(payload)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    print(payload, end="")


if __name__ == "__main__":
    main()
