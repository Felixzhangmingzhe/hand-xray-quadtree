"""Evaluate named joint boxes, compare paired patients, and measure online inference."""

import argparse
import csv
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from data_pipeline import JOINTS, load_canvas, tokenize


METHODS = ("uniform", "edge", "entropy")
BUDGETS = (64, 256)
METRICS = ("mean_iou", "center_error_diagonal", "iou_ge_0_5")


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def joint_targets(rows):
    truth = np.asarray([r["boxes"] for r in rows], dtype=np.float64)
    mask = np.asarray([r["mask"] for r in rows], dtype=bool)
    if not rows or truth.shape != (len(rows), len(JOINTS), 4) or mask.shape != truth.shape[:2]:
        raise ValueError("Malformed or empty split in manifest")
    if not mask.any(axis=1).all() or not np.isfinite(truth[mask]).all():
        raise ValueError("Each hand must have a finite, labelled joint")
    return truth, mask


def template(train_rows):
    boxes, mask = joint_targets(train_rows)
    if not mask.any(axis=0).all():
        raise ValueError("The training split has no labels for at least one joint")
    return np.nanmedian(np.where(mask[..., None], boxes, np.nan), axis=0)


def load_predictions(runs, method, budget, seed, split, rows):
    path = runs / f"{method}_{budget}_s{seed}" / f"{split}_predictions.npz"
    with np.load(path, allow_pickle=False) as pred:
        ids = pred["ids"].astype(str).tolist()
        boxes = np.asarray(pred["boxes"], dtype=np.float64)
    expected = [str(row["id"]) for row in rows]
    if len(set(ids)) != len(ids) or len(set(expected)) != len(expected) or set(ids) != set(expected):
        raise ValueError(f"{path}: predictions must cover every expected hand exactly once")
    if boxes.shape != (len(ids), len(JOINTS), 4) or not np.isfinite(boxes).all():
        raise ValueError(f"{path}: invalid box shape or nonfinite prediction")
    if (boxes[..., 2:] < 0).any():
        raise ValueError(f"{path}: negative box sizes")
    index = {key: i for i, key in enumerate(ids)}
    return boxes[[index[key] for key in expected]]


def per_joint_scores(pred, truth, mask):
    """Score paired named boxes in normalized square-canvas coordinates."""
    pred = np.broadcast_to(pred, truth.shape)
    p0, p1 = pred[..., :2] - pred[..., 2:] / 2, pred[..., :2] + pred[..., 2:] / 2
    t0, t1 = truth[..., :2] - truth[..., 2:] / 2, truth[..., :2] + truth[..., 2:] / 2
    overlap = np.maximum(0, np.minimum(p1, t1) - np.maximum(p0, t0)).prod(axis=-1)
    area = pred[..., 2:].prod(axis=-1) + truth[..., 2:].prod(axis=-1)
    iou = overlap / np.maximum(area - overlap, 1e-12)
    distance = np.linalg.norm(pred[..., :2] - truth[..., :2], axis=-1) / math.sqrt(2)
    scores = np.stack((iou, distance, iou >= 0.5), axis=-1)
    return np.where(mask[..., None], scores, np.nan)


def summary_row(method, budget, seed, scores, rows):
    avg = np.nanmean(scores, axis=1).mean(axis=0)
    return dict(method=method, budget=budget, seed=seed, hands=len(rows),
                patients=len({r["patient"] for r in rows}), **dict(zip(METRICS, avg)))


def bootstrap_contrasts(rows, score_by_condition, args):
    patients = np.asarray([r["patient"] for r in rows]).astype(str)
    unique, index, hands = np.unique(patients, return_inverse=True, return_counts=True)
    # Sample whole patients. A patient appearing twice contributes every associated hand twice.
    draws = np.random.default_rng(2026).multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=args.bootstrap)
    n_hands = draws @ hands
    contrasts = []

    def add(name, seed, differences):
        # Differences are one value per hand for each metric, giving the same weighting as summary.csv.
        totals = np.zeros((len(unique), len(METRICS)), dtype=np.float64)
        np.add.at(totals, index, differences)
        reps = (draws @ totals) / n_hands[:, None]
        limits = np.quantile(reps, [0.025, 0.975], axis=0)
        for j, metric in enumerate(METRICS):
            contrasts.append(dict(contrast=name, seed=seed, metric=metric,
                                  estimate=differences[:, j].mean(),
                                  lower_95=limits[0, j], upper_95=limits[1, j],
                                  patient_clusters=len(unique), replicates=args.bootstrap))

    for method in METHODS[1:]:
        by_seed = {}
        for seed in args.seeds:
            delta = {}
            for budget in BUDGETS:
                q = score_by_condition[method, budget, seed]
                u = score_by_condition["uniform", budget, seed]
                delta[str(budget)] = np.nanmean(q - u, axis=1)
            delta["64_minus_256"] = delta["64"] - delta["256"]
            by_seed[seed] = delta
            for key, diff in delta.items():
                add(f"{method}_minus_uniform_{key}", seed, diff)
        for key in ("64", "256", "64_minus_256"):
            fixed_seed_mean = np.mean([x[key] for x in by_seed.values()], axis=0)
            add(f"{method}_minus_uniform_{key}", "seed_mean", fixed_seed_mean)
    return contrasts


def covering_sides(geom, centers):
    # Half-open rectangles ensure a center exactly on a leaf boundary is counted once.
    centers = np.clip(centers, 0, np.nextafter(1., 0.))
    lower = geom[:, :2] - geom[:, 2:] / 2
    upper = geom[:, :2] + geom[:, 2:] / 2
    hits = ((centers[:, None] >= lower) & (centers[:, None] < upper)).all(axis=2)
    if not (hits.sum(axis=1) == 1).all():
        raise ValueError("Leaf geometry does not cover each valid joint center exactly once")
    return hits @ geom[:, 2]


def draw_panel(canvas, label, truth, mask, pred, geom=None):
    size = 320
    photo = Image.fromarray(canvas).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(photo)
    if geom is not None:
        for cx, cy, side in geom:
            x, y = (cx - side / 2) * size, (cy - side / 2) * size
            draw.rectangle((x, y, x + side * size - 1, y + side * size - 1), outline=(80, 116, 128))
    for boxes, color in ((truth, "#24e381"), (pred, "#ff5757")):
        for cx, cy, w, h in boxes[mask]:
            draw.rectangle(((cx - w / 2) * size, (cy - h / 2) * size,
                            (cx + w / 2) * size, (cy + h / 2) * size), outline=color, width=2)
    panel = Image.new("RGB", (size, size + 25), "white")
    panel.paste(photo, (0, 25))
    ImageDraw.Draw(panel).text((5, 5), label, fill="black")
    return panel


def pilot(args, manifest):
    rows = manifest["val"]
    truth, mask = joint_targets(rows)
    prior = template(manifest["train"])
    seed = args.seeds[0]
    pred = load_predictions(args.runs, "uniform", 256, seed, "val", rows)
    results = [summary_row("training_median", "", "", per_joint_scores(prior, truth, mask), rows),
               summary_row("uniform", 256, seed, per_joint_scores(pred, truth, mask), rows)]
    save_csv(args.out / "pilot.csv", results)
    samples = np.linspace(0, len(rows)-1, min(3, len(rows)), dtype=int)
    panels = Image.new("RGB", (640, len(samples)*345), "white")
    for i, k in enumerate(samples):
        canvas = load_canvas(rows[k])
        for j, (name, b) in enumerate((("Training median", prior), ("Uniform-256", pred[k]))):
            tile = draw_panel(canvas, f"{name} | val hand {k} | GT green / prediction red",
                              truth[k], mask[k], b)
            panels.paste(tile, (320*j, 345*i))
    panels.save(args.out / "pilot.png")
    # Measure per-identity movement across different validation images, omitting missing joint labels.
    moves = [np.std(pred[mask[:, j], j, :2], axis=0).mean() for j in range(len(JOINTS))
             if mask[:, j].sum() >= 2]
    print(f"Val IoU: training median {results[0]['mean_iou']:.4f}, "
          f"Uniform-256 {results[1]['mean_iou']:.4f}.")
    if moves:
        print(f"Mean per-joint predicted center SD across hands (canvas units): {np.mean(moves):.5f}.")
    print("Inspect pilot.png for input-specific movement; if boxes stay near the same template "
          "or validation IoU fails to improve, check labels, coordinate transforms and optimization.")


def allocation_and_example(args, rows, truth, mask, preds, scores):
    details, summaries = [], []
    # Deterministic illustrative hand, selected using only its ID, independently of outcomes.
    example_k = sorted(range(len(rows)), key=lambda k: str(rows[k]["id"]))[len(rows) // 2]
    montage = Image.new("RGB", (960, 690), "white")
    for b, budget in enumerate(BUDGETS):
        for m, method in enumerate(METHODS):
            iou = np.mean([scores[method, budget, seed][..., 0] for seed in args.seeds], axis=0)
            centers_err = np.mean([scores[method, budget, seed][..., 1] for seed in args.seeds], axis=0)
            sizes = {"finger": [], "wrist": []}
            for k, row in enumerate(rows):
                canvas = load_canvas(row)
                _, geom = tokenize(canvas, method, budget)
                indices = np.flatnonzero(mask[k])
                sides = covering_sides(geom, truth[k, indices, :2]) * canvas.shape[0]
                for j, side in zip(indices, sides):
                    group = "finger" if str(JOINTS[j]).upper().startswith(("MCP", "PIP")) else "wrist"
                    sizes[group].append(side)
                    details.append(dict(hand=row["id"], patient=row["patient"], joint=JOINTS[j], region=group,
                                        method=method, budget=budget, leaf_side_px=side, mean_iou=iou[k,j],
                                        center_error_diagonal=centers_err[k,j]))
                if k == example_k:
                    seed = args.seeds[0]
                    tile = draw_panel(canvas, f"{method}-{budget} seed {seed} | GT green / prediction red",
                                      truth[k], mask[k], preds[method, budget, seed][k], geom)
                    montage.paste(tile, (320 * m, 345 * b))
            for region, sides in sizes.items():
                if sides:
                    summaries.append(dict(method=method, budget=budget, region=region, joints=len(sides),
                                          median_leaf_side_px=np.median(sides), mean_leaf_side_px=np.mean(sides)))
    save_csv(args.out / "allocation.csv", summaries)
    save_csv(args.out / "joint_details.csv", details)
    montage.save(args.out / "examples.png")
    (args.out / "example_id.txt").write_text(str(rows[example_k]["id"]) + "\n", encoding="utf-8")


def full_report(args, manifest):
    rows = manifest["test"]
    truth, mask = joint_targets(rows)
    prior = template(manifest["train"])
    scores, predictions = {}, {}
    summaries = [summary_row("training_median", "", "", per_joint_scores(prior, truth, mask), rows)]
    for method in METHODS:
        for budget in BUDGETS:
            for seed in args.seeds:
                key = (method, budget, seed)
                predictions[key] = load_predictions(args.runs, *key, "test", rows)
                scores[key] = per_joint_scores(predictions[key], truth, mask)
                summaries.append(summary_row(*key, scores[key], rows))
            pooled = np.mean([scores[method, budget, seed] for seed in args.seeds], axis=0)
            summaries.append(summary_row(method, budget, "seed_mean", pooled, rows))
    save_csv(args.out / "summary.csv", summaries)
    save_csv(args.out / "contrasts.csv", bootstrap_contrasts(rows, scores, args))
    allocation_and_example(args, rows, truth, mask, predictions, scores)
    print(f"Reported {len(scores)} fits on {len(rows)} test hands; see {args.out}")


def measure_latency(args, manifest):
    import torch
    from data_pipeline import preprocess_bmp
    from train import JointModel

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA timing requires a GPU allocation with a working CUDA-enabled PyTorch.")
    rows = manifest["test"]
    # Sample once independently of model predictions, and reuse the same images in every condition.
    rng = np.random.default_rng(2026)
    sample = rng.choice(len(rows), size=min(len(rows), args.timing_images), replace=False)
    items = [(str(rows[i]["id"]), rows[i]["raw_image"]) for i in sample]
    # Touch each raw file once under identical conditions. Timings do not purport to be cold-disk I/O.
    for _, path in items:
        preprocess_bmp(path)
    records = []
    summaries = []
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def tensors(parts):
        return [torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(0).to(device) for a in parts]

    with torch.inference_mode():
        for method in METHODS:
            for budget in BUDGETS:
                seed = args.seeds[0]
                state = torch.load(args.runs / f"{method}_{budget}_s{seed}" / "best.pt",
                                   map_location="cpu", weights_only=True)
                model = JointModel().to(device)
                model.load_state_dict(state["model"])
                model.eval()
                del state
                for i in range(5):
                    canvas = preprocess_bmp(items[i % len(items)][1])
                    model(*tensors(tokenize(canvas, method, budget))).cpu()
                sync()
                timings = []
                for rep in range(args.timing_repeats):
                    for key, path in items:
                        sync()
                        raw_start = time.perf_counter()
                        canvas = preprocess_bmp(path)
                        start = time.perf_counter()
                        parts = tokenize(canvas, method, budget)
                        after_tokens = time.perf_counter()
                        inputs = tensors(parts)
                        sync()
                        before_forward = time.perf_counter()
                        output = model(*inputs)
                        sync()
                        after_forward = time.perf_counter()
                        output.cpu()
                        sync()
                        end = time.perf_counter()
                        timings.append([(after_tokens-start)*1000, (after_forward-before_forward)*1000,
                                        (end-start)*1000, (start-raw_start)*1000, (end-raw_start)*1000])
                        records.append(dict(method=method, budget=budget, seed=seed, repeat=rep+1, hand=key,
                                            tokenize_ms=timings[-1][0], forward_ms=timings[-1][1],
                                            canvas_to_cpu_boxes_ms=timings[-1][2],
                                            bmp_to_canvas_ms=timings[-1][3],
                                            bmp_to_cpu_boxes_ms=timings[-1][4]))
                med = np.median(timings, axis=0)
                summaries.append(dict(method=method, budget=budget, seed=seed, trials=len(timings),
                                      median_tokenize_ms=med[0], median_forward_ms=med[1],
                                      median_canvas_to_cpu_boxes_ms=med[2], median_bmp_to_canvas_ms=med[3],
                                      median_bmp_to_cpu_boxes_ms=med[4]))
                del model
    save_csv(args.out / "latency.csv", summaries)
    save_csv(args.out / "latency_trials.csv", records)
    metadata = dict(device=str(device), hardware=(torch.cuda.get_device_name(device) if device.type == "cuda"
                                                else platform.processor() or platform.machine()),
                    pytorch=torch.__version__, dtype="fp32", batch=1, warmups=5, thread_count=torch.get_num_threads(),
                    sample_images=len(items), repeat_count=args.timing_repeats,
                    input="raw BMP from dataset path, read once before timing; OS may cache bytes; "
                          "decode and preprocess each timed image; online tokenizer; no precomputed canvas or tokens",
                    output="15 CPU boxes in normalized 512x512 canvas coordinates; "
                           "synchronization at component boundaries",
                    slurm_job_id=os.environ.get("SLURM_JOB_ID"))
    (args.out / "latency_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Measured all six conditions on {metadata['hardware']}; see {args.out / 'latency.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "runs", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Validation only: template vs Uniform-256")
    mode.add_argument("--latency", action="store_true", help="Time uncached tokenization and inference")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29])
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--timing-images", type=int, default=20)
    parser.add_argument("--timing-repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.bootstrap, args.timing_images, args.timing_repeats) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Counts must be positive and seeds unique.")
    manifest = json.loads((args.work / "manifest.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        pilot(args, manifest)
    elif args.latency:
        measure_latency(args, manifest)
    else:
        full_report(args, manifest)


if __name__ == "__main__":
    main()
