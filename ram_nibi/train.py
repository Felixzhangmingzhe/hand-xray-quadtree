"""Train and evaluate fixed-identity joint localization on RAM-H1200."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from cache_tokens import dataset_key, get_tokens
from data_pipeline import JOINTS


class JointModel(nn.Module):
    """A tiny ViT encoder and a query for each named joint, returning cx, cy, w, h."""

    def __init__(self):
        super().__init__()
        dim = 192
        self.patch = nn.Linear(16 * 16, dim)
        self.register_buffer("frequencies", torch.tensor([1., 2., 4., 8.]) * (2 * math.pi))
        self.position = nn.Sequential(nn.Linear(27, dim), nn.GELU(), nn.Linear(dim, dim))
        # Instantiate layers independently so their initial random weights differ.
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, nhead=3, dim_feedforward=4 * dim,
                                       dropout=0.1, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(12)
        ])
        self.final_norm = nn.LayerNorm(dim)
        self.queries = nn.Parameter(torch.empty(len(JOINTS), dim))
        nn.init.normal_(self.queries, std=0.02)
        self.query_norm = nn.LayerNorm(dim)
        self.readout = nn.MultiheadAttention(dim, 3, batch_first=True)
        self.box_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                      nn.Linear(dim, 4))
        nn.init.normal_(self.box_head[-1].weight, std=0.005)
        with torch.no_grad():
            self.box_head[-1].bias.copy_(torch.tensor([0., 0., -2.3, -2.3]))

    def forward(self, patches, geom):
        # Geometry contains the patch centre (x,y) and side on a unit square.
        phase = geom.unsqueeze(-1) * self.frequencies
        position = torch.cat([geom, phase.sin().flatten(-2), phase.cos().flatten(-2)], dim=-1)
        tokens = self.patch((patches.flatten(2) - 0.5) * 2) + self.position(position)
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.final_norm(tokens)
        queries = self.query_norm(self.queries).unsqueeze(0).expand(tokens.shape[0], -1, -1)
        features, attention = self.readout(queries, tokens, tokens)
        adjustments = self.box_head(queries + features)
        # Each query's cross-attention gives a coarse location. A small continuous
        # offset allows sub-patch predictions even on an 8-by-8 grid.
        centers = attention @ geom[:, :, :2] + 0.15 * adjustments[:, :, :2].tanh()
        sizes = adjustments[:, :, 2:].sigmoid()
        low = (centers - sizes * 0.5).clamp(0, 1)
        high = (centers + sizes * 0.5).clamp(0, 1)
        return torch.cat([(low + high) * 0.5, high - low], dim=-1)


class HandDataset(Dataset):
    def __init__(self, rows, work, method, budget):
        self.rows = rows
        self.work = work
        self.method = method
        self.budget = budget

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        patches, geom = get_tokens(row, self.method, self.budget, self.work)
        return (torch.as_tensor(patches, dtype=torch.float32),
                torch.as_tensor(geom, dtype=torch.float32),
                torch.as_tensor(row["boxes"], dtype=torch.float32),
                torch.as_tensor(row["mask"], dtype=torch.bool))


def overlaps(prediction, target):
    """Pairwise aligned IoU and generalized IoU in normalized canvas coordinates."""
    a, b = prediction[..., :2], target[..., :2]
    sa, sb = prediction[..., 2:], target[..., 2:]
    a0, a1 = a - sa / 2, a + sa / 2
    b0, b1 = b - sb / 2, b + sb / 2
    intersection = (torch.minimum(a1, b1) - torch.maximum(a0, b0)).clamp_min(0).prod(-1)
    union = (sa.prod(-1) + sb.prod(-1) - intersection).clamp_min(1e-8)
    area_cover = (torch.maximum(a1, b1) - torch.minimum(a0, b0)).prod(-1).clamp_min(1e-8)
    iou = intersection / union
    return iou, iou - (area_cover - union) / area_cover


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def make_loader(args, rows, shuffle, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(HandDataset(rows, args.work, args.method, args.budget),
                      batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
                      pin_memory=args.device == "cuda", generator=generator)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total, count = 0., 0
    for patches, geom, target, mask in loader:
        patches, geom, target, mask = (x.to(device, non_blocking=True)
                                       for x in (patches, geom, target, mask))
        optimizer.zero_grad(set_to_none=True)
        pred = model(patches, geom)
        p, t = pred[mask], target[mask]
        if not p.numel():
            continue
        _, giou = overlaps(p, t)
        loss = 5 * (p - t).abs().mean() + 2 * (1 - giou).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss; inspect prepared boxes and patches.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1., error_if_nonfinite=True)
        optimizer.step()
        total += float(loss.detach()) * len(p)
        count += len(p)
    if not count:
        raise ValueError("No annotated training boxes were available.")
    return total / count


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    boxes = []
    total, n = 0., 0
    for patches, geom, target, mask in loader:
        pred = model(patches.to(device), geom.to(device)).float().cpu()
        if not torch.isfinite(pred).all():
            raise FloatingPointError("Non-finite prediction.")
        # Targets corresponding to missing annotations may be NaN.
        iou, _ = overlaps(pred, target.nan_to_num())
        counts = mask.sum(-1)
        valid = counts > 0
        per_hand = (iou * mask).sum(-1) / counts.clamp_min(1)
        total += per_hand[valid].sum(dtype=torch.float64).item()
        n += int(valid.sum())
        boxes.append(pred.numpy())
    if not n:
        raise ValueError("No labeled evaluation images.")
    return np.concatenate(boxes), total / n


@contextmanager
def atomic_path(destination):
    # Same directory makes os.replace atomic on the shared filesystem.
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".writing-",
                                     delete=False) as f:
        temp = Path(f.name)
    try:
        yield temp
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def save_tensor(path, value):
    with atomic_path(path) as temp, temp.open("wb") as stream:
        torch.save(value, stream)


def save_json(path, obj):
    with atomic_path(path) as temp:
        temp.write_text(json.dumps(obj, indent=2) + "\n")


def save_history(path, history):
    with atomic_path(path) as temp, temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)


def save_predictions(path, rows, boxes):
    with atomic_path(path) as temp, temp.open("wb") as f:
        np.savez_compressed(f, ids=np.asarray([str(r["id"]) for r in rows]),
                           boxes=boxes.astype(np.float32, copy=False))


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def run(args, directory):
    manifest = args.work / "manifest.json"
    raw = manifest.read_bytes()
    splits = json.loads(raw)
    train_rows, val_rows = splits["train"], splits["val"]
    if args.overfit:
        train_rows = train_rows[:args.overfit]
        val_rows = train_rows
    if not train_rows or not val_rows:
        raise ValueError("Training/validation splits must contain labeled images.")

    # Computing this in the parent also lets Linux data workers inherit the
    # cache key instead of stat'ing all 1,200 files on every loader startup.
    cfg = {"model_version": 1, "manifest_sha256": hashlib.sha256(raw).hexdigest(),
           "data_cache_key": dataset_key(str(args.work)),
           "method": args.method, "budget": args.budget, "seed": args.seed,
           "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
           "overfit": args.overfit, "joints": list(JOINTS)}
    config_path = directory / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != cfg:
        raise ValueError(f"Run settings or manifest changed for {directory}. Use a separate --runs path.")
    save_json(config_path, cfg)
    validation_only = args.validation_only or bool(args.overfit)
    done_path = directory / ("validation_complete.json" if validation_only else "complete.json")
    needed = ["best.pt", "last.pt", "history.csv", "val_predictions.npz"]
    if not validation_only:
        needed.append("test_predictions.npz")
    if done_path.exists() and all((directory / name).is_file() for name in needed):
        print(f"Already complete: {directory}", flush=True)
        return

    seed_all(args.seed)
    model = JointModel().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    epoch0, history, best_score, best_epoch, best_model = 0, [], -1., 0, None
    last = directory / "last.pt"
    if last.exists():
        # Checkpoints written by this script contain tensors and primitive types.
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Checkpoint configuration mismatch.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch0, history = state["epoch"], state["history"]
        best_score, best_epoch, best_model = (state[k] for k in ("best_score", "best_epoch", "best_model"))
        del state
        print(f"Resuming after epoch {epoch0}; best validation IoU {best_score:.4f}.", flush=True)

    validation = make_loader(args, val_rows, False, args.seed)
    for epoch in range(epoch0 + 1, args.epochs + 1):
        start = time.monotonic()
        seed_all(args.seed + epoch)
        training = make_loader(args, train_rows, True, args.seed + epoch)
        # Three-epoch warmup for long runs, then cosine decay to 10% of base LR.
        warmup = min(3, max(1, args.epochs // 5))
        progress = (epoch - warmup) / max(1, args.epochs - warmup)
        mult = epoch / warmup if epoch <= warmup else 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * mult
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        loss = train_epoch(model, training, optimizer, args.device)
        _, score = predict(model, validation, args.device)
        elapsed = time.monotonic() - start
        gpu_mib = torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else 0.
        history.append({"epoch": epoch, "train_loss": loss, "val_mean_iou": score,
                        "lr": args.lr * mult, "seconds": elapsed, "peak_cuda_mib": gpu_mib})
        if score > best_score:
            best_model, best_score, best_epoch = cpu_state(model), score, epoch
        save_tensor(last, {"config": cfg, "epoch": epoch, "model": model.state_dict(),
                           "optimizer": optimizer.state_dict(), "history": history,
                           "best_model": best_model, "best_score": best_score, "best_epoch": best_epoch})
        if best_epoch == epoch:
            save_tensor(directory / "best.pt", {"model": best_model, "epoch": best_epoch,
                                                 "config": cfg, "val_mean_iou": best_score})
        save_history(directory / "history.csv", history)
        print(f"epoch {epoch}/{args.epochs} loss={loss:.4f} val_mean_iou={score:.4f} "
              f"best={best_score:.4f} epoch_seconds={elapsed:.1f} peak_allocated_MiB={gpu_mib:.0f}",
              flush=True)

    # Rebuild any partial exports after preemption from the atomic training state.
    model.load_state_dict(best_model)
    save_tensor(directory / "best.pt", {"model": best_model, "epoch": best_epoch,
                                         "config": cfg, "val_mean_iou": best_score})
    save_history(directory / "history.csv", history)
    val_boxes, val_score = predict(model, validation, args.device)
    save_predictions(directory / "val_predictions.npz", val_rows, val_boxes)
    summary = {"best_epoch": best_epoch, "val_mean_iou": val_score,
               "train_images": len(train_rows), "val_images": len(val_rows), "device": args.device,
               "device_model": torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU",
               "pytorch": str(torch.__version__)}
    save_json(directory / "validation_complete.json", summary)
    if not validation_only:
        test_rows = splits["test"]
        predictions, test_score = predict(model, make_loader(args, test_rows, False, args.seed),
                                          args.device)
        save_predictions(directory / "test_predictions.npz", test_rows, predictions)
        save_json(directory / "complete.json", {**summary, "test_images": len(test_rows),
                                                 "test_mean_iou": test_score})
    print(f"Wrote {done_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--method", choices=("uniform", "edge", "entropy"), required=True)
    parser.add_argument("--budget", type=int, choices=(64, 256), required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--overfit", nargs="?", const=8, type=int, metavar="N",
                        help="Train and validate on first N training images in a separate directory.")
    parser.add_argument("--validation-only", action="store_true",
                        help="Finish validation; defer test export until rerun without this option.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.workers < 0 or args.seed < 0:
        parser.error("epochs, batch size and lr must be positive; workers and seed nonnegative.")
    if args.overfit is not None and args.overfit < 1:
        parser.error("--overfit requires a positive image count.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Run on an allocated NVIDIA GPU, or specify --device cpu.")
    # Cap CPU threads if the scheduler specified a per-task allocation.
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(max(1, int(os.environ["SLURM_CPUS_PER_TASK"]) - args.workers))
    runs = args.runs / f"overfit_n{args.overfit}" if args.overfit else args.runs
    directory = runs / f"{args.method}_{args.budget}_s{args.seed}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another process is already using {directory}.\n")
        print(f"{directory}: {args.method}/{args.budget}, seed={args.seed}, "
              f"torch={torch.__version__}, device={args.device}", flush=True)
        run(args, directory)


if __name__ == "__main__":
    main()
