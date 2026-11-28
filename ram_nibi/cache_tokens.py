"""Precompute fixed image tokens on a CPU node; expose the same tokens to every seed."""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from data_pipeline import load_canvas, tokenize


@lru_cache(maxsize=4)
def dataset_key(work):
    manifest = Path(work) / "manifest.json"
    digest = hashlib.sha256(manifest.read_bytes())
    digest.update(Path(__file__).with_name("data_pipeline.py").read_bytes())
    rows = json.loads(manifest.read_text())
    for name in sorted({r["image"] for split in rows.values() for r in split}):
        stat = Path(name).stat()
        digest.update(f"{name} {stat.st_size} {stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def location(work, method, budget):
    return Path(work) / "tokens" / dataset_key(str(work)) / f"{method}_{budget}"


@lru_cache(maxsize=24)
def open_cache(path):
    path = Path(path)
    ids = json.loads((path / "ids.json").read_text())
    index = {item: idx for idx, item in enumerate(ids)}
    return (index, np.load(path / "patches.npy", mmap_mode="r"),
            np.load(path / "geometry.npy", mmap_mode="r"))


def get_tokens(row, method, budget, work):
    path = location(work, method, budget)
    index, patches, geometry = open_cache(str(path))
    idx = index[row["id"]]
    return np.array(patches[idx]), np.array(geometry[idx])


def build(work, rows, method, budget):
    path = location(work, method, budget)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / (path.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            index, p, g = open_cache(str(path))
            if (len(index) != len(rows) or p.shape != (len(rows), budget, 16, 16)
                    or g.shape != (len(rows), budget, 3)):
                raise ValueError(f"Invalid cache {path}; inspect before rebuilding")
            print(f"Reusing {path.name}", flush=True)
            return
        tmp = Path(tempfile.mkdtemp(prefix=path.name + ".", dir=path.parent))
        try:
            patches = np.lib.format.open_memmap(tmp / "patches.npy", mode="w+", dtype="float32",
                                                shape=(len(rows), budget, 16, 16))
            geometry = np.lib.format.open_memmap(tmp / "geometry.npy", mode="w+", dtype="float32",
                                                 shape=(len(rows), budget, 3))
            for i, row in enumerate(rows):
                patches[i], geometry[i] = tokenize(load_canvas(row), method, budget)
            patches.flush()
            geometry.flush()
            del patches, geometry
            (tmp / "ids.json").write_text(json.dumps([r["id"] for r in rows]))
            os.rename(tmp, path)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
        print(f"Cached {path.name}: {len(rows)} images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.work / "manifest.json").read_text())
    rows = [r for split in ("train", "val", "test") for r in manifest[split]]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("IDs must be globally distinct in the audited manifest")
    for method in ("uniform", "edge", "entropy"):
        for budget in (64, 256):
            build(args.work, rows, method, budget)
