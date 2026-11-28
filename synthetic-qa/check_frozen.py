"""Verify the split manifest, six cached tokenizations and full canvas coverage."""
import itertools
import json
import os
from pathlib import Path

import numpy as np

from cache_tokens import get_tokens
from data_pipeline import CANVAS, PATCH, SPLITS, load_canvas, tokenize

work = Path(os.environ["RAM_QA_BASE"]) / "work"
manifest = json.loads((work / "manifest.json").read_text())
assert [len(manifest[s]) for s in SPLITS] == [8, 4, 4]
patients = [{r["patient"] for r in manifest[s]} for s in SPLITS]
assert list(map(len, patients)) == [4, 2, 2]  # Left/right pairs belong to one patient.
assert all(first.isdisjoint(second) for first, second in itertools.combinations(patients, 2))
row = manifest["train"][0]
assert all(row["mask"])
canvas = load_canvas(row)
assert canvas.shape == (CANVAS, CANVAS) and canvas.dtype == np.uint8

for method, budget in itertools.product(("uniform", "edge", "entropy"), (64, 256)):
    patches, geometry = tokenize(canvas, method, budget)
    cached_patches, cached_geometry = get_tokens(row, method, budget, work)
    assert patches.shape == (budget, PATCH, PATCH) and geometry.shape == (budget, 3)
    assert np.isfinite(patches).all() and np.isfinite(geometry).all()
    assert 0 <= patches.min() <= patches.max() <= 1
    np.testing.assert_array_equal(cached_patches, patches)
    np.testing.assert_array_equal(cached_geometry, geometry)

    occupancy = np.zeros((CANVAS, CANVAS), dtype=np.uint16)
    for cx, cy, side in geometry:
        x, y, width = np.rint([(cx-side/2)*CANVAS, (cy-side/2)*CANVAS, side*CANVAS]).astype(int)
        assert width >= PATCH and width & (width-1) == 0
        assert 0 <= x <= CANVAS-width and 0 <= y <= CANVAS-width
        occupancy[y:y+width, x:x+width] += 1
    assert np.all(occupancy == 1)

    zeros, zero_geometry = tokenize(np.zeros_like(canvas), method, budget)
    assert len(zeros) == len(zero_geometry) == budget and zeros.max() == 0
    print(f"PASS {method}/{budget}: coverage, bounds, cache, and constant image")
