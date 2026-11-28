"""Prepare RAM-H1200 JSN localization data and generate fixed-budget image patches."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from openpyxl import load_workbook
from PIL import Image, ImageDraw
from scipy import ndimage

CANVAS = 512
PATCH = 16
JOINTS = ("MCP-T", "MCP-I", "MCP-M", "MCP-R", "MCP-S",
          "PIP-I", "PIP-M", "PIP-R", "PIP-S",
          "CMC-M", "CMC-R", "CMC-S", "SC", "SR", "STT")
SPLITS = ("train", "val", "test")
ANNOTATION = "_annotations_jsn_joint_detection.coco.json"


def nonzero_rectangle(array):
    """Bounds (left, top, right, bottom) of the non-black extent."""
    ys = np.flatnonzero(np.any(array, axis=1))
    xs = np.flatnonzero(np.any(array, axis=0))
    if not ys.size:
        return 0, 0, 0, 0
    return int(xs[0]), int(ys[0]), int(xs[-1] + 1), int(ys[-1] + 1)


def canny(image):
    """Canny with Gaussian sigma 1, Sobel derivatives and fixed 8-bit thresholds."""
    if min(image.shape) < 3:
        return np.zeros(image.shape, dtype=bool)
    blurred = ndimage.gaussian_filter(image.astype(np.float32), 1.0, mode="nearest")
    gx = ndimage.sobel(blurred, axis=1, mode="nearest")
    gy = ndimage.sobel(blurred, axis=0, mode="nearest")
    magnitude = np.hypot(gx, gy)
    angle = np.arctan2(gy, gx) % np.pi
    direction = np.rint(angle * (4.0 / np.pi)).astype(np.uint8) % 4
    maxima = np.zeros(image.shape, dtype=bool)
    for i, delta in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
        forward = np.roll(magnitude, delta, axis=(0, 1))
        backward = np.roll(magnitude, (-delta[0], -delta[1]), axis=(0, 1))
        maxima |= (direction == i) & (magnitude >= forward) & (magnitude > backward)
    maxima[[0, -1], :] = False
    maxima[:, [0, -1]] = False
    weak = maxima & (magnitude >= 35.0)
    strong = maxima & (magnitude >= 90.0)
    return ndimage.binary_propagation(strong, structure=np.ones((3, 3), bool), mask=weak)


def leaf_scorer(canvas, method):
    left, top, right, bottom = nonzero_rectangle(canvas)
    if method == "edge":
        edges = np.zeros_like(canvas, dtype=np.int32)
        if right > left:
            edges[top:bottom, left:right] = canny(canvas[top:bottom, left:right])
        integral = np.zeros((CANVAS + 1, CANVAS + 1), dtype=np.int32)
        integral[1:, 1:] = edges.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)

        def count_edges(y, x, side):
            stop_y, stop_x = y + side, x + side
            return int(integral[stop_y, stop_x] - integral[stop_y, x]
                       - integral[y, stop_x] + integral[y, x])
        return count_edges

    quantized = canvas >> 3  # 32 gray levels, with a common range on all images.

    def area_times_entropy(y, x, side):
        y1, x1 = max(y, top), max(x, left)
        y2, x2 = min(y + side, bottom), min(x + side, right)
        if y1 >= y2 or x1 >= x2:
            return 0.0
        region = quantized[y1:y2, x1:x2]
        counts = np.bincount(region.ravel(), minlength=32)
        counts = counts[counts > 0]
        # Equivalent to n * [-sum(p*log2(p))], computed only over nonpadding pixels.
        return float(np.dot(counts, np.log2(region.size / counts)))
    return area_times_entropy


def tokenize(canvas, method, budget):
    """Return (patches [N,16,16] in [0,1], geometry [N,3] = cx,cy,side/512)."""
    if canvas.shape != (CANVAS, CANVAS) or canvas.dtype != np.uint8:
        raise ValueError(f"Expected a 512x512 uint8 canvas, got {canvas.shape}, {canvas.dtype}")
    if budget not in (64, 256):
        raise ValueError("Supported image-token budgets are 64 and 256")
    method = str(method).lower().replace("-qt", "").replace("_qt", "")
    if method == "uniform":
        side = CANVAS // int(np.sqrt(budget))
        leaves = [(y, x, side) for y in range(0, CANVAS, side) for x in range(0, CANVAS, side)]
    elif method in ("edge", "entropy"):
        score = leaf_scorer(canvas, method)
        # Heap ties: larger leaves first, then top-to-bottom and left-to-right.
        heap = [(0.0, -CANVAS, 0, 0)]
        finished = []
        for _ in range((budget - 1) // 3):
            _, negative_side, y, x = heapq.heappop(heap)
            child = -negative_side // 2
            for child_y in (y, y + child):
                for child_x in (x, x + child):
                    if child == PATCH:
                        finished.append((child_y, child_x, child))
                    else:
                        priority = -score(child_y, child_x, child)
                        heapq.heappush(heap, (priority, -child, child_y, child_x))
        leaves = sorted(finished + [(y, x, -neg_side) for _, neg_side, y, x in heap])
    else:
        raise ValueError(f"Unknown method {method!r}. Use uniform, edge or entropy.")
    blocks = np.asarray(leaves, dtype=np.int32)
    patches = np.empty((budget, PATCH, PATCH), dtype=np.float32)
    for side in np.unique(blocks[:, 2]):
        indices = np.flatnonzero(blocks[:, 2] == side)
        n, ratio = CANVAS // side, side // PATCH
        grid = canvas.reshape(n, side, n, side).transpose(0, 2, 1, 3)
        chunks = grid[blocks[indices, 0] // side, blocks[indices, 1] // side]
        patches[indices] = chunks.reshape(-1, PATCH, ratio, PATCH, ratio).mean(
            axis=(2, 4), dtype=np.float32)
    patches /= 255.0
    y, x, side = blocks.astype(np.float32).T
    geometry = np.stack((x + side * 0.5, y + side * 0.5, side), axis=1) / CANVAS
    return patches, geometry.astype(np.float32, copy=False)


@lru_cache(maxsize=4)
def _mapped(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def load_canvas(row):
    """Read a manifest row; packed split arrays are opened at most once per worker."""
    path = Path(row["image"])
    if path.suffix.lower() == ".npy":
        array = _mapped(str(path))
        return array[row["index"]] if array.ndim == 3 else array
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def basename(text):
    return str(text).strip().replace("\\", "/").rsplit("/", 1)[-1]


def image_key(value):
    name = basename(value).casefold()
    # COCO exports occasionally retain an extension before .rf.<hash>.jpg.
    name = re.sub(r"\.rf\.[0-9a-f]{8,}(?:\.\w+)?$", "", name)
    return re.sub(r"(?:[._](?:bmp|png|jpe?g|tiff?))+$", "", name)


def metadata_index(path):
    book = load_workbook(path, read_only=True, data_only=True)
    lookup = {}
    try:
        for sheet in book:
            indices = None
            for row in sheet.values:
                if indices is None:
                    headers = [re.sub("[^a-z0-9]", "", str(v).lower()) for v in row]
                    if "mappedimagestem" in headers and "normalizedpatientid" in headers:
                        indices = headers.index("mappedimagestem"), headers.index("normalizedpatientid")
                        center_col = headers.index("center") if "center" in headers else None
                    continue
                stem, patient = row[indices[0]], row[indices[1]]
                if stem is None or patient is None:
                    continue
                key, pid = image_key(stem), str(patient).strip().upper()
                if not key or not pid:
                    continue
                if center_col is not None:
                    center = str(row[center_col] or "").strip().upper()
                    if not center:
                        raise ValueError(f"Missing center for {key} in {path}")
                    pid = f"{center}:{pid}"
                if key in lookup and lookup[key] != pid:
                    raise ValueError(f"Conflicting patient IDs for image {key} in {path}")
                lookup[key] = pid
    finally:
        book.close()
    if not lookup:
        raise ValueError(f"No usable 'Mapped Image Stem' and 'Normalized PatientID' in {path}")
    return lookup


def normalized_category(name):
    n = str(name).strip().upper().replace("_", "-").replace(" ", "")
    return n.removeprefix("JSN-")


def read_split(raw, split):
    split_dir = raw / "Segmentation" / split
    score_dir = raw / "SvdH_Scoring" / "SvdH_JSN_Scoring" / split
    with (score_dir / ANNOTATION).open(encoding="utf-8-sig") as handle:
        coco = json.load(handle)
    images = {}
    for f in sorted(split_dir.iterdir()):
        if f.suffix.lower() == ".bmp" and f.is_file():
            key = image_key(f.name)
            if key in images:
                raise ValueError(f"Ambiguous whole-hand BMP {key} in {split_dir}")
            images[key] = f
    categories = {str(c["id"]): normalized_category(c["name"]) for c in coco["categories"]}
    absent = sorted(set(JOINTS) - set(categories.values()))
    if absent:
        raise ValueError(f"{split}: categories missing {absent}. Actual categories: {categories}")
    coco_ids = {str(i["id"]) for i in coco["images"]}
    if len(coco_ids) != len(coco["images"]):
        raise ValueError(f"{split}: duplicate COCO image IDs")
    annotations = defaultdict(dict)
    for a in coco["annotations"]:
        image_id, cat = str(a["image_id"]), str(a["category_id"])
        if image_id not in coco_ids or cat not in categories:
            raise ValueError(f"{split}: unknown annotation reference image={image_id}, category={cat}")
        joint = categories[cat]
        if joint not in JOINTS:
            raise ValueError(f"{split}: unmapped JSN annotation class {joint!r}; inspect actual categories")
        if joint in annotations[image_id]:
            raise ValueError(f"{split}: duplicate {joint} in image {image_id}; audit annotations")
        annotations[image_id][joint] = None if a.get("ignore") or a.get("iscrowd") else a["bbox"]
    if not coco["images"]:
        raise ValueError(f"Empty split {split}")
    records, used = [], set()
    for item in sorted(coco["images"], key=lambda v: str(v["file_name"])):
        key = image_key(item["file_name"])
        if key in used or key not in images:
            raise ValueError(f"{split}: missing or repeated BMP match for COCO image {item['file_name']}")
        used.add(key)
        records.append((images[key], item, annotations[str(item["id"])]))
    return records, sorted(set(images) - used)


def _read_canvas(image_path):
    with Image.open(image_path) as img:
        img = img.convert("L")
        w, h = img.size
        x0, y0, x1, y1 = nonzero_rectangle(np.asarray(img))
        if x0 == x1:
            raise ValueError(f"{image_path.name}: entire image is zero")
        scale = CANVAS / max(x1 - x0, y1 - y0)
        new_w, new_h = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
        ox, oy = (CANVAS - new_w) // 2, (CANVAS - new_h) // 2
        cropped = img.crop((x0, y0, x1, y1)).resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
        canvas[oy:oy + new_h, ox:ox + new_w] = np.asarray(cropped)
    sx, sy = new_w / (x1 - x0), new_h / (y1 - y0)
    return canvas, (w, h), (x0, y0, x1, y1), (sx, sy), (ox, oy)


def preprocess_bmp(path):
    """Decode a full-hand BMP and apply the shared, image-only canvas transform."""
    return _read_canvas(Path(path))[0]


def prep_canvas(image_path, item, annotations):
    canvas, (w, h), (x0, y0, x1, y1), (sx, sy), (ox, oy) = _read_canvas(image_path)
    if (int(item.get("width", w)), int(item.get("height", h))) != (w, h):
        raise ValueError(f"{image_path.name}: COCO image dimensions disagree with actual BMP")
    boxes, mask, clipped = [], [], []
    for joint in JOINTS:
        coords = annotations.get(joint)
        if coords is None:
            boxes.append([0.0] * 4)
            mask.append(False)
            continue
        a, b, bw, bh = np.asarray(coords, dtype=float)
        if not np.isfinite((a, b, bw, bh)).all() or bw <= 0 or bh <= 0:
            raise ValueError(f"{image_path.name} {joint}: invalid COCO xywh {coords}")
        source = np.array((a, b, a + bw, b + bh))
        within = np.clip(source, (x0, y0, x0, y0), (x1, y1, x1, y1))
        if np.any(np.abs(source - within) > 1e-5):
            clipped.append(joint)
        if within[0] >= within[2] or within[1] >= within[3]:
            raise ValueError(f"{image_path.name} {joint}: box is outside the valid image; inspect JSON/BMP")
        ax, ay, bx, by = (within - (x0, y0, x0, y0)) * (sx, sy, sx, sy) + (ox, oy, ox, oy)
        boxes.append([float(v / CANVAS) for v in ((ax + bx) / 2, (ay + by) / 2, bx - ax, by - ay)])
        mask.append(True)
    if not any(mask):
        raise ValueError(f"{image_path.name}: no evaluable joint boxes")
    return canvas, boxes, mask, clipped


def draw_audit(examples, path):
    combined = Image.new("RGB", (CANVAS * len(examples), CANVAS + 26), "white")
    for col, (row, canvas) in enumerate(examples):
        img = Image.fromarray(canvas).convert("RGB")
        draw = ImageDraw.Draw(img)
        for j, (valid, box) in enumerate(zip(row["mask"], row["boxes"])):
            if valid:
                cx, cy, w, h = np.asarray(box) * CANVAS
                x, y = cx - w / 2, cy - h / 2
                color = ("#6bff88", "#67d9ff", "#ffd040")[0 if j < 5 else 1 if j < 9 else 2]
                draw.rectangle((x, y, x + w, y + h), outline=color, width=1)
                draw.text((x, max(0, y - 11)), JOINTS[j], fill=color, stroke_width=1, stroke_fill="black")
        combined.paste(img, (col * CANVAS, 26))
        ImageDraw.Draw(combined).text((col * CANVAS + 4, 5), row["id"], fill="black")
    combined.save(path)


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def prepare(raw, work):
    raw, work = Path(raw).resolve(), Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    meta_file = raw / "Metadata.xlsx"
    if not meta_file.is_file():
        raise FileNotFoundError(f"{meta_file} is required. --raw must contain Metadata.xlsx, Segmentation and SvdH_Scoring")
    patients = metadata_index(meta_file)
    records, unpaired = {}, {}
    signature = hashlib.sha256(Path(__file__).read_bytes() + meta_file.read_bytes())
    for split in SPLITS:
        records[split], unpaired[split] = read_split(raw, split)
        annotation_path = raw / "SvdH_Scoring/SvdH_JSN_Scoring" / split / ANNOTATION
        signature.update(annotation_path.read_bytes())
        for p, _, _ in records[split]:
            st = p.stat()
            signature.update(f"{p}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    immutable = work / ("canvases-" + signature.hexdigest()[:16])
    if not immutable.is_dir():
        staging = Path(tempfile.mkdtemp(prefix=".preparing-", dir=work))
        try:
            manifest, split_counts, examples = {}, {}, []
            used_images, patient_split = set(), {}
            for split in SPLITS:
                rows = []
                missing, clipped_counts = Counter(), Counter()
                images_file = split + ".npy"
                packed = np.lib.format.open_memmap(staging / images_file, mode="w+", dtype=np.uint8,
                                                    shape=(len(records[split]), CANVAS, CANVAS))
                for index, (p, item, annotations) in enumerate(records[split]):
                    key = image_key(p.name)
                    if key in used_images:
                        raise ValueError(f"{p.name} occurs in more than one split")
                    used_images.add(key)
                    # Some metadata tables have one entry per bilateral study.
                    patient = patients.get(key) or patients.get(re.sub(r"_[lr]$", "", key))
                    if patient is None:
                        raise ValueError(f"{p.name}: no matching Mapped Image Stem in Metadata.xlsx")
                    if patient_split.setdefault(patient, split) != split:
                        raise ValueError(f"Normalized PatientID {patient} occurs in two official splits")
                    canvas, boxes, mask, clipped = prep_canvas(p, item, annotations)
                    missing.update(j for j, ok in zip(JOINTS, mask) if not ok)
                    clipped_counts.update(clipped)
                    row = {"id": p.name, "patient": patient, "image": str(immutable / images_file),
                           "index": index, "boxes": boxes, "mask": mask, "raw_image": str(p)}
                    rows.append(row)
                    packed[index] = canvas
                    if split == "train" and index in (0, len(records[split]) // 2, len(records[split]) - 1):
                        examples.append((row, canvas))
                packed.flush()
                del packed
                manifest[split] = rows
                split_counts[split] = {"hands": len(rows), "patients": len({r["patient"] for r in rows}),
                                       "missing_or_ignored_boxes_by_joint": missing, "clipped_boxes_by_joint": clipped_counts,
                                       "full_images_without_detection_record": unpaired[split]}
            write_json(staging / "manifest.json", manifest)
            audit = {"joints": JOINTS, "splits": split_counts, "patient_split_overlap": 0,
                     "geometry_order": ["cx", "cy", "side"], "box_order": ["cx", "cy", "width", "height"],
                     "canvas": CANVAS, "patch_pixels": PATCH, "preparation_id": immutable.name}
            write_json(staging / "audit.json", audit)
            draw_audit(examples, staging / "qc_train.png")
            # A concurrent preparer with the identical source may publish first.
            try:
                staging.rename(immutable)
            except OSError:
                if not (immutable / "manifest.json").is_file():
                    raise
        finally:
            # Release a mapped staging file before network filesystem cleanup.
            packed = None
            if staging.exists():
                shutil.rmtree(staging)
    for filename in ("audit.json", "qc_train.png", "manifest.json"):
        with tempfile.NamedTemporaryFile(dir=work, delete=False) as out:
            with (immutable / filename).open("rb") as src:
                shutil.copyfileobj(src, out)
        os.replace(out.name, work / filename)
    print((work / "audit.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.raw, args.work)
