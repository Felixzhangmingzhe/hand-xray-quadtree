"""Create 16 artificial paired-hand images with shuffled COCO category IDs."""
import json
import os
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from PIL import Image, ImageDraw

from data_pipeline import ANNOTATION

# An independent category order exercises name-based mapping into the model's joint order.
CENTERS = {
    "CMC-M": (.51, .68), "CMC-R": (.60, .69), "CMC-S": (.70, .71),
    "SC": (.48, .76), "SR": (.43, .80), "STT": (.35, .73),
    "MCP-T": (.30, .58), "MCP-I": (.40, .53), "MCP-M": (.50, .50),
    "MCP-R": (.60, .53), "MCP-S": (.70, .58), "PIP-I": (.38, .34),
    "PIP-M": (.50, .28), "PIP-R": (.61, .32), "PIP-S": (.76, .40),
}


def make_fixture(raw):
    book = Workbook()
    sheet = book.active
    sheet.append(["Mapped Image Stem", "Normalized PatientID", "Center"])
    categories = [{"id": 3*k + 2, "name": name} for k, name in enumerate(CENTERS)]
    for split, count, offset in (("train", 8, 100), ("val", 4, 200), ("test", 4, 300)):
        images_dir = raw / "Segmentation" / split
        labels_dir = raw / "SvdH_Scoring" / "SvdH_JSN_Scoring" / split
        images_dir.mkdir(parents=True)
        labels_dir.mkdir(parents=True)
        images, annotations = [], []
        for j in range(count):
            patient = f"P{offset + j//2:04d}"
            stem = f"SYN_SITE_A_{patient}_{offset + j}_{'LR'[j % 2]}"
            sheet.append([stem, patient, "SITE_A"])
            w, h = 260 + 2*j, 338 + j
            yy, xx = np.indices((h, w))
            rng = np.random.default_rng(offset + j)
            gray = 13 + 12*np.sin(xx/27)*np.cos(yy/31) + rng.normal(0, 2, (h, w))
            image = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
            draw = ImageDraw.Draw(image)
            images.append({"id": j+1, "file_name": stem+".bmp", "width": w, "height": h})
            for k, (cx, cy) in enumerate(CENTERS.values()):
                x = round(w*(cx-.04+.007*j))
                y = round(h*(cy+.014*np.cos(j+k)))
                bw, bh = (18 if k < 6 else 14), 20
                draw.rectangle([x-bw//2, y-bh//2, x+bw//2, y+bh//2], fill=140+k*5)
                annotations.append({"id": len(annotations)+1, "image_id": j+1,
                                    "category_id": categories[k]["id"],
                                    "bbox": [x-bw/2, y-bh/2, bw, bh]})
            image.save(images_dir / (stem+".bmp"))
        record = {"images": images, "annotations": annotations, "categories": categories[::-1]}
        (labels_dir / ANNOTATION).write_text(json.dumps(record))
    book.save(raw / "Metadata.xlsx")


if __name__ == "__main__":
    make_fixture(Path(os.environ["RAM_QA_BASE"]) / "raw")
