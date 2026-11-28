"""Check missing labels, ambiguous labels and center-aware patient separation."""
import json
import os
import shutil
import tempfile
from pathlib import Path

from openpyxl import load_workbook

from data_pipeline import ANNOTATION, JOINTS, prepare

source = Path(os.environ["RAM_QA_BASE"]) / "raw"
for case in ("same_center_leak", "cross_center_reuse", "duplicate", "missing", "dimension"):
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw"
        work = Path(tmp) / "work"
        shutil.copytree(source, raw)
        labels = raw / "SvdH_Scoring" / "SvdH_JSN_Scoring" / "val" / ANNOTATION
        data = json.loads(labels.read_text())
        if case in ("same_center_leak", "cross_center_reuse"):
            book = load_workbook(raw / "Metadata.xlsx")
            sheet = book.active
            # Give both hands of the first validation patient the training patient's number.
            for row in (10, 11):
                sheet.cell(row, 2).value = sheet.cell(2, 2).value
                if case == "cross_center_reuse":
                    sheet.cell(row, 3).value = "SITE_B"
            book.save(raw / "Metadata.xlsx")
            book.close()
        elif case == "duplicate":
            data["annotations"].append(dict(data["annotations"][0], id=999))
        elif case == "missing":
            first = data["annotations"].pop(0)
            name = next(c["name"] for c in data["categories"] if c["id"] == first["category_id"])
            filename = next(i["file_name"] for i in data["images"] if i["id"] == first["image_id"])
        elif case == "dimension":
            data["images"][0]["height"] *= 2
        labels.write_text(json.dumps(data))

        expected_errors = {"same_center_leak": "two official splits",
                           "duplicate": "duplicate", "dimension": "dimensions disagree"}
        try:
            prepare(raw, work)
        except ValueError as exc:
            if case not in expected_errors or expected_errors[case] not in str(exc):
                raise
        else:
            assert case not in expected_errors, f"Expected rejection for {case}"
            manifest = json.loads((work / "manifest.json").read_text())
            if case == "missing":
                record = next(r for r in manifest["val"] if r["id"] == filename)
                assert not record["mask"][JOINTS.index(name)]
                assert sum(record["mask"]) == len(JOINTS)-1
            else:
                train_ids = {r["patient"] for r in manifest["train"]}
                val_ids = {r["patient"] for r in manifest["val"]}
                assert len(train_ids) == 4 and len(val_ids) == 2 and train_ids.isdisjoint(val_ids)
        print("PASS", case)
