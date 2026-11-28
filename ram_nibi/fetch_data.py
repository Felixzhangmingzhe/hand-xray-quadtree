"""Download the full hands, JSN localization labels and patient metadata in local WSL."""
import argparse
import getpass
import json
import sys
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi, get_token, snapshot_download

REPO = "TokyoTechMagicYang/RAM-H1200-v1"
SPLITS = ("train", "val", "test")
ANN = "_annotations_jsn_joint_detection.coco.json"


def wanted(name):
    parts = PurePosixPath(name).parts
    if not parts:
        return False
    return (parts[-1] == "Metadata.xlsx"
            or (len(parts) >= 3 and parts[-3] == "Segmentation" and parts[-2] in SPLITS
                and parts[-1].lower().endswith(".bmp"))
            or (len(parts) >= 3 and parts[-3] == "SvdH_JSN_Scoring" and parts[-2] in SPLITS
                and parts[-1] == ANN))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    dst = args.destination.expanduser().resolve()
    dst.mkdir(parents=True, exist_ok=True)
    record = dst / "source_revision.json"
    token = get_token()
    if not token:
        if not sys.stdin.isatty():
            p.exit(1, "Authenticate to Hugging Face in your local WSL first: hf auth login\n")
        token = getpass.getpass("Hugging Face read token (hidden, local download only): ").strip()
    api = HfApi(token=token)
    revision = (json.loads(record.read_text())["revision"] if record.exists()
                else api.dataset_info(REPO).sha)
    names = api.list_repo_files(REPO, repo_type="dataset", revision=revision)
    paths = [name for name in names if wanted(name)]
    for split in SPLITS:
        if not any(f"Segmentation/{split}/" in name for name in paths):
            raise RuntimeError(f"No full-hand BMP files listed for {split}")
        if not any(name.endswith(f"SvdH_JSN_Scoring/{split}/{ANN}") for name in paths):
            raise RuntimeError(f"No JSN box labels listed for {split}")
    if not any(PurePosixPath(n).name == "Metadata.xlsx" for n in paths):
        raise RuntimeError("No Metadata.xlsx found.")
    roots = {str(PurePosixPath(n).parent) for n in paths if PurePosixPath(n).name == "Metadata.xlsx"}
    if roots != {"."}:
        raise ValueError(f"Dataset layout differs: metadata at {roots}; verify the dataset root.")
    print(f"Dataset revision {revision}: {len(paths)} selected files.", flush=True)
    record.write_text(json.dumps({"repo": REPO, "revision": revision, "files": len(paths)}, indent=2))
    snapshot_download(repo_id=REPO, repo_type="dataset", revision=revision, token=token,
                      local_dir=dst, allow_patterns=paths, max_workers=4)
    for name in paths:
        if not (dst / name).is_file() or (dst / name).stat().st_size == 0:
            raise RuntimeError(f"Missing or empty download: {name}")
    print("Download verified:", dst)


if __name__ == "__main__":
    main()
