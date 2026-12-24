# Hand X-ray joint localization with quadtree patches

[中文版](README_zh.md)

Given a whole-hand radiograph, the model predicts a bounding box for each of 15 joints. This guide takes you from a fresh checkout to a table of test scores. You can check the data pipeline on a CPU before requesting access to any radiographs.

For the full experiment, complete steps 1 and 2, then choose **one** training environment, [Nibi with Slurm](#nibi) or [a single Linux machine with an NVIDIA GPU](#local). Both paths produce the same directory structure for [verification](#verify). The repository contains the code and [reference results](#results). You will generate the checkpoints, predictions and per-run scores yourself.

## 1. Check the installation on synthetic images

Start on an internet-connected Linux or WSL machine with Bash, Git and Python 3.11. After cloning, run the commands from the repository root. The first check needs neither a GPU nor PyTorch.

```bash
git clone https://github.com/Felixzhangmingzhe/hand-xray-quadtree.git
cd hand-xray-quadtree
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy Pillow openpyxl huggingface_hub
bash synthetic-qa/run.sh --data-only
```

Look for `All requested synthetic checks passed.` The script creates 16 artificial images, checks that each patient belongs to only one split, and tests how the pipeline handles missing or duplicate labels. It also checks that all six ways of dividing an image into patches cover every pixel exactly once and that the cached patches match those computed directly.

## 2. Download the study data

Obtain access to [RAM-H1200-v1](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1) through your own Hugging Face account. The [dataset authors’ benchmark](https://github.com/YSongxiao/RAM-H1200) describes the original annotations and tasks. Keep the images, patient-level outputs and checkpoints in authorized private storage. The [downloader](ram_nibi/fetch_data.py) uses your existing Hugging Face login or prompts for a read token.

Copying [dataset_revision.json](dataset_revision.json) before the first download selects the revision used in the study, `4fd528bbf697dd5d7db293cbba0f849297ad536d`. The `-n` option preserves any existing revision file. If `raw/source_revision.json` already exists, check that its `revision` matches the value above before downloading. To resume a download, rerun the downloader in the same directory.

```bash
mkdir -p raw
cp -n dataset_revision.json raw/source_revision.json
python ram_nibi/fetch_data.py raw
```

The downloader should select **1,204 files** and finish with `Download verified`. In the paths below, `<split>` stands for `train`, `val` or `test`.

| Path under `raw/` | Purpose |
|---|---|
| `Metadata.xlsx` | Identify patients by center and normalized patient ID to check for overlap between splits. |
| `Segmentation/<split>/*.bmp` | Supply the 1,200 whole-hand radiographs. |
| `SvdH_Scoring/SvdH_JSN_Scoring/<split>/_annotations_jsn_joint_detection.coco.json` | Supply the joint names and reference boxes for each split. |

## 3. Train and evaluate the models

The pipeline crops, resizes and pads each image to 512 × 512 pixels, then divides it into 64 or 256 patches. Each patch becomes one input token. The code compares a regular grid (`uniform`) with two quadtree methods that subdivide regions according to edge counts (`edge`) or grayscale entropy (`entropy`). Training each of these six configurations with seeds 17 and 29 gives **12 runs**.

Train for 50 epochs with a batch size of 16, zero data-loader workers and an AdamW base learning rate of 0.0003. Intersection over union (IoU) measures the area shared by a predicted box and its reference box divided by the area of their union. After each epoch, the trainer measures mean IoU on the validation set. The checkpoint with the highest score is used for test evaluation.

<a id="nibi"></a>

### 3A. Nibi with Slurm

**On the download machine**, replace `YOUR_USER@YOUR_NIBI_HOST` with your SSH destination. The following command creates a new project under your Nibi scratch directory and transfers the code and data. It leaves the local virtual environment and Hugging Face credentials on the download machine. Skip the transfer if the code and data are already in `$SCRATCH/hand-xray-quadtree/` on Nibi.

```bash
NIBI='YOUR_USER@YOUR_NIBI_HOST'
(
  set -eo pipefail
  tar -cf - ram_nibi analysis synthetic-qa requirements.txt dataset_revision.json \
      raw/source_revision.json raw/Metadata.xlsx raw/Segmentation raw/SvdH_Scoring |
    ssh "$NIBI" 'set -eu
      umask 077
      cd "$SCRATCH"
      mkdir hand-xray-quadtree
      cd hand-xray-quadtree
      tar -xf -'
)
```

The transfer stops if the destination directory already exists, protecting any previous runs. Once it succeeds, run `ssh "$NIBI"` in the same terminal to log in.

**On the Nibi login node**, replace `YOUR_ALLOCATION_BASE` with the base name of your allocation. The [launcher](ram_nibi/submit.sh) adds `_cpu` or `_gpu`. Check that the Python module and GPU resource in [settings.sh](ram_nibi/settings.sh) match your allocation. The defaults are `python/3.11.5` and `h100_1g.10gb`.

```bash
cd "$SCRATCH/hand-xray-quadtree"
export RAM_ACCOUNT='YOUR_ALLOCATION_BASE'
bash ram_nibi/submit.sh prepare
```

Repeat the `cd` and `export` lines whenever you log in again. Each submission returns a job ID. **Wait for each stage and its dependent jobs to finish successfully before submitting the next stage.** Use `bash ram_nibi/submit.sh status` to check the queue and `logs/` to inspect the output and errors.

| Stage | What to check before continuing |
|---|---|
| `prepare`, submitted above | This job builds `venv/` with Alliance packages and caches the six patch configurations. Check for `work/prepare.ok`. In `results/data_audit.json`, expect 793 training, 140 validation and 267 test images with zero patient overlap. Inspect the boxes in `results/qc_train.png`. |
| `bash ram_nibi/submit.sh smoke` | The model trains and evaluates on the same 16 training images. Check that loss decreases and that the model learns to localize joints on this small subset. |
| `bash ram_nibi/submit.sh pilot` | Uniform with 256 tokens and seed 17 runs on the training and validation splits. In `results/pilot.csv` and `results/pilot.png`, compare its predictions with a fixed box for each joint derived from training-set medians. |
| `bash ram_nibi/submit.sh matrix` | The launcher reuses the pilot checkpoint, completes the remaining fits and exports test predictions. Wait for both `report` and `latency` to finish. |

If a training job stops early, check its error log. Once the project’s jobs leave the queue, resubmit the interrupted stage with the same settings. The trainer resumes from `last.pt` when available, and the matrix skips runs with completed test exports.

After the matrix and its dependent jobs finish, request an interactive CPU allocation for verification. Run this example on the login node.

```bash
salloc --account="${RAM_ACCOUNT}_cpu" --time=00:15:00 --cpus-per-task=1 --mem=4G
```

On the allocated compute node, load the same modules as `prepare` and activate the environment it created. The commands below use the defaults. If you changed modules, consult `logs/modules.txt`.

```bash
cd "$SCRATCH/hand-xray-quadtree"
module load StdEnv/2023 python/3.11.5
source venv/bin/activate
```

With the environment active, continue directly to [step 4](#verify).

<a id="local"></a>

### 3B. Single Linux machine with an NVIDIA GPU

Use the checkout and `.venv` from step 1. Install the training dependencies and check that PyTorch can see your GPU. If the check fails, install a CUDA-enabled PyTorch build compatible with your driver and [requirements.txt](requirements.txt) before continuing.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.cuda.get_device_name(0))'
```

For an optional CPU training check, `bash synthetic-qa/run.sh` runs one epoch per method on synthetic images. Prepare the real images once so that both seeds use the same cached inputs.

```bash
python ram_nibi/data_pipeline.py --raw raw --work work
python ram_nibi/cache_tokens.py --work work
```

Check the split sizes in `work/audit.json` (793/140/267) and inspect `work/qc_train.png`. Run Uniform with 256 tokens and seed 17 through validation first. [train.py](ram_nibi/train.py) defaults to a batch size of 8 and two data-loader workers. The commands below set these to 16 and 0 to match the Nibi jobs.

```bash
python ram_nibi/train.py --work work --runs runs --method uniform --budget 256 \
    --seed 17 --epochs 50 --batch-size 16 --workers 0 --device cuda --validation-only
python ram_nibi/results.py --work work --runs runs --out results --pilot
```

Use `results/pilot.csv` and `results/pilot.png` to compare the model with a fixed template derived from the median box coordinates for each joint in the training set. If the predicted boxes remain nearly identical across hands, check the labels and coordinate transforms before training the other models. The loop below reuses the pilot for test evaluation and stops if a run fails. Rerun the same block to resume.

```bash
(
  set -e
  for method in uniform edge entropy; do
    for budget in 64 256; do
      for seed in 17 29; do
        python ram_nibi/train.py --work work --runs runs \
            --method "$method" --budget "$budget" --seed "$seed" \
            --epochs 50 --batch-size 16 --workers 0 --device cuda
      done
    done
  done
  python ram_nibi/results.py --work work --runs runs --out results
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  python ram_nibi/results.py --work work --runs runs --out results --latency --device cuda
)
```

<a id="verify"></a>

## 4. Verify the run and read the outputs

After training, reporting and timing finish, run the following commands from the project root in the environment used for training.

```bash
python analysis/verify_matrix.py &&
  python analysis/regional_metrics.py > results/regional_metrics.csv
```

[verify_matrix.py](analysis/verify_matrix.py) checks patient separation and checkpoint selection, recomputes metrics from the saved predictions and checks the timing records. For the study split, expect **12 runs, 600 epochs, 24 prediction sets and 360 timing trials**. These checks test the consistency of the files generated by your run. Compare your scores with the final table separately.

| Where to look | What to read |
|---|---|
| `runs/edge_256_s17/`, for example | `config.json` and `history.csv` record the settings and learning curve. `complete.json` identifies the best epoch and test IoU. |
| `results/summary.csv` | Rows with `seed` equal to `17` or `29` give individual scores. Read mean IoU and hit rate from the six `seed_mean` rows. |
| `results/contrasts.csv` | Paired differences from Uniform and 95% intervals from 2,000 patient-level bootstrap samples, with the training seeds held fixed. |
| `results/regional_metrics.csv` and `results/allocation.csv` | Localization errors and patch sizes for finger and wrist joints. |
| `results/latency.csv` | `median_bmp_to_cpu_boxes_ms` measures elapsed time from opening a BMP to returning 15 boxes to the CPU. See `results/latency_metadata.json` for hardware details. |

An optional check, `python analysis/validation_image_check.py .`, compares the pilot's validation predictions with those obtained by substituting same-side hand images from other patients. It writes `results/step2_image_check.json`.

To print your results in the same order as the reference table, run the command below. It joins `summary.csv` and `latency.csv` by method and token count, then converts the hit rate to a percentage.

```bash
python - <<'PY'
import csv
from pathlib import Path

def read_table(name):
    with (Path("results") / name).open(newline="") as f:
        return list(csv.DictReader(f))

times = {(r["method"], r["budget"]): float(r["median_bmp_to_cpu_boxes_ms"])
         for r in read_table("latency.csv")}
print("Tokens  Method      Mean IoU  Hit rate  ms/hand")
rows = [r for r in read_table("summary.csv") if r["seed"] == "seed_mean"]
names = {"uniform": "Uniform", "edge": "Edge-QT", "entropy": "Entropy-QT"}
for r in sorted(rows, key=lambda row: int(row["budget"])):
    method, budget = r["method"], r["budget"]
    print(f"{budget:>6}  {names[method]:<10}  {float(r['mean_iou']):.4f}  "
          f"{float(r['iou_ge_0_5']):>8.2%}  {times[method, budget]:>7.2f}")
PY
```

<a id="results"></a>

## 5. Reference test results

The original test set contained 267 radiographs from 101 patients and 4,005 labeled boxes. For each seed, the evaluator averages joint scores within each hand and then across hands. Mean IoU and hit rate below average the two seeds. A hit means IoU ≥ 0.5.

Latency was measured with the seed-17 checkpoint on an NVIDIA H100 10 GB MIG instance at FP32 precision and batch size one. Each configuration used five warmups followed by three passes over the same 20 images. Software versions and GPU hardware can affect the measurements.

| Tokens | Method | Mean IoU | Hit rate | Median latency (ms/hand) |
|---:|---|---:|---:|---:|
| 64 | Uniform | 0.7238 | 88.26% | 9.11 |
| 64 | Edge-QT | 0.7259 | 89.79% | 16.88 |
| 64 | Entropy-QT | 0.7243 | 88.80% | 9.44 |
| 256 | Uniform | 0.7392 | 90.47% | 9.74 |
| 256 | Edge-QT | 0.7818 | 96.19% | 17.33 |
| 256 | Entropy-QT | 0.7634 | 95.62% | 11.06 |
