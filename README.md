# Hand X-ray Quadtree

[中文说明](README_zh.md)

Does allocating more image tokens around edges or high-entropy regions improve localization of individual joints in a whole-hand radiograph? This project compares three ways to partition the same 512 × 512 grayscale image. Each model predicts one box for each of 15 named joints. The task and annotations come from [RAM-H1200](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1).

## Test results

Each row averages two training seeds (17 and 29) on 267 held-out radiographs from 101 patients, covering 4,005 labeled joint boxes. Mean IoU first averages the labeled joints within each hand. The hit rate uses IoU ≥ 0.5.

| Image tokens | Partition | Mean IoU | Hit rate | Median latency (ms/hand) |
|---:|---|---:|---:|---:|
| 64 | Uniform | 0.7238 | 88.26% | 9.11 |
| 64 | Edge-QT | 0.7259 | 89.79% | 16.88 |
| 64 | Entropy-QT | 0.7243 | 88.80% | 9.44 |
| 256 | Uniform | 0.7392 | 90.47% | 9.74 |
| 256 | Edge-QT | 0.7818 | 96.19% | 17.33 |
| 256 | Entropy-QT | 0.7634 | 95.62% | 11.06 |

The prespecified comparison was Edge-QT minus Uniform at 64 tokens. Its mean IoU difference was +0.0022 (95% interval −0.0071 to +0.0107). In the 256-token comparison, the difference was +0.0425 (+0.0336 to +0.0504). Intervals come from 2,000 paired patient-cluster bootstrap samples conditional on the two trained seeds. At 64 tokens, median leaf width at annotated finger centers fell from 64 pixels with Uniform to 32 pixels with Edge-QT. The wrist median remained 64 pixels. At 256 tokens, Edge-QT had the best average IoU and the longest median end-to-end inference time.

## Experiment

- **Uniform** uses an 8 × 8 or 16 × 16 grid. **Edge-QT** repeatedly splits the leaf with the most Canny edge pixels. **Entropy-QT** uses the number of pixels inside the valid image rectangle times their 32-bin Shannon entropy. A split replaces one square with four children, so 21 or 85 splits produce exactly 64 or 256 leaves. The minimum leaf width is 16 pixels.
- Each leaf is area-averaged to 16 × 16 pixels. The encoder adds an embedding of the leaf center and side length. All conditions use the same randomly initialized 12-layer, 192-dimensional, three-head ViT architecture. Fifteen learned joint queries attend to its visual tokens and regress normalized centers and sizes.
- The official splits contain 793 training, 140 validation and 267 test radiographs. A patient is identified by acquisition center and normalized patient ID. Each run uses batch size 16 and 50 AdamW epochs with base learning rate 0.0003. The validation epoch with the highest mean IoU selects the checkpoint for testing.
- Timing uses one NVIDIA H100 10 GB MIG slice, FP32, batch size one, and the seed-17 checkpoint. All six conditions run on the same 20 test radiographs, three repetitions per image after five warmups. Timing includes BMP decoding, preprocessing, online partitioning, model inference and transfer of all boxes back to CPU. Raw file bytes may be cached by the OS.

## Data and installation

Use Linux or WSL with Python 3.11. Obtain access from the dataset provider under the terms on its [dataset card](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1). Each user needs their own authorized copy. The following commands run from the repository root on a machine with internet access.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p raw
cp -n dataset_revision.json raw/source_revision.json
python ram_nibi/fetch_data.py raw
```

The downloader uses an existing Hugging Face login or prompts for a read token. The commands above pin dataset revision `4fd528bbf697dd5d7db293cbba0f849297ad536d` on a fresh checkout. On resume, the downloader reads `raw/source_revision.json`. Hold the same revision throughout the experiment. A complete localization input contains `Metadata.xlsx`, whole-hand BMPs under `Segmentation/{train,val,test}/` and JSN detection COCO files under `SvdH_Scoring/SvdH_JSN_Scoring/{train,val,test}/`. Store data, patient-level outputs and checkpoints privately. The Git repository contains code and cohort-level results.

## Run on Nibi

Place this checkout and the authorized `raw/` directory under your own `$SCRATCH`. Set `RAM_ACCOUNT` to your Nibi allocation's base name. The launcher appends the site-specific CPU/GPU suffix. Review `ram_nibi/settings.sh` for the Python module and MIG resource name. The following commands illustrate separate stages. Wait for each stage to finish successfully before submitting the next one.

| Stage | Command from repository root | What to inspect |
|---|---|---|
| Prepare | `bash ram_nibi/submit.sh prepare` | `results/data_audit.json`, `results/qc_train.png` and token caches |
| Smoke test | `bash ram_nibi/submit.sh smoke` | Overfit 16 training images and check the loss and validation on that subset |
| Validation pilot | `bash ram_nibi/submit.sh pilot` | Uniform-256, seed 17 against a fixed training-median box template |
| Six conditions | `bash ram_nibi/submit.sh matrix` | Run missing fits, export held-out predictions and launch the report and latency jobs |
| Status | `bash ram_nibi/submit.sh status` | Queue and recent submission IDs |

The data pipeline, tokenizer cache, model, evaluator, downloader and batch job match the experiment source on Nibi. The submission wrapper accepts the base allocation name from the environment so other team members can use their allocations.

The prepare job installs packages into a project-local environment using Alliance wheels. For the validation image-substitution check, run `python analysis/validation_image_check.py .` after the pilot using that environment. The script pairs each validation radiograph with same-side hands from other patients. For local development, `bash synthetic-qa/run.sh` checks synthetic data and trains three one-epoch CPU models. Use `bash synthetic-qa/run.sh --data-only` to check patient isolation, annotation handling, all six token grids and their caches without PyTorch. Direct CLI entry points in `ram_nibi/` also run on allocated non-Slurm hardware. For example, on a Linux machine with the dependencies installed and a GPU, the following commands run one formal fit.

```bash
python ram_nibi/data_pipeline.py --raw raw --work work
python ram_nibi/cache_tokens.py --work work
python ram_nibi/train.py --work work --runs runs --method edge --budget 64 \
    --seed 17 --epochs 50 --batch-size 16 --workers 0 --device cuda
```

## Where to find results

| Path | Contents |
|---|---|
| `runs/<method>_<budget>_s<seed>/` | Configuration, history, best/last checkpoints and validation/test predictions |
| `results/summary.csv` and `results/contrasts.csv` | Full test metrics, paired comparisons and interactions between method and token budget |
| `results/allocation.csv`, `results/joint_details.csv`, `results/examples.png` | Finger/wrist leaf sizes, individual joint errors, and a fixed test hand with all six partitions |
| `results/latency.csv`, `latency_trials.csv`, `latency_metadata.json` | Median timings, individual measurements and benchmark environment under `results/` |

From the repository root, run `python analysis/regional_metrics.py > results/regional_metrics.csv` to recover descriptive finger/wrist mean IoU, center error divided by the canvas diagonal, labeled counts and paired differences from Uniform. Individual rows of `joint_details.csv` already average the two seeds. The script weights joints equally within a hand and hands equally within a region.

After the full matrix and latency benchmark, `python analysis/verify_matrix.py` reruns the original Nibi checks on the local artifacts, including patient split isolation, checkpoint selection, recomputed test metrics, regional coverage and timing consistency.

See the [RAM-H1200 authors' benchmark repository](https://github.com/YSongxiao/RAM-H1200) for the dataset's original tasks and evaluation code.
