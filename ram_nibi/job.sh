#!/bin/bash
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit with submit.sh from ram_nibi}"
source ./settings.sh
root=$(dirname "$PWD")
work="$root/work"
runs="$root/runs"
out="$root/results"
venv="$root/venv"
export XDG_CACHE_HOME="$root/cache" PIP_CACHE_DIR="$root/cache/pip"
export MPLCONFIGDIR="$root/cache/mpl" TORCH_HOME="$root/cache/torch"
export VIRTUALENV_OVERRIDE_APP_DATA="$root/cache/virtualenv" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
# No installation caches or bytecode written to home.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$root/cache" "$out"
module load StdEnv/2023 "$RAM_PY_MODULE"
if [[ -n "$RAM_EXTRA_MODULES" ]]; then
    read -r -a extra_modules <<< "$RAM_EXTRA_MODULES"
    module load "${extra_modules[@]}"
fi
stage=${1:?missing job stage}
printf 'stage=%s  job=%s  account=%s  host=%s  cpus=%s\n' "$stage" "$SLURM_JOB_ID" "${SLURM_JOB_ACCOUNT:-unknown}" "$(hostname)" "$SLURM_CPUS_PER_TASK"
if [[ $stage == prepare ]]; then
    if [[ ! -x $venv/bin/python ]]; then
        virtualenv --no-download "$venv"
    fi
    source "$venv/bin/activate"
    python -m pip install --no-index --disable-pip-version-check "$RAM_TORCH_SPEC" numpy scipy pillow openpyxl
    python -c 'import torch, numpy, scipy, PIL, openpyxl; print("torch", torch.__version__, "CUDA build", torch.version.cuda); assert torch.version.cuda, "CUDA-enabled Alliance torch wheel required"'
    python -m pip freeze > "$root/logs/python-packages.txt"
    module -t list > "$root/logs/modules.txt" 2>&1
    sha256sum ./*.py ./*.sh > "$root/logs/code-sha256.txt"
    if [[ -f "$root/raw/source_revision.json" ]]; then
        cp "$root/raw/source_revision.json" "$out/source_revision.json"
    fi
    python data_pipeline.py --raw "$root/raw" --work "$work"
    python cache_tokens.py --work "$work"
    cp "$work/audit.json" "$out/data_audit.json"
    cp "$work/qc_train.png" "$out/qc_train.png"
    touch "$work/prepare.ok"
    exit 0
fi
source "$venv/bin/activate"
train_options=(--work "$work" --runs "$runs" --epochs "$RAM_EPOCHS" --batch-size "$RAM_BATCH" --workers "$RAM_WORKERS" --device cuda)
report_options=(--work "$work" --runs "$runs" --out "$out")
case "$stage" in
    smoke|pilot|matrix|latency)
        python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable on allocated node"; p=torch.cuda.get_device_properties(0); print(p.name, f"{p.total_memory/2**30:.1f} GiB")'
        ;;
esac
case "$stage" in
    smoke)
        python train.py --work "$work" --runs "$root/smoke-b${RAM_BATCH}" --method uniform --budget 256 --seed 17 \
            --epochs 40 --batch-size "$RAM_BATCH" --workers "$RAM_WORKERS" --device cuda --overfit 16
        ;;
    pilot)
        python train.py "${train_options[@]}" --method uniform --budget 256 --seed 17 --validation-only
        ;;
    pilotreport)
        python results.py "${report_options[@]}" --pilot
        ;;
    matrix)
        methods=(uniform edge entropy)
        budgets=(64 256)
        seeds=(17 29)
        i=${SLURM_ARRAY_TASK_ID:?missing Slurm array index}
        python train.py "${train_options[@]}" --method "${methods[i/4]}" --budget "${budgets[(i/2)%2]}" --seed "${seeds[i%2]}"
        ;;
    report)
        python results.py "${report_options[@]}"
        ;;
    latency)
        python results.py "${report_options[@]}" --latency --device cuda
        ;;
    *) echo "Unknown job stage $stage" >&2; exit 2 ;;
esac
