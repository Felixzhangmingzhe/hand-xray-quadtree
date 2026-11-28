#!/usr/bin/env bash
# --data-only runs the split, annotation, tokenizer and cache checks without PyTorch.
set -euo pipefail
case "${1:-}" in
    ""|--data-only) ;;
    *) echo "usage: bash synthetic-qa/run.sh [--data-only]" >&2; exit 2 ;;
esac
umask 077
qa=$(cd "$(dirname "$0")" && pwd)
code=$(cd "$qa/../ram_nibi" && pwd)
export PYTHONPATH="$code${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export RAM_QA_BASE
RAM_QA_BASE=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hand-xray-qa.XXXXXXXX")
export TMPDIR="$RAM_QA_BASE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trap 'rm -rf -- "$RAM_QA_BASE"' EXIT

python "$qa/make_fixture.py"
python "$code/data_pipeline.py" --raw "$RAM_QA_BASE/raw" --work "$RAM_QA_BASE/work"
python "$code/cache_tokens.py" --work "$RAM_QA_BASE/work"
python "$qa/check_frozen.py"
python "$qa/negative.py"
if [[ ${1:-} != --data-only ]]; then
    for method in uniform edge entropy; do
        python "$code/train.py" --work "$RAM_QA_BASE/work" --runs "$RAM_QA_BASE/runs" \
            --method "$method" --budget 64 --seed 17 --epochs 1 --batch-size 4 --workers 0 \
            --device cpu --validation-only
    done
fi
echo "All requested synthetic checks passed."
