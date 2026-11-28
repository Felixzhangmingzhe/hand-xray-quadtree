#!/bin/bash
# Launch each phase from the login node. GPU jobs start with cached input.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
code=$(pwd -P)
root=$(dirname "$code")
cluster_user=${USER:-$(id -un)}
scratch=$(realpath -e "${SCRATCH:-/scratch/$cluster_user}")
case "$root/" in "$scratch"/*/) ;; *) echo "Clone the repository under your scratch directory: $scratch/hand-xray-quadtree" >&2; exit 2;; esac
source ./settings.sh
mkdir -p "$root/logs" "$root/results" "$root/runs"
action=${1:-status}
if [[ $action == status ]]; then
    squeue -u "$cluster_user" -o '%.18i %.18j %.19a %.2t %.10M %.11l %R'
    last="$root/logs/submissions.tsv"
    if [[ -f $last ]]; then tail -n 18 "$last"; fi
    exit 0
fi
: "${RAM_ACCOUNT:?Export the base name of your authorized Nibi allocation before submitting}"
exec 8>"$root/logs/.submit.lock"
flock -n 8 || { echo "Another submission is in progress." >&2; exit 1; }
# Block accidental duplicates within this workflow. Never cancel or alter other jobs.
active=$(squeue -h -u "$cluster_user" -o '%j')
if grep -q '^ram9875-' <<< "$active"; then
    echo "A ram9875 job is already pending or running. Check bash submit.sh status first." >&2
    exit 1
fi
if [[ $action != prepare && ! -f "$root/work/prepare.ok" ]]; then
    echo "Complete CPU preparation first: bash submit.sh prepare" >&2; exit 2
fi
if [[ $action == matrix || $action == report || $action == latency || $action == pilotreport ]]; then
    python3 - "$root" "$RAM_BATCH" "$RAM_EPOCHS" <<'CHECK_CONFIG'
import hashlib
import json
from pathlib import Path
import sys
root, batch, epochs = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
digest = hashlib.sha256((root / "work/manifest.json").read_bytes()).hexdigest()
for config in sorted((root / "runs").glob("*/config.json")):
    saved = json.loads(config.read_text())
    if (saved["manifest_sha256"], saved["batch_size"], saved["epochs"]) != (digest, batch, epochs):
        sys.exit(f"{config}: existing formal run belongs to a different dataset or training configuration. Use a fresh project root.")
CHECK_CONFIG
fi
base=(--parsable --nodes=1 --ntasks=1 --mem-per-cpu=4096M --chdir="$code"
      --output="$root/logs/%x-%A_%a.out" --error="$root/logs/%x-%A_%a.err")
submit() {
    local name=$1 kind=$2 wall=$3 cores=$4
    shift 4
    local opts=(--account="${RAM_ACCOUNT}_${kind}" --cpus-per-task="$cores" --time="$wall" --job-name="ram9875-$name")
    if [[ $kind == gpu ]]; then opts+=(--gpus="$RAM_MIG:1"); fi
    local response
    response=$(sbatch "${base[@]}" "${opts[@]}" "$@" "$code/job.sh" "$name")
    jobid=${response%%;*}
    if [[ ! $jobid =~ ^[0-9]+$ ]]; then echo "Unexpected sbatch response: $response" >&2; exit 1; fi
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$name" "$jobid" "${RAM_ACCOUNT}_${kind}" >> "$root/logs/submissions.tsv"
    printf '%-12s %s (%s_%s)\n' "$name" "$jobid" "$RAM_ACCOUNT" "$kind"
}
case "$action" in
    prepare)
        [[ -f "$root/raw/Metadata.xlsx" ]] || { echo "Transfer the dataset to $root/raw first." >&2; exit 2; }
        rm -f "$root/work/prepare.ok"
        submit prepare cpu 02:00:00 2
        ;;
    smoke) submit smoke gpu 00:20:00 2 ;;
    pilot)
        submit pilot gpu "$RAM_TRAIN_TIME" 2
        submit pilotreport cpu 00:15:00 1 "--dependency=afterok:$jobid" --kill-on-invalid-dep=yes
        ;;
    matrix)
        [[ -s "$root/results/pilot.csv" ]] || { echo "Run pilot and inspect its validation results first." >&2; exit 2; }
        methods=(uniform edge entropy); budgets=(64 256); seeds=(17 29); missing=()
        for i in {0..11}; do
            run="${methods[i/4]}_${budgets[(i/2)%2]}_s${seeds[i%2]}"
            if [[ ! -s "$root/runs/$run/complete.json" || ! -s "$root/runs/$run/test_predictions.npz" ]]; then missing+=("$i"); fi
        done
        dep=()
        if (( ${#missing[@]} )); then
            indices=$(IFS=,; echo "${missing[*]}")
            submit matrix gpu "$RAM_TRAIN_TIME" 2 "--array=$indices%1"
            dep=("--dependency=afterok:$jobid" --kill-on-invalid-dep=yes)
        fi
        submit report cpu 00:45:00 2 "${dep[@]}"
        if (( ${#missing[@]} )) || [[ ! -s "$root/results/latency.csv" ]]; then
            submit latency gpu 00:30:00 2 "${dep[@]}"
        fi
        ;;
    pilotreport) submit pilotreport cpu 00:15:00 1 ;;
    report) submit report cpu 00:45:00 2 ;;
    latency) submit latency gpu 00:30:00 2 ;;
    *) echo "Usage: bash submit.sh {status|prepare|smoke|pilot|matrix|pilotreport|report|latency}" >&2; exit 2 ;;
esac
