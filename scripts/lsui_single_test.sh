#!/usr/bin/env bash
# Run in tmux; rerun the same command to resume completed batches and methods.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CPDM_GPU:-0}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
py=${CPDM_PYTHON:-/data2/huangwei/anaconda3/envs/underwater/bin/python}
exec 8>output/lsui_single_test.lock
flock -n 8 || { echo 'Matched test already running'; exit 1; }
exec > >(tee -a output/lsui_single_test.log) 2>&1
trap 'code=$?; if (( code != 0 )); then printf "failed exit=%s at=%s\n" "$code" "$(date -Is)" > output/lsui_single_test.state; fi' EXIT
nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
for method in distill gt ddim50 ddim1000 ddpm1000; do
    printf 'method=%s at=%s\n' "$method" "$(date -Is)" | tee output/lsui_single_test.state
    "$py" -u scripts/lsui_single_test.py --method "$method"
done
"$py" scripts/lsui_single_test_report.py
printf 'complete at=%s\n' "$(date -Is)" | tee output/lsui_single_test.state
