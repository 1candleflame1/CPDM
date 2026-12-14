#!/usr/bin/env bash
# Run or resume both arms to the requested total step count (default: 5000).
set -euo pipefail
cd "$(dirname "$0")/.."
export CPDM_PYTHON=${CPDM_PYTHON:-/data2/huangwei/anaconda3/envs/underwater/bin/python}
export CUDA_VISIBLE_DEVICES=${CPDM_GPU:-2}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
steps=${1:-5000}
if [[ ! "$steps" =~ ^[1-9][0-9]*$ ]]; then
    echo 'Supply a positive total optimizer step count' >&2
    exit 2
fi
root=output/lsui_single_v1
mkdir -p "$root"
exec 8>"$root/pilot.lock"
flock -n 8 || { echo 'Pilot already running'; exit 1; }
exec > >(tee -a "$root/pilot.log") 2>&1
trap 'code=$?; if (( code != 0 )); then printf "failed exit=%s at=%s\n" "$code" "$(date -Is)" > "$root/pilot.state"; fi' EXIT
stage() {
    printf '%s at=%s\n' "$1" "$(date -Is)" | tee "$root/pilot.state"
}
printf 'physical_gpu=%s python=%s\n' "$CUDA_VISIBLE_DEVICES" "$CPDM_PYTHON"
"$CPDM_PYTHON" -c 'import os, torch; print("CUDA_VISIBLE_DEVICES=" + os.environ["CUDA_VISIBLE_DEVICES"], "free/total=" + str(torch.cuda.mem_get_info()), flush=True)'
stage split
bash scripts/lsui_single.sh split
stage cache
bash scripts/lsui_single.sh cache
for method in distill gt; do
    stage "train-$method total_steps=$steps"
    bash scripts/lsui_single.sh train "$method" "$steps"
    # Preserve this budget's EMA weights before any later extension of training.
    "$CPDM_PYTHON" - "$root/$method" "$steps" <<'PY'
import os
import sys
from pathlib import Path
import torch
root = Path(sys.argv[1])
steps = int(sys.argv[2])
source = root / 'student.pt'
checkpoint = torch.load(source, map_location='cpu')
if checkpoint['step'] != steps:
    raise ValueError(f'Expected a completed {steps}-step EMA checkpoint')
destination = root / f'ema_{steps}.pt'
if destination.exists():
    existing = torch.load(destination, map_location='cpu')
    if existing['step'] != steps or existing['training'] != checkpoint['training']:
        raise ValueError('Existing snapshot has different metadata')
else:
    os.link(source, destination)
PY
    stage "validate-$method"
    CPDM_STUDENT="$root/$method/ema_${steps}.pt" bash scripts/lsui_single.sh eval val "$method"
done
stage "complete total_steps=$steps"
