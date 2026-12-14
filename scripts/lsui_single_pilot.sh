#!/usr/bin/env bash
# Run the approved 5000-step comparison. Reissue this command after a restart.
set -euo pipefail
cd "$(dirname "$0")/.."
export CPDM_PYTHON=${CPDM_PYTHON:-/data2/huangwei/anaconda3/envs/underwater/bin/python}
export CUDA_VISIBLE_DEVICES=${CPDM_GPU:-2}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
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
    stage "train-$method total_steps=5000"
    bash scripts/lsui_single.sh train "$method" 5000
    # Preserve this budget's EMA weights before any later extension of training.
    "$CPDM_PYTHON" - "$root/$method" <<'PY'
import os
import sys
from pathlib import Path
import torch
root = Path(sys.argv[1])
source = root / 'student.pt'
checkpoint = torch.load(source, map_location='cpu')
if checkpoint['step'] != 5000:
    raise ValueError('Expected a completed 5000-step EMA checkpoint')
destination = root / 'ema_5000.pt'
if destination.exists():
    existing = torch.load(destination, map_location='cpu')
    if existing['step'] != 5000 or existing['training'] != checkpoint['training']:
        raise ValueError('Existing snapshot has different metadata')
else:
    os.link(source, destination)
PY
    stage "validate-$method"
    CPDM_STUDENT="$root/$method/ema_5000.pt" bash scripts/lsui_single.sh eval val "$method"
done
stage complete
