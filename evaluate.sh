#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PYTHON_BIN=${PYTHON_BIN:-/data2/huangwei/anaconda3/envs/dtiuie/bin/python}

"$PYTHON_BIN" scripts/evaluate_metrics.py \
  --generated-dir eval64/generate \
  --gt-dir eval64/gt \
  --output-dir eval64/metrics \
  "$@"
