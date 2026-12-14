#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
py=${CPDM_PYTHON:-python}
root=output/lsui_single_v1
model=output/ema_0.9999_0600000.pt
mkdir -p "$root"
entry=("$py" -u scripts/image_single_step.py)
stage=${1:?choose split, teacher, cache, train, or eval}
case "$stage" in
split) "$py" scripts/lsui_single_split.py ;;
teacher|eval)
    phase=${2:-val}
    case "$phase" in val) data="$root/split/val";; test) data=data/LSUI/test;; *) exit 2;; esac
    method=${3:-ddim50}
    case "$method" in
        ddim50|ddim1) flags=(--teacher_checkpoint "$model" --teacher_steps "${method#ddim}");;
        distill|gt) flags=(--checkpoint "${CPDM_STUDENT:-$root/$method/student_latest.pt}");;
        *) exit 2;;
    esac
    dest=$(mktemp -d "$root/${phase}-${method}.XXXXXX")
    "${entry[@]}" sample "${flags[@]}" --device cuda --data_dir "$data/input" --data_gt_dir "$data/GT" --output_dir "$dest"
    "$py" scripts/lsui_single_scores.py "$dest" "$phase"
    ;;
cache)
    exec 9>"$root/cache.lock"; flock -n 9
    if [[ -f "$root/cache/manifest.json" ]]; then echo 'Cache complete'; exit 0; fi
    "${entry[@]}" cache --device cuda --data_dir "$root/split/train/input" --data_gt_dir "$root/split/train/GT" --output_dir "$root/cache"
    ;;
train)
    method=${2:?choose distill or gt}
    case "$method" in distill) weight=1;; gt) weight=0;; *) exit 2;; esac
    steps=${3:?supply total steps}
    exec 9>"$root/$method.lock"; flock -n 9
    out="$root/$method"
    resume=()
    if [[ -f "$out/student_latest.pt" ]]; then
        resume=(--resume_checkpoint "$out/student_latest.pt")
    elif [[ -d "$out" ]]; then
        # Preserve remnants if the first checkpoint write was interrupted.
        archive=$(mktemp -d "$root/${method}-before-checkpoint.XXXXXX")
        mv "$out" "$archive/"
    fi
    "${entry[@]}" train --device cuda --teacher_cache "$root/cache" --lambda_distill "$weight" --train_steps "$steps" --output_dir "$out" --save_interval 250 "${resume[@]}" 2>&1 | tee -a "$root/$method.console.log"
    ;;
*) exit 2;;
esac
