#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p logs
stage="${1:-100}"
name=vit8_lejepa
case "$stage" in
  3) name=vit8_calibration ;;
  100) ;;
  200) ;;
  *) echo "usage: bash scripts/submit_vit.sh [3|100|200]" >&2; exit 2 ;;
esac
resume=()
if [[ -f "runs/$name/checkpoint.pt" || "$stage" == 200 ]]; then
  resume=(--resume)
fi
# Also support an existing checkout of the official challenge on Oscar.
official="$HOME/projects/stable-challenge-image"
if [[ -z "${TRAIN_PYTHON:-}" && ! -x .venv/bin/python && -x "$official/.venv/bin/python" ]]; then
  export TRAIN_PYTHON="$official/.venv/bin/python"
fi
if [[ -z "${TRAIN_PARQUET:-}" && ! -f challenge/data/train.parquet && -f "$official/data/train.parquet" ]]; then
  TRAIN_PARQUET="$official/data/train.parquet"
fi
data=()
if [[ -n "${TRAIN_PARQUET:-}" ]]; then data=(--data "$TRAIN_PARQUET"); fi
sbatch scripts/train.sbatch --name "$name" --arch vit --vit-depth 8 --vit-dim 192 \
  --vit-heads 3 --patch 8 --drop-path 0.1 --method lejepa --views 4 --aug standard \
  --proj-layers 3 --proj-hidden 2048 --proj-dim 16 --batch-size 64 --lr 0.0005 \
  --weight-decay 0.05 --epochs 200 --warmup-epochs 10 --seed 17 --keep-epochs 50 100 \
  --eval-every 10 --stop-after "$stage" "${data[@]}" "${resume[@]}"
