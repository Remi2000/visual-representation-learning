#!/bin/bash
# Oscar (Brown CCV): sbatch scripts/train.sbatch --name r0
# Exploratory accounts get 4 cores and 2 GPUs on the gpu partition, 48 hours per job.
#SBATCH -p gpu --gres=gpu:l40s:1
#SBATCH -n 4
#SBATCH --mem=16G
#SBATCH -t 06:00:00
#SBATCH -o logs/%j.out

# --no-sync keeps the CUDA build of PyTorch installed for Oscar's driver (see README); a plain
# `uv run` would swap it back for the PyPI build, which needs a newer driver than Oscar has.
cd "$SLURM_SUBMIT_DIR"
set -eu
if [[ -n "${TRAIN_PYTHON:-}" ]]; then
    exec "$TRAIN_PYTHON" train.py --workers 4 "$@"
fi
exec uv run --no-sync train.py --workers 4 "$@"
