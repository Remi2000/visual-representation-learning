#!/bin/bash
# Oscar (Brown CCV): sbatch scripts/train.sbatch --name r0
# Cores, memory and time are starting estimates; adjust them after the first job.
#SBATCH -p gpu --gres=gpu:1
#SBATCH -n 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o logs/%j.out

cd "$SLURM_SUBMIT_DIR"
uv run train.py --workers 8 "$@"
