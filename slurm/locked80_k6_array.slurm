#!/usr/bin/env bash
#SBATCH --job-name=scgs-csci-k6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-79
#SBATCH --output=logs/locked80_k6_%A_%a.out
#SBATCH --error=logs/locked80_k6_%A_%a.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source .env.local

python run_locked80_k6.py --array-index "$SLURM_ARRAY_TASK_ID" --run-root "$RUN_ROOT" --execute "$@"
