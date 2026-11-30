#!/bin/bash

#SBATCH --job-name=2d_j1j2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --array=0-19
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=40G
#SBATCH --time=0-04:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu-short
#SBATCH --constraint=A100.80G
#SBATCH --cpus-per-task=8

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
module purge
module load ALICE/default
module load CUDA/12.4.0
export HYDRA_FULL_ERROR=1
source .venv/bin/activate
set -a
if [[ -f "$SLURM_SUBMIT_DIR/.env" ]]; then
  source "$SLURM_SUBMIT_DIR/.env"
fi
set +a

TASK_ID=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}
if (( TASK_ID < 0 || TASK_ID > 19 )); then
  printf 'Invalid array task ID: %s\n' "$TASK_ID" >&2
  exit 1
fi
SEED=$((TASK_ID % 10))

if (( TASK_ID < 10 )); then
  METHOD=pwo
  METHOD_ARGS=(
    ppo_epochs=4
    normalize_advantage=true
    normalize_imag_advantage=true
    peak_lr=0.0001
    transition_steps=40000
  )
else
  METHOD=adam
  METHOD_ARGS=(
    ppo_epochs=1
    normalize_advantage=false
    normalize_imag_advantage=false
    peak_lr=0.0003
    transition_steps=10000
  )
fi

OUTPUT_ROOT=${OUTPUT_ROOT:-"$SLURM_SUBMIT_DIR/outputs/2d"}
RUN_DIR="$OUTPUT_ROOT/${SLURM_ARRAY_JOB_ID:?SLURM_ARRAY_JOB_ID is required}/$METHOD/seed_$SEED"
CMD=(
  python -m src.2d.pwo_j1j2_square
  "seed=$SEED"
  lr_schedule_type=cosine_onecycle
  "wandb_mode=${WANDB_MODE:-online}"
  "wandb_project=${WANDB_PROJECT:-square_lattice}"
  "wandb_run_name=${METHOD}_j1j2_2d_seed_${SEED}"
  "wandb_tags='2d,j1j2,$METHOD'"
  "output_directory=$RUN_DIR"
  "${METHOD_ARGS[@]}"
  "$@"
)

printf 'Executing:'
printf ' %q' "${CMD[@]}"
printf '\n'
exec "${CMD[@]}"
