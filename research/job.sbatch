#!/bin/bash
#SBATCH --job-name=paired-study
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
root="${RUN_ROOT:?Set RUN_ROOT to a private absolute output directory}"
[[ "$root" = /* ]] || exit 2
umask 077
job="$root/${SLURM_JOB_ID:?}"
mkdir -p "$root"
mkdir "$job"
git rev-parse HEAD > "$job/revision.txt"
case "${1:-}" in
  replay)
    shift
    exec python research/replay.py --out "$job/report" "$@"
    ;;
  train)
    shift
    [[ $# -gt 0 ]] || { echo "Supply the study's training command" >&2; exit 2; }
    export STUDY_OUTPUT="$job"
    exec "$@"
    ;;
  *)
    echo "Choose replay or train" >&2
    exit 2
    ;;
esac
