#!/usr/bin/env bash
#SBATCH --job-name=e0c_clean
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=e0c_clean-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

ARM="${1:?arm required: control or e0c}"
FOLD="${2:?fold required}"
SEED="${3:?seed required}"
INIT="${4:?compatible HUPF initialization required}"

WORKERS="${SLURM_CPUS_PER_TASK:-4}" \
bash scripts/run_e0c_clean_screen_hpc.sh \
  "$ARM" "$FOLD" "$SEED" "$INIT"

