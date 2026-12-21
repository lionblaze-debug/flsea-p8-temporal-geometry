#!/usr/bin/env bash
#SBATCH --job-name=arc_env
#SBATCH --partition=hpxg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
bash "$HOME/project/ARC-Depth/scripts/install_hpc_env.sh"
