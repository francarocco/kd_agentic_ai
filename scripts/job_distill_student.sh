#!/bin/bash
#SBATCH --job-name=kd_student
#SBATCH --partition=ingnormal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=8-23:59:59
#SBATCH --output=logs/student-%j.out
#SBATCH --error=logs/student-%j.err

set -eo pipefail
source scripts/slurm_env.sh
CONFIG_PATH="${1:-configs/cifar10_50epochs.yaml}"
python distill_student.py --config "$CONFIG_PATH" --device cuda
