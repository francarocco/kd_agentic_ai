#!/bin/bash
#SBATCH --job-name=kd_teacher
#SBATCH --partition=ingnormal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=8-23:59:59
#SBATCH --output=logs/teacher-%j.out
#SBATCH --error=logs/teacher-%j.err

set -eo pipefail
source scripts/slurm_env.sh
CONFIG_PATH="${1:-configs/cifar10_50epochs.yaml}"
python train_teacher.py --config "$CONFIG_PATH" --download --device cuda
