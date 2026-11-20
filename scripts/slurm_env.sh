#!/bin/bash
# Sourced by each job after Slurm changes to the repository directory.
set -eo pipefail
source "${KD_CONDA_SH:-/home/SOFTWARE/miniforge3/etc/profile.d/conda.sh}"
conda activate "${KD_CONDA_ENV:-kd_pytorch}"
set -u
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TORCH_HOME="${TORCH_HOME:-$PWD/data/torch_cache}"
mkdir -p "$TORCH_HOME"
printf 'Job: %s | Node: %s | Repo: %s\n' "${SLURM_JOB_ID:-manual}" "${SLURMD_NODENAME:-local}" "$PWD"
# A GPU job must fail if the environment cannot access its allocated GPU.
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in GPU job"; print(torch.cuda.get_device_name(0), flush=True)'
