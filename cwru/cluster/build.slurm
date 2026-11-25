#!/bin/bash
#SBATCH --job-name=iotj_build
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=ingnormal
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0
# Uso, da ~/iotj: sbatch kd_agentic_ai/cwru/cluster/build.slurm
set -euo pipefail
R=$HOME/iotj
A=$(command -v apptainer || echo $HOME/rvfl/apptainer/bin/apptainer)
export APPTAINER_TMPDIR=${TMPDIR:-/tmp}
$A --version
$A build --force $R/images/iotj-0.1.sif $R/kd_agentic_ai/cwru/cluster/iotj.def
sha256sum $R/images/iotj-0.1.sif
$A exec $R/images/iotj-0.1.sif python3 -c "import torch, numpy, scipy, sklearn; print(torch.__version__, numpy.__version__, scipy.__version__, sklearn.__version__)"
