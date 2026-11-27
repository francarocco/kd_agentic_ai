#!/bin/bash
#SBATCH --job-name=iotj
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=ingnormal
#SBATCH --gres=gpu:0
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=32
# Nodi con GPU perche' hanno apptainer di sistema (i nodi htc no); la GPU non si chiede.
# Un solo task in un solo container: i core li usa il pool di processi di ladder.py.
# Uso, da ~/iotj: sbatch kd_agentic_ai/cwru/cluster/ladder.slurm search run check
#                 sbatch kd_agentic_ai/cwru/cluster/ladder.slurm smoke
#                 sbatch --export=ALL,SCRIPT=rung4.py --cpus-per-task=50 kd_agentic_ai/cwru/cluster/ladder.slurm table
set -euo pipefail
R=$HOME/iotj
A=$(command -v apptainer || echo $HOME/rvfl/apptainer/bin/apptainer)
echo "nodo $(hostname) cpu $SLURM_CPUS_PER_TASK commit $(git -C $R/kd_agentic_ai rev-parse --short HEAD 2>/dev/null || echo ?)"
for c in "$@"; do
    $A exec --bind $R:$R --pwd $R/kd_agentic_ai --env CWRU_ROOT=$R/data/CWRU_full $R/images/iotj-0.1.sif python3 cwru/${SCRIPT:-ladder.py} $c
done
