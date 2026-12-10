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
# Un solo task in un solo container: i core li usa il pool di processi di pilot.py.
set -euo pipefail
# Apptainer remains the default; Conda reuses the existing CIFAR environment.
RUNTIME=${IOTJ_RUNTIME:-apptainer}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
case "$RUNTIME" in
    conda)
        REPO=${IOTJ_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
        [[ -f "$REPO/cwru/labelshift.py" ]] || { echo "Missing repository: $REPO; submit from the repository or set IOTJ_REPO." >&2; exit 1; }
        cd "$REPO"
        # Do not source slurm_env.sh: its CUDA assertion belongs to GPU training.
        set +u
        source "${KD_CONDA_SH:-/home/SOFTWARE/miniforge3/etc/profile.d/conda.sh}"
        conda activate "${KD_CONDA_ENV:-kd_pytorch}"
        set -u
        python -c 'import sys, tomllib, torch, numpy, scipy; print("Python", sys.version.split()[0], "Torch", torch.__version__, "NumPy", numpy.__version__, "SciPy", scipy.__version__, flush=True)'
        RUN=(python)
        ;;
    apptainer)
        # Original layout and image remain the defaults.
        R=${IOTJ_ROOT:-$HOME/iotj}
        REPO=${IOTJ_REPO:-$R/kd_agentic_ai}
        IMAGE=${IOTJ_IMAGE:-$R/images/iotj-0.1.sif}
        CWRU_DATA=${CWRU_ROOT:-$R/data/CWRU_full}
        A=$(command -v apptainer || echo "$HOME/rvfl/apptainer/bin/apptainer")
        [[ -d "$R" ]] || { echo "Missing IOTJ_ROOT: $R; set it to the existing project/data root." >&2; exit 1; }
        [[ -f "$REPO/cwru/labelshift.py" ]] || { echo "Missing repository: $REPO; set IOTJ_REPO." >&2; exit 1; }
        [[ -f "$IMAGE" ]] || { echo "Missing existing Apptainer image: $IMAGE; set IOTJ_IMAGE or use IOTJ_RUNTIME=conda." >&2; exit 1; }
        BIND=(--bind "$R:$R")
        EXTRA_BIND=${EXTRA_ROOT:-}
        if [[ "${SCRIPT:-}" == ladder_kd.py && -n "$EXTRA_BIND" ]]; then EXTRA_BIND=$(dirname "$EXTRA_BIND"); fi
        for path in "$REPO" "$(dirname "$IMAGE")" "$CWRU_DATA" "$EXTRA_BIND" "${UDTL_DIR:+$(dirname "$UDTL_DIR")}"; do
            if [[ -n "$path" && -d "$path" ]]; then
                BIND+=(--bind "$path:$path")
            fi
        done
        RUN=("$A" exec "${BIND[@]}" --pwd "$REPO" --env CWRU_ROOT="$CWRU_DATA" "$IMAGE" python3)
        ;;
    *) echo "Unknown IOTJ_RUNTIME=$RUNTIME; use apptainer or conda." >&2; exit 1 ;;
esac
echo "runtime $RUNTIME nodo $(hostname) cpu $SLURM_CPUS_PER_TASK commit $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo ?)"
case "${SCRIPT:-labelshift.py}" in
    labelshift.py|analyze.py|ladder_kd.py) exec "${RUN[@]}" "cwru/${SCRIPT:-labelshift.py}" "$@" ;;
    prepare_data.py) for command in "$@"; do "${RUN[@]}" cwru/prepare_data.py "$command"; done ;;
    *) echo "Unknown entry point: $SCRIPT" >&2; exit 2 ;;
esac
