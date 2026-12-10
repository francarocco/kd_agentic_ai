#!/usr/bin/env bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
check_only=false
case "$#:${1:-}" in
    0:) ;;
    1:--check) check_only=true ;;
    *) fail 'Usage: bash cwru/cluster/submit_ladder_kd.sh [--check]' ;;
esac

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$repo"
export IOTJ_REPO="$repo"
export IOTJ_ROOT="${IOTJ_ROOT:-$HOME/iotj}"
export IOTJ_RUNTIME="${IOTJ_RUNTIME:-apptainer}"
export SCRIPT=ladder_kd.py

case "$IOTJ_RUNTIME" in
    apptainer)
        export IOTJ_IMAGE="${IOTJ_IMAGE:-$IOTJ_ROOT/images/iotj-0.1.sif}"
        [[ -d "$IOTJ_ROOT" && -r "$IOTJ_IMAGE" ]] || fail \
            "Apptainer needs an existing IOTJ_ROOT ($IOTJ_ROOT) and IOTJ_IMAGE ($IOTJ_IMAGE). To reuse your SA-entropy Conda environment, set IOTJ_RUNTIME=conda."
        runtime_path=$IOTJ_IMAGE
        ;;
    conda)
        export KD_CONDA_SH="${KD_CONDA_SH:-/home/SOFTWARE/miniforge3/etc/profile.d/conda.sh}"
        export KD_CONDA_ENV="${KD_CONDA_ENV:-kd_pytorch}"
        [[ -r "$KD_CONDA_SH" ]] || fail "Conda setup script is missing: $KD_CONDA_SH. Set KD_CONDA_SH to the path used by your existing campaign."
        if [[ "$KD_CONDA_ENV" == */* && ! -x "$KD_CONDA_ENV/bin/python" ]]; then
            fail "Conda Python is missing: $KD_CONDA_ENV/bin/python"
        fi
        runtime_path=$KD_CONDA_ENV
        ;;
    *) fail "Unknown IOTJ_RUNTIME: $IOTJ_RUNTIME. Use conda or apptainer." ;;
esac

dataset_root() {
    local name=$1 cache=${2:-} local_root="$repo/data/$1"
    if [[ "$name" == CWRU_full && -r "$local_root/manifest.csv" ]] ||
       [[ -n "$cache" && ( -d "$local_root" || -e "$repo/data/cache/$cache.npz" || -e "$repo/data/cache/$cache.json" ) ]]; then
        printf '%s\n' "$local_root"
    else
        printf '%s\n' "$IOTJ_ROOT/data/$name"
    fi
}
cache_stem() {
    local name=$1 fs_hz
    fs_hz=$(awk '$1 == "fs_hz" && $2 == "=" {print $3; exit}' "cwru/datasets/$name-ladder.toml")
    [[ "$fs_hz" =~ ^[1-9][0-9]*$ ]] || fail "Missing sample rate for $name in its ladder config."
    printf '%s_%s\n' "$name" "$fs_hz"
}
hust_cache=$(cache_stem hust)
paderborn_cache=$(cache_stem paderborn)
export CWRU_ROOT="${CWRU_ROOT:-$(dataset_root CWRU_full)}"
hust_root="${HUST_ROOT:-$(dataset_root HUST "$hust_cache")}"
paderborn_root="${PADERBORN_ROOT:-$(dataset_root Paderborn "$paderborn_cache")}"
[[ -r "$CWRU_ROOT/manifest.csv" ]] || fail "CWRU manifest is missing: $CWRU_ROOT/manifest.csv. Prepare CWRU or set CWRU_ROOT."

check_extra_dataset() {
    local name=$1 root=$2 stem=$3 cache
    cache="$(dirname -- "$root")/cache/$stem"
    if [[ -e "$cache.npz" || -e "$cache.json" ]]; then
        [[ -r "$cache.npz" && -r "$cache.json" ]] || fail "Incomplete $name cache at $cache. Both .npz and .json are required."
    elif [[ ! -d "$root" ]]; then
        fail "Missing $name data at $root. Set the dataset root used by your existing campaign."
    fi
}
check_extra_dataset hust "$hust_root" "$hust_cache"
check_extra_dataset paderborn "$paderborn_root" "$paderborn_cache"

seed_count=$(awk '$1 == "seeds_campaign" && $2 == "=" {print $3; exit}' cwru/ladder-config.toml)
cpus="${KD_LADDER_CPUS:-8}"
array_limit="${KD_LADDER_ARRAY_LIMIT:-2}"
for setting in "$seed_count" "$cpus" "$array_limit"; do
    [[ "$setting" =~ ^[1-9][0-9]*$ ]] || fail 'The campaign seed count, KD_LADDER_CPUS and KD_LADDER_ARRAY_LIMIT must be positive integers.'
done
array="0-$((seed_count - 1))%$array_limit"

printf 'Runtime %s (%s)\nCWRU %s\nHUST %s\nPaderborn %s\nSeed array %s, %s CPUs per task\n' \
    "$IOTJ_RUNTIME" "$runtime_path" "$CWRU_ROOT" "$hust_root" "$paderborn_root" "$array" "$cpus"
if "$check_only"; then exit 0; fi
command -v sbatch >/dev/null || fail 'sbatch is unavailable. Run this launcher from the cluster login node.'

mkdir -p logs runs/ladder-kd
export KD_OFFLINE_RUN
KD_OFFLINE_RUN=$(mktemp -d "$repo/runs/ladder-kd/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
runner=cwru/cluster/run.slurm

submit() {
    local stage=$1 dataset=$2 submission
    shift 2
    # Use compute-node process limits while Slurm enforces the requested allocation.
    submission=$(sbatch --parsable --export=ALL --propagate=NONE --kill-on-invalid-dep=yes \
        --job-name="kd-${stage}-${dataset}" --output="logs/%x-%j.out" "$@" "$runner" "$stage") || return
    submission=${submission%%;*}
    [[ "$submission" =~ ^[0-9]+$ ]] || fail "Unexpected Slurm job ID for $dataset/$stage: $submission"
    printf 'Submitted %s/%s as %s\n' "$dataset" "$stage" "$submission" >&2
    printf '%s\n' "$submission"
}

join_ids() { local IFS=:; printf '%s' "$*"; }

datasets=(cwru hust paderborn)
declare -a selection_jobs=() evaluation_jobs=()
export PILOT_DATASET EXTRA_ROOT
set_dataset() {
    PILOT_DATASET=$1
    case "$1" in
        hust) EXTRA_ROOT=$hust_root ;;
        paderborn) EXTRA_ROOT=$paderborn_root ;;
        cwru) EXTRA_ROOT='' ;;
    esac
}

for dataset in "${datasets[@]}"; do
    set_dataset "$dataset"
    prep=$(submit prepare "$dataset" --cpus-per-task="$cpus")
    tune=$(submit tune "$dataset" --cpus-per-task="$cpus" --array="$array" --dependency="afterok:$prep")
    selection=$(submit select "$dataset" --cpus-per-task=1 --dependency="afterok:$tune")
    selection_jobs+=("$selection")
done

# Freeze every dataset's selections before the first final evaluation job can start.
selection_dependency=$(join_ids "${selection_jobs[@]}")
for dataset in "${datasets[@]}"; do
    set_dataset "$dataset"
    evaluation=$(submit evaluate "$dataset" --cpus-per-task="$cpus" --array="$array" \
        --dependency="afterok:$selection_dependency")
    evaluation_jobs+=("$evaluation")
done

set_dataset cwru
report=$(submit report all --cpus-per-task=1 --dependency="afterany:$(join_ids "${evaluation_jobs[@]}")")
printf 'Run directory %s\nReport job %s\n' "$KD_OFFLINE_RUN" "$report"
