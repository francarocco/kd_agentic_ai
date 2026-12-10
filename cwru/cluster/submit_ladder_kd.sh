#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$repo"
export IOTJ_REPO="$repo"
export IOTJ_ROOT="${IOTJ_ROOT:-$HOME/iotj}"
export IOTJ_RUNTIME="${IOTJ_RUNTIME:-apptainer}"
export SCRIPT=ladder_kd.py

dataset_root() {
    if [[ -d "$repo/data/$1" ]]; then printf '%s\n' "$repo/data/$1";
    else printf '%s\n' "$IOTJ_ROOT/data/$1"; fi
}
export CWRU_ROOT="${CWRU_ROOT:-$(dataset_root CWRU_full)}"
hust_root="${HUST_ROOT:-$(dataset_root HUST)}"
paderborn_root="${PADERBORN_ROOT:-$(dataset_root Paderborn)}"

seed_count=$(awk '$1 == "seeds_campaign" && $2 == "=" {print $3; exit}' cwru/ladder-config.toml)
[[ "$seed_count" =~ ^[1-9][0-9]*$ ]]
cpus="${KD_LADDER_CPUS:-8}"
array_limit="${KD_LADDER_ARRAY_LIMIT:-2}"
array="0-$((seed_count - 1))%$array_limit"

mkdir -p logs runs/ladder-kd
export KD_OFFLINE_RUN
KD_OFFLINE_RUN=$(mktemp -d "$repo/runs/ladder-kd/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
runner=cwru/cluster/run.slurm

submit() {
    local stage=$1 dataset=$2 submission
    shift 2
    submission=$(sbatch --parsable --export=ALL --kill-on-invalid-dep=yes \
        --job-name="kd-${stage}-${dataset}" --output="logs/%x-%j.out" "$@" "$runner" "$stage")
    printf '%s\n' "${submission%%;*}"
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
    selection_jobs+=("$(submit select "$dataset" --cpus-per-task=1 --dependency="afterok:$tune")")
done

# Freeze every dataset's selections before the first final evaluation job can start.
selection_dependency=$(join_ids "${selection_jobs[@]}")
for dataset in "${datasets[@]}"; do
    set_dataset "$dataset"
    evaluation_jobs+=("$(submit evaluate "$dataset" --cpus-per-task="$cpus" --array="$array" \
        --dependency="afterok:$selection_dependency")")
done

set_dataset cwru
report=$(submit report all --cpus-per-task=1 --dependency="afterany:$(join_ids "${evaluation_jobs[@]}")")
printf 'Run directory %s\nReport job %s\n' "$KD_OFFLINE_RUN" "$report"
