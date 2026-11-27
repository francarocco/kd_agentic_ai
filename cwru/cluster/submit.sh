#!/usr/bin/env bash
# Manual Slurm submission; preview unless --submit is explicitly provided.
set -euo pipefail
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
mode=preview;stage=train;resume=();baselines=();plots=();cpus=32;steps=200
datasets=(cwru hust paderborn);seeds=()
while (($#));do
 case "$1" in
  --submit) mode=submit;shift ;;
  --preview) mode=preview;shift ;;
  --stage) stage=${2:?Missing stage};shift 2 ;;
  --resume) resume=(--resume);shift ;;
  --baselines) baselines=(--baselines);shift ;;
  --plots) plots=(--plots);shift ;;
  --cpus) cpus=${2:?Missing CPUs};shift 2 ;;
  --steps) steps=${2:?Missing total steps};shift 2 ;;
  --datasets|--seeds)
   option=$1;shift;values=()
   while (($#)) && [[ $1 != --* ]];do values+=("$1");shift;done
   ((${#values[@]})) || { echo 'Missing option values' >&2;exit 2; }
   if [[ $option == --datasets ]];then datasets=("${values[@]}");else seeds=(--seeds "${values[@]}");fi ;;
  *) echo 'Options: --submit|--preview --stage data|train|all|report --resume --baselines --plots --datasets cwru hust paderborn --seeds 0 1 2 --cpus 32 --steps 200' >&2;exit 2 ;;
 esac
done
case "$stage" in data|train|all|report) ;; *) echo 'Invalid stage' >&2;exit 2 ;; esac
for dataset in "${datasets[@]}";do case "$dataset" in cwru|hust|paderborn) ;; *) echo 'Invalid dataset' >&2;exit 2 ;; esac;done
[[ $cpus =~ ^[1-9][0-9]*$ && $steps =~ ^[1-9][0-9]*$ ]] && ((steps>=200)) || { echo 'Invalid CPUs/total steps' >&2;exit 2; }
export IOTJ_REPO="$REPO" IOTJ_RUNTIME=${IOTJ_RUNTIME:-apptainer}
export CWRU_ROOT=${CWRU_ROOT:-$REPO/data/CWRU_full}
unset EXTRA_ROOT UDTL_DIR LS_EXPERIMENT LS_SOURCES
cd "$REPO"
if [[ $mode == submit ]];then mkdir -p logs;fi
submit(){
 printf '%q ' "$@" >&2;printf '\n' >&2
 if [[ $mode == submit ]];then
  local reply
  reply=$("$@");reply=${reply%%;*}
  [[ $reply =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $reply" >&2;exit 1; }
  printf '%s' "$reply"
 else printf '%s' JOB_ID
 fi
}
train_ids=()
for dataset in "${datasets[@]}";do
 export_args="ALL,PILOT_DATASET=$dataset"
 case "$dataset" in
  hust) export_args+=",EXTRA_ROOT=${HUST_ROOT:-$REPO/data/HUST}" ;;
  paderborn) export_args+=",EXTRA_ROOT=${PADERBORN_ROOT:-$REPO/data/Paderborn}" ;;
 esac
 dependency=()
 if [[ $stage == data || $stage == all ]];then
  data_job=$(submit sbatch --parsable --open-mode=append "--job-name=${dataset}_data" "--cpus-per-task=$cpus" \
   --output=logs/%x_%j.out --error=logs/%x_%j.err "--export=$export_args,SCRIPT=prepare_data.py" cwru/cluster/run.slurm download prepare check)
  dependency=("--dependency=afterok:$data_job")
 fi
 if [[ $stage == train || $stage == all ]];then
  train_job=$(submit sbatch --parsable --open-mode=append "--job-name=${dataset}_sa_entropy" "--cpus-per-task=$cpus" \
   --output=logs/%x_%j.out --error=logs/%x_%j.err "--export=$export_args,SCRIPT=labelshift.py" "${dependency[@]}" \
   cwru/cluster/run.slurm run "${seeds[@]}" --steps "$steps" "${baselines[@]}" "${resume[@]}")
  train_ids+=("$train_job")
 fi
done
if [[ $stage != data ]];then
 dependency=()
 if ((${#train_ids[@]}));then ids=$(IFS=:;echo "${train_ids[*]}");dependency=("--dependency=afterany:$ids");fi
 report_job=$(submit sbatch --parsable --open-mode=append --job-name=sa_entropy_report --cpus-per-task=1 \
  --output=logs/%x_%j.out --error=logs/%x_%j.err --export=ALL,SCRIPT=analyze.py "${dependency[@]}" \
  cwru/cluster/run.slurm run --datasets "${datasets[@]}" "${seeds[@]}" "${plots[@]}")
 if [[ $mode == submit ]];then echo "Report job: $report_job" >&2;fi
fi
