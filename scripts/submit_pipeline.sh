#!/bin/bash
# Submit teacher then student with a success dependency and a shared config snapshot.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
if [[ "${1:-}" == --help || "$#" -gt 1 ]]; then
    echo "Usage: bash scripts/submit_pipeline.sh [configs/cifar10_50epochs.yaml]"
    exit 0
fi
CONFIG_SOURCE="${1:-configs/cifar10_50epochs.yaml}"
[[ -f "$CONFIG_SOURCE" ]] || { echo "Missing config: $CONFIG_SOURCE" >&2; exit 1; }
command -v sbatch >/dev/null || { echo 'sbatch is unavailable; run on the Slurm login node.' >&2; exit 1; }
mkdir -p logs/configs
CONFIG_SNAPSHOT="$(mktemp "$PROJECT_DIR/logs/configs/pipeline-XXXXXXXX.yaml")"
cp -- "$CONFIG_SOURCE" "$CONFIG_SNAPSHOT"
TEACHER_REPLY="$(sbatch --parsable --chdir="$PROJECT_DIR" scripts/job_train_teacher.sh "$CONFIG_SNAPSHOT")"
TEACHER_ID="${TEACHER_REPLY%%;*}"
[[ "$TEACHER_ID" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $TEACHER_REPLY" >&2; exit 1; }
printf 'Teacher job: %s\nConfig snapshot: %s\n' "$TEACHER_ID" "$CONFIG_SNAPSHOT"
if ! STUDENT_REPLY="$(sbatch --parsable --chdir="$PROJECT_DIR" --dependency="afterok:$TEACHER_ID" scripts/job_distill_student.sh "$CONFIG_SNAPSHOT")"; then
    echo "Student submission failed. Teacher $TEACHER_ID remains submitted." >&2
    echo "Submit the student using this snapshot and --dependency=afterok:$TEACHER_ID." >&2
    exit 1
fi
STUDENT_ID="${STUDENT_REPLY%%;*}"
[[ "$STUDENT_ID" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch reply: $STUDENT_REPLY" >&2; exit 1; }
printf 'Student job: %s (after teacher succeeds)\n' "$STUDENT_ID"
printf 'Monitor: squeue -j %s,%s\n' "$TEACHER_ID" "$STUDENT_ID"
