# kd_agentic_ai

Standalone knowledge distillation on CIFAR-10: train an EfficientNet-B3 teacher,
then distill it into an EfficientNet-B0 student using the **exact entropy4
second-stage rules**. Both models start from torchvision ImageNet weights by
default, with new 10-class heads. The teacher is fine-tuned on CIFAR-10 before
student training. There are no clients, federated rounds, or runtime dependencies
on `fl_kd`. The name does not imply an LLM agent; this version uses deterministic
rules.

## Setup

Use Python 3.10 or newer and a compatible PyTorch/torchvision pair. For GPU use,
install the PyTorch build appropriate for your CUDA environment first.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run from a fresh checkout

From the repository root:

```bash
python train_teacher.py --config configs/cifar10.yaml --download
python distill_student.py --config configs/cifar10.yaml
```

The first command downloads CIFAR-10 into `data/` when necessary and loads
ImageNet weights through the standard torchvision cache. Student initialization
also downloads its own ImageNet weights if uncached. Internet access is needed
for those first downloads. No pre-existing models or checkpoints are required.
The commands run sequentially; distillation needs the teacher command to finish.

To run on CPU, append `--device cpu` to each command. If CUDA is unavailable,
the default device automatically falls back to CPU. Full EfficientNet training
at 224 pixels is intended for a GPU. Run `--help` for script options.

## Slurm: 50 teacher epochs followed by 50 student epochs

From the repository root on the cluster login node:

```bash
bash scripts/submit_pipeline.sh
```

This submits two GPU jobs with `sbatch`. The student has an
`afterok:<teacher_job_id>` dependency, so it starts only after successful teacher
completion. Both jobs use one persisted config snapshot under `logs/configs/`,
so editing your original YAML after submission cannot change either queued run.
The default is `configs/cifar10_50epochs.yaml`: 50 teacher epochs, 50 student
epochs, pretrained initialization, and output directory
`runs/cifar10_b3_b0_50epochs`. It uses the best validation teacher checkpoint.
You can pass another YAML as the submission script's sole argument.

Job defaults match the earlier cluster setup: partition `ingnormal`, one GPU,
64 GB RAM, 4 CPUs, time limit `8-23:59:59`, and conda environment `kd_pytorch`
activated through `/home/SOFTWARE/miniforge3/etc/profile.d/conda.sh`.
Edit the `#SBATCH` directives in the two job scripts to change resources.
Override the environment with exported `KD_CONDA_SH` and `KD_CONDA_ENV` if needed.
GPU availability is checked before training. Logs go into `logs/teacher-<id>.out`
and `logs/student-<id>.out`, with corresponding `.err` files.

The teacher job downloads CIFAR-10 if missing. Each model's ImageNet weights
also require first-time download; the jobs share `data/torch_cache` as their
Torch cache. If compute nodes cannot access the internet, prepare CIFAR-10 and
both weight files in those locations before submitting.

To submit the stages manually instead:

```bash
mkdir -p logs
sbatch scripts/job_train_teacher.sh configs/cifar10_50epochs.yaml
# Once that teacher job has finished successfully:
sbatch scripts/job_distill_student.sh configs/cifar10_50epochs.yaml
```

The helper prints job IDs and an `squeue` command. If teacher training fails,
the dependent student cannot start; inspect the teacher logs and cancel the
pending student with `scancel <student_job_id>` before retrying. Stage outputs
are protected against overwriting, so use a fresh output directory for another
experiment. The scripts submit jobs only when you execute them.

## Configuration and outputs

`configs/cifar10.yaml` controls architecture, epochs, learning rates, image size,
seed, paths, and entropy rules. Defaults: B3 → B0, 20 teacher epochs, 20 student
epochs, Adam at 0.001, batch size 64, and a stratified 90%/10% train/validation
split (45,000/5,000 images). These are starting settings, not tuned results.
Paths in the config are relative to the repository root; absolute paths work too.

Both stages use the same persisted `runs/cifar10_b3_b0/split.json`. The student
checks its SHA-256 against the teacher checkpoint, plus architecture and
preprocessing compatibility. Validation selects each stage's best epoch by
accuracy, breaking ties with lower cross-entropy loss. The official 10,000-image
test set is evaluated only after loading that stage's best checkpoint.

Outputs under `runs/cifar10_b3_b0/`:

- `teacher_best.pt`, `teacher_history.json`, `teacher_results.json`
- `student_best.pt`, `student_history.json`, `student_results.json`
- `kd_selection.json`: selected beta, temperature, entropy diagnostics, reliability,
  and parameter counts
- `split.json`: training and validation indices and split metadata

Checkpoints contain the model state, resolved config, split hash, epoch, and
validation metrics. Student outputs additionally record the teacher checkpoint's
path and SHA-256. Results JSON includes final test accuracy and loss. No epoch
resume is implemented. Existing stage outputs cause an error to prevent accidental
overwriting. For a new experiment, choose a new `output_dir` and train the teacher
there first. Interrupted experiments require a fresh output directory or manual
archiving of their stage outputs. Do not run two jobs against the same output directory.

For a compatible teacher stored elsewhere, use
`python distill_student.py --teacher-checkpoint /path/to/teacher_best.pt`;
the configured output directory must still contain the identical saved split.

## Preserved entropy4 rules

Let `a` be teacher validation accuracy and `rho = student_params / teacher_params`:

```text
r = clip((a - 0.1) / 0.9, 0, 1)
beta = 0.5 * clip(r / 0.75, 0, 1)
q = clip(r * sqrt(rho), 0, 1)
H_target = H(T_min) + q * (H(T_cap) - H(T_min))
loss = (1 - beta) * CE(student, labels)
       + beta * T² * KL(softmax(teacher/T) || softmax(student/T))
```

`H` is mean class entropy normalized by `log(10)`. Binary search selects `T`
within `[1, 10]` by default, with entropy tolerance 0.001 and 30 iterations.
When the entropy span is below 0.01, the source rule instead interpolates
`T = T_min + q * (T_cap - T_min)`. Both beta and temperature are selected
**once before student training** and remain fixed. All validation logits are
used, matching the source's final stage; its `entropy_num_samples` setting is
not a final-stage sampling limit.

Teacher accuracy at or above 77.5% saturates beta at 0.5 under the default rule.
Capacity uses all model parameters, including those frozen for teacher inference.
Teacher parameters and BatchNorm statistics remain frozen during distillation.
The student must have fewer parameters than the teacher.

Preprocessing preserves the source implementation: resize to 224 × 224 and
normalize with CIFAR-10 mean/std, without random augmentation. Both stages use
this same transform. This intentionally preserves source behavior rather than
switching to the ImageNet weight transforms. Rule formulas, search behavior, and
low-sensitivity fallback are preserved; the centralized teacher preparation and
global stratified split replace the original FL preparation and client splits.

## Checks

```bash
python -m unittest discover -s tests -v
```

Tests use synthetic data and tiny networks to exercise both training stages,
checkpoint round trips, teacher freezing, split integrity, and entropy boundaries
without downloading data or weights. Full CIFAR-10 training is a separate run.

The rules and loss were extracted from `code/fl_kd_rule_based_entropy4.py` and
`code/train_utils.py` in the original `fl_kd` project. The extracted code lives
inside this repository and requires no access to that project.
