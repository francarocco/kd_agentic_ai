# Project instructions

- The industrial campaign in `cwru/labelshift.py` exposes SA-entropy-w/wo and optional CE/gateway_pari baselines. The separate ladder campaign supports offline-tuned Vanilla KD and Logit Standardization KD. With/without source refers to teacher adaptation; all matched KD students use source data.
- Preserve the original data preprocessing, disjoint train/validation/test partitions, teacher/student initialization and extracted rules in `kd_agentic_ai/rules.py`.
- Source models use their documented 1D source-training protocol. The independent legacy CIFAR-10 project retains ImageNet-pretrained initialization (`pretrained: true`, `final_student_pretrained: true`).
- Never use independent test labels for teacher selection or distillation hyperparameters.
- Training, data preparation and model evaluation require Slurm. Do not run local training or training-based smoke tests. Non-training unit/static checks are allowed.
- Do not introduce runtime dependencies on research-trial scripts, historical artifacts, or the fl_kd project.
- Do not commit data, runs, logs, weights, generated reports or embedded result tables.
- For training/rule changes, run `KD_NONTRAINING_TESTS=1 python -m unittest discover -s tests -v`; training-dependent tests must remain skipped locally.

## Local development and cluster workflow

- Develop in this local Windows checkout on the `sa-entropy-final` branch. Preserve existing local changes and results. Keep datasets, checkpoints, and other large files on the cluster.
- The user manages synchronization through GitHub and personally runs pushes, fetches, and updates to the cluster checkout. When a change needs synchronization, provide the commands and specify where to run each one.
- The user connects from their Windows terminal with `ssh hpc_scope`. The cluster checkout is `~/kd_agentic_ai`. When asked to check jobs, logs, or results, provide read-only commands for the cluster and wait for the user to paste the output.
- When asked to prepare an experiment, respond only with the Bash/Slurm command for the user to run on the cluster. Reuse existing scripts, configurations, and environments.
- Leave all experiment and training execution to the user. Never run `sbatch`, `srun`, or `scancel`, directly or through wrappers, or start experiments or training locally.
