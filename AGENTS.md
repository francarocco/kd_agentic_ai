# Project instructions

- The industrial pipeline in `cwru/` exposes only SA-entropy-w/wo and optional CE/gateway_pari baselines. With/without source refers to teacher adaptation; both SA students use source data.
- Preserve the original data preprocessing, disjoint train/validation/test partitions, teacher/student initialization and extracted rules in `kd_agentic_ai/rules.py`.
- Source models use their documented 1D source-training protocol. The independent legacy CIFAR-10 project retains ImageNet-pretrained initialization (`pretrained: true`, `final_student_pretrained: true`).
- Never use independent test labels for teacher selection or distillation hyperparameters.
- Training, data preparation and model evaluation require Slurm. Do not run local training or training-based smoke tests. Non-training unit/static checks are allowed.
- Do not introduce runtime dependencies on research-trial scripts, historical artifacts, or the fl_kd project.
- Do not commit data, runs, logs, weights, generated reports or embedded result tables.
- For training/rule changes, run `KD_NONTRAINING_TESTS=1 python -m unittest discover -s tests -v`; training-dependent tests must remain skipped locally.
