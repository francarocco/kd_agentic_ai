# SA-entropy on CWRU, HUST and Paderborn

Two final methods share the same student-aware Entropy4 rule and source-based student objective. **With/without source refers only to teacher adaptation.**

| Method | Teacher adaptation | Student supervision |
|---|---|---|
| `sa-entropy-w` | source + target, original supervised adaptation | pooled source + labeled target CE, plus target KD |
| `sa-entropy-wo` | target-only AdaBN and few-shot fine-tuning | the same pooled source + labeled target CE, plus target KD |

`beta = r_t (1-r_s)`, `q = clip(r_t sqrt(P_student/P_teacher), 0, 1)`, with chance-adjusted accuracies on the **same target adaptation labels**. Entropy interpolation, temperature search/bounds/tolerance/fallback and T-squared KD scaling use the original shared rules. Teacher and initial student accuracy are measured in eval mode without gradients or BN updates. Independent test labels never enter selection.

Optional benchmarks: `ce` is the matched pooled no-KD control with identical source-based batches; `gateway_pari` calls the original direct supervised adaptation (separate CE means and fresh target permutation). The latter is methodologically different despite the same 200-update budget.

## Structure

- `pilot.py`: original CWRU preprocessing, disjoint source splits, CNN, supervised/source-KD training, source-free teacher adaptation.
- `extra.py`, `datasets/`: original HUST/Paderborn preprocessing and measurement/recording splits.
- `udtl.py`: original supervised source/target adaptation path.
- `sa_entropy.py`: final phase rules, teacher caching, pooled KD/CE objective, exact student continuation.
- `labelshift.py`: one fresh-checkout campaign entry point.
- `pilot-config.toml`: data/model/rule/campaign configuration; dataset TOML files override the data layer.
- `analyze.py`: one saved-metric report (Markdown/JSON/CSV, optional curves).
- `cluster/`: existing Apptainer definition/build/runtime and one submission wrapper.

There are no intermediate trial-script or archived-checkpoint dependencies. No data, trained weights, results, logs or result tables belong in Git.

## Fresh checkout on the cluster

Clone the `sa-entropy-final` branch of this repository, then work from its root. Existing checkouts can instead use `git fetch origin` followed by `git switch sa-entropy-final` after saving any local changes. No historical experiment files or another user's checkpoints are needed.

Python 3.11+ and the existing PyTorch/NumPy/SciPy runtime are required. Use the existing Apptainer environment; set paths for your own account:

```bash
cd /path/to/kd_agentic_ai
export IOTJ_REPO="$PWD"
export IOTJ_RUNTIME=apptainer
export IOTJ_ROOT="$HOME/iotj"
export IOTJ_IMAGE="$IOTJ_ROOT/images/iotj-0.1.sif"
export CWRU_ROOT="$PWD/data/CWRU_full"
export HUST_ROOT="$PWD/data/HUST"
export PADERBORN_ROOT="$PWD/data/Paderborn"

# Preview; no commands submitted by default.
bash cwru/cluster/submit.sh --preview --stage all
# Download/prepare each dataset, then train, then report.
bash cwru/cluster/submit.sh --submit --stage all
```

For an established Conda runtime instead, export `IOTJ_RUNTIME=conda`, `KD_CONDA_ENV=<your-existing-environment>` and, if needed, `KD_CONDA_SH=/path/to/conda.sh`. The launcher never creates a new environment. The original Apptainer build script retains its resources/default layout and also accepts IOTJ_REPO/IOTJ_ROOT/IOTJ_IMAGE; it refuses to overwrite an image. Build manually before submission if needed. The definition retains the original Python/scientific package versions and adds only the 7-Zip OS package needed for fresh Paderborn extraction. Paderborn RAR extraction requires `7zz` or `7z` in the chosen runtime. Dataset licenses/access terms remain those of the original providers.

When datasets are already prepared, use `--stage train`. Each dataset gets **one training job containing both methods**, using the original CPU process pool; one report follows. `--stage all` additionally schedules one data job per dataset with training dependencies. Existing Slurm partition, memory/time and process/thread settings are preserved.

```bash
# Optional baseline benchmarks, in the same dataset jobs.
bash cwru/cluster/submit.sh --submit --stage train --baselines
# Exact student continuation / expanded seed coverage.
bash cwru/cluster/submit.sh --submit --stage train --resume --seeds 0 1 2 3 4 5 6 7 8 9
# Reporting only; no model evaluation or training.
bash cwru/cluster/submit.sh --submit --stage report
```

Use `--resume` whenever the same campaign already exists, including when adding optional baselines later. The default pilot uses seeds 0/1/2; use explicit `--seeds` for a full campaign. Datasets, CPUs and total update count are configurable. `PILOT_DATASET` is still the per-job dataset selector. `SA_CONFIG` can point to another TOML file; changing scientific configuration/code/data signatures creates a separate campaign.

## Protocol and outputs

Initial teacher: 30 epochs supervised CE. Initial half-width student: 30 epochs original source-validation Entropy4 KD+CE. Both use Adam LR .001, batch 64 and source-validation checkpoint selection. Teacher widths 16/32/64/64, student 8/16/32/32, global average pooling and linear classifier. Source train/validation/test partitions and normalization match the original data loaders.

The campaign covers all matched operating-condition transitions, fractions 55%/85%, processes `costante`/`graduale`/`periodico`, and their original phases. Target pools and labeled indices are drawn once per source/seed/condition/phase, shared by methods, saved and validated on reuse. Every student starts from S0. Both students use `[target pool minibatch, all labeled target, 64 sampled source]`, original reshuffling at pass boundaries, the final partial minibatch and Adam LR .001. No previous adapted student's weights carry into a fresh phase.

One trajectory reaches **200 TOTAL optimizer updates**, with evaluations at the original 30-pool-pass endpoint and 100/150/200. Student weights/BN, optimizer, global/sampling RNG, permutation/cursor, cached teacher/logits and fixed beta/T are checkpointed. Resume uses the latest valid state and preserves older checkpoints/results. Teacher adaptation restarts only when its complete cache was never published. The original `gateway_pari` function exposes only a completed final model: interrupted baseline phases restart from S0 and have only the final 200-update evaluation.

Outputs are Git-ignored:

- `runs/<dataset>/sa-<scientific-hash>/manifest.json`
- `cache/`: source models, phase data/indices, adapted teachers/selections.
- `methods/<method>/<case>/`: checkpoints and immutable metric JSON.
- `runs/reports/sa-entropy-<timestamp>/report.md`, `report.json`, `metrics.csv`, `paired.csv`, `coverage.csv`.
- `logs/`: unique Slurm stdout/stderr files.

No historical numbered-experiment cache is read. Those archives remain in the research workspace; this branch defines a fresh reproducible campaign rather than migrating old optimizer states or scores.

Reports use complete matched cells within seed and paired seed intersections, with mean/sample SD and explicit coverage. They show source/target F1, source retention, stream accuracy and teacher/student timing. Teacher replacement includes induced beta/T changes; no automatic final-rule selection or significance claim is made. If multiple scientific campaigns exist for a dataset, choose explicit paths using `analyze.py --campaign-cwru PATH` (similarly HUST/Paderborn); the reporter refuses ambiguous mixing. Default reporting has no plotting dependency; add `--plots` only if Matplotlib exists in the runtime. Multiple campaign selection is available via direct `sbatch --export=ALL,SCRIPT=analyze.py cwru/cluster/run.slurm run ...`.

## Offline KD baselines for the ladder

From the cluster checkout, use the same runtime and dataset paths as your SA-entropy campaign. For Conda, `KD_CONDA_ENV` accepts either an environment name or its absolute path. Set `KD_CONDA_SH` if your cluster uses a different Conda setup script.

```bash
export IOTJ_RUNTIME=conda
export KD_CONDA_ENV=kd_pytorch
bash cwru/cluster/submit_ladder_kd.sh --check
bash cwru/cluster/submit_ladder_kd.sh
```

For Apptainer, set `IOTJ_RUNTIME=apptainer`, `IOTJ_ROOT` and `IOTJ_IMAGE` to your existing setup and run the same two launcher commands. The defaults are `$HOME/iotj` and `$IOTJ_ROOT/images/iotj-0.1.sif`. Set `CWRU_ROOT`, `HUST_ROOT` and `PADERBORN_ROOT` if the datasets live outside the checkout's `data/` directory or `$IOTJ_ROOT/data/`. The launcher expects the existing CWRU manifest and either the prepared HUST and Paderborn caches or their extracted recording directories. The `--check` option verifies local paths and prints settings without submitting jobs. Runtime imports are checked on the allocated compute nodes.

The launcher uses all ladder campaign seeds and schedules preparation, tuning, selection, held-out evaluation and reporting through Slurm dependencies. It uses the compute-node resource limits so a login shell's virtual-memory limit does not affect PyTorch on the nodes. Slurm still enforces the requested allocation. Every submission writes to a fresh `runs/ladder-kd/` directory. Source and teacher checkpoints produced by the campaign are reused when their input identities match.

`vanilla_w`, `vanilla_wo`, `logit_std_w` and `logit_std_wo` change the target KD objective and freeze one `(T, beta)` per dataset, held-out shift group and teacher policy. All four use the same source replay, 5-shot target labels and 200 optimizer updates as the matched SA students. The comparison includes Rung 2 with feature realignment, ladder Entropy4, both SA teacher policies, source JSA, target JSA where defined, and pooled CE on the same batches. Both FP32 and simulated INT8 compressed students are scored using the ladder's folding and calibration.

Vanilla KD follows Hinton et al. (2015) and uses `T ∈ {1, 2, 4, 8}` and `beta ∈ {0.25, 0.50, 0.75}`. Logit Standardization KD uses `T ∈ {0.5, 1, 2}` and `beta ∈ {0.50, 0.90, 0.99, 0.995}`. For the latter, each teacher and student logit vector is centered and divided by its own sample standard deviation over classes plus `1e-7`. KL applies temperature to these standardized logits and retains the `T²` factor. CE uses raw student logits. With the official independent weights `a` on CE and `b` on `T² KL`, `beta = b / (a + b)` yields the same relative weights and divides the full loss by `a + b`. Fixing that normalization preserves the ladder's convex weighting and shared optimizer settings. [Sun et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Sun_Logit_Standardization_in_Knowledge_Distillation_CVPR_2024_paper.pdf) · [Official KD implementation](https://github.com/sunshangquan/logit-standardization-KD/blob/master/mdistiller/distillers/KD.py)

Tuning leaves out entire shift groups in turn, including both directions of a transition and variants sharing a sensing pool. It scores unused windows from development adaptation blocks. Development adaptation and validation exclude recording intervals overlapping any final target test interval. The selector prefers eligible development cases with adaptation intervals disjoint from the held-out group's adaptation intervals. If recordings prevent that separation, the selector records the shared intervals and uses the eligible development cases from other groups. Original source initialization and replay remain part of the ladder protocol. Evaluation uses the original ladder partitions, pools and label draws and starts after all choices have been frozen.

The campaign keeps dataset manifests, frozen selections and validation scores alongside `report/report.md`, `report/report.json`, detailed CSVs and significance heatmaps. Training times are cumulative fit times. Offline KD fitting, teacher preparation and final online student fitting have separate fields. Target JSA reports total updates including its search and the update count for the selected student fit. Comparisons pair identical source, transition, seed, variant and data fingerprints, then average the matched differences by seed for significance testing.
