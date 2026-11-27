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
