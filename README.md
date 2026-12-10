# SA-entropy knowledge distillation

Clean industrial-domain campaign for **SA-entropy-w** and **SA-entropy-wo** on CWRU, HUST and Paderborn. The names distinguish teacher adaptation with/without source data; **both students retain historical source supervision**.

Start with [cwru/README.md](cwru/README.md). One configuration, campaign entry point, Slurm submission wrapper and reporting script reproduce the final methods from a fresh checkout. Optional pooled CE and original `gateway_pari` benchmarks are separate from the default methods. No intermediate trial scripts, old experiment caches or published result tables are required.

```bash
# From the cluster login node, after setting your runtime/data paths:
bash cwru/cluster/submit.sh --preview --stage all
bash cwru/cluster/submit.sh --submit --stage all
```

Data preparation, model training and evaluation run through Slurm. Results, logs, datasets and model files are Git-ignored. The default scientific campaign is 200 total student updates; seeds and optional benchmarks are configurable. See the campaign guide for checkpoint restoration, 30-pass/100/150/200 evaluation points and comparison reports.

The [offline KD ladder campaign](cwru/README.md#offline-kd-baselines-for-the-ladder) compares Vanilla KD and Logit Standardization KD against both SA-Entropy4 teacher policies and the existing ladder baselines. Its launcher reuses the same Slurm runner and accepts the Conda or Apptainer setup used for the SA-entropy campaign.

The original standalone CIFAR-10 components remain under `kd_agentic_ai/`, `configs/`, `train_teacher.py`, `distill_student.py` and `scripts/`. Their ImageNet initialization and extracted Entropy4 rules are preserved. They are independent of the industrial pipeline; no federated-learning project is imported.

Dependencies are listed in `requirements.txt`; the industrial code requires Python 3.11+ (TOML support). Reuse your existing Conda/Apptainer runtime and the supplied cluster infrastructure. This repository contains implementation and configuration, not experimental claims.
