# Industrial data readers

CWRU uses `../cwru_download.py`. HUST and Paderborn use the original readers and dataset-specific TOML configuration in this directory. Data preparation is invoked by `../prepare_data.py` through Slurm, with `PILOT_DATASET=cwru|hust|paderborn` and the relevant `CWRU_ROOT` / `EXTRA_ROOT` path.

HUST: recording-based windows and the original non-overlapping adaptation/test partitions. Paderborn: measurement-based source train/validation/test and independent target adaptation/test measurements, preserving the original bearing/recording exclusions, classes, sample rate and normalization. See `hust.toml` and `paderborn.toml` for exact data settings.

Downloaders verify existing artifacts where supported. Official Paderborn archives require a 7-Zip executable (`7zz` or `7z`) inside the runtime. Use only your own authorized data paths; no colleague checkpoint or dataset directory is assumed. Dataset licenses remain those of their providers. See [the campaign instructions](../README.md) for fresh preparation, training and reporting.
