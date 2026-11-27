"""Slurm-only data setup using the repository's existing downloaders/readers.

PILOT_DATASET=cwru|hust|paderborn; commands: download, prepare, check.
Paderborn uses all 32 official RAR archives and the 7-Zip reader.
All datasets and caches can be created independently in this account.
"""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys


def main(command):
    if not os.environ.get('SLURM_JOB_ID'):
        raise SystemExit('Run data setup through Slurm')
    here = Path(__file__).resolve().parent
    repo = here.parent
    dataset = os.environ.get('PILOT_DATASET', 'cwru')
    if dataset not in ('cwru', 'hust', 'paderborn'):
        raise SystemExit('PILOT_DATASET must be cwru, hust or paderborn')
    root = Path(os.environ.get('CWRU_ROOT', repo / 'data/CWRU_full') if dataset == 'cwru'
                else os.environ.get('EXTRA_ROOT', repo / 'data' / ('HUST' if dataset == 'hust' else 'Paderborn')))

    def run(script, *args):
        subprocess.run([sys.executable, str(here / script), *map(str, args)], check=True)

    if command == 'download':
        if dataset == 'paderborn':
            from datasets.paderborn_setup import setup
            setup(root)
            return 0
        if dataset == 'cwru':
            run('cwru_download.py', root)
        else:
            run('datasets/download.py', dataset, root)
        return 0
    if command not in ('prepare', 'check'):
        raise SystemExit('Use download|prepare|check')
    if dataset == 'cwru':
        manifest = root / 'manifest.csv'
        with manifest.open() as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise RuntimeError(f'Empty CWRU manifest: {manifest}')
        for row in rows:
            path = root / row['path']
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise RuntimeError(f'CWRU checksum mismatch: {path}')
        print('CWRU manifest and checksums OK:', len(rows), 'files; preprocessing occurs in the original data loader', flush=True)
    else:
        import extra
        cache, metadata = extra.CACHE, extra.CACHE.with_suffix('.json')
        if cache.exists() and metadata.exists():
            print('Reusing existing prepared cache:', cache, flush=True)
            import json
            import numpy as np
            records = json.loads(metadata.read_text())
            with np.load(cache) as data:
                if not records or not all(r['recording_id'] in data.files for r in records):
                    raise RuntimeError(f'Incomplete prepared cache: {cache}')
            return 0
        if cache.exists() or metadata.exists():
            raise FileExistsError(f'Partial cache: {cache}; inspect it before choosing a new writable data/cache location')
        if command == 'check':
            raise FileNotFoundError(f'Prepared cache missing: {cache}; submit prepare first')
        if dataset == 'paderborn':
            from datasets.paderborn_setup import validate_layout
            from datasets.download import KAT_BEARINGS
            validate_layout(root, KAT_BEARINGS)
        run(f'datasets/{dataset}.py', '--check', root)
        cache.parent.mkdir(parents=True, exist_ok=True)
        extra.prepare()
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
