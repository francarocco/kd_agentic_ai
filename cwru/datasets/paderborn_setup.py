"""Independent official Paderborn setup; run only through cwru/prepare_data.py.

Uses the existing official downloader and the 7-Zip RAR reader.
No third-party dataset mirror, colleague files, extra Python packages or container. Requires a 7zz/7z executable.
Only the expected 80 MATLAB measurements per bearing are extracted.
"""
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile

EXPECTED = re.compile(r'N\d\d_M\d\d_F\d\d_(K[AIB]?\d\d\d?)_\d+\.mat')


class Archive:
    def __init__(self):
        self.binary = shutil.which('7zz') or shutil.which('7z')
        if not self.binary:
            raise RuntimeError('Paderborn requires 7-Zip: activate kd_pytorch and run '
                               'conda install --freeze-installed conda-forge::7zip. '
                               'System libarchive cannot decode the RAR filters in these archives.')

    def extract_measurements(self, archive, destination, bearing):
        if any(destination.iterdir()):
            raise FileExistsError(f'Extraction destination is not empty: {destination}')
        # The e command flattens paths, and the wildcard limits extraction to
        # measurements. The private staging directory is published only after
        # validation; the original archive is always retained.
        subprocess.run([self.binary, 'e', '-y', '-aos', '-bd', '-bsp0',
                        f"-mmt={max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))}",
                        f'-o{destination}', str(archive), '*.mat', '-r'], check=True)
        files = list(destination.iterdir())
        for path in files:
            match = EXPECTED.fullmatch(path.name)
            if not match or match.group(1) != bearing or path.is_symlink() or not path.is_file():
                raise ValueError(f'Unexpected measurement: {path.name}')
        return len(files)


def validate_layout(root, bearings):
    for bearing in bearings:
        files = list((root / bearing).glob('*.mat'))
        if len(files) != 80 or any(not EXPECTED.fullmatch(p.name) or EXPECTED.fullmatch(p.name).group(1) != bearing for p in files):
            raise RuntimeError(f'{root / bearing}: expected 80 measurements; found {len(files)}')


def setup(root):
    from datasets.download import KAT_BASE, KAT_BEARINGS, fetch
    from sa_entropy import lock
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with lock(root / '.setup.lock'):
        reader = Archive()  # fail before downloading if 7-Zip is absent
        archives = root / 'archives'
        for bearing in KAT_BEARINGS:
            target = root / bearing
            if target.exists():
                validate_layout(root, [bearing])
                print('Reusing own completed bearing:', bearing, flush=True)
                continue
            # The university's index lists every one of these 32 RAR archives.
            fetch([(f'{bearing}.rar', f'{KAT_BASE}{bearing}.rar', None)], archives)
            # Keep staging outside the data root so interrupted .mat files cannot
            # enter the original recursive dataset reader.
            staging = Path(tempfile.mkdtemp(prefix=f'.paderborn_{bearing}_', dir=root.parent))
            try:
                count = reader.extract_measurements(archives / f'{bearing}.rar', staging, bearing)
                if count != 80:
                    raise RuntimeError(f'{bearing}: expected 80 measurements; archive contained {count}')
                staging.rename(target)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
            print('Extracted', bearing, count, 'measurements', flush=True)
        validate_layout(root, KAT_BEARINGS)
        # Existing downloader writes per-call checksums; publish a complete list.
        from datasets.download import sha256
        checksums = ''.join(f'{sha256(archives / (b + ".rar"))}  {b}.rar\n'
                            for b in KAT_BEARINGS if (archives / (b + '.rar')).exists())
        (archives / 'SHA256SUMS').write_text(checksums)
        print('Paderborn complete: 32 bearings, 2560 MATLAB measurements', flush=True)
