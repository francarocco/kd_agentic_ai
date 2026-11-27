"""Scarica HUST (Hanoi) e Paderborn (KAt) dalle fonti ufficiali. Solo libreria standard.

Uso: python3 download.py hust <dest>        # 99 .mat da Mendeley Data, sha256 verificato
     python3 download.py paderborn <dest>   # 32 archivi .rar dal server KAt (indice ufficiale verificato; trasferimento su Slurm)
Scrive i file in <dest> e SHA256SUMS. I file gia' presenti e integri si saltano.
"""
import hashlib, http.client, json, os, sys, time, urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0"}
# HUST Hanoi, DOI 10.17632/cbv7jyx4p9.3 (CC BY 4.0). La cartella e' quella dei .mat nella versione 3.
HUST_LIST = ("https://data.mendeley.com/public-api/datasets/cbv7jyx4p9/files"
             "?folder_id=72793f17-cac2-4cc6-ac18-2b047e0d45f8&version=3")
# Paderborn (CC BY-NC 4.0): un archivio per cuscinetto. Nomi <cuscinetto>.rar verificati nell’indice ufficiale il 26 novembre 2026.
KAT_BASE = "https://groups.uni-paderborn.de/kat/BearingDataCenter/"
KAT_BEARINGS = ("K001 K002 K003 K004 K005 K006 "
                "KA01 KA03 KA05 KA06 KA07 KA08 KA09 KI01 KI03 KI05 KI07 KI08 "
                "KA04 KA15 KA16 KA22 KA30 KI04 KI14 KI16 KI17 KI18 KI21 KB23 KB24 KB27").split()


def get(url):
    for attempt in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300).read()
        except Exception as e:
            print(f"retry {attempt + 1} {url}: {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


CHUNK_BYTES = 1 << 20


def download_file(url, out, want=None, attempts=8):
    """Stream bounded writes; retry network/filesystem failures before publication."""
    partial = out.with_name(out.name + '.part')
    for attempt in range(attempts):
        try:
            digest, prefix, count = hashlib.sha256(), b'', 0
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as response:
                length = response.headers.get('Content-Length')
                with partial.open('wb') as handle:
                    while True:
                        block = response.read(CHUNK_BYTES)
                        if not block:
                            break
                        handle.write(block)
                        digest.update(block)
                        prefix += block[:max(0, 4 - len(prefix))]
                        count += len(block)
            if length is not None and count != int(length):
                raise IOError(f'Incomplete transfer: {count}/{length} bytes')
            if want and digest.hexdigest() != want:
                raise ValueError(f'{out.name}: sha256 {digest.hexdigest()} differs from {want}')
            if not want and prefix != b'Rar!':
                raise ValueError(f'{out.name}: response is not a RAR archive')
            os.replace(partial, out)
            return
        except (OSError, http.client.IncompleteRead) as exc:
            print(f'retry {attempt + 1}/{attempts} {url}: {exc}; completed files retained', flush=True)
            if attempt + 1 == attempts:
                raise RuntimeError(f'Download/write failed: {url}; partial retained at {partial}') from exc
            time.sleep(min(30, 5 * (attempt + 1)))


def fetch(items, dest):
    """items: (nome, url, sha256 atteso o None). Scrive anche SHA256SUMS."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    sums = []
    for name, url, want in items:
        out = dest / name
        if not out.exists() or (want and sha256(out) != want):
            download_file(url, out, want)
            time.sleep(0.3)
        sums.append(f"{sha256(out)}  {name}\n")
        print(name, out.stat().st_size, flush=True)
    (dest / "SHA256SUMS").write_text("".join(sums))
    print(f"{len(sums)} file, {sum((dest / n).stat().st_size for n, _, _ in items) / 1e6:.0f} MB")


if __name__ == "__main__":
    which, dest = sys.argv[1:3]
    if which == "hust":
        files = [f for f in json.loads(get(HUST_LIST)) if f["filename"].endswith(".mat")]
        assert len(files) == 99, len(files)
        fetch([(f["filename"], f["content_details"]["download_url"], f["content_details"]["sha256_hash"])
               for f in sorted(files, key=lambda f: f["filename"])], dest)
    elif which == "paderborn":
        fetch([(f"{b}.rar", f"{KAT_BASE}{b}.rar", None) for b in KAT_BEARINGS], dest)
    else:
        sys.exit(__doc__)
