"""Lettore del dataset HUST di Hanoi (Thuan e Hong, BMC Research Notes 2023; CC BY 4.0).

Una riga per registrazione, con cuscinetto fisico, classe, carico e percorso: gli split si fanno per
cuscinetto o per carico da chi usa il manifest. Qui non c'e' nessuno split.

Uso: python3 -I cwru/datasets/hust.py --check <cartella con i 99 .mat>
"""
import re, sys
from collections import Counter
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat
from scipy.signal import resample_poly

FS = 51200  # Hz, dall'articolo. La variabile `fs` dentro i file e' la frequenza dell'albero, non questa.
NAME = re.compile(r"(N|I|O|B|IO|IB|OB)([4-8])0([024])")  # difetto, modello 620x, carico in centinaia di W


def manifest(root):
    rows = []
    for p in sorted(Path(root).glob("*.mat")):
        m = NAME.fullmatch(p.stem)
        assert m, f"nome non riconosciuto: {p.name}"
        label, model, load = m.group(1), 6200 + int(m.group(2)), 100 * int(m.group(3))
        shape = {name: shape for name, shape, _ in whosmat(str(p))}["data"]
        rows.append({
            "recording_id": p.stem,
            # un solo cuscinetto fisico per coppia modello-difetto: i tre carichi sono lo stesso oggetto
            "bearing_id": f"{model}-{label}",
            "label": label,
            "bearing_model": model,
            "load_w": load,
            "condition": f"{load}W",
            "path": str(p),
            "fs": FS,
            "n_samples": max(shape),
        })
    return rows


def signal(row):
    """Vibrazione (un accelerometro) alla frequenza originale, float32."""
    return loadmat(row["path"], variable_names=["data"])["data"].ravel().astype(np.float32)


def resample(x, fs_in, fs_out):
    """Polifase con anti-aliasing FIR. 51200 -> 12800 e' decimazione intera (1/4); -> 12000 e' 15/64."""
    g = gcd(fs_in, fs_out)
    return resample_poly(x.astype(np.float64), fs_out // g, fs_in // g).astype(np.float32)


def check(root):
    rows = manifest(root)
    for key in ("label", "bearing_model", "condition", "n_samples"):
        print(key, dict(sorted(Counter(r[key] for r in rows).items(), key=str)))
    bearings = Counter(r["bearing_id"] for r in rows)
    print("cuscinetti", len(bearings), "registrazioni per cuscinetto", set(bearings.values()))
    print("file non da 10 s", {r["recording_id"]: r["n_samples"] for r in rows if r["n_samples"] < 512000 or r["n_samples"] > 512001})
    print("variabili per file -> file", dict(Counter(" ".join(sorted(n for n, _, _ in whosmat(r["path"]))) for r in rows)))
    shaft, bad = {}, []
    for r in rows:
        try:
            x = signal(r)
            assert len(x) == r["n_samples"] and np.isfinite(x).all() and x.std() > 0
            shaft.setdefault(r["condition"], []).append(float(loadmat(r["path"], variable_names=["fs"])["fs"].ravel()[0]))
        except Exception as e:
            bad.append((r["recording_id"], repr(e)))
    print("variabile fs (Hz dell'albero) per carico: min, media, max",
          {c: (round(min(v), 2), round(sum(v) / len(v), 2), round(max(v), 2)) for c, v in shaft.items()})
    print("file illeggibili", bad)
    x = signal(rows[0])
    print("ricampionamento", rows[0]["recording_id"], len(x), "->", len(resample(x, FS, 12800)), "a 12800,",
          len(resample(x, FS, 12000)), "a 12000")
    assert len(rows) == 99, len(rows)
    assert Counter(r["label"] for r in rows) == dict(N=15, I=15, O=15, IO=15, OB=15, B=12, IB=12)
    assert len(bearings) == 33 and set(bearings.values()) == {3}
    assert not bad
    print("OK: 99 registrazioni, 33 cuscinetti, 3 carichi")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--check":
        sys.exit(__doc__)
    check(sys.argv[2])
