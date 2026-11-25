"""Lettore del dataset Paderborn (KAt DataCenter, Lessmeier et al. 2016; CC BY-NC 4.0).

Provato il 22 novembre 2026 sui file veri della copia su Zenodo (record 15845309, 31 cuscinetti: manca
KA08), perche' il server ufficiale dei download rispondeva 503: la struttura dei .mat (struct col nome
del file, campo Y, canale 'vibration_1') e' confermata, nessun file illeggibile.

Una riga per misura, con cuscinetto fisico, classe, origine del danno, regime e percorso: gli split
si fanno per cuscinetto o per regime da chi usa il manifest. Qui non c'e' nessuno split.

Uso: python3 -I cwru/datasets/paderborn.py --check <radice con una cartella per cuscinetto>
"""
import re, sys
from collections import Counter
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

FS = 64000  # Hz, vibrazione (Lessmeier et al. 2016, par. 4.1)
NAME = re.compile(r"N(\d\d)_M(\d\d)_F(\d\d)_(K[AIB]?\d\d\d?)_(\d+)")
# cuscinetto -> origine del danno (Lessmeier et al. 2016, tabelle 4, 5 e 7)
ORIGIN = {b: o for o, names in {
    "healthy": "K001 K002 K003 K004 K005 K006",
    "artificial": "KA01 KA03 KA05 KA06 KA07 KA08 KA09 KI01 KI03 KI05 KI07 KI08",
    "real": "KA04 KA15 KA16 KA22 KA30 KI04 KI14 KI16 KI17 KI18 KI21 KB23 KB24 KB27",
}.items() for b in names.split()}
# KB = danno su entrambi gli anelli: gli autori li escludono dalle tabelle 8 e 10, qui restano marcati
LABEL = {"K0": "N", "KA": "OR", "KI": "IR", "KB": "OR+IR"}


def manifest(root):
    rows = []
    for p in sorted(Path(root).rglob("*.mat")):
        m = NAME.fullmatch(p.stem)
        assert m, f"nome non riconosciuto: {p.name}"
        n, t, f, bearing, k = m.groups()
        rows.append({
            "recording_id": p.stem,
            "bearing_id": bearing,
            "label": LABEL[bearing[:2]],
            "damage_origin": ORIGIN[bearing],
            "condition": p.stem[:11],  # es. N15_M07_F10
            "speed_rpm": 100 * int(n),
            "torque_nm": int(t) / 10,
            "radial_force_n": 100 * int(f),
            "measurement": int(k),
            "path": str(p),
            "fs": FS,
            "n_samples": None,  # nominale 256000; quello vero si sa solo aprendo il file (len(signal(row)))
        })
    return rows


def signal(row):
    """Vibrazione (accelerometro sulla sede del cuscinetto) alla frequenza originale, float32."""
    m = loadmat(row["path"], struct_as_record=False, squeeze_me=True)
    for ch in m[row["recording_id"]].Y:
        if ch.Name == "vibration_1":
            return np.asarray(ch.Data, np.float32).ravel()
    raise KeyError(f"vibration_1 assente in {row['path']}")


def resample(x, fs_in, fs_out):
    """Polifase con anti-aliasing FIR. 64000 -> 12800 e' decimazione intera (1/5); -> 12000 e' 3/16."""
    g = gcd(fs_in, fs_out)
    return resample_poly(x.astype(np.float64), fs_out // g, fs_in // g).astype(np.float32)


def check(root):
    rows = manifest(root)
    for key in ("label", "damage_origin", "condition"):
        print(key, dict(sorted(Counter(r[key] for r in rows).items())))
    bearings = Counter(r["bearing_id"] for r in rows)
    print("cuscinetti", len(bearings), "misure per cuscinetto", set(bearings.values()))
    lengths, bad = Counter(), []
    for r in rows:
        try:
            x = signal(r)
            assert np.isfinite(x).all() and x.std() > 0
            lengths[len(x)] += 1
        except Exception as e:
            bad.append((r["recording_id"], repr(e)))
    print("campioni per misura -> file", dict(sorted(lengths.items())))
    print("file illeggibili", bad)
    # Una copia puo' non avere tutti i 32 cuscinetti (quella su Zenodo 15845309 non ha KA08): i mancanti si
    # dichiarano, il resto deve essere completo.
    missing = sorted(set(ORIGIN) - set(bearings))
    assert set(bearings) <= set(ORIGIN) and set(bearings.values()) == {80}, bearings
    assert len(rows) == 80 * len(bearings), len(rows)
    assert set(Counter((r["bearing_id"], r["condition"]) for r in rows).values()) == {20}
    # atteso un solo file guasto, secondo la scheda dpmhm; se ne esce un altro va guardato
    assert {b for b, _ in bad} <= {"N15_M01_F10_KA08_2"}, bad
    per_origin = {o: len({r["bearing_id"] for r in rows if r["damage_origin"] == o}) for o in sorted(set(ORIGIN.values()))}
    print(f"OK: {len(rows)} misure, {len(bearings)} cuscinetti {per_origin}, 4 regimi; cuscinetti mancanti: {missing or 'nessuno'}")

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--check":
        sys.exit(__doc__)
    check(sys.argv[2])
