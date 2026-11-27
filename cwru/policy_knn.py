"""Policy per somiglianza (prova): sceglie il gradino guardando i casi piu' simili gia' visti.

Per una riga (variante, coppia, seed) i proxy senza etichette calcolati sulle 64 finestre del nodo
vengono confrontati con quelli di righe di calibrazione; per ogni stato candidato si media
l'accuratezza di validazione dei k vicini e si tiene lo stato meno costoso entro 1 punto dal migliore
(stessa regola dell'oracolo sulla validazione, ma senza guardare la riga in esame).
Calibrazione: le altre coppie dello stesso dataset (esclusa quella in esame) oppure gli altri dataset.

Uso: python3 cwru/policy_knn.py nome=cartella [nome=cartella ...]
"""
import json, sys
from pathlib import Path

import numpy as np

K, X, NN, TOL = 5, "conv", 25, 0.01
PX = ["px_d_feat", "px_d_conv", "px_d_conv0", "px_shift_d_cov", "px_shift_d_pred", "px_shift_entropy",
      f"px_r1_recal_{X}_d_cov", f"px_r1_recal_{X}_d_pred", f"px_r1_recal_{X}_entropy"]
CAND = [("shift", 0), (f"r1_recal_{X}", 1), (f"r2K{K}_none", 2), (f"r2K{K}_{X}", 2), (f"r3saK{K}", 3)]

data = {}
for a in sys.argv[1:]:
    name, d = a.split("=")
    data[name] = [r for p in sorted(Path(d).glob("rows_*.json")) for r in json.loads(p.read_text())]


def arr(rows):
    return (np.log1p(np.array([[r[k] for k in PX] for r in rows])),
            np.array([[r[f"{n}_vacc"] for n, _ in CAND] for r in rows]),
            np.array([[r[f"{n}_acc"] for n, _ in CAND] for r in rows]))


def decide(ftr, vtr, fte):
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-9
    a, b = (ftr - mu) / sd, (fte - mu) / sd
    out = np.empty(len(b), int)
    for i in range(0, len(b), 512):
        d = ((b[i:i + 512, None] - a[None]) ** 2).sum(2)
        est = vtr[np.argpartition(d, NN, 1)[:, :NN]].mean(1)
        out[i:i + 512] = (est >= est.max(1, keepdims=True) - TOL).argmax(1)  # primo = meno costoso
    return out


def report(label, acc, cost):
    print(f"| {label} | {100 * np.mean(acc):.1f} | {np.mean(cost):.2f} |")


G = np.array([g for _, g in CAND])
for name, rows in data.items():
    f, v, t = arr(rows)
    pairs = np.array([r["pair"] for r in rows])
    lopo = np.empty(len(rows), int)
    for p in np.unique(pairs):
        lopo[pairs == p] = decide(f[pairs != p], v[pairs != p], f[pairs == p])
    others = [r for n, rs in data.items() if n != name for r in rs]
    print(f"\n### {name}: {len(rows)} righe, K = {K}, nodi senza NPU\n\n| Regola | Accuratezza | Gradino pagato |\n|---|---|---|")
    report("per somiglianza, calibrata sulle altre coppie", t[np.arange(len(rows)), lopo], G[lopo])
    if others and len({len(r) for r in others[:1]}):
        fo, vo, _ = arr(others)
        lodo = decide(fo, vo, f)
        report("per somiglianza, calibrata sugli altri dataset", t[np.arange(len(rows)), lodo], G[lodo])
    orc = (v >= v.max(1, keepdims=True) - TOL).argmax(1)
    report("oracolo sulla validazione", t[np.arange(len(rows)), orc], G[orc])
    for j, lab in ((1, "sempre gradino 1"), (3, "sempre gradino 2"), (4, "sempre gradino 3")):
        report(lab, t[:, j], G[[j] * len(rows)])
    print("\n| Coppia | Accuratezza | Gradino pagato | Oracolo | Gradino dell'oracolo |\n|---|---|---|---|---|")
    for p in np.unique(pairs):
        m = pairs == p
        i = np.arange(len(rows))[m]
        print(f"| {p} | {100 * t[i, lopo[m]].mean():.1f} | {G[lopo[m]].mean():.2f} | {100 * t[i, orc[m]].mean():.1f} | {G[orc[m]].mean():.2f} |")
