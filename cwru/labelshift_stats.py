"""Test sui risultati di labelshift.py: Wilcoxon dei ranghi con segno, appaiato sulle celle sorgente-seed
(macro-F1 mediata su coppie e andamenti), correzione di Holm su tutta la famiglia, intervallo bootstrap
al 95% della differenza media (ricampionando le celle: le righe non hanno il dettaglio per registrazione).

Uso, da kd_agentic_ai:  python3 cwru/labelshift_stats.py runs/cwru/pilot-... runs/hust/pilot-... ...
"""
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

COMPS = [("nodo_g1", "nessuno"), ("nodo_g2", "nessuno"), ("gateway_pari", "nessuno"), ("gateway_pari", "nodo_g2"),
         ("gateway_e4", "nodo_g2"), ("gateway_e4_src", "gateway_pari"), ("gateway_e4", "gateway_e4_src"), ("gateway", "gateway_pari")]


def holm(p):
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def main(dirs):
    assert np.allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    rng, res = np.random.default_rng(0), []
    for d in dirs:
        rows = [r for p in sorted(Path(d).glob("labelshift_*.json")) for r in json.loads(p.read_text()) if r["net"] == "a0.5_distilled"]
        for ev in ("nessuno", "cambio"):
            for frac in (0.55, 0.85):
                c = defaultdict(lambda: defaultdict(list))
                for r in rows:
                    if (r["pair"] == "nessun_evento") == (ev == "nessuno") and r["frac"] == frac:
                        c[(r["source"], r["seed"])][r["strategy"]].append(r["f1"])
                for a, b in COMPS:
                    dd = 100 * np.array([np.mean(v[a]) - np.mean(v[b]) for v in c.values()])
                    boot = dd[rng.integers(len(dd), size=(10000, len(dd)))].mean(1)
                    p = wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
                    res.append([Path(d).parent.name, ev, frac, a, b, dd.mean(), *np.percentile(boot, [2.5, 97.5]), int((dd > 0).sum()), len(dd), p])
    ph = holm(np.array([r[-1] for r in res]))
    print(f"{len(res)} test, Holm su tutti\n\n| Dataset | Evento | Dominante | A | B | A - B | IC 95% | A avanti | p Holm |\n|---|---|---|---|---|---|---|---|---|")
    for r, q in zip(res, ph):
        print(f"| {r[0]} | {r[1]} | {int(r[2] * 100)}% | {r[3]} | {r[4]} | {r[5]:+.1f} | [{r[6]:+.1f}, {r[7]:+.1f}] | {r[8]}/{r[9]} | {q:.3g}{' *' if q < 0.05 else ''} |")


if __name__ == "__main__":
    main(sys.argv[1:])
