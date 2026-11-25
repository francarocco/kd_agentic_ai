"""Finestre target non stratificate: dopo il drift il nodo vede una miscela di classi sbilanciata.

Stesse coppie e reti della campagna; cambia solo la composizione delle 64 finestre del nodo:
  bilanciato  come nella campagna (estrazione casuale dal blocco di adattamento)
  dominante   una classe (scelta dal seed) al 70%, le altre in parti uguali
  solo_sano   solo finestre della classe sana
Le etichette sono K per classe fra le classi presenti nelle 64 finestre. Il test resta quello della
campagna, con tutte le classi: si riportano accuratezza e macro-F1.
Strategie: nessuno; nodo_g1 (riallineamento di ogni convoluzione); nodo_g1_feat (solo feature);
nodo_g2 (gradino 1 piu' testa sulle etichette); nodo_g2_solo (testa sulle etichette, senza gradino 1);
gateway (dati sorgente + finestre + etichette, JMMD); gateway_noal (lo stesso senza allineamento).

Uso, da kd_agentic_ai:  [PILOT_DATASET=...] [UDTL_DIR=...] python3 cwru/skew.py run|table
"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import udtl as U
P = U.P
NETS, K, MIXES = ("a0.5_distilled", "full"), 5, ("bilanciato", "dominante", "solo_sano")
STRATS = ("nessuno", "nodo_g1", "nodo_g1_feat", "nodo_g2", "nodo_g2_solo", "gateway", "gateway_noal")


def draw(ya, mix, seed, n):
    g = torch.Generator().manual_seed(seed)
    if mix == "bilanciato":
        return torch.randperm(len(ya), generator=g)[:n]
    C = len(P.CLASSES)
    dom = P.CLASSES.index("N") if mix == "solo_sano" else int(torch.randint(C, (1,), generator=g))
    want = [n if c == dom else 0 for c in range(C)] if mix == "solo_sano" else [round(0.7 * n) if c == dom else round(0.3 * n / (C - 1)) for c in range(C)]
    idx = [torch.where(ya == c)[0][torch.randperm(int((ya == c).sum()), generator=g)[:w]] for c, w in enumerate(want)]
    return torch.cat(idx)


def run_task(args):
    source, seed, outdir = args
    torch.set_num_threads(1)
    choices = json.loads((outdir / "kd_choices.json").read_text()) if P.COMPARE else {}
    recs, d, mu, sd, fs, D, nets, _ = P.variants_for(source, seed, choices)
    calib = D[0][torch.randperm(len(D[0]), generator=torch.Generator().manual_seed(seed))[:512]]
    rows = []
    for pair, spec, pert in P.pairs_for(source):
        t = P.target_data(recs, spec, pert, seed, fs)
        Xa, ya = P.tens(t["adapt"][0], mu, sd), torch.from_numpy(t["adapt"][1])
        Xt, yt = P.tens(t["test"][0], mu, sd), torch.from_numpy(t["test"][1])
        for mix in MIXES:
            pool = draw(ya, mix, seed, P.CFG["rung1"]["target_windows"])
            xu, yu = Xa[pool], ya[pool]
            lab = P.few_shot(yu, K, torch.Generator().manual_seed(seed + K))
            Xl, yl = xu[lab], yu[lab]
            for name in NETS:
                with torch.no_grad():
                    m0 = P.Folded(nets[name], calib, False)
                    g1, gf = m0.recal_every_conv(xu), m0.recal_features(xu)
                models = {"nessuno": m0, "nodo_g1": g1, "nodo_g1_feat": gf, "nodo_g2": g1.retrain_head(Xl, yl, seed), "nodo_g2_solo": m0.retrain_head(Xl, yl, seed),
                          "gateway": U.adapt(nets[name], "jmmd", D[0], D[1], xu, Xl, yl, seed), "gateway_noal": U.adapt(nets[name], "none", D[0], D[1], xu, Xl, yl, seed)}
                for s, m in models.items():
                    with torch.no_grad():
                        pred = m(Xt).argmax(1)
                    rows.append({"source": source, "seed": seed, "pair": pair, "net": name, "mix": mix, "strategy": s,
                                 "classes_in_pool": int(len(torch.unique(yu))), "acc": float((pred == yt).float().mean()), "f1": P.macro_f1(pred, yt)})
    (outdir / f"skew_{source}_s{seed}.json").write_text(json.dumps(rows))
    return source, seed, len(rows)


def table(out):
    rows = [r for p in sorted(out.glob("skew_*.json")) for r in json.loads(p.read_text()) if r["net"] == NETS[0]]
    m = lambda v: f"{100 * np.mean(v):.1f}" if v else "-"
    print(f"\n### {out.parent.name}: macro-F1 in percentuale, rete a0.5 distillata FP32, K = {K}, {len(rows)} righe\n")
    print("| Finestre del nodo | " + " | ".join(STRATS) + " |\n|" + "---|" * (len(STRATS) + 1))
    for mix in MIXES:
        print(f"| {mix} | " + " | ".join(m([r["f1"] for r in rows if r["mix"] == mix and r["strategy"] == s]) for s in STRATS) + " |")
    for mix in MIXES[1:]:
        print(f"\n| Coppia, {mix} | " + " | ".join(STRATS) + " |\n|" + "---|" * (len(STRATS) + 1))
        by = defaultdict(list)
        for r in rows:
            if r["mix"] == mix:
                by[(r["pair"], r["strategy"])].append(r["f1"])
        for p in sorted({k[0] for k in by}):
            print(f"| {p} | " + " | ".join(m(by[(p, s)]) for s in STRATS) + " |")


def main(cmd):
    out = U.campaign_dir()
    if cmd == "run":
        with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 7))) as ex:
            for s, seed, n in ex.map(run_task, [(s, seed, out) for s in P.SOURCES for seed in P.seeds()]):
                print("fatto", s, seed, n, flush=True)
    table(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
