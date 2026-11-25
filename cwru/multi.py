"""Sequenza di condizioni operative (partizione orizzontale): il nodo insegue la condizione corrente,
il gateway tiene un modello che copre tutte quelle viste.

Per ogni sorgente con almeno tre coppie, le sue coppie sono le condizioni; l'impianto le attraversa in
un ordine che dipende dal seed. Dopo ogni cambio si confrontano:
  nessuno   il modello del sorgente
  nodo_g1   riallineamento di ogni convoluzione sulle 64 finestre della condizione corrente
  nodo_g2   gradino 1 piu' testa riaddestrata sulle K etichette della condizione corrente
  gateway+nodo_g2  la rete del gateway, poi gradini 1 e 2 sul nodo per la condizione corrente
  gateway   rete riaddestrata con i dati sorgente e con finestre ed etichette di tutte le condizioni
            viste finora (udtl.adapt con JMMD); una sola rete per tutte
Misure: accuratezza sulla condizione corrente e sulle condizioni gia' viste (sorgente compreso), cioe'
cosa succede se l'impianto torna a un regime precedente senza un nuovo intervento.

Uso, da kd_agentic_ai:  [PILOT_DATASET=...] [UDTL_DIR=...] python3 cwru/multi.py run|table
"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import udtl as U
P = U.P
NETS, KS = ("a0.5_distilled", "full"), (5, 20)
STRATS = ("nessuno", "nodo_g1", "nodo_g2", "gateway", "gateway+nodo_g2")


def run_task(args):
    source, seed, outdir = args
    torch.set_num_threads(1)
    choices = json.loads((outdir / "kd_choices.json").read_text()) if P.COMPARE else {}
    recs, d, mu, sd, fs, D, nets, _ = P.variants_for(source, seed, choices)
    Xs, ys = D[0], D[1]
    tests = {"sorgente": (P.tens(d["test"][0], mu, sd), torch.from_numpy(d["test"][1]))}
    conds = {}
    for pair, spec, pert in P.pairs_for(source):
        t = P.target_data(recs, spec, pert, seed, fs)
        Xa, ya = P.tens(t["adapt"][0], mu, sd), torch.from_numpy(t["adapt"][1])
        pool = torch.randperm(len(Xa), generator=torch.Generator().manual_seed(seed))[:P.CFG["rung1"]["target_windows"]]
        conds[pair] = (Xa[pool], ya[pool])
        tests[pair] = (P.tens(t["test"][0], mu, sd), torch.from_numpy(t["test"][1]))
    order = [list(conds)[i] for i in np.random.default_rng(seed).permutation(len(conds))]
    calib = D[0][torch.randperm(len(D[0]), generator=torch.Generator().manual_seed(seed))[:512]]
    rows = []
    for name in NETS:
        with torch.no_grad():
            m0 = P.Folded(nets[name], calib, False)
        for K in KS:
            labs = {c: P.few_shot(conds[c][1], K, torch.Generator().manual_seed(seed + K)) for c in order}
            for i, c in enumerate(order):
                xu, yu = conds[c]
                with torch.no_grad():
                    g1 = m0.recal_every_conv(xu)
                seen = order[:i + 1]
                gw = U.adapt(nets[name], "jmmd", Xs, ys, torch.cat([conds[s][0] for s in seen]),
                             torch.cat([conds[s][0][labs[s]] for s in seen]), torch.cat([conds[s][1][labs[s]] for s in seen]), seed)
                with torch.no_grad():
                    gf = P.Folded(gw, calib, False).recal_every_conv(xu)
                models = {"nessuno": m0, "nodo_g1": g1, "nodo_g2": g1.retrain_head(xu[labs[c]], yu[labs[c]], seed), "gateway": gw,
                          "gateway+nodo_g2": gf.retrain_head(xu[labs[c]], yu[labs[c]], seed)}
                for strat, m in models.items():
                    with torch.no_grad():
                        acc = {k: P.accuracy(m(tests[k][0]), tests[k][1]) for k in ["sorgente"] + seen}
                    rows.append({"source": source, "seed": seed, "net": name, "K": K, "step": i + 1, "cond": c, "strategy": strat,
                                 "acc_cur": acc[c], "acc_prev": float(np.mean([v for k, v in acc.items() if k != c])), "acc": acc})
    (outdir / f"multi_{source}_s{seed}.json").write_text(json.dumps(rows))
    return source, seed, len(rows)


def table(out):
    rows = [r for p in sorted(out.glob("multi_*.json")) for r in json.loads(p.read_text())]
    m = lambda v: f"{100 * np.mean(v):.1f}"
    for src in sorted({r["source"] for r in rows}):
        n = max(r["step"] for r in rows if r["source"] == src)
        print(f"\n### {out.parent.name}, sorgente {src}: {n} condizioni in sequenza, rete a0.5 distillata FP32\n")
        print("| K | Strategia | Condizione corrente | Condizioni gia' viste | Tutte, alla fine della sequenza |\n|---|---|---|---|---|")
        for K in KS:
            for s in STRATS:
                R = [r for r in rows if r["source"] == src and r["K"] == K and r["strategy"] == s and r["net"] == NETS[0]]
                print(f"| {K} | {s} | {m([r['acc_cur'] for r in R])} | {m([r['acc_prev'] for r in R])} | "
                      f"{m([np.mean(list(r['acc'].values())) for r in R if r['step'] == n])} |")
        by = defaultdict(list)
        for r in rows:
            if r["source"] == src and r["K"] == 5 and r["net"] == NETS[0]:
                by[(r["cond"], r["strategy"])].append(r["acc_cur"])
        print("\n| Condizione (K = 5, quando e' la corrente) | " + " | ".join(STRATS) + " |\n|" + "---|" * (len(STRATS) + 1))
        for c in sorted({k[0] for k in by}):
            print(f"| {c} | " + " | ".join(m(by[(c, s)]) for s in STRATS) + " |")


def main(cmd):
    out = U.campaign_dir()
    if cmd == "run":
        tasks = [(s, seed, out) for s in P.SOURCES if len(P.pairs_for(s)) >= 3 for seed in P.seeds()]
        with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 7))) as ex:
            for s, seed, n in ex.map(run_task, tasks):
                print("fatto", s, seed, n, flush=True)
    table(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
