"""Metodi del benchmark UDTL (Zhao et al., IEEE TIM 2021) sul gateway, come concorrenti della scala.

Stesse coppie, stessi split, stesse reti e stesse finestre target di pilot.py: per ogni (sorgente, seed)
si riaddestrano le reti sorgente con `variants_for` (deterministico: stessi pesi della campagna) e, per
ogni coppia, si adatta una copia della rete con dati sorgente etichettati e finestre target senza
etichetta. Perdite riprese dal codice ufficiale (github.com/ZhaoZhibin/UDTL, loss/DAN.py, loss/JAN.py,
loss/CORAL.py, models/AdversarialNet.py): MK-MMD e JMMD sulle feature, CORAL sui logit, DANN con
inversione del gradiente; peso dell'allineamento a rampa 2/(1+exp(-10 p))-1.

Scostamenti dichiarati dal benchmark: la rete e' la nostra CNN (nessuno strato a collo di bottiglia: si
allinea il vettore di feature dopo la media globale); si parte dai pesi sorgente della campagna invece
che da zero; passi fissi invece di epoche; si tiene l'ultimo modello (nessuna scelta sul test).

Assi: metodo x rete x finestre senza etichetta (node_pool = le 64 del nodo, come il gradino 3;
adapt_block = tutto il blocco di adattamento) x K etichette target per classe (0 = benchmark puro).
"none" = stesso addestramento senza allineamento (controllo).

Uso, da kd_agentic_ai:  [PILOT_DATASET=paderborn|hust] python3 cwru/udtl.py smoke|run|check|table
Uscite: udtl_<sorgente>_s<seed>.json nella cartella della campagna (stesso hash, stessi dati).
"""
import copy, json, math, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if os.environ.get("PILOT_DATASET"):
    import extra  # noqa: F401  (sostituisce lo strato dei dati di pilot)
import pilot as P

METHODS = ("none", "mkmmd", "jmmd", "coral", "dann")
NETS = ("full", "a0.5_distilled", "a0.25_distilled")
POOLS = ("node_pool", "adapt_block")
KS = (0, 5, 20)
STEPS, SRC_BATCH, TGT_BATCH = 200, 64, 64


def kernel(a, b, mul=2.0, num=5, sigma=None):
    t = torch.cat([a, b])
    d = ((t[None] - t[:, None]) ** 2).sum(2)
    bw = sigma or d.detach().sum() / (len(t) ** 2 - len(t))
    bw = bw / mul ** (num // 2)
    return sum(torch.exp(-d / (bw * mul ** i + 1e-12)) for i in range(num))


def mmd(k, n):
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def coral(a, b):
    ca, cb = (a.mean(0, keepdim=True) - a), (b.mean(0, keepdim=True) - b)
    return ((ca.t() @ ca - cb.t() @ cb) ** 2).mean() / (4 * a.shape[1] ** 2)


class Grl(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c):
        ctx.c = c
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.c * g, None


def forward(m, x):
    for conv, bn in zip(m.convs, m.bns):
        x = F.relu(bn(conv(x)))
    f = x.mean(-1)
    return f, m.head(f)


def adapt(net, method, Xs, ys, Xu, Xl, yl, seed):
    m = copy.deepcopy(net)
    params = list(m.parameters())
    if method == "dann":
        torch.manual_seed(seed)
        disc = nn.Sequential(nn.Linear(m.head.in_features, 1024), nn.ReLU(), nn.Dropout(),
                             nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(), nn.Linear(1024, 1))
        params += list(disc.parameters())
    opt = torch.optim.Adam(params, lr=P.LR)
    g = torch.Generator().manual_seed(seed)
    m.train(True)
    for step in range(STEPS):
        lam = 2.0 / (1.0 + math.exp(-10.0 * step / STEPS)) - 1.0
        bs = torch.randint(len(Xs), (SRC_BATCH,), generator=g)
        xt = Xu[torch.randperm(len(Xu), generator=g)[:TGT_BATCH]]
        n, nt = len(bs), len(xt)
        f, out = forward(m, torch.cat([Xs[bs], xt] + ([Xl] if len(Xl) else [])))  # un passaggio: statistiche di batch comuni
        loss = F.cross_entropy(out[:n], ys[bs])
        if len(Xl):
            loss = loss + F.cross_entropy(out[n + nt:], yl)
        fs, ft, os_, ot = f[:n], f[n:n + nt], out[:n], out[n:n + nt]
        if method == "mkmmd":
            loss = loss + lam * mmd(kernel(fs, ft), n)
        elif method == "jmmd":
            loss = loss + lam * mmd(kernel(fs, ft) * kernel(F.softmax(os_, 1), F.softmax(ot, 1), num=1, sigma=1.68), n)
        elif method == "coral":
            loss = loss + lam * coral(os_, ot)
        elif method == "dann":
            d = disc(Grl.apply(torch.cat([fs, ft]), lam)).squeeze(1)
            loss = loss + F.binary_cross_entropy_with_logits(d, torch.cat([torch.ones(n), torch.zeros(nt)]))
        opt.zero_grad(); loss.backward(); opt.step()
    return m.train(False)


def run_task(args):
    source, seed, outdir, smoke = args
    torch.set_num_threads(1)
    choices = json.loads((outdir / "kd_choices.json").read_text()) if P.COMPARE else {}
    recs, d, mu, sd, fs, D, nets, _ = P.variants_for(source, seed, choices)
    Xs, ys = D[0], D[1]
    rows = []
    for pair, spec, pert in list(P.pairs_for(source))[:1 if smoke else None]:
        t = P.target_data(recs, spec, pert, seed, fs)  # da qui: stesse righe di pilot.run_task
        Xa, ya = P.tens(t["adapt"][0], mu, sd), torch.from_numpy(t["adapt"][1])
        Xt, yt = P.tens(t["test"][0], mu, sd), torch.from_numpy(t["test"][1])
        pool = torch.randperm(len(Xa), generator=torch.Generator().manual_seed(seed))[:P.CFG["rung1"]["target_windows"]]
        xu, yu = Xa[pool], ya[pool]
        for K in KS[:2 if smoke else None]:
            lab = P.few_shot(yu, K, torch.Generator().manual_seed(seed + K)) if K else torch.zeros(0, dtype=torch.long)
            Xl, yl = xu[lab], yu[lab]
            for name in NETS[:1 if smoke else None]:
                with torch.no_grad():
                    base = P.accuracy(nets[name](Xt), yt)
                for pool_name, Xu in (("node_pool", xu), ("adapt_block", Xa)):
                    for method in METHODS:
                        if method == "none" and (K == 0 or pool_name == "adapt_block"):
                            continue  # senza etichette e senza allineamento le finestre target entrano solo nelle statistiche di batch: un caso solo
                        m = adapt(nets[name], method, Xs, ys, Xu, Xl, yl, seed)
                        with torch.no_grad():
                            pred = m(Xt).argmax(1)
                        rows.append({"source": source, "seed": seed, "pair": pair, "net": name, "method": method, "pool": pool_name,
                                     "K": K, "n_unlabelled": len(Xu), "shift_acc": base,
                                     "acc": float((pred == yt).float().mean()), "f1": P.macro_f1(pred, yt)})
    (outdir / f"udtl_{source}_s{seed}.json").write_text(json.dumps(rows))
    return source, seed, len(rows)


def campaign_dir():
    """Cartella della campagna (stesso hash) senza riscriverne il manifest."""
    if os.environ.get("UDTL_DIR"):  # campagna archiviata con un config precedente (cambiato solo in sezioni di costo)
        return Path(os.environ["UDTL_DIR"]).resolve()
    before = {p: p.read_bytes() for p in (P.ROOT / "runs").glob("*/pilot-*/manifest.json")}
    d = P.out_dir()
    if (d / "manifest.json") in before:
        (d / "manifest.json").write_bytes(before[d / "manifest.json"])
    return d


def table(out):
    rows = [r for p in sorted(out.glob("udtl_*.json")) for r in json.loads(p.read_text())]
    camp = {(r["source"], r["seed"], r["pair"], r["variant"]): r for p in sorted(out.glob("rows_*.json")) for r in json.loads(p.read_text())}
    acc, ref = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[(r["pair"], r["K"], r["pool"], r["method"])].append(r["acc"])
        c = camp.get((r["source"], r["seed"], r["pair"], f"{r['net']}_fp32"))
        if c and r["method"] == "mkmmd" and r["pool"] == "node_pool":  # una volta per (rete, seed, coppia, K)
            k = max(r["K"], 5)  # a K = 0 il confronto e' con i gradini a 5 etichette
            e = ref[(r["pair"], r["K"])]
            e["nessuno"].append(c["shift_acc"]); e["rif"].append(c["gateway_ref_acc"])
            e["g1"].append(max(c["r1_recal_conv_acc"], c["r1_recal_feat_acc"]))
            e["g2"].append(max(c[f"r2K{k}_{st}_acc"] for st in ("none", "feat", "conv"))); e["g3"].append(c[f"r3e4K{k}_acc"])
    m = lambda v: f"{100 * np.mean(v):.1f}" if v else "-"
    print(f"righe UDTL: {len(rows)}; reti {NETS}, FP32; accuratezza media in percentuale\n")
    for K in KS:
        cols = [(p, me) for p in POOLS for me in METHODS if (me != "none" or (K and p == "node_pool"))]
        print(f"### K = {K} etichette target per classe" + (" (gradini 2 e 3 della scala a K = 5)" if K == 0 else ""))
        print("| Coppia | Nessuno | G1 | G2 | G3 | " + " | ".join(f"{me} {'64' if p == 'node_pool' else 'blocco'}" for p, me in cols) + " | Riferimento |")
        print("|" + "---|" * (len(cols) + 6))
        for pair in sorted({k[0] for k in acc}):
            e = ref[(pair, K)]
            print(f"| {pair} | {m(e['nessuno'])} | {m(e['g1'])} | {m(e['g2'])} | {m(e['g3'])} | "
                  + " | ".join(m(acc[(pair, K, p, me)]) for p, me in cols) + f" | {m(e['rif'])} |")
        print()


def main(cmd):
    smoke = cmd == "smoke"
    out = campaign_dir()
    srcs = list(P.SOURCES)[-1:] if smoke else list(P.SOURCES)
    seeds = [0] if smoke else P.seeds()
    if cmd in ("run", "smoke"):
        tasks = [(s, seed, out, smoke) for s in srcs for seed in seeds]
        with ProcessPoolExecutor(1 if smoke else int(os.environ.get("SLURM_CPUS_PER_TASK", 7))) as ex:
            for s, seed, n in ex.map(run_task, tasks):
                print("fatto", s, seed, n, flush=True)
    if cmd == "check":
        per = len(KS) * len(NETS) * (len(POOLS) * (len(METHODS) - 1)) + (len(KS) - 1) * len(NETS)
        bad = [(s, seed) for s in srcs for seed in seeds
               if not (out / f"udtl_{s}_s{seed}.json").exists() or len(json.loads((out / f"udtl_{s}_s{seed}.json").read_text())) != per * len(P.pairs_for(s))]
        print("COMPLETO" if not bad else f"INCOMPLETO {bad}", "->", out)
        return 1 if bad else 0
    if cmd in ("table", "smoke"):
        table(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
