"""Shift delle etichette alla Wu et al. (NeurIPS 2021) sopra le modalita' operative dei dataset.

Eventi: ogni cambio di modalita' operativa disponibile (CWRU carico, HUST carico, Paderborn velocita',
coppia, forza) piu' "nessun_evento" (stesso regime del sorgente: shift delle sole etichette).
Miscele: una classe dominante con frazione f (0,55 come nel paper, e 0,85), le altre in parti uguali.
Andamenti, a fasi (in ogni fase il nodo raccoglie 64 finestre con la miscela della fase):
  costante   4 fasi con la miscela q1
  graduale   5 fasi da q1 a q2 per interpolazione lineare
  periodico  6 fasi che alternano q1 e q2
Strategie, applicate a ogni fase:
  nessuno          modello del sorgente
  ripeso           uscite ripesate con la stima di p(y) della fase (matrice di confusione del sorgente)
  ripeso_storia    come sopra, con la media delle stime di tutte le fasi viste
  nodo_g1          riallineamento di ogni convoluzione sulle 64 finestre
  nodo_g1_ripeso   gradino 1 e poi ripesatura
  nodo_g2          gradino 1 piu' testa riaddestrata sulle etichette (K per classe presente)
  gateway_pari     rete riaddestrata con dati sorgente e con finestre ed etichette della sola fase
                   corrente: stesse etichette del gradino 2
  gateway          rete riaddestrata con dati sorgente ed etichette di tutte le fasi viste
  gateway_e4       gradino 3 della campagna, senza dati sorgente: teacher riallineato sulle 64 finestre
                   della fase e rifinito sulle sue etichette, poi student distillato con le regole
                   entropy4 (per la rete piena: il teacher stesso). Stesse etichette del gradino 2
  gateway_e4_src   come gateway_e4, con i dati sorgente: il teacher e' la rete piena di gateway_pari e lo
                   student si distilla con 64 finestre sorgente etichettate in ogni batch. L'accuratezza
                   per le regole e' quella della rete piena del sorgente sulle etichette, prima di adattarla
Misure, medie sulle fasi: accuratezza sullo stream (richiami per classe pesati con la miscela della
fase: il protocollo del paper) e macro-F1 su tutte le classi (il nostro).

Uso, da kd_agentic_ai:  [PILOT_DATASET=...] [UDTL_DIR=...] python3 cwru/labelshift.py run|table
"""
import copy, json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

import udtl as U
P = U.P
NAME = os.environ.get("PILOT_DATASET", "cwru")
NETS, K, FRACS, N = ("a0.5_distilled", "full"), 5, (0.55, 0.85), P.CFG["rung1"]["target_windows"]
STRATS = ("nessuno", "ripeso", "ripeso_storia", "nodo_g1", "nodo_g1_ripeso", "nodo_g2", "gateway_pari", "gateway", "gateway_e4", "gateway_e4_src")
PROCS = {"costante": [0, 0, 0, 0], "graduale": [0, .25, .5, .75, 1], "periodico": [0, 1, 0, 1, 0, 1]}


def mode_pairs(source):
    s = P.SOURCES[source]
    if NAME == "cwru":
        out = [(f"load_{s['load']}to{b}", dict(s, load=b), None) for b in (1, 2, 3) if b != s["load"]] if "load" in s else []
    elif NAME == "hust":
        out = [(f"load_{s['load_w']}to{b}", dict(s, load_w=b), None) for b in (0, 200, 400) if b != s["load_w"]] if s["kind"] == "load" else []
    else:
        out = [p for p in P.pairs_for(source) if p[0].startswith("regime_")]
    return out + [("nessun_evento", None, None)] if out else []


def draw(ya, q, g):
    idx = [torch.where(ya == c)[0] for c in range(len(q))]
    return torch.cat([i[torch.randperm(len(i), generator=g)[:int(round(float(w) * N))]] for i, w in zip(idx, q)])


def prior(logits, conf):
    """Stima di p(y) dalle predizioni (inversione della matrice di confusione del sorgente)."""
    C = conf.shape[0]
    mu = torch.bincount(logits.argmax(1), minlength=C).double() / len(logits)
    q = torch.linalg.lstsq(conf.T, mu[:, None]).solution[:, 0].clamp_min(0)
    return (q / q.sum() if q.sum() > 0 else torch.full((C,), 1 / C, dtype=torch.double)).float()


def score(logits, y, q):
    pred, C = logits.argmax(1), len(q)
    rec = torch.tensor([float((pred[y == c] == c).float().mean()) if (y == c).any() else 0.0 for c in range(C)])
    return float((rec * q).sum()), P.macro_f1(pred, y)


def distill_src(student, teacher, Xs, ys, Xp, Xl, yl, beta, tau, seed):
    """P.distill_on_target con 64 finestre sorgente etichettate in ogni batch, nel termine supervisionato."""
    m = copy.deepcopy(student)
    opt = torch.optim.Adam(m.parameters(), lr=P.LR)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        zt = teacher(Xp)
    for _ in range(P.R3_EPOCHS):
        m.train(True)
        perm = torch.randperm(len(Xp), generator=g)
        for i in range(0, len(perm), 32):
            b, bs = perm[i:i + 32], torch.randint(len(Xs), (64,), generator=g)
            out = m(torch.cat([Xp[b], Xl, Xs[bs]]))
            ld = F.kl_div(F.log_softmax(out[:len(b)] / tau, 1), F.softmax(zt[b] / tau, 1), reduction="batchmean") * tau * tau
            loss = (1 - beta) * F.cross_entropy(out[len(b):], torch.cat([yl, ys[bs]])) + beta * ld
            opt.zero_grad(); loss.backward(); opt.step()
    return m.train(False)


def run_task(args):
    source, seed, outdir = args
    torch.set_num_threads(1)
    choices = json.loads((outdir / "kd_choices.json").read_text()) if P.COMPARE else {}
    recs, d, mu, sd, fs, D, nets, _ = P.variants_for(source, seed, choices)
    Xs, ys, C = D[0], D[1], len(P.CLASSES)
    q0 = torch.bincount(ys, minlength=C).float() / len(ys)
    calib = D[0][torch.randperm(len(D[0]), generator=torch.Generator().manual_seed(seed))[:512]]
    a, b = [int(x) for x in np.random.default_rng(seed).permutation(C)[:2]]
    rows = []
    for pair, spec, pert in mode_pairs(source):
        if spec is None:  # nessun evento: validazione e test del sorgente
            Xa, ya = D[2], D[3]
            Xt, yt = P.tens(d["test"][0], mu, sd), torch.from_numpy(d["test"][1])
        else:
            t = P.target_data(recs, spec, pert, seed, fs)
            Xa, ya = P.tens(t["adapt"][0], mu, sd), torch.from_numpy(t["adapt"][1])
            Xt, yt = P.tens(t["test"][0], mu, sd), torch.from_numpy(t["test"][1])
        for name in NETS:
            with torch.no_grad():
                m0 = P.Folded(nets[name], calib, False)
                pv = m0(D[2]).argmax(1)
                conf = torch.stack([torch.bincount(pv[D[3] == c], minlength=C).double() / max(1, int((D[3] == c).sum())) for c in range(C)])
                z0 = m0(Xt)
            for frac in FRACS:
                mix = lambda dom: torch.tensor([frac if c == dom else (1 - frac) / (C - 1) for c in range(C)])
                for proc, lams in PROCS.items():
                    g = torch.Generator().manual_seed(seed)
                    hist, Xu_all, Xl_all, yl_all, res = [], [], [], [], defaultdict(list)
                    for lam in lams:
                        q = (1 - lam) * mix(a) + lam * mix(b)
                        pool = draw(ya, q, g)
                        xu, yu = Xa[pool], ya[pool]
                        lab = P.few_shot(yu, K, g)
                        Xl, yl = xu[lab], yu[lab]
                        Xu_all.append(xu); Xl_all.append(Xl); yl_all.append(yl)
                        with torch.no_grad():
                            g1 = m0.recal_every_conv(xu)
                            qh = prior(m0(xu), conf)
                            hist.append(qh)
                            z1 = g1(Xt)
                            w = lambda p: torch.log(p / q0 + 1e-6)
                            out = {"nessuno": z0, "ripeso": F.log_softmax(z0, 1) + w(qh), "ripeso_storia": F.log_softmax(z0, 1) + w(torch.stack(hist).mean(0)),
                                   "nodo_g1": z1, "nodo_g1_ripeso": F.log_softmax(z1, 1) + w(prior(g1(xu), conf))}
                        m2 = g1.retrain_head(Xl, yl, seed)
                        gw = U.adapt(nets[name], "none", Xs, ys, torch.cat(Xu_all), torch.cat(Xl_all), torch.cat(yl_all), seed)
                        gp = U.adapt(nets[name], "none", Xs, ys, xu, Xl, yl, seed)
                        ge, acc, _ = P.adapt_teacher(nets["full"], xu, Xl, yl, seed)
                        if name != "full":  # stesse chiamate di pilot.run_task
                            sel = P.entropy4_select(ge, float(name.split("_")[0][1:]), xu, None, acc=acc)
                            ge = P.distill_on_target(nets[name], ge, xu, Xl, yl, sel["beta"], sel["temperature"], seed)
                        gs = U.adapt(nets["full"], "none", Xs, ys, xu, Xl, yl, seed)
                        if name != "full":
                            with torch.no_grad():
                                acc0 = float(P.accuracy(nets["full"](Xl), yl))
                            sel = P.entropy4_select(gs, float(name.split("_")[0][1:]), xu, None, acc=acc0)
                            gs = distill_src(nets[name], gs, Xs, ys, xu, Xl, yl, sel["beta"], sel["temperature"], seed)
                        with torch.no_grad():
                            out["gateway_e4_src"] = gs(Xt)
                            out["nodo_g2"], out["gateway"], out["gateway_pari"], out["gateway_e4"] = m2(Xt), gw(Xt), gp(Xt), ge(Xt)
                        for s, z in out.items():
                            res[s].append(score(z, yt, q))
                    for s, v in res.items():
                        rows.append({"source": source, "seed": seed, "pair": pair, "net": name, "frac": frac, "process": proc, "strategy": s,
                                     "stream_acc": float(np.mean([x[0] for x in v])), "f1": float(np.mean([x[1] for x in v])), "phases": v})
    (outdir / f"labelshift_{source}_s{seed}.json").write_text(json.dumps(rows))
    return source, seed, len(rows)


def table(out):
    rows = [r for p in sorted(out.glob("labelshift_*.json")) for r in json.loads(p.read_text()) if r["net"] == NETS[0]]
    m = lambda v: f"{100 * np.mean(v):.1f}" if v else "-"
    head = "| " + " | ".join(STRATS) + " |\n|" + "---|" * (len(STRATS) + 3)
    for metric, label in (("f1", "macro-F1 su tutte le classi"), ("stream_acc", "accuratezza sullo stream sbilanciato")):
        print(f"\n### {NAME}: {label}, rete a0.5 distillata FP32, K = {K}, {len(rows)} righe\n")
        print("| Evento | Classe dominante | Andamento " + head)
        for ev, sel in (("nessun evento", lambda r: r["pair"] == "nessun_evento"), ("cambio di modalita'", lambda r: r["pair"] != "nessun_evento")):
            for frac in FRACS:
                for proc in PROCS:
                    R = [r for r in rows if sel(r) and r["frac"] == frac and r["process"] == proc]
                    print(f"| {ev} | {int(frac * 100)}% | {proc} | " + " | ".join(m([r[metric] for r in R if r["strategy"] == s]) for s in STRATS) + " |")
    print("\n| Coppia (macro-F1, 85%, periodico) | " + " | ".join(STRATS) + " |\n|" + "---|" * (len(STRATS) + 1))
    for p in sorted({r["pair"] for r in rows}):
        R = [r for r in rows if r["pair"] == p and r["frac"] == 0.85 and r["process"] == "periodico"]
        print(f"| {p} | " + " | ".join(m([r["f1"] for r in R if r["strategy"] == s]) for s in STRATS) + " |")


def main(cmd):
    out = U.campaign_dir()
    if cmd == "run":
        srcs = [s for s in P.SOURCES if mode_pairs(s) and s in os.environ.get("LS_SOURCES", s)]
        with ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 7))) as ex:
            for s, seed, n in ex.map(run_task, [(s, seed, out) for s in srcs for seed in P.seeds()]):
                print("fatto", s, seed, n, flush=True)
    table(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
