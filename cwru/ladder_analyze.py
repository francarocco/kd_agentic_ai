"""Lettura del pilota con i criteri fissati in [criteria] di ladder-config.toml (ticket 04).

Uso: python3 cwru/analyze.py runs/cwru/pilot-<hash> [runs/cwru/rung4-<hash>/episodes.json]
Con il secondo argomento aggiunge la scala completa (sezione 18): gradino 4 agganciato a stream e policy.
Scrive report.md nella cartella dei risultati e lo stampa.
"""
import glob, json, sys, tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

R = Path(sys.argv[1])
CFG = tomllib.loads((Path(__file__).resolve().parent / "ladder-config.toml").read_text())
ORIGINS = ["scratch", "pruned", "distilled"] + (["distilledjsa"] if CFG["distillation"]["compare_with_search"] else [])
C = CFG["criteria"]
rows = [r for f in glob.glob(str(R / "rows_*.json")) for r in json.load(open(f))]
W = {}
for f in glob.glob(str(R / "windows_*.npz")):
    seed = int(f.rsplit("_s", 1)[1].split(".")[0])
    z = np.load(f)
    for k in z.files:
        W[(seed, k)] = z[k]
seeds = sorted({r["seed"] for r in rows})
pairs = sorted({r["pair"] for r in rows})
variants = sorted({r["variant"] for r in rows}, key=lambda v: (v.split("_")[0] != "full", v))
R1 = ["r1_adabn", "r1_recal_conv", "r1_recal_feat"]
rng = np.random.default_rng(0)


def gap_ci(pair, variant, stage, n_boot=2000):
    """Divario dal riferimento del gateway in punti, con bootstrap a blocchi per registrazione."""
    per_rec = defaultdict(list)
    for s in seeds:
        if (s, f"{pair}|{variant}|{stage}") not in W:
            return None
        d = W[(s, f"{pair}|gateway_ref")].astype(float) - W[(s, f"{pair}|{variant}|{stage}")].astype(float)
        for rec in np.unique(W[(s, f"{pair}|rec")]):
            per_rec[rec].append(d[W[(s, f"{pair}|rec")] == rec])
    recs = list(per_rec)
    sums = np.array([sum(x.sum() for x in per_rec[r]) for r in recs])
    cnts = np.array([sum(len(x) for x in per_rec[r]) for r in recs])
    idx = rng.integers(0, len(recs), (n_boot, len(recs)))
    boot = 100 * sums[idx].sum(1) / cnts[idx].sum(1)
    return 100 * sums.sum() / cnts.sum(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def mean(pair, variant, key):
    v = [r[key] for r in rows if r["pair"] == pair and r["variant"] == variant and key in r]
    return 100 * float(np.mean(v)) if v else None


out = []
P = out.append
P(f"# Lettura del pilota {R.name}\n")
P(f"Criteri: recupero = intervallo al 95% del divario sotto {C['recovery_gap_points']} punti; go = divario dopo il miglior "
  f"gradino 1 con media >= {C['go_gap_mean_points']} e estremo inferiore > {C['go_gap_ci_low_points']}. "
  f"{len(seeds)} seed, bootstrap a blocchi per registrazione.\n")

P("## 1. Accuratezza media per coppia (modello pieno FP32)\n")
P("| Coppia | Sorgente | Dopo lo shift | Riferimento gateway |\n|---|---|---|---|")
for p in pairs:
    P(f"| {p} | {mean(p,'full_fp32','source_test_acc'):.1f} | {mean(p,'full_fp32','shift_acc'):.1f} | {mean(p,'full_fp32','gateway_ref_acc'):.1f} |")

P("\n## 2. Divario dal riferimento del gateway dopo il miglior gradino 1, e gradino minimo\n")
P("Divario in punti, con intervallo al 95%. Gradino minimo: 0 = nessun intervento, 1, 2, oppure >2 (serve il gateway).\n")
P("| Coppia | Variante | Shift | Miglior gradino 1 | Divario dopo g.1 [IC] | Divario dopo g.2 [IC] | Gradino minimo | Go |\n|---|---|---|---|---|---|---|---|")
go_cells, minrung, resid = [], {}, {}
for p in pairs:
    for v in variants:
        g0 = gap_ci(p, v, "shift")
        r1 = {st: gap_ci(p, v, st) for st in R1}
        r1 = {k: x for k, x in r1.items() if x}
        best = min(r1, key=lambda k: r1[k][0])
        g1 = r1[best]
        g2s = {st: gap_ci(p, v, st) for st in ("r2_after_conv", "r2_after_feat")}
        g2 = min(g2s.values(), key=lambda x: x[0])
        rec = C["recovery_gap_points"]
        rung = 0 if g0[2] < rec else 1 if g1[2] < rec else 2 if g2[2] < rec else 3
        go = g1[0] >= C["go_gap_mean_points"] and g1[1] > C["go_gap_ci_low_points"]
        minrung[(p, v)], resid[(p, v)] = rung, g1[0]
        if go:
            go_cells.append((p, v, g1))
        P(f"| {p} | {v} | {g0[0]:.1f} | {best[3:]} | {g1[0]:.1f} [{g1[1]:.1f}, {g1[2]:.1f}] | {g2[0]:.1f} [{g2[1]:.1f}, {g2[2]:.1f}] | "
          f"{'>2' if rung == 3 else rung} | {'SI' if go else ''} |")

P("\n## 3. Criterio di go\n")
P(f"Celle (coppia, variante) che soddisfano il criterio: {len(go_cells)} su {len(pairs) * len(variants)}.")
by_pair = defaultdict(int)
for p, v, g in go_cells:
    by_pair[p] += 1
for p in pairs:
    P(f"- {p}: {by_pair[p]} varianti su {len(variants)}")

P("\n## 4. Gradino minimo: quante varianti per coppia\n")
P("| Coppia | 0 | 1 | 2 | >2 |\n|---|---|---|---|---|")
for p in pairs:
    c = [sum(1 for v in variants if minrung[(p, v)] == k) for k in range(4)]
    P(f"| {p} | {c[0]} | {c[1]} | {c[2]} | {c[3]} |")

P("\n## 5. H2: a pari alpha e precisione, il divario dopo il gradino 1 dipende dall'origine?\n")
P("Differenza massima fra origini, in punti; distilled = regole entropy4, distilledjsa = ricerca JSA. "
  f"Testabile se >= {C['h2_origin_diff_points']}.\n")
P("| Coppia | Gruppo | " + " | ".join(ORIGINS) + " | Differenza massima | Testabile |\n|" + "---|" * (len(ORIGINS) + 4))
h2 = 0
for p in pairs:
    for a in [a for a in CFG["model"]["alphas"] if a < 1]:
        for q in CFG["variants"]["precisions"]:
            g = [resid[(p, f"a{a}_{o}_{q}")] for o in ORIGINS]
            d = max(g) - min(g)
            h2 += d >= C["h2_origin_diff_points"]
            P(f"| {p} | a{a} {q} | " + " | ".join(f"{x:.1f}" for x in g) + f" | {d:.1f} | {'SI' if d >= C['h2_origin_diff_points'] else ''} |")
P(f"\nGruppi testabili: {h2}.")

P("\n## 6. H1: calo allo shift, in punti (sorgente meno target non adattato), media sulle coppie\n")
P("| Variante | Calo medio | Calo massimo |\n|---|---|---|")
for v in variants:
    d = [mean(p, v, "source_test_acc") - mean(p, v, "shift_acc") for p in pairs]
    P(f"| {v} | {np.mean(d):.1f} | {np.max(d):.1f} |")

P("\n## 7. Proxy senza etichette contro accuratezza vera sul target non adattato\n")
P("Correlazione di Spearman su tutte le righe (coppia, variante, seed).\n")
acc = [r["shift_acc"] for r in rows]
for k in ("proxy_entropy", "proxy_margin", "proxy_teacher_agreement"):
    rho = spearmanr([r[k] for r in rows], acc).statistic
    P(f"- {k}: rho = {rho:.2f}")

P("\n## 8. Distillazione: regole entropy4, ricerca JSA e griglia di controllo\n")
P("Regole entropy4, media sui seed (beta e temperatura fissati prima dell'addestramento, zero addestramenti di ricerca).\n")
P("| Regime | alpha | Teacher (val) | beta | q | H(1) | H(10) | H obiettivo | T |\n|---|---|---|---|---|---|---|---|---|")
e4 = defaultdict(list)
for f in glob.glob(str(R / "entropy4_*_s*.json")):
    src = Path(f).stem[len("entropy4_"):].rsplit("_s", 1)[0]
    for a, s in json.load(open(f)).items():
        e4[(src, a)].append(s)
for (src, a), ss in sorted(e4.items()):
    m = lambda k: float(np.mean([s[k] for s in ss]))
    P(f"| {src} | {a} | {100 * m('teacher_validation_accuracy'):.1f} | {m('beta'):.2f} | {m('q'):.2f} | {m('entropy_low'):.3f} | "
      f"{m('entropy_high'):.3f} | {m('target_entropy'):.3f} | {m('temperature'):.2f} |")
P("\nStudent distillato con entropy4 contro lo stesso student con la ricerca JSA, accuratezza media in punti:\n")
P("| alpha | Precisione | Sorgente e4 / JSA | Dopo lo shift e4 / JSA (media sulle coppie) |\n|---|---|---|---|")
for a in [a for a in CFG["model"]["alphas"] if a < 1]:
    for q in CFG["variants"]["precisions"]:
        if "distilledjsa" in ORIGINS:
            v = [[np.mean([mean(p, f"a{a}_{o}_{q}", k) for p in pairs]) for o in ("distilled", "distilledjsa")] for k in ("source_test_acc", "shift_acc")]
            P(f"| {a} | {q} | {v[0][0]:.1f} / {v[0][1]:.1f} | {v[1][0]:.1f} / {v[1][1]:.1f} |")
P("\nRicerca JSA (seed 0, tre ripetizioni):\n")
P("| Regime | alpha | Teacher (val) | tau a E=0.5 | Sonda (0.25/0.5/0.75) | Scelta (E, lambda, tau) | Piatta |\n|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(str(R / "kd_*_a*.json"))):
    k = json.load(open(f))
    name = Path(f).stem[3:]
    src, a = name.rsplit("_a", 1)
    pr = "/".join(f"{100 * k['probe'][e]:.1f}" for e in sorted(k["probe"]))
    c = k["choice"]
    P(f"| {src} | {a} | {100 * k['teacher_val_acc']:.1f} | {k['table']['0.50']:.1f} | {pr} | {c['entropy']}, {c['lambda']}, {c['tau']:.1f} | {'si' if k['flat'] else ''} |")
for g in ([json.load(open(R / "kd_all_a0.25.json"))] if (R / "kd_all_a0.25.json").exists() else []):  # griglia di controllo: solo CWRU
    grid = g["grid"]
    best = max(grid, key=grid.get)
    ch = g["choice"]
    ref = g["refine"]
    P(f"\nGriglia completa (all, alpha 0.25, validazione): migliore {best} = {100 * grid[best]:.2f}; "
      f"minimo {100 * min(grid.values()):.2f}; lambda = 0 (da zero) in media {100 * np.mean([v for k2, v in grid.items() if k2.endswith('|0.0')]):.2f}. "
      f"Scelta dell'euristica: E = {ch['entropy']}, lambda = {ch['lambda']}; miglior valore nel suo raffinamento {100 * max(ref.values()):.2f}. "
      f"Addestramenti: euristica {3 + len(ref)} configurazioni contro {len(grid)} della griglia.")
KS = CFG["labels"]["per_class"]
KM = CFG["labels"]["per_class_main"]
REC = C["recovery_gap_points"]
STARTS = ["none", "feat", "conv"]
if any(k.endswith(f"|r3saK{KM}") for _, k in W):
    G = {}

    def g(p, v, st):
        if (p, v, st) not in G:
            G[(p, v, st)] = gap_ci(p, v, st)
        return G[(p, v, st)]

    ok = lambda x: x is not None and x[2] < REC
    P("\n## 9. Gradino 2 con il budget di etichette\n")
    P(f"Per stato di partenza: divario medio sulle varianti, in punti, e quante varianti su {len(variants)} recuperano. "
      "Tetto = tutte le etichette del blocco di adattamento.\n")
    P("| Coppia | K | " + " | ".join(STARTS) + " | Tetto |\n|---|---|---|---|---|---|")
    for p in pairs:
        for K in KS:
            cells = []
            for s in STARTS:
                x = [g(p, v, f"r2K{K}_{s}") for v in variants]
                cells.append(f"{np.mean([a[0] for a in x]):.1f} ({sum(map(ok, x))})")
            t = [min((g(p, v, st) for st in ("r2_after_conv", "r2_after_feat")), key=lambda a: a[0]) for v in variants]
            P(f"| {p} | {K} | " + " | ".join(cells) + f" | {np.mean([a[0] for a in t]):.1f} ({sum(map(ok, t))}) |")

    P("\n## 10. Gradino 3: ricetta fissa del gateway\n")
    P("Divario medio sulle varianti che il gradino 3 produce e quante recuperano; e4 = regole entropy4, jsa = iperparametri JSA del sorgente.\n")
    v3 = [v for v in variants if g(pairs[0], v, f"r3saK{KM}") is not None]
    S3 = "r3g" if g(pairs[0], v3[0], f"r3gK{KM}") is not None else "r3sa"  # con la guardia, se la campagna la contiene
    P(f"Varianti con gradino 3: {len(v3)} ({', '.join(v3)}).\n")
    P("| Coppia | " + " | ".join(f"e4 K={K} | jsa K={K}" for K in KS) + " |\n|" + "---|" * (1 + 2 * len(KS)))
    for p in pairs:
        cells = []
        for K in KS:
            for m in ("e4", "jsa"):
                x = [g(p, v, f"r3{m}K{K}") for v in v3]
                cells.append(f"{np.mean([a[0] for a in x]):.1f} ({sum(map(ok, x))})")
        P(f"| {p} | " + " | ".join(cells) + " |")

    P("\n## 11. Gradino minimo a budget, e celle che restano al gradino 4\n")
    P(f"Gradino 2 = almeno uno dei tre stati di partenza recupera con K etichette; gradino 3 = colonna {S3} con K etichette; "
      f">3 = nemmeno quella. Solo le {len(v3)} varianti con gradino 3.\n")
    left = defaultdict(list)
    for K in KS:
        P(f"\nK = {K}:\n\n| Coppia | 0 | 1 | 2 | 3 | >3 |\n|---|---|---|---|---|---|")
        for p in pairs:
            c = [0] * 5
            for v in v3:
                r = (0 if ok(g(p, v, "shift")) else 1 if any(ok(g(p, v, st)) for st in R1)
                     else 2 if any(ok(g(p, v, f"r2K{K}_{s}")) for s in STARTS) else 3 if ok(g(p, v, f"{S3}K{K}")) else 4)
                c[r] += 1
                if r == 4:
                    left[K].append((p, v, g(p, v, f"{S3}K{K}")))
            P(f"| {p} | " + " | ".join(map(str, c)) + " |")
    for K in KS:
        P(f"\nCelle oltre il gradino 3 con K = {K}: {len(left[K])} su {len(pairs) * len(v3)}.")
    P(f"\nDettaglio con K = {KM} (divario dopo il gradino 3 [IC]):\n")
    for p, v, x in left[KM]:
        P(f"- {p}, {v}: {x[0]:.1f} [{x[1]:.1f}, {x[2]:.1f}]")

    P("\n## 12. Regole entropy4 sotto shift\n")
    P("Media sui seed. Accuratezza del teacher stimata sulle K etichette prima della rifinitura.\n")
    P("| Coppia | K | alpha | Teacher sulle etichette | beta | T | Acc. e4 | Acc. jsa |\n|---|---|---|---|---|---|---|---|")
    r3 = defaultdict(list)
    for f in glob.glob(str(R / "rung3_*.json")):
        for k, s in json.load(open(f)).items():
            r3[tuple(k.split("|"))].append(s)
    for (p, K, a), ss in sorted(((k, v) for k, v in r3.items() if len(k) == 3), key=lambda kv: (kv[0][0], int(kv[0][1][1:]), kv[0][2])):
        m = lambda k: float(np.mean([s[k] for s in ss]))
        acc = [np.mean([x for x in (mean(p, v, f"r3{w}{K}_acc") for v in v3 if v.startswith(a + "_")) if x is not None]) for w in ("e4", "jsa")]
        P(f"| {p} | {K[1:]} | {a[1:]} | {100 * m('teacher_accuracy_on_labels'):.1f} | {m('beta'):.2f} | {m('temperature'):.2f} | {acc[0]:.1f} | {acc[1]:.1f} |")

    vt = [v for v in variants if g(pairs[0], v, f"r3jsatK{KM}") is not None]
    if vt:
        P(f"\n## 13. Ricerca JSA rifatta sul target (K = {KM}, student distillati)\n")
        P("Accuratezza media: regole entropy4 (0 addestramenti di ricerca), JSA del sorgente (0), JSA rifatta sul target (12 per drift).\n")
        P("| Coppia | entropy4 | JSA sorgente | JSA target | Superficie piatta |\n|---|---|---|---|---|")
        for p in pairs:
            a3 = [np.mean([mean(p, v, f"r3{w}K{KM}_acc") for v in vt]) for w in ("e4", "jsa", "jsat")]
            fl = [s["flat"] for k, ss in r3.items() if k[0] == p and k[-1] == "jsat" for s in ss]
            P(f"| {p} | {a3[0]:.1f} | {a3[1]:.1f} | {a3[2]:.1f} | {sum(fl)}/{len(fl)} |")
    if S3 == "r3g":
        P("\n## 14. Guardia del gradino 3 e teacher di partenza\n")
        P("Quante righe tengono il gradino 2 al posto del gradino 3, e in quante il teacher parte riallineato.\n")
        P("| Coppia | K | Resta il gradino 2 | Teacher riallineato |\n|---|---|---|---|")
        for p in pairs:
            for K in KS:
                kept = np.mean([not np.array_equal(W[(s, f"{p}|{v}|r3gK{K}")], W[(s, f"{p}|{v}|r3saK{K}")]) for s in seeds for v in v3])
                ra = [s["teacher_realigned"] for k, ss in r3.items() if k[0] == p and k[1] == f"K{K}" and len(k) == 3 for s in ss]
                P(f"| {p} | {K} | {100 * kept:.0f}% | {100 * np.mean(ra):.0f}% |")

if "px_d_feat" in rows[0]:
    from sklearn.metrics import roc_auc_score
    P("\n## 15. Proxy senza etichette calcolati sulle 64 finestre del nodo\n")
    P("Spearman con l'accuratezza vera e con il divario dal riferimento del gateway nello stesso stato; fra parentesi la mediana "
      f"delle correlazioni calcolate dentro ogni variante. AUC: capacita' di separare le righe con divario oltre {REC} punti.\n")
    P("| Stato | Proxy | rho accuratezza | rho divario | AUC divario |\n|---|---|---|---|---|")
    STG = [("shift", ["px_d_feat", "px_d_conv", "px_d_conv0"]), ("r1_recal_feat", []), ("r1_recal_conv", [])]
    best = {}
    for st, extra in STG:
        acc = np.array([r[f"{st}_acc"] for r in rows])
        gap = np.array([r["gateway_ref_acc"] - r[f"{st}_acc"] for r in rows])
        vs = np.array([r["variant"] for r in rows])
        for k in extra + [f"px_{st}_{q}" for q in ("d_cov", "d_pred", "entropy")]:
            x = np.array([r[k] for r in rows])
            w = np.median([spearmanr(x[vs == v], gap[vs == v]).statistic for v in variants])
            auc = roc_auc_score(gap * 100 > REC, x) if 0 < (gap * 100 > REC).mean() < 1 else float("nan")
            best[(st, k)] = auc
            P(f"| {st} | {k} | {spearmanr(x, acc).statistic:.2f} | {spearmanr(x, gap).statistic:.2f} ({w:.2f}) | {auc:.2f} |")

    P("\nSoglia per la policy: per il proxy con AUC maggiore in ogni stato, soglia scelta sulle altre coppie e provata sulla coppia "
      "esclusa (accuratezza bilanciata nel decidere \"divario oltre la soglia di recupero, quindi si sale\").\n")
    P("| Stato | Proxy | Soglia (tutte le coppie) | Acc. bilanciata, coppia esclusa | Salite mancate | Salite inutili |\n|---|---|---|---|---|---|")
    pr = np.array([r["pair"] for r in rows])

    def thr(x, y):
        c = np.unique(x)
        return max(c, key=lambda t: ((x >= t) & y).sum() / max(1, y.sum()) + ((x < t) & ~y).sum() / max(1, (~y).sum()))

    for st, _ in STG:
        k = max((kk for (s2, kk) in best if s2 == st), key=lambda kk: best[(st, kk)])
        x = np.array([r[k] for r in rows])
        y = np.array([100 * (r["gateway_ref_acc"] - r[f"{st}_acc"]) > REC for r in rows])
        pred = np.zeros(len(x), bool)
        for p in pairs:
            pred[pr == p] = x[pr == p] >= thr(x[pr != p], y[pr != p])
        ba = ((pred & y).sum() / y.sum() + (~pred & ~y).sum() / (~y).sum()) / 2
        P(f"| {st} | {k} | {thr(x, y):.3f} | {100 * ba:.0f}% | {100 * (~pred & y).sum() / y.sum():.0f}% | {100 * (pred & ~y).sum() / (~y).sum():.0f}% |")

    P("\nIl gradino 1 aiuta o danneggia? Spearman fra i proxy prima dell'intervento e il guadagno del riallineamento (accuratezza dopo meno prima).\n")
    P("| Proxy | rho guadagno recal_feat | rho guadagno recal_conv |\n|---|---|---|")
    for k in ("px_d_feat", "px_d_conv", "px_d_conv0", "px_shift_d_cov", "px_shift_d_pred", "px_shift_entropy"):
        x = [r[k] for r in rows]
        P(f"| {k} | " + " | ".join(f"{spearmanr(x, [r[f'r1_recal_{q}_acc'] - r['shift_acc'] for r in rows]).statistic:.2f}" for q in ("feat", "conv")) + " |")

if "est_K5_r3" in rows[0]:
    MARGIN = CFG["policy"]["recovery_margin_points"] / 100
    KP = [K for K in KS if K > 1]
    P("\n## 16. Stima a esclusione e policy di escalation\n")
    P("Stima a esclusione contro accuratezza vera sul test (Spearman e scarto assoluto medio in punti).\n")
    P("| K | Stato | rho | Scarto medio |\n|---|---|---|---|")
    for K in KP:
        for e, c in [("none", "shift"), ("feat", "r1_recal_feat"), ("conv", "r1_recal_conv")] + [(f"r2_{q}", f"r2K{K}_{q}") for q in STARTS] + [("r3", f"r3saK{K}")]:
            x, y = np.array([r[f"est_K{K}_{e}"] for r in rows]), np.array([r[f"{c}_acc"] for r in rows])
            P(f"| {K} | {c} | {spearmanr(x, y).statistic:.2f} | {100 * np.abs(x - y).mean():.1f} |")

    gapof = lambda r, c: r["gateway_ref_acc"] - r[f"{c}_acc"]
    PRE2 = CFG["policy"].get("second_threshold_on", "post") == "pre"
    PX2 = lambda x: "px_shift_d_cov" if PRE2 else f"px_r1_recal_{x}_d_cov"  # proxy della seconda soglia
    P(f"Seconda soglia della policy sul proxy {'di prima dell\'intervento (correzione fatta dopo il pilota)' if PRE2 else 'dopo il gradino 1 (regola originale)'}.\n")
    T = {}  # soglie del proxy fissate sulle altre coppie
    for x in ("conv", "feat"):
        for p in pairs:
            o = [r for r in rows if r["pair"] != p]
            T[(x, p)] = (thr(np.array([r["px_shift_d_cov"] for r in o]), np.array([100 * gapof(r, "shift") > REC for r in o])),
                         thr(np.array([r[PX2(x)] for r in o]), np.array([100 * gapof(r, f"r1_recal_{x}") > REC for r in o])))

    def policy(r, K, x, gate=True):
        """Restituisce (stato tenuto, gradino pagato, etichette chieste, chiede il gradino 4)."""
        t0, t1 = T[(x, r["pair"])]
        if gate and r["px_shift_d_cov"] < t0:
            return "shift", 0, False, False
        if gate and r[PX2(x)] < t1:
            return f"r1_recal_{x}", 1, False, False
        s = x if r[f"est_K{K}_{x}"] >= r[f"est_K{K}_none"] else "none"  # conferma o annulla il gradino 1
        cur, est, target = (f"r1_recal_{x}" if s == x else "shift"), r[f"est_K{K}_{s}"], r["source_val_acc"] - MARGIN
        if est >= target:
            return cur, 1, True, False
        if r[f"est_K{K}_r2_{s}"] >= est:
            cur, est = f"r2K{K}_{s}", r[f"est_K{K}_r2_{s}"]
        if est >= target:
            return cur, 2, True, False
        if r[f"est_K{K}_r3"] >= est:
            cur, est = f"r3saK{K}", r[f"est_K{K}_r3"]
        return cur, 3, True, est < target

    def oracle(r, K, x):
        c = [("shift", 0), (f"r1_recal_{x}", 1), (f"r2K{K}_none", 2), (f"r2K{K}_{x}", 2), (f"r3saK{K}", 3)]
        top = max(r[f"{n}_vacc"] for n, _ in c)
        n, g = next((n, g) for n, g in c if r[f"{n}_vacc"] >= top - 0.01)
        return n, g, g >= 2, False

    from scipy.stats import wilcoxon
    prm, PV = np.random.default_rng(0).permutation(len(rows)), {}  # PV: policy contro casuale a pari costo (differenza, p per riga, p per seed)
    for x, where in (("conv", "nodi senza NPU: riallineamento di ogni convoluzione"), ("feat", "nodo con NPU: riallineamento delle sole feature")):
        P(f"\nPolicy, {where}. Recuperate = righe con divario dal riferimento entro {REC} punti (per riga, descrittivo).\n")
        P("| K | Regola | Accuratezza | Recuperate | Gradino pagato medio | Chiede etichette | Arriva al gateway | Chiede il gradino 4 |\n|---|---|---|---|---|---|---|---|")
        for K in KP:
            byrung = lambda g: ["shift", f"r1_recal_{x}", f"r2K{K}_{x}", f"r3saK{K}"][g]
            pol = [policy(r, K, x) for r in rows]
            rules = [("policy", pol), ("etichette sempre", [policy(r, K, x, gate=False) for r in rows]),
                     ("sempre gradino 1", [(byrung(1), 1, False, False)] * len(rows)), ("sempre gradino 2", [(byrung(2), 2, True, False)] * len(rows)),
                     ("sempre gradino 3", [(byrung(3), 3, True, False)] * len(rows)), ("oracolo sulla validazione", [oracle(r, K, x) for r in rows]),
                     ("casuale a pari costo", [(byrung(pol[j][1]), pol[j][1], pol[j][1] >= 2, False) for j in prm])]
            accs = {}
            for name, dec in rules:
                acc = accs[name] = np.array([r[f"{d[0]}_acc"] for r, d in zip(rows, dec)])
                rec = np.mean([100 * (r["gateway_ref_acc"] - a) <= REC for r, a in zip(rows, acc)])
                P(f"| {K} | {name} | {100 * acc.mean():.1f} | {100 * rec:.0f}% | {np.mean([d[1] for d in dec]):.2f} | {100 * np.mean([d[2] for d in dec]):.0f}% | "
                  f"{100 * np.mean([d[1] == 3 for d in dec]):.0f}% | {100 * np.mean([d[3] for d in dec]):.0f}% |")
            dd = accs["policy"] - accs["casuale a pari costo"]
            PV[(x, K)] = (100 * dd.mean(), wilcoxon(dd).pvalue, wilcoxon([dd[[r["seed"] == s for r in rows]].mean() for s in seeds]).pvalue)
        K = KM
        P(f"\nPer coppia, K = {K}: gradino pagato medio dalla policy e accuratezza (policy / sempre gradino 3).\n")
        P("| Coppia | Gradino pagato | Chiede il gradino 4 | Accuratezza policy | Accuratezza gradino 3 |\n|---|---|---|---|---|")
        for p in pairs:
            Rp = [r for r in rows if r["pair"] == p]
            d = [policy(r, K, x) for r in Rp]
            P(f"| {p} | {np.mean([q[1] for q in d]):.2f} | {100 * np.mean([q[3] for q in d]):.0f}% | "
              f"{100 * np.mean([r[q[0] + '_acc'] for r, q in zip(Rp, d)]):.1f} | {100 * np.mean([r[f'r3saK{K}_acc'] for r in Rp]):.1f} |")
    # Holm sui confronti (classe di nodo x K): il p corretto e' il massimo cumulato di (m - rango) * p
    def holm_col(i):
        o = sorted(PV, key=lambda k: PV[k][i])
        return dict(zip(o, np.minimum(1, np.maximum.accumulate([(len(o) - j) * PV[k][i] for j, k in enumerate(o)]))))
    hr, hs = holm_col(1), holm_col(2)
    P("\nPolicy contro casuale a pari costo: differenza di accuratezza in punti, Wilcoxon appaiato per riga e sulle medie dei seed, corretto con Holm.\n")
    P("| Riallineamento | K | Differenza | p per riga | p sulle medie dei seed |\n|---|---|---|---|---|")
    for k in PV:
        P(f"| {k[0]} | {k[1]} | {PV[k][0]:+.1f} | {hr[k]:.3g} | {hs[k]:.3g} |")

if any(k[1].endswith("|stat") for k in W) and "est_K5_r3" in rows[0]:
    from zlib import crc32
    S = CFG["stream"]
    PRE, POST, POOL = S["pre_windows"], S["post_windows"], CFG["rung1"]["target_windows"]
    LAB, GW = CFG["labels"]["pool_windows"] + CFG["labels"]["delay_windows"], S["gateway_latency_windows"]

    def ph_stat(z):
        m = np.cumsum(z - S["ph_delta"])
        return m - np.minimum.accumulate(np.minimum(m, 0))

    def ks_stat(z, ref):  # distanza di Kolmogorov-Smirnov dal riferimento, ogni ks_step finestre
        rs, v = np.sort(ref), np.zeros(len(z))
        for t in range(S["ks_window"], len(z) + 1, S["ks_step"]):
            w = np.sort(z[t - S["ks_window"]:t])
            allv = np.concatenate([rs, w])
            v[t - 1] = np.abs(np.searchsorted(rs, allv, "right") / len(rs) - np.searchsorted(w, allv, "right") / len(w)).max()
        return v

    def psi_stat(z, ref):
        e = np.quantile(ref, np.linspace(0, 1, S["psi_bins"] + 1)[1:-1])
        q = np.full(S["psi_bins"], 1 / S["psi_bins"])
        v = np.zeros(len(z))
        for t in range(S["psi_window"], len(z) + 1):
            h = (np.bincount(np.searchsorted(e, z[t - S["psi_window"]:t]), minlength=S["psi_bins"]) + 0.5) / (S["psi_window"] + 0.5 * S["psi_bins"])
            v[t - 1] = ((h - q) * np.log(h / q)).sum()
        return v

    STAT = {"ph": lambda z, ref: ph_stat(z), "ks": ks_stat, "psi": psi_stat}
    cal = {}  # (seed, sorgente, variante) -> riferimento, tratto prima dello shift, soglie: dipende solo dal sorgente

    def calibrate(r):
        key = (r["seed"], r["source"], r["variant"])
        if key not in cal:
            g = np.random.default_rng(crc32("|".join(map(str, key)).encode()))  # seme stabile fra esecuzioni
            src = W[(r["seed"], f"src_{r['source']}|{r['variant']}|stat")]
            a, b, c = np.array_split(src[g.permutation(len(src))], 3)
            mu, sd = a.mean(), a.std() + 1e-9
            za, zb = (a - mu) / sd, (b - mu) / sd
            lim = {}
            for d in [d for d in S["detectors"] if "+" not in d]:
                mx = [STAT[d](g.choice(zb, PRE + POST), za).max() for _ in range(S["calibration_streams"])]
                lim[(d, d)] = np.quantile(mx, 1 - S["false_alarm_per_stream"])
            zpre = (g.choice(c, PRE) - mu) / sd
            # "a+b" scatta al primo dei due, ciascuno tarato sulla quota di falsi allarmi divisa; generatore a parte,
            # dopo il resto, cosi' i detector semplici restano identici alle campagne precedenti
            g2 = np.random.default_rng(crc32(("+|" + "|".join(map(str, key))).encode()))
            streams = [g2.choice(zb, PRE + POST) for _ in range(S["calibration_streams"])]
            for d in [d for d in S["detectors"] if "+" in d]:
                for q in d.split("+"):
                    lim[(d, q)] = np.quantile([STAT[q](z, za).max() for z in streams], 1 - S["false_alarm_per_stream"] / len(d.split("+")))
            cal[key] = (mu, sd, za, zpre, lim)
        return cal[key]

    det = defaultdict(dict)  # (seed, coppia, variante) -> {detector: (falso allarme prima dello shift, ritardo o None)}
    order = {}
    for r in rows:
        key = (r["seed"], r["pair"], r["variant"])
        mu, sd, za, zpre, lim = calibrate(r)
        tgt = W[(r["seed"], f"{r['pair']}|{r['variant']}|stat")]
        order[key] = np.random.default_rng(crc32(f"{key[0]}|{key[1]}".encode())).permutation(len(tgt))[:POST]
        z = np.concatenate([zpre, (tgt[order[key]] - mu) / sd])
        for d in S["detectors"]:
            hit = np.where(np.any([STAT[q](z, za) > lim[(d, q)] for q in d.split("+")], axis=0))[0]
            post = hit[hit >= PRE]
            det[key][d] = (bool(len(hit) and hit[0] < PRE), int(post[0] - PRE) if len(post) else None)

    P("\n## 17. Stream: rilevazione e accuratezza media dopo lo shift\n")
    P(f"Stream = {PRE} finestre del sorgente poi {POST} del target in ordine casuale (classi mescolate; l'ordine temporale delle "
      f"registrazioni non e' conservato). Statistica per finestra: scarto delle feature dal sorgente. Soglie tarate sul sorgente.\n")
    P("| Coppia | " + " | ".join(f"{d}: rilevati, ritardo mediano, falsi allarmi" for d in S["detectors"]) + " | Divario allo shift |\n|---|" + "---|" * (len(S["detectors"]) + 1))
    for p in pairs + ["tutte"]:
        ks_ = [k for k in det if p in (k[1], "tutte")]
        cells = []
        for d in S["detectors"]:
            dl = [det[k][d][1] for k in ks_]
            ok = [x for x in dl if x is not None]
            cells.append(f"{100 * len(ok) / len(dl):.0f}%, {np.median(ok) if ok else float('nan'):.0f}, {100 * np.mean([det[k][d][0] for k in ks_]):.0f}%")
        gp = np.mean([100 * gapof(r, "shift") for r in rows if p in (r["pair"], "tutte")])
        P(f"| {p} | " + " | ".join(cells) + f" | {gp:.1f} |")

    def curve(r, dec, x, td):
        """Correttezza finestra per finestra lungo lo stream, dato lo stato finale `dec` e il ritardo di rilevazione."""
        key = (r["seed"], r["pair"], r["variant"])
        w = lambda st: W[(r["seed"], f"{r['pair']}|{r['variant']}|{st}")][order[key]].astype(float)
        c = w("shift")
        if td is None or dec[1] == 0:
            return c
        n, r1 = len(c), w(f"r1_recal_{x}")
        c[min(n, td + POOL):] = r1[min(n, td + POOL):]  # gradino 1 appena raccolte le finestre
        if dec[2] or dec[1] >= 2:  # stato finale quando le etichette sono utilizzabili (piu' la latenza del gateway)
            t = min(n, td + LAB + (GW if dec[1] == 3 else 0))
            c[t:] = w(dec[0])[t:]
        return c

    EN = CFG.get("energy", {})
    classes = [("conv", "nodo su CPU", EN.get("n6_cpu", {}).get("alpha"), "fp32"), ("feat", "nodo con NPU", EN.get("n6_npu", {}).get("alpha"), "int8")]
    K = KM
    for x, where, alpha, prec in classes:
        sel = lambda v: alpha is None or (v.endswith(prec) and (v.startswith("full") if alpha == 1.0 else v.startswith(f"a{alpha}_")))
        for scope, Rs in (("tutte le varianti", rows), (f"alpha = {alpha} scelto dal budget di energia, {prec}", [r for r in rows if sel(r["variant"])])):
            if not Rs:
                continue
            byrung = lambda g: ["shift", f"r1_recal_{x}", f"r2K{K}_{x}", f"r3saK{K}"][g]
            pol = [policy(r, K, x) for r in Rs]
            prm2 = np.random.default_rng(0).permutation(len(Rs))
            rules = [("nessun intervento", [("shift", 0, False, False)] * len(Rs)), ("policy", pol),
                     ("sempre gradino 1", [(byrung(1), 1, False, False)] * len(Rs)), ("sempre gradino 2", [(byrung(2), 2, True, False)] * len(Rs)),
                     ("sempre gradino 3", [(byrung(3), 3, True, False)] * len(Rs)), ("oracolo sulla validazione", [oracle(r, K, x) for r in Rs]),
                     ("casuale a pari costo", [(byrung(pol[j][1]), pol[j][1], pol[j][1] >= 2, False) for j in prm2])]
            P(f"\nAccuratezza media sulle {POST} finestre dopo lo shift, {where}, {scope} ({len(Rs)} righe), K = {K}, detector {S['detector']}.\n")
            P("| Regola | Con il detector | Rilevazione immediata | Stato finale | Gradino pagato medio |\n|---|---|---|---|---|")
            for name, dec in rules:
                a = np.mean([curve(r, d, x, det[(r["seed"], r["pair"], r["variant"])][S["detector"]][1]).mean() for r, d in zip(Rs, dec)])
                b = np.mean([curve(r, d, x, 0).mean() for r, d in zip(Rs, dec)])
                P(f"| {name} | {100 * a:.1f} | {100 * b:.1f} | {100 * np.mean([r[d[0] + '_acc'] for r, d in zip(Rs, dec)]):.1f} | {np.mean([d[1] for d in dec]):.2f} |")
            P("\nLa stessa policy con ciascun detector: " + ", ".join(
                f"{d} {100 * np.mean([curve(r, q, x, det[(r['seed'], r['pair'], r['variant'])][d][1]).mean() for r, q in zip(Rs, pol)]):.1f}" for d in S["detectors"]) + ".")

    if len(sys.argv) > 2:  # scala completa: l'esito del gradino 4 (episodi di rung4.py) agganciato a stream e policy
        import rung4 as G
        from scipy.stats import wilcoxon
        EPF, CL = Path(sys.argv[2]), S.get("cloud_latency_windows", 0)
        EP = {(e["episode"], e["method"]): e for e in json.loads(EPF.read_text()) if e.get("rep", 0) == 0}
        NAMES = {"llm": "pianificatore", "llm_no_memory": "pianificatore senza memoria", "llm_no_hw": "pianificatore senza contesto hardware",
                 "llm_single_shot": "pianificatore a colpo singolo", "grid": "griglia", "random": "casuale", "table": "tabella", "bayesian": "bayesiana",
                 "fixed_recipe_20_labels": "ricetta fissa con 20 etichette", "oracle_estimate": "oracolo sulla stima", "oracle_test": "oracolo sul test"}
        P("\n## 18. Scala completa: stream, detector, policy, gradini da 0 a 4, costi\n")
        P(f"Episodi del gradino 4 da `{EPF.parent.name}/{EPF.name}`. Variante sul nodo per classe: {G.R4['deployed']}. Il gradino 4 entra dove la "
          f"policy lo chiede, con la ricetta scelta da ciascun metodo; il suo stato vale da quando le etichette sono utilizzabili piu' la latenza "
          f"del gateway ({GW} finestre) e del cloud ({CL}). Il detector e' un fattore dell'esperimento (deciso il 2026-11-22): una tabella per detector, piu' la rilevazione immediata come riferimento; un drift non rilevato non paga nulla e resta allo stato dello shift. K = {KM}. Energia netta per inferenza del modello che resta "
          f"sul nodo. Energia degli interventi sul nodo: gradino 1 e scambio dei pesi misurati, gradino 2 = passo misurato x passi della ricetta. "
          f"Byte calcolati dalle dimensioni dei contenuti. p: Wilcoxon appaiato sullo stato finale contro la policy senza gradino 4, corretto con Holm.\n")
        eps = {}
        for x, node in (("conv", "n6_cpu"), ("feat", "n6_npu")):
            var, e0 = f"{G.R4['deployed'][node]}_{G.R4['precision'][node]}", G.energy(node, G.rung3_recipe(node))[0]
            ek, a0, CO = (lambda r: f"{r['source']}|s{r['seed']}|{r['pair']}|{node}"), str(G.rung3_recipe(node)["alpha"]), CFG["cost"]
            Rs = [r for r in rows if r["variant"] == var and (ek(r), "grid") in EP]
            if not Rs:
                continue
            pol = [policy(r, KM, x) for r in Rs]

            def run(r, dec, m, d):
                """Per riga, con il detector `d` ("immediata" = rilevazione alla finestra dello shift): (accuratezza sullo stream,
                rilevato, stato finale, gradino, etichette, addestramenti, energia per inferenza, energia degli interventi sul
                nodo in mJ, byte verso il nodo, byte dal nodo). Un drift non rilevato non paga nulla e resta com'e'."""
                key = (r["seed"], r["pair"], r["variant"])
                td = 0 if d == "immediata" else det[key][d][1]
                if td is None or dec[1] == 0:
                    return curve(r, dec, x, None).mean(), td is not None, r["shift_acc"], 0, 0, 0, e0, 0.0, 0, 0
                lab, tr = KM if dec[2] else 0, int(dec[1] == 3)
                ca, fin, rung, en = curve(r, dec, x, td), r[dec[0] + "_acc"], dec[1], e0
                if m and dec[3]:
                    e = EP[(ek(r), m)]
                    if ek(r) not in eps:
                        eps[ek(r)] = G.Episode(EPF.parent, r["source"], r["seed"], r["pair"], node)
                    i = G.INDEX[e["chosen"]]
                    w = eps[ek(r)].win[i][order[key]].astype(float)
                    ca[min(len(ca), td + LAB + GW + CL):] = w[min(len(ca), td + LAB + GW + CL):]
                    fin, rung, en = eps[ek(r)].acc[i], 4, G.energy(node, G.RECIPES[i])[0]
                    # gli oracoli guardano lo spazio intero: etichette della ricetta scelta, addestramenti non contati
                    lab, tr = max(e["labels"], e["labels_chosen"]), float("nan") if m.startswith("oracle") else 1 + e["attempts"]
                al = str(G.RECIPES[i]["alpha"] if rung == 4 else G.rung3_recipe(node)["alpha"])
                gw = rung >= 3  # i pesi nuovi arrivano dal gateway: finestre del pool in salita, aggiornamento in discesa
                ei = ((rung >= 1) * EN[node]["rung1_net_uj"][a0] + (rung >= 2) * CO["rung2_step_net_uj"] * CO["rung2_steps"] + gw * EN[node]["swap_net_uj"][al]) / 1000
                return ca.mean(), True, fin, rung, lab, tr, en, ei, gw * CO["update_bytes"][node][al], gw * CO["pool_upload_bytes"]

            r3 = [(f"r3saK{KM}", 3, True, False)] * len(Rs)
            rules = [("nessun intervento", [("shift", 0, False, False)] * len(Rs), None), ("sempre gradino 3", r3, None), ("policy senza gradino 4", pol, None)]
            rules += [(f"policy + {NAMES[m]}", pol, m) for m in NAMES if all((ek(r), m) in EP for r in Rs)]
            ref = np.array([r["gateway_ref_acc"] for r in Rs])
            P(f"\n### {node}, variante {var}: {len(Rs)} drift, la policy chiede il gradino 4 in {sum(d[3] for d in pol)}\n")
            for d in S["detectors"] + ["immediata"]:  # il detector e' un fattore dell'esperimento: una tabella per detector
                res = {name: np.array([run(r, q, m, d) for r, q in zip(Rs, dec)], dtype=float) for name, dec, m in rules}
                base = res["policy senza gradino 4"][:, 2]
                pv = {n: wilcoxon(v[:, 2], base).pvalue for n, v in res.items() if n.startswith("policy +") and np.any(v[:, 2] != base)}
                holm = {n: min(1.0, max((len(pv) - j) * q for j, (_, q) in enumerate(sorted(pv.items(), key=lambda t: t[1])[:k + 1])))
                        for k, (n, _) in enumerate(sorted(pv.items(), key=lambda t: t[1]))}
                P(f"\nDetector {d}: rilevati {100 * res['sempre gradino 3'][:, 1].mean():.0f}% dei drift.\n")
                P("| Regola | Stream | Stato finale | Recuperati | Gradino pagato | Etichette per classe | Addestramenti sul gateway | Arriva al cloud | Energia per inferenza uJ | Energia degli interventi mJ | kB verso il nodo | kB dal nodo | p |\n" + "|---" * 13 + "|")
                for name, v in res.items():
                    P((f"| {name} | {100 * v[:, 0].mean():.1f} | {100 * v[:, 2].mean():.1f} | {100 * np.mean(100 * (ref - v[:, 2]) <= REC):.0f}% | "
                       f"{v[:, 3].mean():.2f} | {v[:, 4].mean():.1f} | {v[:, 5].mean():.2f} | {100 * np.mean(v[:, 3] == 4):.0f}% | {v[:, 6].mean():.1f} | {v[:, 7].mean():.1f} | "
                       f"{v[:, 8].mean() / 1000:.1f} | {v[:, 9].mean() / 1000:.1f} | " + (f"{holm[name]:.3f}" if name in holm else "-") + " |").replace("nan", "-"))

(R / "report.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
