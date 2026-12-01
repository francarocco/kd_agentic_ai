"""Gradino 4: pianificatore e baseline a pari tentativi (ticket 30 e 31).

Due stadi. `table` addestra, per ogni coppia sorgente->target, tutte le ricette dello spazio di
[rung4] e ne salva stima a esclusione, validazione e test: e' l'unico stadio che addestra, e gira sul
cluster. `plan` fa lavorare su quella tabella il pianificatore e le baseline: gli strumenti leggono la
tabella, quindi ogni metodo vede gli stessi numeri e l'oracolo e' gratis. Uso, dalla radice:

    python3 cwru/rung4.py table     # cluster
    python3 cwru/rung4.py plan      # baseline; con ANTHROPIC_API_KEY (o risposte in cache) anche l'LLM
    python3 cwru/rung4.py report
    python3 cwru/rung4.py smoke     # giro minimo, con un pianificatore finto al posto dell'API

Un episodio e' (sorgente, seme, coppia, classe di nodo). Uscite in runs/cwru/rung4-<hash>/.
"""
import copy, hashlib, itertools, json, os, sys, threading, time, zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ladder as P  # noqa: E402

# RUNG4_MODEL, RUNG4_EFFORT, RUNG4_SEEDS: solo per le prove; la campagna usa i valori di [rung4] e tutti i semi
R4 = dict(P.CFG["rung4"], model=os.environ.get("RUNG4_MODEL", P.CFG["rung4"]["model"]), effort=os.environ.get("RUNG4_EFFORT", P.CFG["rung4"]["effort"]))
NODES = list(R4["deployed"])
BASE_FL = next(k for k, v in R4["first_layers"].items() if v == P.CFG["model"]["layers"][0])
KEYS = ("first_layer", "alpha", "origin", "kd", "teacher_layers", "teacher_epochs", "labels_per_class")
K_MAIN = P.CFG["labels"]["per_class_main"]
MARGIN = P.CFG["policy"]["recovery_margin_points"] / 100
COMPILE = json.loads((HERE / "rung4_compile.json").read_text())["cells"]
SMOKE = False
# dollari per token di claude-opus-5-5 (listino di novembre 2026): servono al tetto di spesa e al rapporto
USD = {"input_tokens": 4e-6, "output_tokens": 20e-6, "cache_creation_input_tokens": 5e-6, "cache_read_input_tokens": 0.2e-6}


def all_recipes():
    out = []
    for fl, tl, te, K in itertools.product(R4["first_layers"], R4["teacher_layers"], R4["teacher_epochs"], R4["labels_per_class"]):
        t = dict(first_layer=fl, teacher_layers=tl, teacher_epochs=te, labels_per_class=K)
        out.append(dict(t, alpha=1.0, origin="full", kd="none"))  # alpha = 1: lo student e' il teacher adattato
        out += [dict(t, alpha=a, origin=o, kd=k) for a in P.CFG["model"]["alphas"] if a < 1 for o in R4["origins"] for k in R4["kd"]
                if k == "sa_wo" or (tl, te) == ("all", P.R3_EPOCHS)]
    return out


def rid(r):
    if r["kd"] in ("sa_w", "ce_src"):  # il teacher senza sorgente non c'entra: un solo punto per le sue due leve
        r = dict(r, teacher_layers="all", teacher_epochs=P.R3_EPOCHS)
    return "|".join(str(r[k]) for k in KEYS)


RECIPES = all_recipes()
INDEX = {rid(r): i for i, r in enumerate(RECIPES)}


def rung3_recipe(node):
    """La ricetta fissa del gradino 3 e' un punto dello spazio: variante sul nodo, tutto il teacher, SA-Entropy4 con sorgente."""
    name = R4["deployed"][node]
    r = dict(first_layer=BASE_FL, teacher_layers="all", teacher_epochs=P.R3_EPOCHS, labels_per_class=K_MAIN)
    if name == "full":
        return dict(r, alpha=1.0, origin="full", kd="none")
    return dict(r, alpha=float(name.split("_")[0][1:]), origin=name.split("_")[1], kd="sa_w")


def energy(node, r):
    """Energia netta per inferenza (uJ) e se e' misurata: le misure di [energy] per forma del primo
    strato e larghezza. Una forma senza misura ricade su una stima per MAC, segnalata come tale."""
    a, E = str(r["alpha"]), P.CFG["energy"][node]["measured"]
    if r["first_layer"] == BASE_FL:
        return E[a][2], True
    if f"measured_{r['first_layer']}" in P.CFG["energy"][node]:
        return P.CFG["energy"][node][f"measured_{r['first_layer']}"][a][2], True
    base, new = COMPILE[f"{BASE_FL}|{a}"]["conv_macc"], COMPILE[f"{r['first_layer']}|{a}"]
    sw = new["conv_macc"][0] if new["epochs"]["pure_sw"] else 0
    cpu_per_mac = P.CFG["energy"]["n6_cpu"]["measured"]["1.0"][2] / sum(COMPILE[f"{BASE_FL}|1.0"]["conv_macc"])
    return E[a][2] * (sum(new["conv_macc"]) - sw) / sum(base) + sw * cpu_per_mac, False


def allowed(node, r):
    return energy(node, r)[0] <= P.CFG["energy"][node]["budget_net_uj"]


# ───────────────────────────── stadio 1: tabella delle ricette ─────────────────────────────

def adapt_teacher4(full, Xp, Xl, yl, seed, layers, epochs):
    """Teacher riallineato sul pool e rifinito sulle etichette. "all" e' il passo del gradino 3; con
    "head" e "last_block" gli altri strati e le statistiche di normalizzazione restano ferme."""
    t = P.adabn(full, Xp)
    with torch.no_grad():
        acc = float(P.accuracy(t(Xl), yl))  # prima della rifinitura, per le regole entropy4
    if layers == "all":
        P.train(t, Xl, yl, Xl, yl, seed, epochs=epochs)
        return t, acc
    params = list(t.head.parameters()) + (list(t.convs[-1].parameters()) + list(t.bns[-1].parameters()) if layers == "last_block" else [])
    opt, g = torch.optim.Adam(params, lr=P.LR), torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(Xl), generator=g)
        for i in range(0, len(perm), P.BATCH):
            loss = F.cross_entropy(t(Xl[perm[i:i + P.BATCH]]), yl[perm[i:i + P.BATCH]])
            opt.zero_grad(); loss.backward(); opt.step()
    return t, acc


def student(r, nets, teacher, tacc, Xs, ys, Xp, Xl, yl, seed):
    """sa_wo: SA-Entropy4 col teacher adattato sul target; sa_w: col teacher riaddestrato con sorgente;
    ce_src: riaddestramento con sorgente, senza teacher."""
    if r["alpha"] == 1.0:
        return teacher, float("nan"), float("nan")
    net = nets[f"a{r['alpha']}_{r['origin']}"]
    if r["kd"] == "ce_src":
        return P.adapt_src(net, Xs, ys, Xp, Xl, yl, seed), 0.0, float("nan")
    if r["kd"] == "sa_w":
        teacher = P.adapt_src(nets["full"], Xs, ys, Xp, Xl, yl, seed)
    sel = P.sa_select(teacher, net, Xp, Xl, yl)
    return P.distill_src(net, teacher, Xs, ys, Xp, Xl, yl, sel["beta"], sel["temperature"], seed), sel["beta"], sel["temperature"]


def table_task(args):
    source, seed, pi, out = args
    torch.set_num_threads(1)
    t0 = time.time()
    choices = json.loads((P.ROOT / "runs" / "cwru" / R4["kd_choices_from"] / "kd_choices.json").read_text()) if P.COMPARE else {}
    fam = {}
    for fl, first in R4["first_layers"].items():  # una famiglia di modelli sul sorgente per forma del primo strato
        P.FIRST = None if fl == BASE_FL else first
        fam[fl] = P.variants_for(source, seed, choices)
    recs, d, mu, sd, fs, D, _, _ = fam[BASE_FL]
    pair, spec, pert = P.pairs_for(source)[pi]
    t = P.target_data(recs, spec, pert, seed, fs)
    Xa, ya = P.tens(t["adapt"][0], mu, sd), torch.from_numpy(t["adapt"][1])
    Xt, yt = P.tens(t["test"][0], mu, sd), torch.from_numpy(t["test"][1])
    pool = torch.randperm(len(Xa), generator=torch.Generator().manual_seed(seed))[:P.CFG["rung1"]["target_windows"]]
    xu, yu = Xa[pool], ya[pool]  # come nel pilota: le finestre del nodo dopo la rilevazione
    rest = torch.ones(len(Xa), dtype=torch.bool); rest[pool] = False
    Xv, yv = Xa[rest], ya[rest]
    labs = {}
    for K in sorted(set(R4["labels_per_class"]) | {K_MAIN}):
        lab = P.few_shot(yu, K, torch.Generator().manual_seed(seed + K))
        Xl, yl = xu[lab], yu[lab]
        nf, pos = min(K, P.CFG["policy"]["max_folds"]), torch.zeros(len(yl), dtype=torch.long)
        for c in range(len(P.CLASSES)):
            i = torch.where(yl == c)[0]
            pos[i] = torch.arange(len(i)) % nf
        labs[K] = (Xl, yl, pos)

    n, C = len(RECIPES), len(P.CLASSES)
    col = {k: np.full((2, n), np.nan) for k in ("est", "vacc", "acc", "f1", "tacc", "beta", "tau")}
    estc, win = np.full((2, n, C), np.nan), np.zeros((2, n, len(yt)), dtype=bool)
    tsrc = {}  # accuratezza sul test del teacher riaddestrato con sorgente, per primo strato e numero di etichette
    todo = [i for i, r in enumerate(RECIPES) if not SMOKE or (r["labels_per_class"] == K_MAIN and r["teacher_epochs"] == P.R3_EPOCHS and r["teacher_layers"] != "last_block")]
    for fl, tl, te, K in itertools.product(R4["first_layers"], R4["teacher_layers"], R4["teacher_epochs"], R4["labels_per_class"]):
        mine = [i for i in todo if (RECIPES[i]["first_layer"], RECIPES[i]["teacher_layers"], RECIPES[i]["teacher_epochs"], RECIPES[i]["labels_per_class"]) == (fl, tl, te, K)]
        if not mine:
            continue
        P.FIRST = None if fl == BASE_FL else R4["first_layers"][fl]
        nets, (Xl, yl, pos) = fam[fl][6], labs[K]
        if (tl, te) == ("all", P.R3_EPOCHS):
            ts = P.adapt_src(nets["full"], D[0], D[1], xu, Xl, yl, seed)
            with torch.no_grad():
                tsrc[f"teacher_src_acc_{fl}_K{K}"] = P.accuracy(ts(Xt), yt)
        fits = [None] + list(range(1 if SMOKE else int(pos.max()) + 1))  # tutte le etichette, poi un turno escluso alla volta
        hit, tot = np.zeros((2, n, C)), np.zeros(C)
        for j in fits:
            tr = torch.ones(len(yl), dtype=torch.bool) if j is None else pos != j
            teacher, tacc = adapt_teacher4(nets["full"], xu, Xl[tr], yl[tr], seed, tl, te)
            if j is not None:
                tot += np.bincount(yl[~tr].numpy(), minlength=C)
            for i in mine:
                model, beta, tau = student(RECIPES[i], nets, teacher, tacc, D[0], D[1], xu, Xl[tr], yl[tr], seed)
                for q in (0, 1):
                    with torch.no_grad():
                        m = P.Folded(model, xu, bool(q))  # int8 ricalibrato sulle finestre target, come al gradino 3
                        if j is None:
                            pred = m(Xt).argmax(1)
                            win[q, i] = (pred == yt).numpy()
                            col["acc"][q, i], col["f1"][q, i] = float((pred == yt).float().mean()), P.macro_f1(pred, yt)
                            col["vacc"][q, i], col["tacc"][q, i], col["beta"][q, i], col["tau"][q, i] = P.accuracy(m(Xv), yv), tacc, beta, tau
                        else:
                            ok = (m(Xl[~tr]).argmax(1) == yl[~tr]).numpy()
                            hit[q, i] += np.bincount(yl[~tr].numpy(), weights=ok, minlength=C)
        for i in mine:
            estc[:, i] = hit[:, i] / tot
            col["est"][:, i] = hit[:, i].sum(1) / tot.sum()

    # sommario del drift per la variante che stava sul nodo, con le stesse grandezze del pilota
    P.FIRST = None
    nets = fam[BASE_FL][6]
    calib = D[0][torch.randperm(len(D[0]), generator=torch.Generator().manual_seed(seed))[:512]]
    ref = copy.deepcopy(nets["full"])  # riferimento del gateway: modello pieno rifinito su tutto il blocco
    P.train(ref, Xa, ya, Xa, ya, seed, epochs=P.EPOCHS // 2)
    Xl, yl, pos = labs[K_MAIN]
    ctx, extra = {}, {}
    for node in NODES:
        name, quant = R4["deployed"][node], R4["precision"][node] == "int8"
        with torch.no_grad():
            m = P.Folded(nets[name], calib, quant)
            c = {"source_val_acc": P.accuracy(m(D[2]), D[3]), "d_cov": m.proxies(xu)["d_cov"], **m.distances(xu)}
            starts = [("none", m), ("feat", m.recal_features(xu))] + ([] if quant else [("conv", m.recal_every_conv(xu))])  # con la NPU solo le feature
        for st, m1 in starts:
            with torch.no_grad():
                c[f"est_{st}"], c[f"acc_{st}"] = P.accuracy(m1(Xl), yl), P.accuracy(m1(Xt), yt)
            m2 = m1.retrain_head(Xl, yl, seed)
            with torch.no_grad():
                c[f"acc_r2_{st}"] = P.accuracy(m2(Xt), yt)
            c[f"est_r2_{st}"] = sum(int((m1.retrain_head(Xl[pos != j], yl[pos != j], seed)(Xl[pos == j]).argmax(1) == yl[pos == j]).sum())
                                    for j in range(int(pos.max()) + 1)) / len(yl)
        ctx[node] = c
        if name != "full" and not SMOKE:  # ricerca JSA rifatta sul target: 12 distillazioni, tetto di costo
            teacher, _ = adapt_teacher4(nets["full"], xu, Xl, yl, seed, "all", P.R3_EPOCHS)
            js, _ = P.kd_search_target(nets[name], teacher, xu, Xl, yl, seed)
            with torch.no_grad():
                extra[f"jsat_{node}"] = (P.Folded(js, xu, quant)(Xt).argmax(1) == yt).numpy()
    with torch.no_grad():
        extra["gateway_ref"] = (ref(Xt).argmax(1) == yt).numpy()
    np.savez_compressed(out / f"table_{source}_s{seed}_{pair}.npz", win=np.packbits(win, axis=-1), n_test=len(yt), rec=t["test"][2],
                        estc=estc, **col, **extra, **tsrc)
    (out / f"ctx_{source}_s{seed}_{pair}.json").write_text(json.dumps({"ctx": ctx, "seconds": time.time() - t0, "recipes": len(todo)}))
    return source, seed, pair, time.time() - t0


# ───────────────────────────── stadio 2: episodi sulla tabella ─────────────────────────────

class Episode:
    def __init__(self, out, source, seed, pair, node):
        T = np.load(out / f"table_{source}_s{seed}_{pair}.npz")
        q = int(R4["precision"][node] == "int8")
        self.key, self.node = f"{source}|s{seed}|{pair}|{node}", node
        self.source, self.seed, self.pair = source, seed, pair
        self.est, self.estc, self.vacc, self.acc, self.tacc, self.beta, self.tau = (T[k][q] for k in ("est", "estc", "vacc", "acc", "tacc", "beta", "tau"))
        self.win = np.unpackbits(T["win"][q], axis=-1)[:, :int(T["n_test"])].astype(bool)
        self.rec, self.ref = T["rec"], T["gateway_ref"]
        self.jsat = float(T[f"jsat_{node}"].mean()) if f"jsat_{node}" in T else None
        self.ctx = json.loads((out / f"ctx_{source}_s{seed}_{pair}.json").read_text())["ctx"][node]
        self.r3 = INDEX[rid(rung3_recipe(node))]
        self.space = [i for i, r in enumerate(RECIPES) if allowed(node, r) and not np.isnan(self.est[i])]
        self.target = self.ctx["source_val_acc"] - MARGIN
        self.triggered = bool(self.est[self.r3] < self.target)  # la regola della policy per salire dal gradino 3

    def summary(self):
        c = self.ctx
        s = {"source_validation_accuracy": round(c["source_val_acc"], 3), "recovery_margin": MARGIN,
             "d_cov": round(c["d_cov"], 4), "d_feat": round(c["d_feat"], 3), "d_conv": round(c["d_conv"], 3),
             "estimate_no_intervention": round(c["est_none"], 3),
             "estimate_rung1": {st: round(c[f"est_{st}"], 3) for st in ("feat", "conv") if f"est_{st}" in c},
             "estimate_rung2": {st: round(c[f"est_r2_{st}"], 3) for st in ("none", "feat", "conv") if f"est_r2_{st}" in c},
             "estimate_rung3": round(float(self.est[self.r3]), 3), "rung3_recipe": rung3_recipe(self.node),
             "labels_per_class_already_available": K_MAIN}
        return s

    def choose(self, tried):
        """Regola comune: fra gradino 3 e tentativi, chi recupera con meno etichette; se nessuno recupera,
        la stima piu' alta. A parita' resta il gradino 3."""
        cands = [self.r3] + [i for i in tried if i is not None and i in self.space]
        ok = [i for i in cands if self.est[i] >= self.target]
        if ok:
            return min(ok, key=lambda i: (RECIPES[i]["labels_per_class"], -self.est[i], cands.index(i)))
        return max(cands, key=lambda i: (self.est[i], -cands.index(i)))

    def result(self, method, tried, chosen=None, **more):
        rule = self.choose(tried)
        c = rule if chosen is None else chosen
        return dict(episode=self.key, source=self.source, seed=self.seed, pair=self.pair, node=self.node, method=method,
                    triggered=self.triggered, tried=[None if i is None else rid(RECIPES[i]) for i in tried], attempts=len(tried),
                    chosen=rid(RECIPES[c]), chosen_is_rung3=c == self.r3, est=float(self.est[c]), acc=float(self.acc[c]),
                    acc_rule=float(self.acc[rule]), labels=max([K_MAIN] + [RECIPES[i]["labels_per_class"] for i in tried if i is not None]),
                    labels_chosen=RECIPES[c]["labels_per_class"], ref_acc=float(self.ref.mean()), rung3_acc=float(self.acc[self.r3]), **more)


class Env:
    """Gli strumenti del gateway visti dal pianificatore. Il limite dei tentativi lo impone il codice."""

    def __init__(self, ep, hw=True):
        self.ep, self.hw, self.tried, self.done, self.bad = ep, hw, [], None, 0

    def compile(self, first_layer, alpha):
        cell = COMPILE[f"{first_layer}|{alpha}"]
        r = dict(first_layer=first_layer, alpha=alpha)
        e, measured = energy(self.ep.node, r)
        budget = P.CFG["energy"][self.ep.node]["budget_net_uj"]
        return {"node": self.ep.node, "epochs": cell["epochs"], "energy_net_uj": round(e, 1), "energy_measured_on_board": measured,
                "budget_net_uj": budget, "within_budget": e <= budget, "stedgeai_report": cell["report"] if self.ep.node == "n6_npu" else "not applicable: this node runs the network on the CPU"}

    def train(self, **r):
        if len(self.tried) >= R4["max_attempts"]:
            return {"error": "no attempts left: call finish"}
        if r["alpha"] == 1.0:
            r = dict(r, origin="full", kd="none")
        if rid(r) not in INDEX or np.isnan(self.ep.est[INDEX[rid(r)]]):
            self.bad += 1
            if self.bad < 2:  # un errore di forma non consuma il tentativo, il secondo di fila si'
                return {"error": "recipe outside the search space (for alpha < 1 origin must be pruned or distilled and kd cannot be none)"}
            self.tried.append(None)
            return {"error": "recipe outside the search space again: attempt consumed", "attempts_left": R4["max_attempts"] - len(self.tried)}
        self.bad, i = 0, INDEX[rid(r)]
        left = R4["max_attempts"] - len(self.tried) - 1
        if i not in self.ep.space:
            self.tried.append(None)
            return {"error": "the node cannot run this recipe within its energy budget: attempt consumed", "attempts_left": left}
        self.tried.append(i)
        return {"id": f"t{len(self.tried)}", "attempts_left": left, "labels_per_class_used": r["labels_per_class"],
                "teacher_accuracy_on_labels_before_finetuning": round(float(self.ep.tacc[i]), 3),
                "kd_beta": None if np.isnan(self.ep.beta[i]) else round(float(self.ep.beta[i]), 3),
                "kd_temperature": None if np.isnan(self.ep.tau[i]) else round(float(self.ep.tau[i]), 2)}

    def evaluate(self, id):
        k = int(id[1:]) - 1 if id[:1] == "t" and id[1:].isdigit() else -1
        if not 0 <= k < len(self.tried) or self.tried[k] is None:
            return {"error": f"unknown id {id}"}
        i = self.tried[k]
        return {"id": id, "leave_out_estimate": round(float(self.ep.est[i]), 3), "target_to_recover": round(self.ep.target, 3),
                "per_class": {c: round(float(v), 2) for c, v in zip(P.CLASSES, self.ep.estc[i])}}

    def finish(self, choice, note):
        k = int(choice[1:]) - 1 if choice[:1] == "t" and choice[1:].isdigit() else -1
        if choice != "rung3" and (not 0 <= k < len(self.tried) or self.tried[k] is None):
            return {"error": f"unknown choice {choice}: use rung3 or the id of a trained attempt"}
        self.done = (self.ep.r3 if choice == "rung3" else self.tried[k], note)
        return {"ok": True}


def rng_for(ep, salt):
    return np.random.default_rng(zlib.crc32(f"{ep.key}|{salt}".encode()))


def variant(base, **ch):
    r = dict(base, **ch)
    return dict(r, origin="full", kd="none") if r["alpha"] == 1.0 else r


def grid_points(ep):
    """Tre punti fissati prima: uno per leva principale (etichette, teacher, alpha), a partire dal gradino 3."""
    b = rung3_recipe(ep.node)
    lower = max((a for a in P.CFG["model"]["alphas"] if a < b["alpha"]), default=b["alpha"])
    small = variant(b, alpha=lower, origin="distilled", kd="sa_w")
    other = variant(b, kd="sa_wo") if b["kd"] == "sa_w" else variant(b, teacher_layers="head")  # con sorgente gli strati del teacher non sono una leva
    return [INDEX[rid(r)] for r in (variant(b, labels_per_class=10), other, small)]


def features(ep, i):
    r = RECIPES[i]
    one = [float(r[k] == v) for k, vals in (("first_layer", list(R4["first_layers"])), ("origin", ["full"] + R4["origins"]), ("kd", ["none"] + R4["kd"]),
                                            ("teacher_layers", R4["teacher_layers"])) for v in vals]
    return one + [r["alpha"], r["teacher_epochs"] / 30, r["labels_per_class"] / 20, ep.ctx["d_cov"] * 10, ep.ctx["est_none"], float(ep.est[ep.r3])]


def bayes(ep, registry):
    """Surrogato gaussiano sugli episodi passati e sui tentativi gia' fatti; tre proposte per miglioramento atteso."""
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel
    X = [f for e in registry for f in e["features"]]
    y = [v for e in registry for v in e["ests"]]
    tried, rng = [], rng_for(ep, "bayes")
    for _ in range(R4["max_attempts"]):
        cand = [i for i in ep.space if i not in tried and i != ep.r3]
        if len(y) < 3:
            i = int(rng.choice(cand))
        else:
            gp = GaussianProcessRegressor(Matern(nu=2.5) + WhiteKernel(1e-2), normalize_y=True, random_state=0).fit(np.array(X), np.array(y))
            mu, sd = gp.predict(np.array([features(ep, c) for c in cand]), return_std=True)
            best = max([float(ep.est[ep.r3])] + [float(ep.est[t]) for t in tried])
            z = (mu - best) / np.maximum(sd, 1e-9)
            i = cand[int(np.argmax((mu - best) * norm.cdf(z) + sd * norm.pdf(z)))]
        tried.append(i); X.append(features(ep, i)); y.append(float(ep.est[i]))
    return tried


def table_baseline(ep, registry):
    """La ricetta che negli episodi passati ha recuperato piu' spesso, poi la seconda, poi la terza."""
    score = {}
    for e in registry:
        for r, est in zip(e["tried"], e["ests"]):
            s = score.setdefault(r, [0, 0.0]); s[0] += est >= e["target"]; s[1] += est
    rank = [INDEX[r] for r in sorted(score, key=lambda r: (-score[r][0], -score[r][1])) if INDEX[r] in ep.space and INDEX[r] != ep.r3]
    return (rank + [i for i in grid_points(ep) if i not in rank])[:R4["max_attempts"]]


def baselines(ep, registry=None):
    out = [ep.result("rung3", []), ep.result("fixed_recipe_20_labels", [INDEX[rid(variant(rung3_recipe(ep.node), labels_per_class=20))]]),
           ep.result("grid", grid_points(ep)),
           ep.result("random", [int(i) for i in rng_for(ep, "random").choice([i for i in ep.space if i != ep.r3], R4["max_attempts"], replace=False)]),
           ep.result("oracle_estimate", [], chosen=max(ep.space, key=lambda i: (ep.est[i] >= ep.target, -RECIPES[i]["labels_per_class"] if ep.est[i] >= ep.target else 0, ep.est[i]))),
           ep.result("oracle_target_validation", [], chosen=max(ep.space, key=lambda i: ep.vacc[i])),
           ep.result("oracle_test", [], chosen=max(ep.space, key=lambda i: ep.acc[i]))]
    if ep.jsat is not None:
        out.append(dict(ep.result("jsa_search_on_target", []), acc=ep.jsat, acc_rule=ep.jsat, attempts=12, chosen="jsa_search_on_target", chosen_is_rung3=False))
    if registry is not None:
        out += [ep.result("table", table_baseline(ep, registry)), ep.result("bayesian", bayes(ep, registry))]
    return out


# ───────────────────────────── pianificatore ─────────────────────────────

def tool_defs(arm):
    recipe = {"first_layer": {"type": "string", "enum": list(R4["first_layers"])}, "alpha": {"type": "number", "enum": P.CFG["model"]["alphas"]},
              "origin": {"type": "string", "enum": ["full"] + R4["origins"]}, "kd": {"type": "string", "enum": ["none"] + R4["kd"]},
              "teacher_layers": {"type": "string", "enum": R4["teacher_layers"]}, "teacher_epochs": {"type": "integer", "enum": R4["teacher_epochs"]},
              "labels_per_class": {"type": "integer", "enum": R4["labels_per_class"]}}
    obj = lambda props: {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    if arm == "llm_single_shot":
        return [{"name": "propose", "strict": True, "input_schema": obj({"recipes": {"type": "array", "items": obj(recipe)}, "note": {"type": "string"}}),
                 "description": f"Submit up to {R4['max_attempts']} recipes at once. They are trained and evaluated after you answer; you will not see the results."}]
    tools = [
        {"name": "compile", "input_schema": obj({k: recipe[k] for k in ("first_layer", "alpha")}),
         "description": "Compile a backbone shape for this node. Returns where each layer runs, the energy per inference against the node's budget and the compiler report. Free."},
        {"name": "train", "input_schema": obj(recipe),
         "description": "Run a recipe on the gateway: adapt the teacher on the target labels, distil the student, quantise it for the node. One attempt. For alpha = 1.0 the student is the adapted teacher: use origin \"full\" and kd \"none\"."},
        {"name": "evaluate", "input_schema": obj({"id": {"type": "string"}}),
         "description": "Leave-out accuracy estimate of a trained attempt on the target labels, overall and per class. Free."},
        {"name": "finish", "input_schema": obj({"choice": {"type": "string"}, "note": {"type": "string"}}),
         "description": "Close the episode. choice is the id of the attempt to deploy, or \"rung3\" to keep the fixed recipe. note is one line for the registry."}]
    return [dict(t, strict=True) for t in tools if not (arm == "llm_no_hw" and t["name"] == "compile")]


KD_NOTES = {  # che cosa fa ogni valore, non quale conviene: le baseline non leggono testo
    "none": "Only with alpha 1.0 and origin \"full\": the student is the teacher adapted on the target labels.",
    "sa_wo": "Distillation from the teacher adapted on the target labels only; teacher_layers and teacher_epochs act on this teacher. "
             "The distillation weight and temperature are set by rule from the teacher's entropy and the student's accuracy on the labels. "
             "The student's loss also includes a small batch of labelled source windows.",
    "sa_w": "Same distillation rule and student loss, but the teacher is retrained on source data together with the target labels. teacher_layers and teacher_epochs are ignored.",
    "ce_src": "No teacher: the student is retrained on source data together with the target labels. teacher_layers and teacher_epochs are ignored."}
assert set(KD_NOTES) == {"none", *R4["kd"]}


def first_message(ep, arm, registry):
    space = {"first_layer": R4["first_layers"], "alpha": P.CFG["model"]["alphas"], "origin": R4["origins"], "kd": R4["kd"],
             "teacher_layers": R4["teacher_layers"], "teacher_epochs": R4["teacher_epochs"], "labels_per_class": R4["labels_per_class"]}
    msg = {"drift": ep.summary(), "search_space": space, "kd_options": KD_NOTES, "max_attempts": R4["max_attempts"],
           "registry": [{k: e[k] for k in ("drift", "attempts", "chosen", "note")} for e in registry]}
    if arm != "llm_no_hw":
        E = P.CFG["energy"][ep.node]
        msg["node"] = {"class": ep.node, "backbone_runs_on": "NPU, int8" if ep.node == "n6_npu" else "CPU, FP32", "head_runs_on": "CPU, FP32",
                       "energy_budget_net_uj_per_inference": E["budget_net_uj"],
                       "measured_net_uj_per_inference_by_alpha": {fl: {a: v[2] for a, v in E[k].items()} for fl, k in
                                                                  [(BASE_FL, "measured")] + [(f, f"measured_{f}") for f in R4["first_layers"] if f"measured_{f}" in E]}}
    return json.dumps(msg, sort_keys=True, indent=1)


class Planner:
    """Chiamate alla Messages API con cache su disco: stessa richiesta, stessa risposta, senza API."""

    def __init__(self, out, client=None):
        self.dir, self.client, self.system = out / "llm", client, (HERE / "rung4_prompt.md").read_text()
        self.dir.mkdir(exist_ok=True)
        # tetto sulla spesa nuova di questa esecuzione: le risposte gia' in cache non costano e non contano
        self.spent, self.cap, self.lock = 0.0, float(os.environ.get("RUNG4_MAX_USD", 10)), threading.Lock()

    def call(self, params, rep):
        key = hashlib.sha256(json.dumps([params, rep], sort_keys=True).encode()).hexdigest()[:24]
        f = self.dir / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())
        if self.client is None:
            raise RuntimeError("risposta non in cache e nessuna chiave: imposta ANTHROPIC_API_KEY")
        if self.spent >= self.cap:  # SystemExit: non deve finire nel ramo "pianificatore saltato"
            raise SystemExit(f"tetto di spesa raggiunto: {self.spent:.2f} dollari (RUNG4_MAX_USD={self.cap:g})")
        resp = self.client.messages.create(**params)  # nessun modello di ripiego: l'identita' del modello fa parte dell'esperimento
        rec = {"key": key, "date": datetime.now(timezone.utc).isoformat(), "model": resp.model, "effort": R4["effort"], "rep": rep,
               "stop_reason": resp.stop_reason, "usage": resp.usage.model_dump(exclude_none=True),
               "content": [b.model_dump(exclude_none=True) for b in resp.content], "request": params}
        f.write_text(json.dumps(rec))
        with self.lock:
            self.spent += sum(USD.get(k, 0) * v for k, v in rec["usage"].items() if isinstance(v, int))
        return rec

    def episode(self, ep, arm, registry, rep=0):
        env, usage, calls = Env(ep, hw=arm != "llm_no_hw"), {}, 0
        messages = [{"role": "user", "content": first_message(ep, arm, registry)}]
        base = dict(model=R4["model"], max_tokens=16000, system=self.system, tools=tool_defs(arm), output_config={"effort": R4["effort"]})
        if arm != "llm_single_shot":  # cache del prompt: i turni successivi rileggono il primo messaggio; a colpo singolo sarebbe solo un sovrapprezzo
            base["cache_control"] = {"type": "ephemeral"}
        note, status = "", "ok"
        for _ in range(4 * R4["max_attempts"] + 4):
            rec = self.call(dict(base, messages=messages), rep)
            calls += 1
            for k, v in rec["usage"].items():
                if isinstance(v, int):
                    usage[k] = usage.get(k, 0) + v
            messages.append({"role": "assistant", "content": rec["content"]})  # blocchi restituiti invariati, anche quelli di ragionamento
            uses = [b for b in rec["content"] if b["type"] == "tool_use"]
            if rec["stop_reason"] not in ("tool_use", "end_turn") or (not uses and status == "nudged"):
                status = f"stopped:{rec['stop_reason']}"
                break
            if not uses:
                status = "nudged"
                messages.append({"role": "user", "content": "Close the episode with the finish tool." if arm != "llm_single_shot" else "Answer with the propose tool."})
                continue
            results = []
            for b in uses:
                if b["name"] == "propose":
                    for r in b["input"]["recipes"][:R4["max_attempts"]]:
                        env.bad = 1  # a colpo singolo un errore di forma non si puo' correggere: consuma
                        env.train(**r)
                    env.done, note = (ep.choose(env.tried), b["input"]["note"]), b["input"]["note"]
                    res = {"ok": True}
                else:
                    res = getattr(env, b["name"])(**b["input"])
                results.append({"type": "tool_result", "tool_use_id": b["id"], "content": json.dumps(res), **({"is_error": True} if "error" in res else {})})
            if env.done:
                status, note = "ok", env.done[1]
                break
            messages.append({"role": "user", "content": results})
        else:
            status = "turn_limit"
        chosen = env.done[0] if env.done else None  # senza chiusura esplicita vale la regola comune
        return ep.result(arm, env.tried, chosen=chosen, status=status, calls=calls, note=note, usage=usage, rep=rep)


class FakeClient:
    """Solo per `smoke`: un pianificatore finto che prova il ciclo senza API (compila, addestra, valuta, chiude)."""

    class _Obj:
        def __init__(self, d):
            self.__dict__.update(d)

        def model_dump(self, exclude_none=True):
            return {k: v for k, v in self.__dict__.items()}

    def __init__(self):
        self.messages = self

    def create(self, **p):
        turn = sum(m["role"] == "assistant" for m in p["messages"])
        r3 = json.loads(p["messages"][0]["content"])["drift"]["rung3_recipe"]
        names = [t["name"] for t in p["tools"]]
        if "propose" in names:
            plan = [("propose", {"recipes": [dict(r3, teacher_layers="head")], "note": "finto"})]
        else:
            plan = [("compile", {"first_layer": r3["first_layer"], "alpha": r3["alpha"]}), ("train", dict(r3, teacher_layers="head")),
                    ("evaluate", {"id": "t1"}), ("finish", {"choice": "t1", "note": "finto"})]
            plan = [x for x in plan if x[0] in names]
        name, inp = plan[min(turn, len(plan) - 1)]
        return self._Obj({"model": "fake", "stop_reason": "tool_use", "usage": self._Obj({"input_tokens": 1, "output_tokens": 1}),
                          "content": [self._Obj({"type": "tool_use", "id": f"tu{turn}", "name": name, "input": inp})]})


def registry_entry(ep, res):
    idx = [INDEX[r] for r in res["tried"] if r is not None]
    return {"drift": ep.summary(), "attempts": [{"recipe": RECIPES[i], "estimate": round(float(ep.est[i]), 3)} for i in idx],
            "chosen": res["chosen"], "note": res.get("note", ""), "pair": ep.pair, "target": ep.target,
            "tried": [rid(RECIPES[i]) for i in idx], "ests": [float(ep.est[i]) for i in idx], "features": [features(ep, i) for i in idx]}


# ───────────────────────────── esecuzione ─────────────────────────────

def out_dir():
    h = hashlib.sha256(b"".join((HERE / f).read_bytes() for f in ("ladder-config.toml", "ladder.py", "rung4.py", "rung4_compile.json", "rung4_prompt.md"))
                       + (P.ROOT / "kd_agentic_ai" / "rules.py").read_bytes()).hexdigest()[:12]
    d = P.ROOT / "runs" / "cwru" / ("rung4-smoke" if SMOKE else os.environ.get("RUNG4_DIR", f"rung4-{h}"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def tasks(out):
    srcs = ["load1"] if SMOKE else list(P.SOURCES)
    seeds = [int(x) for x in os.environ["RUNG4_SEEDS"].split(",")] if os.environ.get("RUNG4_SEEDS") else P.seeds()
    return [(s, seed, pi, out) for s in srcs for seed in seeds for pi in range(len(P.pairs_for(s)))]


def plan(out):
    eps = [Episode(out, s, seed, P.pairs_for(s)[pi][0], node) for s, seed, pi, _ in tasks(out) for node in NODES
           if (out / f"table_{s}_s{seed}_{P.pairs_for(s)[pi][0]}.npz").exists()]
    live = not SMOKE or os.environ.get("RUNG4_LIVE")  # RUNG4_LIVE: il giro di prova chiama l'API vera
    client = None if live else FakeClient()
    if live and (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        import anthropic
        client = anthropic.Anthropic()
    planner, rows, usable = Planner(out, client), [], True
    pool = ThreadPoolExecutor(1 if SMOKE else 8)  # le chiamate all'API sono attese di rete: in parallelo per episodio
    try:  # primo passaggio: memoria vuota (e' anche l'ablation); da qui nasce il registro
        first = dict(zip([ep.key for ep in eps], pool.map(lambda ep: planner.episode(ep, "llm_no_memory", []), eps)))
    except RuntimeError as e:
        print("pianificatore saltato:", e)
        first, usable = {}, False
    rows += list(first.values())
    def one(ep):
        registry, res = None, []
        if usable:  # episodi delle altre coppie dello stesso seme e della stessa classe di nodo, in ordine fisso
            registry = [registry_entry(o, first[o.key]) for o in eps if o.seed == ep.seed and o.node == ep.node and o.pair != ep.pair]
            res = [planner.episode(ep, arm, registry) for arm in ("llm", "llm_no_hw", "llm_single_shot")]
        return res + baselines(ep, registry)

    for res in pool.map(one, eps):
        rows += res
    if usable and not SMOKE and not os.environ.get("RUNG4_SEEDS"):  # variabilita' delle risposte: alcuni episodi ripetuti
        pick = np.random.default_rng(0).permutation(len(eps))[:R4["repeat_episodes"]]
        for i in pick:
            reg = [registry_entry(o, first[o.key]) for o in eps if o.seed == eps[i].seed and o.node == eps[i].node and o.pair != eps[i].pair]
            rows += [planner.episode(eps[i], "llm", reg, rep) for rep in range(1, R4["repeats"])]
    name = os.environ.get("RUNG4_EPISODES", "episodes.json")
    (out / name).write_text(json.dumps(rows, indent=1))
    print("episodi:", len(eps), "righe:", len(rows), "->", out / name, f"; spesa nuova {planner.spent:.2f} dollari")


def report(out):
    from scipy.stats import wilcoxon
    allrows = json.loads((out / os.environ.get("RUNG4_EPISODES", "episodes.json")).read_text())
    rows = [r for r in allrows if r.get("rep", 0) == 0]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    by = {m: {r["episode"]: r for r in rows if r["method"] == m} for m in methods}
    lines = []
    for name, keep in (("tutti gli episodi", lambda r: True), ("episodi in cui la policy sale al gradino 4", lambda r: r["triggered"])):
        eps = [e for e, r in by["rung3"].items() if keep(r)]
        lines += [f"\n## {name} ({len(eps)})\n", "| Metodo | Accuratezza | Recuperati | Etichette | Tentativi | Cambia ricetta | p contro gradino 3 (Holm) |", "|---|---|---|---|---|---|---|"]
        cells, pv = {}, {}
        for m in methods:
            rs = [by[m][e] for e in eps if e in by[m]]
            if not rs:
                continue
            a, b = np.array([r["acc"] for r in rs]), np.array([by["rung3"][r["episode"]]["acc"] for r in rs])
            if len(rs) > 5 and np.any(a != b):
                pv[m] = wilcoxon(a, b).pvalue
            rec = np.mean([r["acc"] >= r["ref_acc"] - P.CFG["criteria"]["recovery_gap_points"] / 100 for r in rs])
            cells[m] = f"| {m} | {a.mean() * 100:.1f} | {rec * 100:.0f}% | {np.mean([r['labels_chosen'] for r in rs]):.1f} | {np.mean([r['attempts'] for r in rs]):.1f} | {np.mean([not r['chosen_is_rung3'] for r in rs]) * 100:.0f}% | "
        hp = P.holm(pv)  # famiglia: i metodi di questa tabella contro il gradino 3
        lines += [c + (f"{hp[m]:.3g}" if m in hp else "-") + " |" for m, c in cells.items()]
    llm = [r for r in allrows if "usage" in r]
    if llm:
        tin = sum(r["usage"].get(k, 0) for r in llm for k in USD if k != "output_tokens")  # con la cache l'ingresso sta in tre voci
        tout, usd = sum(r["usage"].get("output_tokens", 0) for r in llm), sum(USD[k] * r["usage"].get(k, 0) for r in llm for k in USD)
        lines.append(f"\nChiamate all'LLM: {sum(r['calls'] for r in llm)}; token in ingresso {tin}, in uscita {tout}; {usd:.2f} dollari a listino; stati: {dict(zip(*np.unique([r['status'] for r in llm], return_counts=True)))}")
    txt = "\n".join(lines)
    (out / os.environ.get("RUNG4_EPISODES", "episodes.json").replace(".json", "-report.md")).write_text(txt)
    print(txt)


def main(cmd):
    global SMOKE
    if cmd == "smoke":
        SMOKE = P.SMOKE = True
        P.EPOCHS = 2
    out = out_dir()
    if cmd in ("table", "smoke"):
        todo = [t for t in tasks(out) if not (out / f"ctx_{t[0]}_s{t[1]}_{P.pairs_for(t[0])[t[2]][0]}.json").exists()]
        if SMOKE:
            done = map(table_task, todo)
        else:
            ex = ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 7)))
            done = ex.map(table_task, todo)
        for s, seed, pair, sec in done:
            print("fatto", s, seed, pair, f"{sec:.0f} s", flush=True)
    if cmd in ("plan", "smoke"):
        plan(out)
    if cmd in ("report", "smoke"):
        report(out)
    if SMOKE:  # autocontrollo: il limite dei tentativi e il budget di energia li impone il codice
        ep = Episode(out, *tasks(out)[0][:2], P.pairs_for(tasks(out)[0][0])[0][0], "n6_cpu")
        env, r3 = Env(ep), rung3_recipe("n6_cpu")
        assert "error" in env.train(**dict(r3, alpha=1.0)) and env.tried == [None], "alpha = 1.0 sul nodo CPU deve consumare il tentativo"
        assert "error" in env.train(**dict(r3, kd="none")) and len(env.tried) == 1, "il primo errore di forma non consuma"
        assert "id" in env.train(**r3) and "id" in env.train(**dict(r3, teacher_layers="head")) and "error" in env.train(**r3)
        assert len(env.tried) == R4["max_attempts"] and "error" in env.finish("t1", "") and "ok" in env.finish("t2", "")
        print("autocontrollo degli strumenti: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
