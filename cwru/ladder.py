"""Pilota CWRU: quanto recupera ogni gradino, per tipo di shift e per variante.

Gli student distillati usano le regole entropy4 di kd_agentic_ai/rules.py, invariate. Tutti i
valori vengono da ladder-config.toml. Uso, dalla radice del repository:

    python3 cwru/ladder.py search   # ricerca JSA di lambda e tau (confronto) + griglia di controllo
    python3 cwru/ladder.py run      # addestra le varianti e misura su ogni coppia sorgente->target
    python3 cwru/ladder.py check    # controllo di completezza, senza leggere gli effetti
    python3 cwru/ladder.py smoke    # giro minimo per provare la catena

Dati in data/CWRU_full (cwru/cwru_download.py) o in $CWRU_ROOT. Uscite in runs/cwru/pilot-<hash>/.
"""
import copy, csv, hashlib, json, math, os, subprocess, sys, tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.signal import decimate, resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from kd_agentic_ai import rules  # noqa: E402  (solo funzioni pure sui logit: niente torchvision)

CFG_PATH = HERE / "ladder-config.toml"
CFG = tomllib.loads(CFG_PATH.read_text())
DATA = Path(os.environ.get("CWRU_ROOT", ROOT / "data" / "CWRU_full"))
COMPARE = CFG["distillation"]["compare_with_search"]
R3 = CFG["rung3"]
CLASSES = CFG["data"]["classes"]
WIN = CFG["data"]["window"]
# Non stanno nella configurazione perche' non sono scelte dei ticket: iperparametri di addestramento.
EPOCHS, LR, BATCH = 30, 1e-3, 64
R3_EPOCHS = 30  # gradino 3: passate sul pool di finestre target
SMOKE = False


# ───────────────────────────── dati ─────────────────────────────

def manifest():
    return list(csv.DictReader(open(DATA / "manifest.csv")))


_SIG = {}


def signal(row, channel):
    """Segnale a 12 kHz di una registrazione. Si legge solo la variabile con l'id del file."""
    key = (row["path"], channel)
    if key not in _SIG:
        m = loadmat(DATA / row["path"])
        x = m[f"X{int(row['file_id']):03d}_{channel}_time"].ravel().astype(np.float64)
        if row["set"] == "normal":  # registrati a 48 kHz (verificato da check_normal_fs)
            x = decimate(x, 4, ftype="fir", zero_phase=True)
        _SIG[key] = x.astype(np.float32)
    return _SIG[key]


def check_normal_fs():
    """I file sani non dichiarano la frequenza. A 48 kHz la fondamentale dell'albero e le prime
    armoniche cadono dove ci sono picchi; se il file fosse a 12 kHz quei punti sarebbero a un quarto
    di giro, senza picchi (sui file noti a 12 kHz il rapporto picco/fondo li' vale 1-2)."""
    out = {}
    for row in manifest():
        if row["set"] != "normal":
            continue
        x = loadmat(DATA / row["path"])[f"X{int(row['file_id']):03d}_DE_time"].ravel()
        rpm = {0: 1797, 1: 1772, 2: 1750, 3: 1730}[int(row["load_hp"])]
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        ratios = []
        for k in (1, 2, 3):
            b = int(round(k * rpm / 60 / 48000 * len(x)))
            ratios.append(float(spec[b - 3:b + 4].max() / np.median(spec[max(1, b - 200):b + 200])))
        out[row["label"]] = 48000 if min(ratios) > 5 else 12000
    assert set(out.values()) == {48000}, f"frequenza dei file sani non confermata: {out}"
    return out


def recordings(spec):
    """Elenco (riga, canale) di un regime. spec: load, diam (None = tutti), set, channel."""
    d = CFG["data"]
    rows = []
    for r in manifest():
        load, diam = int(r["load_hp"]), int(r["diameter_mils"])
        if spec.get("load") is not None and load != spec["load"]:
            continue
        if r["set"] == "normal":
            rows.append((r, spec.get("normal_channel", spec["channel"])))
        elif r["set"] == spec["set"]:
            diams = [spec["diam"]] if spec.get("diam") is not None else d["diameters_mils"]
            if diam in diams and (r["cls"] != "OR" or r["or_position"] == d["or_position"]):
                rows.append((r, spec["channel"]))
    return rows


def blocks(n):
    """Indici di campione dei blocchi contigui addestramento/validazione/test, con margine."""
    gap = CFG["data"]["split_gap_windows"] * WIN
    a, b = int(n * CFG["data"]["split"][0]), int(n * (CFG["data"]["split"][0] + CFG["data"]["split"][1]))
    return {"train": (0, a), "val": (a + gap, b), "test": (b + gap, n)}


def windows(x, stride):
    n = (len(x) - WIN) // stride + 1
    if n <= 0:
        return np.zeros((0, WIN), np.float32)
    idx = np.arange(n)[:, None] * stride + np.arange(WIN)[None]
    return x[idx]


def perturb(x, kind, level, rng, full_scale):
    if kind == "noise_snr_db":
        return x + rng.normal(0, np.sqrt(np.mean(x ** 2) / 10 ** (level / 10)), len(x)).astype(np.float32)
    if kind == "adc_bits":
        q = 2 ** (level - 1) - 1
        return (np.clip(np.round(x / full_scale * q), -q, q) / q * full_scale).astype(np.float32)
    if kind == "resample_hz":
        return resample_poly(x, level, CFG["data"]["fs_hz"]).astype(np.float32) if level != CFG["data"]["fs_hz"] else x
    return x


def build(recs, parts, stride_for, rng, pert=None, full_scale=1.0, *, paths=False, adaptation_only=False):
    """parts: funzione (riga) -> {nome partizione: nome blocco | (frazione inizio, frazione fine)}."""
    out = {}
    for row, ch in recs:
        x = signal(row, ch)
        for part, blk in parts(row).items():
            lo, hi = blocks(len(x))[blk] if isinstance(blk, str) else (int(len(x) * blk[0]), int(len(x) * blk[1]))
            if adaptation_only and part == "test":
                # Preserve the ladder's RNG sequence for subsequent adaptation recordings.
                if pert and pert[0] == "noise_snr_db":
                    rng.standard_normal(hi - lo)
                continue
            seg = x[lo:hi]
            if pert:
                seg = perturb(seg, pert[0], pert[1], rng, full_scale)
            w = windows(seg, stride_for(part))
            X, y, r = out.setdefault(part, ([], [], []))
            X.append(w); y.append(np.full(len(w), CLASSES.index(row["cls"]))); r.append(np.full(len(w), row["path"] if paths else int(row["file_id"])))
    res = {}
    for part, (X, y, r) in out.items():
        X, y, r = np.concatenate(X), np.concatenate(y), np.concatenate(r)
        n = min((y == c).sum() for c in range(len(CLASSES)))  # stesso numero di finestre per classe
        keep = np.concatenate([rng.permutation(np.where(y == c)[0])[:n] for c in range(len(CLASSES))])
        res[part] = (X[keep], y[keep], r[keep])
    return res


def tens(X, mu, sd):
    return torch.from_numpy((X - mu) / sd).float().unsqueeze(1)


SOURCES = {}
for _a, _b in CFG["shifts"]["load"]:
    SOURCES[f"load{_a}"] = {"set": CFG["data"]["set"], "channel": CFG["data"]["channel"], "load": _a}
for _a, _b in CFG["shifts"]["severity"]:
    SOURCES[f"sev{_a}"] = {"set": CFG["data"]["set"], "channel": CFG["data"]["channel"], "diam": _a}
SOURCES["all"] = {"set": CFG["data"]["set"], "channel": CFG["data"]["channel"]}


def pairs_for(source):
    """Coppie sorgente->target del pilota che partono da questo regime sorgente."""
    s, base, out = CFG["shifts"], SOURCES[source], []
    for a, b in s["load"]:
        if source == f"load{a}":
            out.append((f"load_{a}to{b}", dict(base, load=b), None))
    for a, b in s["severity"]:
        if source == f"sev{a}":
            out.append((f"severity_{a}to{b}", dict(base, diam=b), None))
    if source == "all":
        for kind in ("noise_snr_db", "adc_bits", "resample_hz"):
            out += [(f"{kind}_{lv}", base, (kind, lv)) for lv in s[kind]]
        for a, b in s["sensor_position"]:
            out.append((f"sensor_{a}to{b}", dict(base, channel=b), None))
        ob = s["other_bearing"]
        for d in ob["diameters_mils"]:
            out.append((f"other_bearing_{d}", dict(base, set=ob["set"], channel=ob["channel"], diam=d,
                                                   normal_channel=CFG["data"]["channel"]), None))
    return out


def source_data(source, seed):
    rng = np.random.default_rng(seed)
    recs = recordings(SOURCES[source])
    d = build(recs, lambda r: {"train": "train", "val": "val", "test": "test"},
              lambda p: CFG["data"]["train_stride"] if p == "train" else WIN, rng)
    mu, sd = float(d["train"][0].mean()), float(d["train"][0].std())
    fs = float(np.abs(d["train"][0]).max())
    return recs, d, mu, sd, fs


def target_partitions(source_recs, spec, seed):
    """File mai visti dal sorgente: meta' per adattare, meta' per il test. File condivisi: il blocco
    di validazione per adattare e il blocco di test per il test, mai gli istanti di addestramento."""
    seen = {r["path"] for r, _ in source_recs}
    gap = CFG["data"]["split_gap_windows"] * WIN

    def parts(row):
        if row["path"] in seen:
            return {"adapt": "val", "test": "test"}
        n = len(signal(row, "DE"))
        return {"adapt": (0.0, 0.5), "test": (0.5 + gap / n, 1.0)}

    return recordings(spec), parts


def target_data(source_recs, spec, pert, seed, full_scale):
    recs, parts = target_partitions(source_recs, spec, seed)
    return build(recs, parts, lambda p: WIN, np.random.default_rng(1000 + seed), pert, full_scale)


# ───────────────────────────── modello ─────────────────────────────

FIRST = None  # gradino 4: forma alternativa del primo strato [canali, kernel, passo]; None = quella di [model]


def layers():
    return [FIRST or CFG["model"]["layers"][0]] + CFG["model"]["layers"][1:]


def widths(alpha):
    return [max(1, int(round(c * alpha))) for c, _, _ in layers()]


class Net(nn.Module):
    def __init__(self, alpha):
        super().__init__()
        ch, cin = widths(alpha), 1
        self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
        for cout, (_, k, s) in zip(ch, layers()):
            self.convs.append(nn.Conv1d(cin, cout, k, s, padding=1 if k == 3 else 0))
            self.bns.append(nn.BatchNorm1d(cout))
            cin = cout
        self.head = nn.Linear(cin, len(CLASSES))

    def forward(self, x):
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x)))
        return self.head(x.mean(-1))


def accuracy(logits, y):
    return float((logits.argmax(1) == y).float().mean())


def train(model, Xtr, ytr, Xva, yva, seed, epochs=None, kd=None, lr=LR):
    """Addestra e tiene i pesi con la migliore accuratezza di validazione. kd = (logit teacher, lambda, tau)."""
    epochs = epochs or EPOCHS
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state = -1.0, None
    for _ in range(max(1, epochs)):
        model.train(True)
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            out = model(Xtr[b])
            loss = F.cross_entropy(out, ytr[b])
            if kd is not None:
                zt, lam, tau = kd
                ld = F.kl_div(F.log_softmax(out / tau, 1), F.softmax(zt[b] / tau, 1), reduction="batchmean") * tau * tau
                loss = (1 - lam) * loss + lam * ld
            opt.zero_grad(); loss.backward(); opt.step()
        model.train(False)
        with torch.no_grad():
            acc = accuracy(model(Xva), yva)
        if acc > best:
            best, best_state = acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.train(False)
    return best


def prune(full, alpha):
    """Potatura strutturata: in ogni strato restano i canali con norma L1 maggiore, fino alla larghezza alpha."""
    small, keep_in = Net(alpha), torch.arange(1)
    for i, (conv, bn) in enumerate(zip(full.convs, full.bns)):
        n = small.convs[i].out_channels
        keep = conv.weight.detach().abs().sum((1, 2)).topk(n).indices.sort().values
        small.convs[i].weight.data = conv.weight.data[keep][:, keep_in].clone()
        small.convs[i].bias.data = conv.bias.data[keep].clone()
        for name in ("weight", "bias", "running_mean", "running_var"):
            getattr(small.bns[i], name).data = getattr(bn, name).data[keep].clone()
        keep_in = keep
    small.head.weight.data = full.head.weight.data[:, keep_in].clone()
    small.head.bias.data = full.head.bias.data.clone()
    return small


# ─────────────────── distillazione: regole entropy4 e, per confronto, ricerca JSA ───────────────────

def entropy4_select(teacher, student_alpha, Xva, yva, acc=None):
    """Beta e temperatura dalle regole entropy4, fissati una volta prima dell'addestramento.
    acc: accuratezza del teacher stimata altrove (gradino 3: sulle K etichette); i logit di Xva
    servono allora solo per l'entropia, e yva puo' mancare."""
    e = CFG["distillation"]["entropy4"]
    with torch.no_grad():
        logits = teacher(Xva)
    k = len(CLASSES)
    acc = accuracy(logits, yva) if acc is None else acc
    rel = rules.get_reliability_from_accuracy(acc, k)
    beta = rules.get_beta_from_reliability(rel, e["entropy4_reliability_saturation"])
    count = lambda m: sum(p.numel() for p in m.parameters())
    ratio = count(Net(student_alpha)) / count(teacher)
    q = rules.clip(rel * math.sqrt(ratio), 0.0, 1.0)
    sel = rules.final_entropy_target_and_temperature(logits, q, k, rules.final_entropy_settings(e, k))
    return dict(sel, beta=beta, reliability=rel, capacity_ratio=ratio, teacher_validation_accuracy=acc)


def entropy_table(zt):
    """Temperatura per ogni entropia normalizzata della griglia, dai logit del teacher."""
    d = CFG["distillation"]["search"]
    taus = np.geomspace(d["temperature_range"][0], d["temperature_range"][1], 80)
    ent = []
    for t in taus:
        p = F.softmax(zt / t, 1)
        ent.append(float((-(p * p.clamp_min(1e-12).log()).sum(1) / np.log(zt.shape[1])).mean()))
    ent = np.maximum.accumulate(np.array(ent))
    return lambda e: float(np.interp(e, ent, taus)), {f"{e:.2f}": float(np.interp(e, ent, taus)) for e in d["entropy_grid"]}


def kd_trial(alpha, D, zt_tr, tau, lam, seed, frac=1.0):
    Xtr, ytr, Xva, yva = D
    torch.manual_seed(seed)
    return train(Net(alpha), Xtr, ytr, Xva, yva, seed, epochs=int(round(EPOCHS * frac)), kd=(zt_tr, lam, tau))


def kd_search(alpha, D, teacher, grid=False):
    """Sonda a tre entropie con lambda = 1, poi raffinamento 3x3. Restituisce la configurazione scelta."""
    d = CFG["distillation"]["search"]
    reps = 1 if SMOKE else d["repetitions"]
    with torch.no_grad():
        zt_tr, zt_va = teacher(D[0]), teacher(D[2])
    tau_of, table = entropy_table(zt_va)
    log = {"table": table, "probe": {}, "refine": {}, "grid": {}}

    def score(e, lam, frac=1.0):
        return float(np.mean([kd_trial(alpha, D, zt_tr, tau_of(e), lam, 100 + r, frac) for r in range(reps)]))

    for e in d["probe_entropies"]:
        log["probe"][f"{e:.2f}"] = score(e, d["probe_lambda"], d["probe_epoch_fraction"])
    e0 = float(max(log["probe"], key=log["probe"].get))
    lo, hi = min(d["entropy_grid"]), max(d["entropy_grid"])
    for e in sorted({round(min(hi, max(lo, e0 + k * d["refine_entropy_step"])), 2) for k in (-1, 0, 1)}):
        for lam in d["refine_lambdas"]:
            log["refine"][f"{e:.2f}|{lam}"] = score(e, lam)
    vals = log["refine"]
    if (max(vals.values()) - min(vals.values())) * 100 < d["flat_surface_points"]:
        choice, log["flat"] = (e0, 1.0), True  # superficie piatta: si preferisce non usare etichette
    else:
        e, lam = max(vals, key=vals.get).split("|")
        choice, log["flat"] = (float(e), float(lam)), False
    if grid:
        for e in d["entropy_grid"]:
            for lam in d["control_grid"]["lambdas"]:
                log["grid"][f"{e:.2f}|{lam}"] = score(e, lam)
    log["choice"] = {"entropy": choice[0], "lambda": choice[1], "tau": tau_of(choice[0])}
    return log


# ─────────────────── forma piegata, int8 simulato, gradino 1 ───────────────────

def _corr(f):
    f = (f - f.mean(0)) / f.std(0).clamp_min(1e-6)
    return f.T @ f / len(f)


class Folded:
    """Rete con la normalizzazione fusa nelle convoluzioni. quant=True simula l'int8 post-training:
    pesi simmetrici per canale, attivazioni a 8 bit; la testa resta in virgola mobile (gira sulla CPU)."""

    def __init__(self, net, calib, quant):
        self.W, self.b, self.cfg = [], [], []
        for conv, bn in zip(net.convs, net.bns):
            s = bn.weight.data / torch.sqrt(bn.running_var + bn.eps)
            W = conv.weight.data * s[:, None, None]
            if quant:
                sc = W.abs().amax((1, 2), keepdim=True).clamp_min(1e-8) / 127
                W = torch.round(W / sc).clamp(-127, 127) * sc
            self.W.append(W); self.b.append((conv.bias.data - bn.running_mean) * s + bn.bias.data)
            self.cfg.append((conv.stride[0], conv.padding[0]))
        self.hW, self.hb, self.quant = net.head.weight.data.clone(), net.head.bias.data.clone(), quant
        n = len(self.W)
        self.corr, self.fcorr, self.act = [None] * n, None, [None] * n
        self.in_q = None
        if quant:  # calibrazione sul blocco di addestramento del sorgente
            lo, hi = float(calib.quantile(0.0001)), float(calib.quantile(0.9999))
            self.in_q = (lo, (hi - lo) / 255)
            x = self._qin(calib)
            for i in range(n):
                x = F.relu(F.conv1d(x, self.W[i], self.b[i], *self.cfg[i]))
                self.act[i] = float(x.flatten()[::7].quantile(0.9999)) / 255
                x = self._qact(x, i)
        self.src = self.stats(calib)  # statistiche del sorgente, per il riallineamento
        self.src_corr = _corr(self.features(calib))
        self.src_pred = torch.bincount(self(calib).argmax(1), minlength=len(CLASSES)).float() / len(calib)

    def _qin(self, x):
        lo, sc = self.in_q
        return torch.round((x - lo) / sc).clamp(0, 255) * sc + lo

    def _qact(self, x, i):
        return torch.round(x / self.act[i]).clamp(0, 255) * self.act[i]

    def features(self, x, upto=None, raw_feat=False):
        """upto=i restituisce la pre-attivazione dello strato i (dopo le correzioni dei precedenti)."""
        if self.quant:
            x = self._qin(x)
        for i in range(len(self.W)):
            z = F.conv1d(x, self.W[i], self.b[i], *self.cfg[i])
            if upto == i:
                return z
            if self.corr[i] is not None:
                z = z * self.corr[i][0][:, None] + self.corr[i][1][:, None]
            x = F.relu(z)
            if self.quant:
                x = self._qact(x, i)
        f = x.mean(-1)
        if self.fcorr is not None and not raw_feat:
            f = f * self.fcorr[0] + self.fcorr[1]
        return f

    def __call__(self, x):
        return self.features(x) @ self.hW.T + self.hb

    def stats(self, x):
        zs = []
        for i in range(len(self.W)):
            z = self.features(x, upto=i)
            zs.append((z.mean((0, 2)), z.std((0, 2)).clamp_min(1e-6)))
        f = self.features(x, raw_feat=True)
        return zs, (f.mean(0), f.std(0).clamp_min(1e-6))

    def distances(self, xt):
        """Proxy senza etichette, prima di ogni correzione: distanza fra le statistiche per canale del
        target e del sorgente (scarto della media in deviazioni standard piu' |log| del rapporto fra le
        deviazioni), limitata a 10 per canale perche' i canali spenti non dominino."""
        zs, f = self.stats(xt)
        d = lambda t, s: float(((t[0] - s[0]).abs() / s[1] + (t[1] / s[1]).log().abs()).clamp(max=10).mean())
        per = [d(z, self.src[0][i]) for i, z in enumerate(zs)]
        return {"d_feat": d(f, self.src[1]), "d_conv": float(np.mean(per)), "d_conv0": per[0]}

    def window_stat(self, x):
        """Statistica per finestra, senza etichette, per i detector dello stream: scarto medio assoluto
        delle feature dal sorgente, in deviazioni standard."""
        f = self.features(x, raw_feat=True)
        return ((f - self.src[1][0]) / self.src[1][1].clamp_min(1e-6)).abs().mean(1).numpy()

    def proxies(self, xt):
        """Proxy senza etichette sullo stato attuale della rete, anche dopo il gradino 1: scarto fra le
        correlazioni delle feature, scarto fra le classi predette e quelle del sorgente, entropia."""
        f = self.features(xt)
        lg = f @ self.hW.T + self.hb
        p = F.softmax(lg, 1)
        hist = torch.bincount(lg.argmax(1), minlength=len(CLASSES)).float() / len(xt)
        return {"d_cov": float((_corr(f) - self.src_corr).abs().mean()), "d_pred": float(0.5 * (hist - self.src_pred).abs().sum()),
                "entropy": float((-(p * p.clamp_min(1e-12).log()).sum(1)).mean())}

    def recal_every_conv(self, xt):
        """Riallinea media e scala di ogni canale, uno strato alla volta, in sola inferenza."""
        m = copy.deepcopy(self)
        for i in range(len(m.W)):
            z = m.features(xt, upto=i)
            a = self.src[0][i][1] / z.std((0, 2)).clamp_min(1e-6)
            m.corr[i] = (a, self.src[0][i][0] - a * z.mean((0, 2)))
        return m

    def recal_features(self, xt):
        """Riallinea solo il vettore di feature all'uscita del backbone: l'unica forma possibile con la NPU."""
        m = copy.deepcopy(self)
        f = m.features(xt, raw_feat=True)
        a = self.src[1][1] / f.std(0).clamp_min(1e-6)
        m.fcorr = (a, self.src[1][0] - a * f.mean(0))
        return m

    def retrain_head(self, Xa, ya, seed):
        """Tetto del gradino 2: solo lo strato lineare, con tutte le etichette del blocco di adattamento."""
        m = copy.deepcopy(self)
        f = m.features(Xa)
        W, b = m.hW.clone().requires_grad_(), m.hb.clone().requires_grad_()
        opt = torch.optim.Adam([W, b], lr=1e-2)
        for _ in range(20 if SMOKE else 300):
            loss = F.cross_entropy(f @ W.T + b, ya)
            opt.zero_grad(); loss.backward(); opt.step()
        m.hW, m.hb = W.detach(), b.detach()
        return m


def adabn(net, xt):
    """Ricalcola le statistiche di batch normalization sulle finestre target (solo FP32)."""
    m = copy.deepcopy(net)
    for bn in m.bns:
        bn.reset_running_stats(); bn.momentum = None
    m.train(True)
    with torch.no_grad():
        m(xt)
    return m.train(False)


def few_shot(pool_y, k, g):
    """Indici, dentro il pool, di k finestre etichettate per classe (meno se la classe ne ha meno)."""
    idx = []
    for c in range(len(CLASSES)):
        cand = torch.where(pool_y == c)[0]
        idx.append(cand[torch.randperm(len(cand), generator=g)[:k]])
    return torch.cat(idx)


def adapt_teacher(full, Xp, Xl, yl, seed):
    """Gradino 3, passo 1: teacher riallineato sulle finestre senza etichetta oppure lasciato com'e',
    secondo l'accuratezza sulle etichette (a parita' resta il riallineato); poi rifinitura sulle
    etichette. L'accuratezza per le regole si stima prima della rifinitura, altrimenti varrebbe
    sempre 1 sulle stesse etichette usate per addestrare."""
    cands = [adabn(full, Xp)] + ([copy.deepcopy(full)] if R3["teacher_start"] == "best_on_labels" else [])
    with torch.no_grad():
        accs = [float(accuracy(t(Xl), yl)) for t in cands]
    i = int(np.argmax(accs))
    train(cands[i], Xl, yl, Xl, yl, seed, epochs=R3_EPOCHS)
    return cands[i], accs[i], i == 0


def distill_on_target(student, teacher, Xp, Xl, yl, beta, tau, seed):
    """Gradino 3, passo 3: lo student parte dai pesi attuali; il termine di distillazione usa tutto
    il pool, quello supervisionato solo le finestre etichettate."""
    m = copy.deepcopy(student)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        zt = teacher(Xp)
    for _ in range(R3_EPOCHS):
        m.train(True)
        perm = torch.randperm(len(Xp), generator=g)
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            out = m(torch.cat([Xp[b], Xl]))  # un solo passaggio: statistiche di batch comuni
            ld = F.kl_div(F.log_softmax(out[:len(b)] / tau, 1), F.softmax(zt[b] / tau, 1), reduction="batchmean") * tau * tau
            loss = (1 - beta) * F.cross_entropy(out[len(b):], yl) + beta * ld
            opt.zero_grad(); loss.backward(); opt.step()
    return m.train(False)


def kd_search_target(student, teacher, Xp, Xl, yl, seed):
    """Flusso JSA rifatto sul target: sonda e raffinamento, 12 distillazioni, validate sulle stesse
    K etichette usate per addestrare (il budget non ne ha altre)."""
    d = CFG["distillation"]["search"]
    with torch.no_grad():
        tau_of, _ = entropy_table(teacher(Xp))

    def fit(e, lam):
        m = distill_on_target(student, teacher, Xp, Xl, yl, lam, tau_of(e), seed)
        with torch.no_grad():
            return float(accuracy(m(Xl), yl)), m

    probe = {e: fit(e, d["probe_lambda"])[0] for e in d["probe_entropies"]}
    e0 = max(probe, key=probe.get)
    lo, hi = min(d["entropy_grid"]), max(d["entropy_grid"])
    ref = {(e, lam): fit(e, lam) for e in sorted({round(min(hi, max(lo, e0 + k * d["refine_entropy_step"])), 2) for k in (-1, 0, 1)})
           for lam in d["refine_lambdas"]}
    vals = {k: v[0] for k, v in ref.items()}
    flat = (max(vals.values()) - min(vals.values())) * 100 < d["flat_surface_points"]
    key = (round(e0, 2), 1.0) if flat else max(vals, key=vals.get)
    return ref[key][1], {"entropy": key[0], "lambda": key[1], "tau": tau_of(key[0]), "flat": flat, "trainings": len(probe) + len(ref)}


def sa_select(teacher, student, Xp, Xl, yl):
    """Regola SA-Entropy4 (sa_entropy.select): beta = r_t (1 - r_s), con r_t e r_s misurati sulle stesse
    etichette target; q = r_t sqrt(P_s / P_t); temperatura dalle regole entropy4 sull'entropia del teacher."""
    k = len(CLASSES)
    count = lambda m: sum(q.numel() for q in m.parameters())
    with torch.no_grad():
        logits = teacher(Xp)
        rt, rs = (rules.get_reliability_from_accuracy(float(accuracy(m(Xl), yl)), k) for m in (teacher, student))
    q = rules.clip(rt * math.sqrt(count(student) / count(teacher)), 0.0, 1.0)
    sel = rules.final_entropy_target_and_temperature(logits, q, k, rules.final_entropy_settings(CFG["distillation"]["entropy4"], k))
    assert 0.0 <= rt * (1 - rs) <= 1.0
    return dict(sel, beta=rt * (1 - rs), r_t=rt, r_s=rs)


def distill_src(student, teacher, Xs, ys, Xp, Xl, yl, beta, tau, seed, *, standardize=False):
    """Student SA-Entropy4: cross-entropy su etichette target e finestre sorgente, divergenza dal teacher sul pool."""
    from sa_entropy import kd_kl

    m = copy.deepcopy(student)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        zt = teacher(Xp) if teacher is not None else None
    m.train(True)
    perm = torch.zeros(0, dtype=torch.long)
    for _ in range(4 if SMOKE else R3["student_steps"]):
        if len(perm) == 0:
            perm = torch.randperm(len(Xp), generator=g)
        b, perm, bs = perm[:32], perm[32:], torch.randint(len(Xs), (R3["source_batch"],), generator=g)
        out = m(torch.cat([Xp[b], Xl, Xs[bs]]))
        ce = F.cross_entropy(out[len(b):], torch.cat([yl, ys[bs]]))
        loss = ce
        if zt is not None:
            kd = kd_kl(out[:len(b)], zt[b], tau, standardize) * tau * tau
            loss = (1 - beta) * ce + beta * kd
        opt.zero_grad(); loss.backward(); opt.step()
    return m.train(False)


def adapt_src(net, Xs, ys, Xu, Xl, yl, seed):
    """Riaddestramento con sorgente, senza teacher: udtl.adapt(net, "none", ...) del ramo, stessi passi di distill_src."""
    m = copy.deepcopy(net)
    opt = torch.optim.Adam(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    m.train(True)
    for _ in range(4 if SMOKE else R3["student_steps"]):
        bs = torch.randint(len(Xs), (R3["source_batch"],), generator=g)
        xt = Xu[torch.randperm(len(Xu), generator=g)[:64]]
        out = m(torch.cat([Xs[bs], xt, Xl]))  # le finestre target senza etichetta entrano solo nelle statistiche di batch
        loss = F.cross_entropy(out[:len(bs)], ys[bs]) + F.cross_entropy(out[len(bs) + len(xt):], yl)
        opt.zero_grad(); loss.backward(); opt.step()
    return m.train(False)


def holm(pv):
    """Valori p corretti con Holm; pv e' un dizionario nome -> p, la famiglia sono le sue voci."""
    out, top = {}, 0.0
    for j, (n, q) in enumerate(sorted(pv.items(), key=lambda t: t[1])):
        top = max(top, min(1.0, (len(pv) - j) * q))
        out[n] = top
    return out


def macro_f1(pred, y):
    f = []
    for c in range(len(CLASSES)):
        tp, fp, fn = ((pred == c) & (y == c)).sum(), ((pred == c) & (y != c)).sum(), ((pred != c) & (y == c)).sum()
        f.append(float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn > 0 else 0.0)
    return float(np.mean(f))


# ───────────────────────────── esecuzione ─────────────────────────────

def variants_for(source, seed, choices, *, prepared=None):
    """Addestra le reti FP32 di un regime sorgente; l'int8 si ricava dopo, senza addestramento."""
    recs, d, mu, sd, fs = source_data(source, seed) if prepared is None else prepared
    D = (tens(d["train"][0], mu, sd), torch.from_numpy(d["train"][1]), tens(d["val"][0], mu, sd), torch.from_numpy(d["val"][1]))
    torch.manual_seed(seed)
    full = Net(1.0); train(full, *D, seed)
    nets, selections = {"full": full}, {}
    with torch.no_grad():
        zt = full(D[0])
    for a in [a for a in CFG["model"]["alphas"] if a < 1]:
        torch.manual_seed(seed)
        s = Net(a); train(s, *D, seed); nets[f"a{a}_scratch"] = s
        p = prune(full, a); train(p, *D, seed, epochs=EPOCHS // 2); nets[f"a{a}_pruned"] = p
        sel = entropy4_select(full, a, D[2], D[3])
        selections[str(a)] = sel
        torch.manual_seed(seed)
        k = Net(a); train(k, *D, seed, kd=(zt, sel["beta"], sel["temperature"])); nets[f"a{a}_distilled"] = k
        if COMPARE:  # stesso student con gli iperparametri trovati dalla ricerca JSA
            c = choices[f"{source}|{a}"]["choice"]
            torch.manual_seed(seed)
            j = Net(a); train(j, *D, seed, kd=(zt, c["lambda"], c["tau"])); nets[f"a{a}_distilledjsa"] = j
    return recs, d, mu, sd, fs, D, nets, selections


def run_task(args):
    source, seed, outdir = args
    torch.set_num_threads(1)
    choices = json.loads((outdir / "kd_choices.json").read_text()) if COMPARE else {}
    recs, d, mu, sd, fs, D, nets, selections = variants_for(source, seed, choices)
    (outdir / f"entropy4_{source}_s{seed}.json").write_text(json.dumps(selections, indent=1))
    Xte, yte = tens(d["test"][0], mu, sd), torch.from_numpy(d["test"][1])
    calib = D[0][torch.randperm(len(D[0]), generator=torch.Generator().manual_seed(seed))[:512]]
    rows, per_window, r3_log, labels_for = [], {}, {}, {}
    with torch.no_grad():
        folded = {f"{n}_{'int8' if q else 'fp32'}": Folded(net, calib, q) for n, net in nets.items() for q in (False, True)}
    for pair, spec, pert in pairs_for(source):
        t = target_data(recs, spec, pert, seed, fs)
        Xa, ya = tens(t["adapt"][0], mu, sd), torch.from_numpy(t["adapt"][1])
        Xt, yt, rt = tens(t["test"][0], mu, sd), torch.from_numpy(t["test"][1]), t["test"][2]
        g = torch.Generator().manual_seed(seed)
        pool = torch.randperm(len(Xa), generator=g)[:CFG["rung1"]["target_windows"]]
        xu, yu = Xa[pool], ya[pool]  # le finestre dopo la rilevazione; yu si usa solo per le K etichette
        xg = Xa if R3["unlabelled"] == "adapt_block" else xu  # finestre senza etichetta viste dal gateway
        r3 = {}  # (K, ricetta, rete di base) -> student rigenerato dal gateway
        for K in CFG["labels"]["per_class"]:
            lab = few_shot(yu, K, torch.Generator().manual_seed(seed + K))
            Xl, yl = xu[lab], yu[lab]
            teacher_t, acc_est, realigned = adapt_teacher(nets["full"], xg, Xl, yl, seed)
            r3[(K, "sa", "full")] = r3[(K, "e4", "full")] = r3[(K, "jsa", "full")] = teacher_t
            teacher_s = adapt_src(nets["full"], D[0], D[1], xg, Xl, yl, seed)  # teacher della ricetta fissa: riaddestrato con sorgente
            for base_name, base_net in nets.items():
                if base_name == "full":
                    continue
                a = float(base_name.split("_")[0][1:])
                sel = entropy4_select(teacher_t, a, xg, None, acc=acc_est)
                r3_log[f"{pair}|K{K}|a{a}"] = dict(sel, teacher_accuracy_on_labels=acc_est, labels=len(yl), teacher_realigned=realigned)
                sa = sa_select(teacher_s, base_net, xg, Xl, yl)  # ricetta fissa: SA-Entropy4, teacher con sorgente
                r3_log[f"{pair}|K{K}|a{a}|{base_name.split('_')[1]}|sa"] = {k: sa[k] for k in ("beta", "temperature", "r_t", "r_s")}
                r3[(K, "sa", base_name)] = distill_src(base_net, teacher_s, D[0], D[1], xg, Xl, yl, sa["beta"], sa["temperature"], seed)
                r3[(K, "e4", base_name)] = distill_on_target(base_net, teacher_t, xg, Xl, yl, sel["beta"], sel["temperature"], seed)
                if K == R3["search_on_target_k"] and base_name.endswith("_distilled") and not SMOKE:
                    r3[(K, "jsat", base_name)], r3_log[f"{pair}|K{K}|a{a}|jsat"] = kd_search_target(base_net, teacher_t, xg, Xl, yl, seed)
                if COMPARE:  # stessi passi, iperparametri della ricerca JSA trovati sul sorgente
                    c = choices[f"{source}|{a}"]["choice"]
                    r3[(K, "jsa", base_name)] = distill_on_target(base_net, teacher_t, xg, Xl, yl, c["lambda"], c["tau"], seed)
            labels_for[K] = (Xl, yl)
        ref = copy.deepcopy(nets["full"])  # riferimento del gateway: modello pieno rifinito sul target
        train(ref, Xa, ya, Xa, ya, seed, epochs=EPOCHS // 2)
        with torch.no_grad():
            ref_pred, teacher_pred = ref(Xt).argmax(1), nets["full"](Xt).argmax(1)
        # validazione sul target: finestre del blocco di adattamento fuori dal pool del nodo (per l'oracolo)
        rest = torch.ones(len(Xa), dtype=torch.bool); rest[pool] = False
        Xv, yv = Xa[rest], ya[rest]
        # stima a esclusione: a turno resta fuori un'etichetta per classe (al massimo max_folds turni)
        folds, r3cv = {}, {}
        for K in [K for K in CFG["labels"]["per_class"] if K > 1]:
            Xl, yl = labels_for[K]
            nf = min(K, CFG["policy"]["max_folds"])
            pos = torch.zeros(len(yl), dtype=torch.long)
            for c in range(len(CLASSES)):
                i = torch.where(yl == c)[0]
                pos[i] = torch.arange(len(i)) % nf
            folds[K] = pos
            for j in range(1 if SMOKE else nf):
                tr = pos != j
                tj, aj, _ = adapt_teacher(nets["full"], xg, Xl[tr], yl[tr], seed)
                r3cv[(K, j, "full")] = tj
                tsj = adapt_src(nets["full"], D[0], D[1], xg, Xl[tr], yl[tr], seed)
                for base_name, base_net in nets.items():
                    if base_name != "full":
                        sel = sa_select(tsj, base_net, xg, Xl[tr], yl[tr])
                        r3cv[(K, j, base_name)] = distill_src(base_net, tsj, D[0], D[1], xg, Xl[tr], yl[tr], sel["beta"], sel["temperature"], seed)
        for name, m in folded.items():
            base = name.rsplit("_", 1)[0]
            with torch.no_grad():
                stages = {"source_test": (m(Xte), yte), "shift": (m(Xt), yt),
                          "r1_recal_conv": (m.recal_every_conv(xu)(Xt), yt),
                          "r1_recal_feat": (m.recal_features(xu)(Xt), yt)}
                if name.endswith("fp32"):
                    stages["r1_adabn"] = (adabn(nets[base], xu)(Xt), yt)
            for r1 in ("recal_every_conv", "recal_features"):  # il gradino 2 parte dallo stato del gradino 1
                with torch.no_grad():
                    m1 = getattr(m, r1)(xu)
                m2 = m1.retrain_head(Xa, ya, seed)
                with torch.no_grad():
                    stages[f"r2_after_{'conv' if 'conv' in r1 else 'feat'}"] = (m2(Xt), yt)
            quant = name.endswith("int8")
            with torch.no_grad():
                starts = (("none", m), ("feat", m.recal_features(xu)), ("conv", m.recal_every_conv(xu)))
                extra = {"source_val_acc": accuracy(m(D[2]), D[3])}
                extra.update({f"{st}_vacc": accuracy(mm(Xv), yv) for st, mm in zip(("shift", "r1_recal_feat", "r1_recal_conv"), [x[1] for x in starts])})
            for K in CFG["labels"]["per_class"]:
                Xl, yl = labels_for[K]
                best2 = (-1.0, None)  # miglior gradino 2 sulle K etichette, per la colonna r3g
                pos = folds.get(K)
                for start, m1 in starts:
                    m2 = m1.retrain_head(Xl, yl, seed)  # gradino 2 con il budget di etichette
                    with torch.no_grad():
                        extra[f"est_K{K}_{start}"] = accuracy(m1(Xl), yl)  # nessun addestramento sulle etichette: stima diretta
                        extra[f"r2K{K}_{start}_vacc"] = accuracy(m2(Xv), yv)
                    if pos is not None:
                        hit = sum(int((m1.retrain_head(Xl[pos != j], yl[pos != j], seed)(Xl[pos == j]).argmax(1) == yl[pos == j]).sum()) for j in range(int(pos.max()) + 1))
                        extra[f"est_K{K}_r2_{start}"] = hit / len(yl)
                    with torch.no_grad():
                        stages[f"r2K{K}_{start}"] = (m2(Xt), yt)
                        best2 = max(best2, (float(accuracy(m2(Xl), yl)), f"r2K{K}_{start}"), key=lambda x: x[0])
                for recipe in [r for r in ("sa", "e4", "jsa", "jsat") if (K, r, base) in r3 and (COMPARE or r in ("sa", "e4"))]:
                    with torch.no_grad():  # int8 ricalibrato sulle finestre target del gateway
                        m3 = Folded(r3[(K, recipe, base)], xg, quant)
                        stages[f"r3{recipe}K{K}"] = (m3(Xt), yt)
                        if recipe == "sa":
                            extra[f"r3saK{K}_vacc"] = accuracy(m3(Xv), yv)
                            js = [j for j in range(int(pos.max()) + 1) if (K, j, base) in r3cv] if pos is not None else []
                            if js:
                                n = sum(int((pos == j).sum()) for j in js)
                                extra[f"est_K{K}_r3"] = sum(int((Folded(r3cv[(K, j, base)], xg, quant)(Xl[pos == j]).argmax(1) == yl[pos == j]).sum()) for j in js) / n
                        if recipe == "sa" and R3["keep_rung2_if_better"]:
                            # shortcut: confronto sulle stesse etichette dell'addestramento, quasi sempre pari; serve una stima fuori campione
                            stages[f"r3gK{K}"] = stages[best2[1]] if best2[0] > float(accuracy(m3(Xl), yl)) else stages[f"r3saK{K}"]
            with torch.no_grad():  # proxy calcolati sulle 64 finestre del nodo, non sul test
                px = {f"px_{k}": v for k, v in m.distances(xu).items()}
                for st, mm in (("shift", m), ("r1_recal_feat", m.recal_features(xu)), ("r1_recal_conv", m.recal_every_conv(xu))):
                    px.update({f"px_{st}_{k}": v for k, v in mm.proxies(xu).items()})
            with torch.no_grad():
                per_window[f"{pair}|{name}|stat"] = m.window_stat(Xt)
                per_window.setdefault(f"src_{source}|{name}|stat", m.window_stat(Xte))
            p = F.softmax(stages["shift"][0], 1)
            top2 = p.topk(2, 1).values
            row = {"source": source, "seed": seed, "pair": pair, "variant": name, "n_test": len(yt), "n_adapt": len(ya),
                   "gateway_ref_acc": float((ref_pred == yt).float().mean()),
                   "proxy_entropy": float((-(p * p.clamp_min(1e-12).log()).sum(1)).mean()),
                   "proxy_margin": float((top2[:, 0] - top2[:, 1]).mean()),
                   "proxy_teacher_agreement": float((stages["shift"][0].argmax(1) == teacher_pred).float().mean())}
            row.update(px)
            row.update(extra)
            for st, (lg, y) in stages.items():
                pred = lg.argmax(1)
                row[f"{st}_acc"], row[f"{st}_f1"] = float((pred == y).float().mean()), macro_f1(pred, y)
                if st != "source_test":
                    per_window[f"{pair}|{name}|{st}"] = (pred == y).numpy()
            rows.append(row)
        per_window[f"{pair}|rec"] = rt
        per_window[f"{pair}|gateway_ref"] = (ref_pred == yt).numpy()
    np.savez_compressed(outdir / f"windows_{source}_s{seed}.npz", **per_window)
    (outdir / f"rows_{source}_s{seed}.json").write_text(json.dumps(rows))
    (outdir / f"rung3_{source}_s{seed}.json").write_text(json.dumps(r3_log, indent=1))
    return source, seed, len(rows)


def search_task(args):
    source, alpha, outdir = args
    torch.set_num_threads(1)
    _, d, mu, sd, _ = source_data(source, 0)
    D = (tens(d["train"][0], mu, sd), torch.from_numpy(d["train"][1]), tens(d["val"][0], mu, sd), torch.from_numpy(d["val"][1]))
    torch.manual_seed(0)
    teacher = Net(1.0)
    acc = train(teacher, *D, 0)
    g = CFG["distillation"]["search"]["control_grid"]
    log = kd_search(alpha, D, teacher, grid=(source == "all" and alpha == g["alpha"]))
    log["teacher_val_acc"] = acc
    (outdir / f"kd_{source}_a{alpha}.json").write_text(json.dumps(log, indent=1))
    return f"{source}|{alpha}", log


def out_dir():
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    h = hashlib.sha256(CFG_PATH.read_bytes() + Path(__file__).read_bytes()
                       + (ROOT / "kd_agentic_ai" / "rules.py").read_bytes()).hexdigest()[:12]
    d = ROOT / "runs" / "cwru" / ("smoke" if SMOKE else f"pilot-{h}")
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"commit": commit, "dirty": bool(dirty), "config_sha256_12": h,
                                                 "epochs": EPOCHS, "lr": LR, "batch": BATCH, "torch": torch.__version__,
                                                 "normal_fs": check_normal_fs()}, indent=1))
    return d


def seeds():
    # PILOT_SEEDS=10: la campagna (criteria.seeds_campaign); senza, i semi del pilota
    return [0] if SMOKE else list(range(int(os.environ.get("PILOT_SEEDS", CFG["criteria"]["seeds_pilot"]))))


def expected_rows():
    n_var = (1 + (3 + COMPARE) * (len(CFG["model"]["alphas"]) - 1)) * 2
    return {(s, seed): len(pairs_for(s)) * n_var for s in SOURCES for seed in seeds()}


def main(cmd):
    global SMOKE, EPOCHS
    if cmd == "smoke":
        SMOKE, EPOCHS = True, 2
    out = out_dir()
    alphas = [a for a in CFG["model"]["alphas"] if a < 1]
    srcs = ["load1", "all"] if SMOKE else list(SOURCES)
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 7))  # sul cluster: un task, tanti core quanti ne da' Slurm
    if cmd in ("search", "smoke") and COMPARE:
        tasks = [(s, a, out) for s in srcs for a in alphas]
        if SMOKE:
            res = dict(map(search_task, tasks))
        else:
            with ProcessPoolExecutor(workers) as ex:
                res = dict(ex.map(search_task, tasks))
        (out / "kd_choices.json").write_text(json.dumps(res, indent=1))
        print("ricerca completata:", len(res), "celle")
    if cmd in ("run", "smoke"):
        tasks = [(s, seed, out) for s in srcs for seed in seeds()]
        if SMOKE:
            done = map(run_task, tasks)
            for s, seed, n in done:
                print("fatto", s, seed, n, flush=True)
        else:
            with ProcessPoolExecutor(workers) as ex:
                for s, seed, n in ex.map(run_task, tasks):
                    print("fatto", s, seed, n, flush=True)
    if cmd in ("check", "smoke"):
        exp = {k: v for k, v in expected_rows().items() if k[0] in srcs}
        bad = []
        for (s, seed), n in exp.items():
            f = out / f"rows_{s}_s{seed}.json"
            rws = json.loads(f.read_text()) if f.exists() else []
            need = [f"r3saK{k}_acc" for k in CFG["labels"]["per_class"]] + [f"r2K{k}_none_acc" for k in CFG["labels"]["per_class"]]
            got = sum(1 for r in rws if all(c in r for c in need))
            if got != n or not (out / f"windows_{s}_s{seed}.npz").exists() or not (out / f"rung3_{s}_s{seed}.json").exists():
                bad.append((s, seed, got, n))
        kd = [f"{s}|{a}" for s in srcs for a in alphas if COMPARE and not (out / f"kd_{s}_a{a}.json").exists()]
        print("celle attese:", len(exp), "righe attese:", sum(exp.values()), "| incomplete:", bad, "| ricerche mancanti:", kd)
        print("COMPLETO" if not bad and not kd else "INCOMPLETO", "->", out)
        return 0 if not bad and not kd else 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
