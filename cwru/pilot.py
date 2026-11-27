"""Shared industrial data/model/training primitives; original data splits and Entropy4."""
import copy,csv,json,math,os,sys,tomllib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.signal import decimate,resample_poly
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from kd_agentic_ai import rules
CFG_PATH=Path(os.environ.get('SA_CONFIG',HERE/'pilot-config.toml'))
CFG=tomllib.loads(CFG_PATH.read_text())
DATA=Path(os.environ.get('CWRU_ROOT',ROOT/'data/CWRU_full'))
CLASSES=CFG['data']['classes'];WIN=CFG['data']['window'];R3=CFG['rung3']
EPOCHS,LR,BATCH=30,1e-3,64
R3_EPOCHS=30
SMOKE=False
FIRST=None
_SIG={}
SOURCES={f'load{a}':{'set':CFG['data']['set'],'channel':CFG['data']['channel'],'load':a} for a,b in CFG['shifts']['load']}

def manifest():
    return list(csv.DictReader(open(DATA / "manifest.csv")))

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

def build(recs, parts, stride_for, rng, pert=None, full_scale=1.0):
    """parts: funzione (riga) -> {nome partizione: nome blocco | (frazione inizio, frazione fine)}."""
    out = {}
    for row, ch in recs:
        x = signal(row, ch)
        for part, blk in parts(row).items():
            lo, hi = blocks(len(x))[blk] if isinstance(blk, str) else (int(len(x) * blk[0]), int(len(x) * blk[1]))
            seg = x[lo:hi]
            if pert:
                seg = perturb(seg, pert[0], pert[1], rng, full_scale)
            w = windows(seg, stride_for(part))
            X, y, r = out.setdefault(part, ([], [], []))
            X.append(w); y.append(np.full(len(w), CLASSES.index(row["cls"]))); r.append(np.full(len(w), int(row["file_id"])))
    res = {}
    for part, (X, y, r) in out.items():
        X, y, r = np.concatenate(X), np.concatenate(y), np.concatenate(r)
        n = min((y == c).sum() for c in range(len(CLASSES)))  # stesso numero di finestre per classe
        keep = np.concatenate([rng.permutation(np.where(y == c)[0])[:n] for c in range(len(CLASSES))])
        res[part] = (X[keep], y[keep], r[keep])
    return res

def tens(X, mu, sd):
    return torch.from_numpy((X - mu) / sd).float().unsqueeze(1)

def source_data(source, seed):
    rng = np.random.default_rng(seed)
    recs = recordings(SOURCES[source])
    d = build(recs, lambda r: {"train": "train", "val": "val", "test": "test"},
              lambda p: CFG["data"]["train_stride"] if p == "train" else WIN, rng)
    mu, sd = float(d["train"][0].mean()), float(d["train"][0].std())
    fs = float(np.abs(d["train"][0]).max())
    return recs, d, mu, sd, fs

def target_data(source_recs, spec, pert, seed, full_scale):
    """File mai visti dal sorgente: meta' per adattare, meta' per il test. File condivisi: il blocco
    di validazione per adattare e il blocco di test per il test, mai gli istanti di addestramento."""
    rng = np.random.default_rng(1000 + seed)
    seen = {r["path"] for r, _ in source_recs}
    gap = CFG["data"]["split_gap_windows"] * WIN

    def parts(row):
        if row["path"] in seen:
            return {"adapt": "val", "test": "test"}
        n = len(signal(row, "DE"))
        return {"adapt": (0.0, 0.5), "test": (0.5 + gap / n, 1.0)}

    return build(recordings(spec), parts, lambda p: WIN, rng, pert, full_scale)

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

def macro_f1(pred, y):
    f = []
    for c in range(len(CLASSES)):
        tp, fp, fn = ((pred == c) & (y == c)).sum(), ((pred == c) & (y != c)).sum(), ((pred != c) & (y == c)).sum()
        f.append(float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn > 0 else 0.0)
    return float(np.mean(f))
