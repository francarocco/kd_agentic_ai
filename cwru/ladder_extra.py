"""Paderborn e HUST con il codice della scala (ladder.py): stessi modelli, gradini, uscite e analisi di CWRU,
compreso il gradino 3 a ricetta fissa SA-Entropy4 con teacher riaddestrato con sorgente; cambia solo lo strato
dei dati. ladder.py non si tocca (il suo contenuto entra nell'hash della campagna CWRU): qui si sostituiscono le
sue funzioni di dati prima di chiamarne il main. E' l'adattatore del 2026-11-23 (commit 61a39f3) riportato su
ladder.py; le coppie stanno in datasets/<nome>-ladder.toml, che sono le configurazioni di quella campagna.

Uso, da kd_agentic_ai:  PILOT_DATASET=paderborn|hust python3 cwru/ladder_extra.py prepare|counts|smoke|search|run|check
  prepare  legge i .mat, porta la vibrazione a 12,8 kHz e scrive la cache (una volta)
  counts   finestre per classe e cuscinetti in ogni partizione, seed 0
Dati in ../data/<root> (o $EXTRA_ROOT), cache in ../data/cache. Uscite in runs/<dataset>/pilot-<hash>/.
"""
import hashlib, importlib, json, os, subprocess, sys, tomllib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import ladder as P

NAME = os.environ.get("PILOT_DATASET", "")
assert NAME in ("paderborn", "hust"), "PILOT_DATASET deve essere paderborn o hust"
OV_PATH = P.HERE / "datasets" / f"{NAME}-ladder.toml"
OV = tomllib.loads(OV_PATH.read_text())
L = importlib.import_module(f"datasets.{NAME}")
P.CLASSES[:] = OV["data"]["classes"]  # stessa lista vista da pilot.py: la testa della rete ne prende la lunghezza
P.CFG["data"].update({k: v for k, v in OV["data"].items() if k != "classes"})
P.CFG["shifts"] = SH = OV["shifts"]
D = P.CFG["data"]
DATA = Path(os.environ.get("EXTRA_ROOT", P.ROOT.parent / "data" / OV["root"]))
CACHE = DATA.parent / "cache" / f"{NAME}_{D['fs_hz']}.npz"


def keep(r):
    return (r["label"] in P.CLASSES and r["recording_id"] not in D.get("skip_recordings", [])
            and r.get("bearing_model", 0) in D.get("models", [0]))


def _load(row):
    return row["recording_id"], L.resample(L.signal(row), L.FS, D["fs_hz"])


def prepare():
    rows = [r for r in L.manifest(DATA) if keep(r)]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p:
        sig = dict(p.map(_load, rows, chunksize=8))
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, **sig)
    for r in rows:
        r["n_samples"], r["fs"] = len(sig[r["recording_id"]]), D["fs_hz"]
    CACHE.with_suffix(".json").write_text(json.dumps(rows))
    n = [len(v) // P.WIN for v in sig.values()]
    print(f"{NAME}: {len(rows)} registrazioni, {len({r['bearing_id'] for r in rows})} cuscinetti, finestre per registrazione {min(n)}-{max(n)} -> {CACHE}")


_ROWS, _Z = None, None


def rows():
    """Righe del manifest con i campi che pilot.build si aspetta: cls, file_id (qui il cuscinetto: e' il
    blocco del bootstrap), path."""
    global _ROWS
    if _ROWS is None:
        _ROWS = json.loads(CACHE.with_suffix(".json").read_text())
        ids = sorted({r["bearing_id"] for r in _ROWS})
        for r in _ROWS:
            r.update(cls=r["label"], file_id=ids.index(r["bearing_id"]), path=r["recording_id"])
    return _ROWS


def signal(row, channel=None):
    global _Z
    if row["path"] not in P._SIG:
        if _Z is None:
            _Z = np.load(CACHE)
        P._SIG[row["path"]] = _Z[row["path"]]
    return P._SIG[row["path"]]


def unseen_split(seed):
    """Paderborn, cuscinetto mai visto: per classe, n_source cuscinetti al sorgente e gli altri al target."""
    rng, src = np.random.default_rng(7000 + seed), []
    cls = {r["bearing_id"]: r["label"] for r in rows()}
    for c in P.CLASSES:
        pool = [b for b in SH["unseen"]["pool"] if cls[b] == c]
        src += [pool[i] for i in sorted(rng.permutation(len(pool))[:SH["unseen"]["n_source"]])]
    return src, [b for b in SH["unseen"]["pool"] if b not in src]


def short(c):
    return c.replace("_", "")


def sources():
    if NAME == "paderborn":
        S = {f"reg{short(c)}": {"kind": "regime", "condition": c} for c in [SH["regime"]["base"]] + SH["regime"]["others"]}
        S["origin"] = {"kind": "origin", "condition": SH["regime"]["base"]}
        S["unseen"] = {"kind": "unseen", "condition": SH["regime"]["base"]}
        return S
    S = {f"load{a}": {"kind": "load", "load_w": a} for a, _ in SH["load_w"]}
    S.update({f"model{g}": {"kind": "model", "group": g} for g in SH["model"]})
    if SH.get("sensing"):
        S["all"] = {"kind": "all"}
    return S


def pairs_for(source):
    """(nome della coppia, regime target, None): stessa forma di pilot.pairs_for, senza perturbazioni."""
    s = P.SOURCES[source]
    if s["kind"] == "regime":
        base = SH["regime"]["base"]
        to = SH["regime"]["others"] if s["condition"] == base else [base]
        out = [(f"regime_{short(s['condition'])}to{short(c)}", dict(s, condition=c), None) for c in to]
        return out + (sensing(s) if s["condition"] == base else [])
    if s["kind"] == "origin":
        return [("origin_artificial2real", dict(s, target=True), None)]
    if s["kind"] == "unseen":
        return [("unseen_bearing", dict(s, target=True), None)]
    if s["kind"] == "load":
        return [(f"load_{a}to{b}", dict(s, load_w=b), None) for a, b in SH["load_w"] if a == s["load_w"]]
    if s["kind"] == "all":
        return sensing(s)
    return [(f"model_{s['group']}to{g}", dict(s, group=g), None) for g in SH["model"] if g != s["group"]]


def sensing(s):
    """Intervento sul sensore, simulato come su CWRU: stessi file del sorgente, istanti mai usati in addestramento."""
    return [(f"{kind}_{lv}", dict(s, same=True), (kind, lv)) for kind, levels in SH.get("sensing", {}).items() for lv in levels]


def select(spec, seed, source_bearings=None):
    R = rows()
    if spec["kind"] == "all":
        return R
    if spec["kind"] == "load":
        return [r for r in R if r["load_w"] == spec["load_w"]]
    if spec["kind"] == "model":
        return [r for r in R if r["bearing_model"] in SH["model"][spec["group"]]]
    R = [r for r in R if r["condition"] == spec["condition"]]
    if spec["kind"] == "regime":
        return R
    if spec["kind"] == "origin":
        names = SH["origin"]["target" if spec.get("target") else "source"]
    else:
        names = [b for b in SH["unseen"]["pool"] if b not in source_bearings] if spec.get("target") else unseen_split(seed)[0]
    return [r for r in R if r["bearing_id"] in names]


def by_measure(table):
    def parts(row):  # Paderborn: la misura intera va in una partizione sola
        return {p: (0.0, 1.0) for p, (lo, hi) in table.items() if lo <= row["measurement"] <= hi}
    return parts


def source_data(source, seed):
    rng = np.random.default_rng(seed)
    recs = [(r, None) for r in select(P.SOURCES[source], seed)]
    parts = by_measure(D["source_measures"]) if NAME == "paderborn" else (lambda r: {"train": "train", "val": "val", "test": "test"})
    d = P.build(recs, parts, lambda p: D["train_stride"] if p == "train" else P.WIN, rng)
    mu, sd = float(d["train"][0].mean()), float(d["train"][0].std())
    return recs, d, mu, sd, float(np.abs(d["train"][0]).max())


def target_partitions(source_recs, spec, seed):
    """Paderborn: misure disgiunte fra adattamento e valutazione. HUST: file mai visti dal sorgente,
    prima meta' per adattare e seconda per il test, come su CWRU."""
    recs = [(r, None) for r in select(spec, seed, {r["bearing_id"] for r, _ in source_recs})]
    if spec.get("same"):  # stessi file: validazione per adattare, test per valutare, mai l'addestramento
        m = D.get("source_measures")
        parts = by_measure({"adapt": m["val"], "test": m["test"]}) if m else (lambda r: {"adapt": "val", "test": "test"})
        return recs, parts
    assert not {r["path"] for r, _ in recs} & {r["path"] for r, _ in source_recs}
    if NAME == "paderborn":
        parts = by_measure(D["target_measures"])
    else:
        gap = D["split_gap_windows"] * P.WIN
        parts = lambda r: {"adapt": (0.0, 0.5), "test": (0.5 + gap / r["n_samples"], 1.0)}
    return recs, parts


def target_data(source_recs, spec, pert, seed, full_scale):
    recs, parts = target_partitions(source_recs, spec, seed)
    return P.build(recs, parts, lambda p: P.WIN, np.random.default_rng(1000 + seed), pert, full_scale)


def out_dir():
    git = lambda *a: subprocess.run(["git", *a], cwd=P.HERE, capture_output=True, text=True).stdout.strip()
    files = [P.CFG_PATH, Path(P.__file__), P.ROOT / "kd_agentic_ai" / "rules.py", Path(__file__), OV_PATH]
    h = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:12]
    d = P.ROOT / "runs" / NAME / ("smoke" if P.SMOKE else f"pilot-{h}")
    d.mkdir(parents=True, exist_ok=True)
    man = {"dataset": NAME, "commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
           "config_sha256_12": h, "epochs": P.EPOCHS, "lr": P.LR, "batch": P.BATCH, "torch": torch.__version__,
           "cache": str(CACHE), "recordings": len(rows())}
    if NAME == "paderborn":  # tabella degli split per seed
        man["unseen_source_bearings"] = {s: unseen_split(s)[0] for s in P.seeds()}
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    return d


def counts():
    def line(name, part, t):
        per = Counter(np.asarray(P.CLASSES)[t[1]])
        print(f"| {name} | {part} | {len(t[1])} | {min(per.values())} | {len(np.unique(t[2]))} |")
    print("| Sorgente o coppia | Partizione | Finestre | Per classe | Cuscinetti |\n|---|---|---|---|---|")
    for s in P.SOURCES:
        recs, d, *_, fs = source_data(s, 0)
        for part in ("train", "val", "test"):
            line(s, part, d[part])
        for pair, spec, pert in pairs_for(s):
            t = target_data(recs, spec, pert, 0, fs)
            for part in ("adapt", "test"):
                line(pair, part, t[part])


def smoke():
    """Una sorgente, un seed, due epoche: prova che i dati attraversano tutto il pilota."""
    P.SMOKE, P.EPOCHS = True, 2
    out, s = out_dir(), list(P.SOURCES)[-1]
    if P.COMPARE:
        (out / "kd_choices.json").write_text(json.dumps(dict(P.search_task((s, a, out)) for a in P.CFG["model"]["alphas"] if a < 1), indent=1))
    print("fatto", *P.run_task((s, 0, out))[1:], "->", out)


# sostituzione dello strato dei dati di pilot.py (a livello di modulo: vale anche nei processi figli)
P.SOURCES.clear()
P.SOURCES.update(sources())
P.signal, P.pairs_for, P.source_data, P.target_data, P.out_dir = signal, pairs_for, source_data, target_data, out_dir
P.target_partitions = target_partitions

if __name__ == "__main__":
    cmd = sys.argv[1]
    sys.exit({"prepare": prepare, "counts": counts, "smoke": smoke}.get(cmd, lambda: P.main(cmd))())
