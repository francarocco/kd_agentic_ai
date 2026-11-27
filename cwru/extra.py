"""HUST/Paderborn adapters retaining original recording and measurement splits."""
import importlib,json,os,tomllib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pilot as P
NAME=os.environ.get('PILOT_DATASET','')
if NAME not in ('hust','paderborn'):raise ValueError('Expected HUST or Paderborn')
OV=tomllib.loads((P.HERE/'datasets'/f'{NAME}.toml').read_text())
L=importlib.import_module(f'datasets.{NAME}')
P.CLASSES[:]=OV['data']['classes']
P.CFG['data'].update({k:v for k,v in OV['data'].items() if k!='classes'})
P.CFG['shifts']=SH=OV['shifts'];D=P.CFG['data']
DATA=Path(os.environ.get('EXTRA_ROOT',P.ROOT/'data'/OV['root']))
CACHE=DATA.parent/'cache'/f"{NAME}_{D['fs_hz']}.npz"
_ROWS,_Z=None,None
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

def target_data(source_recs, spec, pert, seed, full_scale):
    """Paderborn: misure disgiunte fra adattamento e valutazione. HUST: file mai visti dal sorgente,
    prima meta' per adattare e seconda per il test, come su CWRU."""
    rng = np.random.default_rng(1000 + seed)
    recs = [(r, None) for r in select(spec, seed, {r["bearing_id"] for r, _ in source_recs})]
    if spec.get("same"):  # stessi file: validazione per adattare, test per valutare, mai l'addestramento
        m = D.get("source_measures")
        parts = by_measure({"adapt": m["val"], "test": m["test"]}) if m else (lambda r: {"adapt": "val", "test": "test"})
        return P.build(recs, parts, lambda p: P.WIN, rng, pert, full_scale)
    assert not {r["path"] for r, _ in recs} & {r["path"] for r, _ in source_recs}
    if NAME == "paderborn":
        parts = by_measure(D["target_measures"])
    else:
        gap = D["split_gap_windows"] * P.WIN
        parts = lambda r: {"adapt": (0.0, 0.5), "test": (0.5 + gap / r["n_samples"], 1.0)}
    return P.build(recs, parts, lambda p: P.WIN, rng)

def short(c):return c.replace('_','')
def sources():
    if NAME=='paderborn':return {f'reg{short(c)}':{'kind':'regime','condition':c} for c in [SH['regime']['base']]+SH['regime']['others']}
    return {f'load{a}':{'kind':'load','load_w':a} for a,b in SH['load_w']}
def pairs_for(source):
    s=P.SOURCES[source];base=SH['regime']['base']
    return [(f"regime_{short(s['condition'])}to{short(c)}",dict(s,condition=c),None) for c in (SH['regime']['others'] if s['condition']==base else [base])]
def select(spec,seed,source_bearings=None):
    if NAME=='hust':return [r for r in rows() if r['load_w']==spec['load_w']]
    return [r for r in rows() if r['condition']==spec['condition']]
P.SOURCES.clear();P.SOURCES.update(sources())
P.signal,P.pairs_for,P.source_data,P.target_data=signal,pairs_for,source_data,target_data
