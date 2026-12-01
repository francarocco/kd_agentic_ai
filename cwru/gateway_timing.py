"""Tempi della ricetta del gateway sul dispositivo dove gira questo script (Jetson): ricetta fissa del
gradino 3 per alpha e un addestramento del gradino 4 per valore di kd e forma del primo strato.
Chiama le stesse funzioni della campagna (ladder.py, rung4.py); non entra nell'hash delle cartelle.

    python3 cwru/gateway_timing.py cpu 6      # dispositivo e thread; scrive runs/gateway-timing/<nome>.json
    tegrastats --interval 500 --logfile ...   # a parte: la potenza si media per fase con gli istanti salvati qui
"""
import json, os, platform, statistics, sys, time
from pathlib import Path

try:
    import tomllib  # noqa: F401
except ImportError:  # Python < 3.11: tomli ha la stessa interfaccia
    import tomli
    sys.modules["tomllib"] = tomli

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ladder as P  # noqa: E402
import rung4 as R  # noqa: E402

P.COMPARE = False  # gli student JSA del sorgente non servono ai tempi
DEV, THREADS = sys.argv[1], int(sys.argv[2])
SOURCE, SEED, PAIR, REPS = "all", 0, int(os.environ.get("PAIR", 0)), int(os.environ.get("REPS", 3))
OUT = P.ROOT / "runs" / "gateway-timing"
LOG = []


def timed(name, fn, reps=None):
    runs, out = [], None
    for _ in range(reps or REPS):
        if DEV == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        out = fn()
        if DEV == "cuda":
            torch.cuda.synchronize()
        runs.append((t0, time.time()))
    med = statistics.median(b - a for a, b in runs)
    LOG.append({"stage": name, "median_s": med, "runs": runs})
    print(f"{name:34s} {med:8.3f} s", flush=True)
    return out


def main():
    torch.set_num_threads(THREADS)
    OUT.mkdir(parents=True, exist_ok=True)
    timed("idle", lambda: time.sleep(10), 1)
    cache = OUT / f"source_{SOURCE}_s{SEED}.pt"
    if cache.exists():  # il pre-addestramento sul sorgente si misura una volta sola
        fam = torch.load(cache)
    else:
        fam = {}
        for fl, first in R.R4["first_layers"].items():
            P.FIRST = None if fl == R.BASE_FL else first
            fam[fl] = timed(f"pretrain_source_{fl}", lambda: P.variants_for(SOURCE, SEED, {}), 1)
        torch.save(fam, cache)
    recs, d, mu, sd, fs, D, _, _ = fam[R.BASE_FL]
    pair, spec, pert = P.pairs_for(SOURCE)[PAIR]
    t = P.target_data(recs, spec, pert, SEED, fs)
    Xa, ya = P.tens(t["adapt"][0], mu, sd), torch.from_numpy(t["adapt"][1])
    Xt, yt = P.tens(t["test"][0], mu, sd).to(DEV), torch.from_numpy(t["test"][1]).to(DEV)
    pool = torch.randperm(len(Xa), generator=torch.Generator().manual_seed(SEED))[:P.CFG["rung1"]["target_windows"]]
    xu, yu = Xa[pool], ya[pool]
    lab = P.few_shot(yu, R.K_MAIN, torch.Generator().manual_seed(SEED + R.K_MAIN))
    Xl, yl, xu = xu[lab].to(DEV), yu[lab].to(DEV), xu.to(DEV)
    Xs, ys = D[0].to(DEV), D[1].to(DEV)
    for f in fam.values():
        for net in f[6].values():
            net.to(DEV)
    acc = {}

    def test(name, model):
        with torch.no_grad():
            for q in (False, True):
                acc[f"{name}_{'int8' if q else 'fp32'}"] = float(P.accuracy(P.Folded(model, xu, q)(Xt), yt))

    # gradino 3, ricetta fissa: teacher riaddestrato con sorgente, regola SA-Entropy4, student, ricalibrazione int8
    P.FIRST, nets = None, fam[R.BASE_FL][6]
    teacher = timed("r3_teacher_with_source", lambda: P.adapt_src(nets["full"], Xs, ys, xu, Xl, yl, SEED))
    for a in [a for a in P.CFG["model"]["alphas"] if a < 1]:
        base = nets[f"a{a}_distilled"]
        sel = timed(f"r3_select_a{a}", lambda: P.sa_select(teacher, base, xu, Xl, yl))
        st = timed(f"r3_student_a{a}", lambda: P.distill_src(base, teacher, Xs, ys, xu, Xl, yl, sel["beta"], sel["temperature"], SEED))
        with torch.no_grad():
            timed(f"r3_int8_recal_a{a}", lambda: P.Folded(st, xu, True))
        test(f"r3_a{a}", st)
    full = timed("r3_full_teacher_on_target", lambda: P.adapt_teacher(nets["full"], xu, Xl, yl, SEED)[0])
    with torch.no_grad():
        timed("r3_int8_recal_a1.0", lambda: P.Folded(full, xu, True))
    test("r3_a1.0", full)

    # gradino 4: un addestramento per valore di kd e forma del primo strato (la stima chiede 1 + min(K, turni) addestramenti)
    for fl, first in R.R4["first_layers"].items():
        P.FIRST, nets = (None if fl == R.BASE_FL else first), fam[fl][6]
        for r in [dict(R.rung3_recipe("n6_cpu"), first_layer=fl, kd=kd) for kd in R.R4["kd"]] + [dict(R.rung3_recipe("n6_npu"), first_layer=fl)]:
            def fit():
                tch, tacc = R.adapt_teacher4(nets["full"], xu, Xl, yl, SEED, r["teacher_layers"], r["teacher_epochs"])
                return R.student(r, nets, tch, tacc, Xs, ys, xu, Xl, yl, SEED)[0]
            timed(f"r4_fit_{fl}_a{r['alpha']}_{r['kd']}", fit)
    timed("idle_end", lambda: time.sleep(10), 1)

    meta = {"device": DEV, "threads": THREADS, "machine": platform.machine(), "python": platform.python_version(), "torch": torch.__version__,
            "source": SOURCE, "seed": SEED, "pair": pair, "labels_per_class": R.K_MAIN, "source_windows": len(Xs), "pool": len(xu),
            "fits_per_rung4_estimate": 1 + min(R.K_MAIN, P.CFG["policy"]["max_folds"]), "test_accuracy": acc}
    name = OUT / f"{os.environ.get('NAME', platform.node())}_{DEV}_t{THREADS}_{pair}.json"
    name.write_text(json.dumps({"meta": meta, "stages": LOG}, indent=1))
    print(json.dumps(meta, indent=1), "\n->", name)


if __name__ == "__main__":
    main()
