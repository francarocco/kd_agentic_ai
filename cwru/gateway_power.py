"""Potenza media per fase: incrocia gli istanti salvati da gateway_timing.py con il log di tegrastats.
Va eseguito sulla macchina che ha prodotto il log (stesso orologio e fuso orario).

    python3 cwru/gateway_power.py runs/gateway-timing/<nome>.json runs/gateway-timing/tegrastats_<nome>.log
"""
import json, re, sys, time

run = json.load(open(sys.argv[1]))
samples = []  # (istante, mW in ingresso)
for line in open(sys.argv[2]):
    m = re.match(r"(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d) .*VDD_IN (\d+)mW", line)
    if m:
        samples.append((time.mktime(time.strptime(m.group(1), "%m-%d-%Y %H:%M:%S")), int(m.group(2))))
assert samples, "nessuna riga con VDD_IN: tegrastats va avviato con sudo"
out = {}
for st in run["stages"]:
    # il log ha la risoluzione del secondo: si tengono i campioni dentro la fase, allargata di mezzo secondo
    mw = [p for t, p in samples for a, b in st["runs"] if a - 0.5 <= t <= b + 0.5]
    out[st["stage"]] = {"median_s": st["median_s"], "mean_w": sum(mw) / len(mw) / 1000 if mw else None, "samples": len(mw)}
idle = [v["mean_w"] for k, v in out.items() if k.startswith("idle") and v["mean_w"]]
idle = min(idle) if idle else None  # la pausa iniziale puo' cadere sul caricamento dei modelli: vale la piu' bassa
print(f"{'fase':34s} {'s':>9s} {'W':>7s} {'J':>9s} {'J netti':>9s}  campioni")
for k, v in out.items():
    if v["mean_w"] is None:
        print(f"{k:34s} {v['median_s']:9.3f}       -         -         -  0")
        continue
    v["energy_j"] = v["mean_w"] * v["median_s"]
    v["net_j"] = (v["mean_w"] - idle) * v["median_s"] if idle else None
    print(f"{k:34s} {v['median_s']:9.3f} {v['mean_w']:7.2f} {v['energy_j']:9.2f} " + (f"{v['net_j']:9.2f}" if idle else "        -") + f"  {v['samples']}")
json.dump({"meta": run["meta"], "idle_w": idle, "stages": out}, open(sys.argv[1].replace(".json", "-power.json"), "w"), indent=1)
