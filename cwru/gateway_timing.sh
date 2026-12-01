#!/bin/bash
# Lancia gateway_timing.py sulla Jetson, una configurazione dopo l'altra.
# uso: cwru/gateway_timing.sh "cuda 6" "cpu 1"     (dalla radice del repository)
# La potenza si registra a parte: sulla Orin NX i sensori chiedono i privilegi di root,
#   sudo tegrastats --interval 500 --logfile runs/gateway-timing/tegrastats_<nome>.log   e poi   sudo tegrastats --stop
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-$HOME/miniconda3/envs/esame/bin/python}
mkdir -p runs/gateway-timing
for c in "$@"; do
    set -- $c
    L=runs/gateway-timing/run_$1_t$2.log
    NAME=orin-nx "$PY" cwru/gateway_timing.py "$1" "$2" > "$L" 2>&1
    echo "rc=$?" >> "$L"
done
