"""Rapporti di compilazione per il gradino 4: una volta per forma del primo strato e alpha.

Gira dove c'e' stedgeai (sul Mac, non sul cluster); il risultato, cwru/rung4_compile.json, e'
versionato e lo strumento `compila` del pianificatore lo legge da li'. Pesi casuali: conta dove
finisce ogni strato (NPU o CPU), non l'accuratezza.

    python3 cwru/rung4_compile.py [/percorso/stedgeai]
"""
import json, re, subprocess, sys, tempfile, tomllib
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

HERE = Path(__file__).resolve().parent
CFG = tomllib.loads((HERE / "ladder-config.toml").read_text())
WIN = CFG["data"]["window"]
PROFILE = Path.home() / "Downloads/embassy/examples/stm32n6-burn-train/IoTJ/npu/neuralart.json"


class Calib(CalibrationDataReader):
    def __init__(self):
        rng = np.random.default_rng(0)
        self.it = iter([{"x": rng.standard_normal((1, 1, WIN)).astype(np.float32)} for _ in range(32)])

    def get_next(self):
        return next(self.it, None)


def backbone(alpha, first):
    mods, cin = [], 1
    for c, k, s in [first] + CFG["model"]["layers"][1:]:
        cout = max(1, int(round(c * alpha)))
        mods += [nn.Conv1d(cin, cout, k, s, padding=1 if k == 3 else 0), nn.BatchNorm1d(cout), nn.ReLU()]
        cin = cout
    return nn.Sequential(*mods, nn.AdaptiveAvgPool1d(1), nn.Flatten()).eval()


def main(stedgeai):
    out = {}
    for name, first in CFG["rung4"]["first_layers"].items():
        for alpha in CFG["model"]["alphas"]:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                torch.manual_seed(0)
                torch.onnx.export(backbone(alpha, first), torch.randn(1, 1, WIN), str(d / "f32.onnx"), input_names=["x"],
                                  output_names=["y"], opset_version=13, dynamo=False)
                quantize_static(str(d / "f32.onnx"), str(d / "qdq.onnx"), Calib(), quant_format=QuantFormat.QDQ,
                                per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
                r = subprocess.run([stedgeai, "generate", "--model", str(d / "qdq.onnx"), "--target", "stm32n6",
                                    "--st-neural-art", f"ram-only@{PROFILE}"], cwd=d, capture_output=True, text=True, timeout=900)
                rep = d / "st_ai_output" / "network_generate_report.txt"
                if r.returncode or not rep.exists():
                    out[f"{name}|{alpha}"] = {"ok": False, "log": (r.stdout + r.stderr)[-2000:]}
                    continue
                txt = rep.read_text()
                flags = re.findall(r"EpochBlock_Flags_(pure_hw|pure_sw|hybrid)", (d / "st_ai_output" / "network.c").read_text())
                macc = {m[0]: int(m[1].replace(",", "")) for m in re.findall(r"(_\d+_Relu_output_0) \(Conv\)\s+\S+\s+\S+\s+([\d,]+)", txt)}
                out[f"{name}|{alpha}"] = {
                    "ok": True, "epochs": {k: flags.count(k) for k in ("pure_hw", "hybrid", "pure_sw")},
                    "conv_macc": list(macc.values()),
                    # la parte del rapporto che dice dove gira ogni epoca; i percorsi locali non servono
                    "report": txt.split("Used memory ranges")[-1][:6000].strip()}
            print(name, alpha, out[f"{name}|{alpha}"].get("epochs"), flush=True)
    (HERE / "rung4_compile.json").write_text(json.dumps({"stedgeai": subprocess.run([stedgeai, "--version"], capture_output=True, text=True).stdout.strip(), "cells": out}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/Applications/ST/STEdgeAI/4.1/Utilities/macarm/stedgeai")
