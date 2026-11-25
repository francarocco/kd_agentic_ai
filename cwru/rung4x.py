"""Tabella delle ricette del gradino 4 su Paderborn e HUST: rung4.py invariato, con lo strato dei dati
di extra.py. Solo lo stadio `table` (nessun LLM): serve a vedere quanto margine c'e' oltre la ricetta fissa.

Uso, da kd_agentic_ai:  PILOT_DATASET=paderborn|hust python3 cwru/rung4x.py table
Uscite in runs/<dataset>/rung4-table/.
"""
import sys

import udtl as U  # importa extra, che sostituisce lo strato dei dati di pilot
import extra
import rung4 as R

CAMP = U.campaign_dir()
R.R4["kd_choices_from"] = f"../{extra.NAME}/{CAMP.name}"  # iperparametri JSA del sorgente: quelli della campagna del dataset


def out_dir():
    d = CAMP.parent / "rung4-table"
    d.mkdir(exist_ok=True)
    return d


R.out_dir = out_dir
if __name__ == "__main__":
    sys.exit(R.main("table"))
