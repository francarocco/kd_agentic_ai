"""Mappe di significativita' a coppie, come nello script di Franca (statistical_significance.py):
colore = dimensione dell'effetto appaiata d_z (blu: il metodo di riga e' migliore), testo = esito dopo Holm.
Differenza dichiarata: il test e' Wilcoxon appaiato (regola del paper), non il t-test appaiato.

uso: python3 cwru/significance_heatmap.py runs/<dataset>/pilot-<hash> runs/cwru/rung4-<hash> <cartella figure>
Per Paderborn e HUST il gradino 4 non esiste: al posto della cartella rung4 si passa "-". I file prendono il nome del dataset."""
import glob, json, sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ALPHA, K = 0.05, 5
LADDER = {"No intervention": "shift_f1", "Rung 1": "r1_recal_feat_f1", f"Rung 2 (K={K})": f"r2K{K}_feat_f1",
          "Rung 3 SA-Entropy4": f"r3saK{K}_f1", "Rung 3 entropy4": f"r3e4K{K}_f1", "Rung 3 JSA": f"r3jsaK{K}_f1"}
RUNG4 = {"rung3": "Rung 3", "llm": "LLM planner", "fixed_recipe_20_labels": "Fixed, 20 labels", "grid": "Grid", "random": "Random",
         "table": "Lookup table", "bayesian": "Bayesian", "oracle_estimate": "Oracle (estimate)", "oracle_target_validation": "Oracle (validation)",
         "jsa_search_on_target": "JSA search"}


def holm(p):
    import pandas as pd

    p = pd.Series(p, dtype=float)
    out, top = pd.Series(np.nan, index=p.index), 0.0
    for j, (i, q) in enumerate(p.dropna().sort_values(kind="mergesort").items()):
        top = max(top, min(1.0, (p.notna().sum() - j) * q))
        out[i] = top
    return out


def paired_effect(d):
    sd = d.std(ddof=1) if len(d) > 1 else 0.0
    effect = d.mean() / sd if sd > 0 else None
    p = float(wilcoxon(d).pvalue) if len(d) > 5 and np.any(d != 0) else None
    return effect, p


def panel(ax, M, title):
    """M: righe = osservazioni appaiate, colonne = metodi, valori piu' alti = meglio. Famiglia di Holm: il pannello."""
    import pandas as pd
    import seaborn as sns

    order = M.mean().sort_values(ascending=False).index.tolist()
    eff, lab = pd.DataFrame(0.0, index=order, columns=order), pd.DataFrame("", index=order, columns=order)
    pairs = list(combinations(order, 2))
    raw = {}
    for a, b in pairs:
        d = (M[b] - M[a]).dropna().to_numpy()  # come nello script di Franca: negativo = a migliore
        effect, p = paired_effect(d)
        eff.loc[a, b] = effect if effect is not None else 0.0
        eff.loc[b, a] = -eff.loc[a, b]
        raw[(a, b)] = p if p is not None else np.nan
    adj = holm(raw)
    for a, b in pairs:
        lab.loc[a, b] = lab.loc[b, a] = "✓" if adj[(a, b)] < ALPHA else "x"
    lim = max(1.0, float(np.abs(eff.to_numpy()).max()))
    sns.heatmap(eff, ax=ax, cmap="vlag", center=0, vmin=-lim, vmax=lim, annot=lab, fmt="", linewidths=0.5, linecolor="white",
                mask=np.eye(len(order), dtype=bool), annot_kws={"fontfamily": "DejaVu Sans", "fontsize": 11},
                cbar_kws={"shrink": 0.78, "label": "Effect size $d_z$"})
    ax.set_title(f"{title} (n={len(M)})", fontsize=11, weight="bold")
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45, labelsize=9); ax.tick_params(axis="y", rotation=0, labelsize=9)
    for t in ax.get_xticklabels():
        t.set_ha("right")
    return [dict(panel=title, method_a=a, method_b=b, n=len(M), mean_a=M[a].mean(), mean_b=M[b].mean(), effect_size_dz=eff.loc[a, b],
                 p_value=raw[(a, b)], p_value_holm=adj[(a, b)]) for a, b in pairs]


def grid(panels, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    cols = min(3, len(panels))
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 5.2 * rows), squeeze=False)
    out = []
    for ax, (name, M) in zip(axes.ravel(), panels):
        out += panel(ax, M, name)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=14, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (5.2 * rows)))
    fig.savefig(path.with_suffix(".pdf")); fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)
    pd.DataFrame(out).to_csv(path.with_suffix(".csv"), index=False)
    print("scritto", path.with_suffix(".pdf"))


def main(pilot, rung4, out):
    import pandas as pd

    out.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame([r for f in sorted(glob.glob(str(pilot / "rows_*.json"))) for r in json.loads(Path(f).read_text())])
    rows = rows[~rows["variant"].str.startswith("full")]  # per alpha = 1 le tre ricette del gradino 3 coincidono
    ds = pilot.parent.name  # runs/<dataset>/pilot-<hash>
    cols = {k: v for k, v in LADDER.items() if v in rows}  # le campagne piu' vecchie non hanno tutte le ricette del gradino 3
    M = rows[list(cols.values())].rename(columns={v: k for k, v in cols.items()}) * 100
    # un pannello per modalita' di funzionamento (operating_modes.json), non per coppia di shift
    modes = json.loads((Path(__file__).parent / "operating_modes.json").read_text())
    inm = lambda spec: rows["pair"].str.startswith(spec) if isinstance(spec, str) else rows["pair"].isin(spec)
    grid([("All shifts", M)] + [(m, M[inm(d[ds])]) for m, d in modes.items() if ds in d], out / ("significance_ladder" + ("" if ds == "cwru" else f"_{ds}")),
         f"Ladder on {dict(cwru='CWRU', paderborn='Paderborn', hust='HUST').get(ds, ds)}, macro-F1, K={K}, compressed variants: paired effect size, Holm-adjusted Wilcoxon")
    if not (rung4 / "episodes.json").exists():
        return
    ep = pd.DataFrame(json.loads((rung4 / "episodes.json").read_text()))
    ep = ep[ep["method"].isin(RUNG4) & (ep["rep"].fillna(0) == 0 if "rep" in ep else True)]
    A = ep.pivot(index="episode", columns="method", values="acc").rename(columns=RUNG4) * 100
    trig = ep[ep["method"] == "rung3"].set_index("episode")["triggered"]
    grid([("All episodes", A), ("Episodes below target after rung 3", A[trig.reindex(A.index).to_numpy()])], out / "significance_rung4",
         "Rung-4 baselines on CWRU, accuracy: paired effect size, Holm-adjusted Wilcoxon")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
