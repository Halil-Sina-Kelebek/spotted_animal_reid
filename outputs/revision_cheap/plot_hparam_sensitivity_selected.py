"""Supplementary Fig. S4 without default hyperparameters (user, 2026-12-18): sensitivity of each head to each
pre-training hyperparameter around the setting that the paper uses, i.e. the one selected on the other two datasets.

From the full grid in outputs/head_tuning (every setting, seed 0, top-k AUC k = 1..20 fused with S_loc, multi-animal
crops left out; the grid covers every combination, so no new runs). For each dataset (colour), solid: top-k AUC as
one hyperparameter varies with all others at the values selected for that dataset (outputs/head_tuning/selected.json,
lodo_seed0[dataset].chosen_on_others); star: the selected value. Dotted / dashed: best / median over all settings with
that value. One figure per head, rows = backbones, columns = hyperparameters.

    outputs/fig4_revision/run_in_docker.sh outputs/revision_cheap/plot_hparam_sensitivity_selected.py
Writes into --out (default figures_hparam_selected_export/, never overwritten; outputs/plot_export.py):
hparam_sensitivity_<head>.{png,pdf} + _data.csv, every panel alone (_panels/, with its _data.csv), and
hparam_spread.csv: per head, backbone, dataset and hyperparameter, the range of the solid curve (max - min AUC).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
TUNING = HERE.parent / "head_tuning"
sys.path.insert(0, str(TUNING))
sys.path.insert(0, str(HERE.parent))
from grid import GRIDS  # noqa: E402
from plot_export import savefig, write_rows  # noqa: E402

SELECTED = json.loads((TUNING / "selected.json").read_text())
DATASETS = {"LeopardID102": "#1f77b4", "SpottedHyenaID109": "#ff7f0e", "SpottedHyenaID415": "#2ca02c"}
BACKBONES = {"megad": "MegaDescriptor", "miewid": "MiewID", "dinov2": "DINOv2"}
HEADS = {"spotted": r"Spotted$_\mathrm{cam}$", "d2k": r"Spotted$_\mathrm{enc}$"}
LABELS = {"lr": "learning rate", "epochs": "epochs", "rank": "rank", "lambda_neg": r"$\lambda_n$ ($\lambda_p$ = 1)",
          "positive_target": r"positive target $c^+$", "lambda_keep": r"$\lambda_{keep}$", "margin": "margin $m$",
          "k": "$k$ (ranking boundary)"}
plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                     "axes.unicode_minus": False, "font.size": 12})


def chosen(head, bb, d):
    return SELECTED[bb][head]["lodo_seed0"][d]["chosen_on_others"]


def panel(ax, head, bb, p, rows, legend):
    out = []
    values = GRIDS[head][p]
    xs = np.arange(len(values))
    for d, col in DATASETS.items():
        sub = [x for x in rows if x["dataset"] == d]
        sel = chosen(head, bb, d)
        oat = [next((x["auc"] for x in sub if x["hp"] == {**sel, p: v}), np.nan) for v in values]
        best = [max((x["auc"] for x in sub if x["hp"][p] == v), default=np.nan) for v in values]
        med = [float(np.median([x["auc"] for x in sub if x["hp"][p] == v])) if sub else np.nan for v in values]
        ax.plot(xs, oat, color=col, lw=2, marker="o", ms=4, label=d if legend else None)
        i = values.index(sel[p])
        ax.plot(xs[i], oat[i], marker="*", ms=13, color=col, mec="k", mew=0.6, zorder=5)
        ax.plot(xs, best, color=col, lw=1, ls=":")
        ax.plot(xs, med, color=col, lw=1, ls="--")
        out += [{"head": head, "backbone": bb, "hyperparameter": p, "value": v, "dataset": d,
                 "selected_value": sel[p], "is_selected": v == sel[p],
                 "selected_setting": json.dumps(sel, sort_keys=True), "auc_others_at_selected": float(o),
                 "auc_best": float(b), "auc_median": float(m),
                 "n_settings": sum(x["hp"][p] == v for x in sub)} for v, o, b, m in zip(values, oat, best, med)]
    ax.set_xticks(xs, [f"{v:g}" for v in values])
    ax.grid(True, color="0.9")
    return out


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=HERE / "figures_hparam_selected_export")
    out = parser.parse_args().out
    spread = []
    for head, name in HEADS.items():
        params = [p for p, v in GRIDS[head].items() if len(v) > 1]
        fig, axes = plt.subplots(len(BACKBONES), len(params), figsize=(3.6 * len(params), 3.2 * len(BACKBONES)),
                                 squeeze=False)
        data, rows_by_bb = [], {}
        for r, bb in enumerate(BACKBONES):
            path = TUNING / "results" / f"{bb}_{head}.jsonl"
            rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
            rows_by_bb[bb] = rows = [x for x in rows if x["seed"] == 0]
            for c, p in enumerate(params):
                ax = axes[r, c]
                prow = panel(ax, head, bb, p, rows, legend=(r, c) == (0, 0))
                data += prow
                for d in DATASETS:
                    v = [x["auc_others_at_selected"] for x in prow if x["dataset"] == d]
                    spread.append({"head": head, "backbone": bb, "dataset": d, "hyperparameter": p,
                                   "auc_selected": next(x["auc_others_at_selected"] for x in prow
                                                        if x["dataset"] == d and x["is_selected"]),
                                   "auc_min": min(v), "auc_max": max(v), "range": max(v) - min(v)})
                if r == len(BACKBONES) - 1:
                    ax.set_xlabel(LABELS.get(p, p))
                if c == 0:
                    ax.set_ylabel(f"{BACKBONES[bb]}\ntop-k AUC")
        fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.suptitle(f"{name}: top-k AUC (k = 1..20, fused with $S_{{loc}}$, seed 0) against each hyperparameter. "
                     "Solid: others at the values selected for the dataset (star: selected value); "
                     "dotted: best, dashed: median over all other settings", fontsize=12, y=1.04)
        fig.tight_layout()
        stem = out / f"hparam_sensitivity_{head}"
        savefig(fig, stem, dpi=110)
        plt.close(fig)
        write_rows(out / f"{stem.name}_data.csv", data)
        for r, bb in enumerate(BACKBONES):
            for c, p in enumerate(params):
                fig, ax = plt.subplots(figsize=(4.6, 3.8))
                prow = panel(ax, head, bb, p, rows_by_bb[bb], legend=True)
                ax.set_xlabel(LABELS.get(p, p))
                ax.set_ylabel("top-k AUC")
                ax.set_title(f"{name}, {BACKBONES[bb]}", fontsize=11)
                ax.legend(fontsize=7, frameon=False, loc="best")
                fig.tight_layout()
                pstem = out / f"{stem.name}_panels" / f"{stem.name}_r{r}c{c}_{bb}_{p}"
                savefig(fig, pstem)
                plt.close(fig)
                write_rows(pstem.parent / f"{pstem.name}_data.csv", prow)
        print(f"wrote {stem} (+ data and {len(BACKBONES) * len(params)} panels)")
    write_rows(out / "hparam_spread.csv", spread)


if __name__ == "__main__":
    main()
