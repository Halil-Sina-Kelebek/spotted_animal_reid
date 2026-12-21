"""Supplementary Fig. S3 with the heads re-selected for the additive fusion (requested 2026-12-18).

The w rows of the earlier Fig. S3 (fusion_s.py --heads lodo) used the heads' hyperparameters selected for the product
S x S_loc. Here the heads use the setting chosen jointly with w for the additive fusion (1 - w) S + w S_loc
(head_tuning/grid_additive.py: results_additive/selected.json, chosen on the other two datasets by top-k AUC), are
trained with 5 seeds and scored at every w = 0, 0.1, ..., 1; the backbone is scored at every w (its w chosen the same
way: fusion_hitl/fusion_w.json). At the selected w this reproduces results_additive/eval.json (checked and printed).
The s rows are unchanged (results/fusion_s_lodo: product, heads with the main-text hyperparameters retrained at each
s); the dashed lines are the product with the main-text heads (same run).

    GPU=2 outputs/fig4_revision/run_in_docker.sh outputs/revision_cheap/fusion_additive_retuned.py           # compute
    outputs/fig4_revision/run_in_docker.sh outputs/revision_cheap/fusion_additive_retuned.py --plot          # figures

Compute writes results/fusion_additive_retuned/<dataset>_<backbone>.json (every seed's top-k curve, k = 1..20, at every
w; never overwritten). --plot writes into --out (default figures_fusion_additive_retuned_export/, new folder):
fusion_retuned_<backbone>.{png,pdf} + _data.csv (plotted top-1: mean and per seed) and every panel alone with its data.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent
sys.path.insert(0, str(OUTPUTS))  # plot_export
sys.path.insert(0, str(OUTPUTS / "head_tuning"))
sys.path.insert(0, str(OUTPUTS / "pretrain_ablation"))
sys.path.insert(0, str(HERE))

RES = HERE / "results" / "fusion_additive_retuned"
S_RES = HERE / "results" / "fusion_s_lodo"
ADD = OUTPUTS / "head_tuning" / "results_additive"
FUSION_W = OUTPUTS / "fusion_hitl" / "fusion_w.json"
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BACKBONES = {"megad": "MegaDescriptor", "miewid": "MiewID"}
W_GRID = [round(w, 1) for w in np.linspace(0, 1, 11)]
SEEDS = [0, 1, 2, 3, 4]
# names as in the paper; keys: this script (backbone / spotted / d2k) and fusion_s.py (backbone / R0 / D2k)
NAMES = {"backbone": "backbone", "spotted": r"Spotted$_\mathrm{cam}$", "d2k": r"Spotted$_\mathrm{enc}$"}
COLOURS = {"backbone": "#e377c2", "spotted": "k", "d2k": "#9467bd"}
S_KEY = {"backbone": "backbone", "spotted": "R0", "d2k": "D2k"}


def compute(backbones, device):
    import torch  # noqa: F401
    from disagreement_ablation import build_context
    from grid_additive import additive, curve
    from heads import train_d2k, train_spotted

    from plot_export import fresh
    from spotted.config import load_config
    from spotted.head import adapted_similarity
    cfg = load_config()
    sel = json.loads((ADD / "selected.json").read_text())
    fw = json.loads(FUSION_W.read_text())
    ev = json.loads((ADD / "eval.json").read_text())
    for bb in backbones:
        for d in DATASETS:
            out = RES / f"{d}_{bb}.json"
            if out.exists():
                print(f"exists, skipped: {out}")
                continue
            ctx = build_context(cfg, d, bb)
            gt, s_loc = ctx.gt.to(device), ctx.s_loc
            rec = {"dataset": d, "backbone": bb, "w_grid": W_GRID, "seeds": SEEDS,
                   "backbone": {"w_selected": fw[d][bb],
                                "curves": {str(w): [curve(additive(ctx.s_backbone, s_loc, w), gt, device)]
                                           for w in W_GRID}}}
            for head in ("spotted", "d2k"):
                a = sel[bb][head][d]
                train = (lambda hp, s: train_spotted(ctx.features, ctx.s_loc, s, device, hp)) if head == "spotted" \
                    else (lambda hp, s: train_d2k(ctx, s, device, hp))
                sims = [adapted_similarity(train(a["hp"], seed), ctx.features) for seed in SEEDS]
                rec[head] = {"w_selected": a["w"], "hp": a["hp"],
                             "curves": {str(w): [curve(additive(s, s_loc, w), gt, device) for s in sims]
                                        for w in W_GRID}}
                mine = np.array(rec[head]["curves"][str(a["w"])])
                ref = np.array(ev[bb][d][head]["additive"]["curves"])
                print(f"{bb} {d} {head}: w = {a['w']}, top-1 {100 * mine[:, 0].mean():.1f} "
                      f"(eval.json {100 * ref[:, 0].mean():.1f}; max |diff| {np.abs(mine - ref).max():.4f})", flush=True)
            fresh(out).write_text(json.dumps(rec))


def plot(backbones, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import fusion_s
    from plot_export import savefig, write_rows
    fusion_s.SEEDS = SEEDS
    fusion_s.SIMS = {S_KEY[k]: NAMES[k] for k in NAMES}
    s_colours = {S_KEY[k]: c for k, c in COLOURS.items()}
    plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 12})

    def top1(curves):
        return float(np.mean([c[0] for c in curves]))

    def panel_w(ax, rec, srec, d, bb):
        rows = []
        for h, col in COLOURS.items():
            ys = [top1(rec[h]["curves"][str(w)]) for w in W_GRID]
            ws = rec[h]["w_selected"]
            ax.plot(W_GRID, ys, color=col, lw=2, label=f"{NAMES[h]}: (1 - w) S + w $S_{{loc}}$")
            ax.plot([ws], [top1(rec[h]["curves"][str(ws)])], color=col, marker="o", ms=7, ls="none")
            prod = srec["product"][S_KEY[h]]
            ax.axhline(top1(prod), color=col, ls="--", lw=1.2)
            for w, y in zip(W_GRID, ys):
                cs = rec[h]["curves"][str(w)]
                rows.append({"dataset": d, "backbone": bb, "panel": "additive_w", "similarity": h,
                             "series": "additive (hyperparameters selected for it)", "w": w,
                             "selected_w": w == ws, "top1": y, **{f"seed{i}_top1": c[0] for i, c in enumerate(cs)}})
            rows.append({"dataset": d, "backbone": bb, "panel": "additive_w", "similarity": h,
                         "series": "product (main-text hyperparameters)", "top1": top1(prod),
                         **{f"seed{i}_top1": c[0] for i, c in enumerate(prod)}})
        ax.set_xlabel("w (additive fusion)")
        ax.grid(True, color="0.9")
        return rows

    for bb in backbones:
        recs = {d: json.loads((RES / f"{d}_{bb}.json").read_text()) for d in DATASETS}
        srecs = {d: json.loads((S_RES / f"{d}_{bb}.json").read_text()) for d in DATASETS}
        name = f"fusion_retuned_{bb}"
        fig, axes = plt.subplots(2, len(DATASETS), figsize=(6.5 * len(DATASETS), 9), squeeze=False)
        rows = []
        for c, d in enumerate(DATASETS):
            rows += panel_w(axes[0, c], recs[d], srecs[d], d, bb)
            axes[0, c].set_title(f"{BACKBONES[bb]}, {d}", fontsize=14)
            rows += fusion_s.panel_s(axes[1, c], srecs[d], d, bb, s_colours)
        axes[0, 0].set_ylabel("top-1 (dashed: product)")
        axes[1, 0].set_ylabel("top-1")
        for a in axes[:, -1]:
            a.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=10)
        fig.tight_layout()
        savefig(fig, out / name, dpi=110)
        plt.close(fig)
        write_rows(out / f"{name}_data.csv", rows)
        for c, d in enumerate(DATASETS):
            for row, (key, ylabel) in enumerate((("additive_w", "top-1 (dashed: product)"), ("s", "top-1"))):
                fig, ax = plt.subplots(figsize=(6.4, 4.6))
                prow = panel_w(ax, recs[d], srecs[d], d, bb) if key == "additive_w" else \
                    fusion_s.panel_s(ax, srecs[d], d, bb, s_colours)
                ax.set_title(f"{BACKBONES[bb]}, {d}", fontsize=12)
                ax.set_ylabel(ylabel)
                ax.legend(loc="best", frameon=False, fontsize=8)
                fig.tight_layout()
                stem = out / f"{name}_panels" / f"{name}_r{row}c{c}_{d}_{key}"
                savefig(fig, stem)
                plt.close(fig)
                write_rows(stem.parent / f"{stem.name}_data.csv", prow)
        print(f"wrote {name} (+ data, {2 * len(DATASETS)} panels)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backbones", default="megad,miewid")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE / "figures_fusion_additive_retuned_export")
    args = parser.parse_args()
    bbs = args.backbones.split(",")
    if args.plot:
        plot(bbs, args.out)
    else:
        compute(bbs, args.device)


if __name__ == "__main__":
    main()
