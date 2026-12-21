"""Weighted fusion and sensitivity to the feasibility parameter s (reviewer 2), top-k, multi-animal crops left out.

S_loc(s) = exp(-s * dx~ / dt~) (paper Eq. 1-3; the paper uses s = 1). Two questions:
  1. Is a weighted fusion better than the product? Additive: (1 - w) * S + w * S_loc, w = 0 ... 1 (w = 0: the
     similarity alone, w = 1: S_loc alone). A weighted product S * S_loc^w is the same as the product with
     s = w, since S_loc(s)^w = S_loc(s * w); it is reported as "fixed head, S_loc^w".
  2. How sensitive are the results to s? For each s the pseudo-labels are rebuilt from S_loc(s) and the heads
     retrained: the paper head's positives (same camera) do not depend on s and its negatives (S_loc == 0)
     only through underflow; D2k's negatives (S_loc < 1e-3 and look-alike) do. Then fused with S_loc(s).
S is the raw backbone, the paper head (R0) or D2k; heads 3 seeds.

    outputs/fig4_revision/run_in_docker.sh outputs/revision_cheap/fusion_s.py [--backbones megad,miewid,dinov2]
    outputs/fig4_revision/run_in_docker.sh outputs/revision_cheap/fusion_s.py --plot
Writes results/fusion_s/<dataset>_<backbone>.json and, into --out (default figures_fusion_s_export/, never
overwritten; outputs/plot_export.py), fusion_s_<backbone>.{png,pdf} + _data.csv (plotted top-1, mean and per seed),
every panel alone (fusion_s_<backbone>_panels/) and fusion_s.md. figures/ and results/*.md hold the earlier version.

--heads lodo: both heads as in the revised Table 2 (head_tuning/heads.train_spotted / train_d2k with the
leave-one-dataset-out hyperparameters for the evaluated dataset, 5 seeds; the s sweep retrains them with the same
hyperparameters). Writes results/fusion_s_lodo/ and figures_fusion_s_lodo_export/ (as above, suffix _lodo).
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pretrain_ablation"))
from disagreement_ablation import INFEASIBLE, build_context, evaluate, head_variants, train_variant  # noqa: E402

from spotted.config import load_config  # noqa: E402
from spotted.head import adapted_similarity  # noqa: E402
from spotted.location import _min_max  # noqa: E402

sys.path.insert(0, str(HERE.parent / "head_tuning"))
from heads import selected_lodo, train_d2k, train_spotted  # noqa: E402

OUT, FIG = HERE / "results" / "fusion_s", HERE / "figures"
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
SEEDS = [0, 1, 2]
W_GRID = [round(w, 1) for w in np.linspace(0, 1, 11)]
S_GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
SIMS = {"backbone": "backbone", "R0": "Spotted head (paper)", "D2k": "D2k head"}
SUFFIX = ""  # "_lodo" with --heads lodo
BACKBONES = {"megad": "MegaDescriptor", "miewid": "MiewID", "dinov2": "DINOv2"}


def s_loc_at(ctx, s: float) -> np.ndarray:
    dx, dt = _min_max(ctx.dist_km), _min_max(ctx.secs)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.exp(-s * dx / dt)
    out[(dx == 0) & (dt == 0)] = 1.0
    return out


def heads(ctx, seed: int, device: str, hp: dict | None = None) -> dict:
    if hp is not None:  # --heads lodo
        return {"R0": adapted_similarity(train_spotted(ctx.features, ctx.s_loc, seed, device, hp["spotted"]),
                                         ctx.features),
                "D2k": adapted_similarity(train_d2k(ctx, seed, device, hp["d2k"]), ctx.features)}
    pos, neg, kind, _ = head_variants(ctx)["D2k"]
    return {"R0": adapted_similarity(train_variant("paper", ctx, None, None, seed, device), ctx.features),
            "D2k": adapted_similarity(train_variant(kind, ctx, pos, neg, seed, device), ctx.features)}


def curve(scores, ctx) -> list[float]:
    return evaluate(scores, ctx)["curve"]


def run(cfg, dataset: str, bb: str, device: str, lodo: bool = False) -> dict:
    ctx = build_context(cfg, dataset, bb)
    hp = {h: selected_lodo(bb, h, dataset) for h in ("spotted", "d2k")} if lodo else None
    off = ~np.eye(len(ctx.secs), dtype=bool)
    assert np.abs(s_loc_at(ctx, 1.0) - ctx.s_loc.numpy()).max() < 1e-5, "S_loc(s = 1) differs from the paper's"
    res = {"product": {}, "additive": {}, "power_fixed_head": {}, "s_retrained": {}, "n_negatives": {}}
    s_loc = ctx.s_loc
    # fixed similarities: the backbone and the heads trained at s = 1
    sims = {"backbone": [ctx.s_backbone]}
    per_seed = [heads(ctx, seed, device, hp) for seed in SEEDS]
    for h in ("R0", "D2k"):
        sims[h] = [p[h] for p in per_seed]
    for name, ss in sims.items():
        res["product"][name] = [curve(s * s_loc, ctx) for s in ss]
        res["additive"][name] = {str(w): [curve((1 - w) * s + w * s_loc, ctx) for s in ss] for w in W_GRID}
        res["power_fixed_head"][name] = {str(w): [curve(s * s_loc.pow(w), ctx) for s in ss] for w in S_GRID}
    # s: rebuild the prior and the pseudo-labels, retrain
    for s_val in S_GRID:
        sl = s_loc_at(ctx, s_val)
        ctx_s = dataclasses.replace(ctx, s_loc=torch.from_numpy(sl).float(), infeasible=(sl < INFEASIBLE) & off)
        pos, neg, _, _ = head_variants(ctx_s)["D2k"]
        res["n_negatives"][str(s_val)] = {"R0 (S_loc == 0)": int(((sl == 0) & off).sum() // 2),
                                          "D2k (S_loc < 1e-3 & look-alike)": int(neg.sum() // 2)}
        out = {"backbone": [curve(ctx.s_backbone * ctx_s.s_loc, ctx)], "R0": [], "D2k": []}
        for seed in SEEDS:
            hs = heads(ctx_s, seed, device, hp)
            for h in ("R0", "D2k"):
                out[h].append(curve(hs[h] * ctx_s.s_loc, ctx))
        res["s_retrained"][str(s_val)] = out
        print(f"  {dataset} {bb} s={s_val:g}: top-1 " + ", ".join(
            f"{h} {np.mean([c[0] for c in v]):.3f}" for h, v in out.items()), flush=True)
    return res


def top1(runs) -> float:
    return float(np.mean([c[0] for c in runs]))


def seed_top1(runs) -> dict:
    return {f"seed{SEEDS[i] if i < len(SEEDS) else i}_top1": float(c[0]) for i, c in enumerate(runs)}


def panel_w(ax, r: dict, d: str, bb: str, colours: dict) -> list[dict]:
    """Top row: additive fusion against w (solid) and the product (dashed). Returns the plotted data."""
    rows = []
    for h, col in colours.items():
        ys = [top1(r["additive"][h][str(w)]) for w in W_GRID]
        ax.plot(W_GRID, ys, color=col, lw=2, label=f"{SIMS[h]}: (1 - w) S + w $S_{{loc}}$")
        ax.axhline(top1(r["product"][h]), color=col, ls="--", lw=1.2)
        rows += [{"dataset": d, "backbone": bb, "panel": "additive_w", "similarity": h, "series": "additive",
                  "w": w, "top1": y, **seed_top1(r["additive"][h][str(w)])} for w, y in zip(W_GRID, ys)]
        rows.append({"dataset": d, "backbone": bb, "panel": "additive_w", "similarity": h, "series": "product",
                     "top1": top1(r["product"][h]), **seed_top1(r["product"][h])})
    ax.set_xlabel("w (additive fusion)")
    ax.grid(True, color="0.9")
    return rows


def panel_s(ax, r: dict, d: str, bb: str, colours: dict) -> list[dict]:
    """Bottom row: top-1 against s, heads retrained at each s (solid) or trained at s = 1 (dotted)."""
    rows = []
    for h, col in colours.items():
        ys = [top1(r["s_retrained"][str(s)][h]) for s in S_GRID]
        ax.plot(S_GRID, ys, color=col, lw=2, marker="o", label=f"{SIMS[h]} "
                + ("" if h == "backbone" else "(retrained) ") + r"$\odot$ $S_{loc}(s)$")
        rows += [{"dataset": d, "backbone": bb, "panel": "s", "similarity": h, "series": "retrained at s",
                  "s": sv, "top1": y, **seed_top1(r["s_retrained"][str(sv)][h])} for sv, y in zip(S_GRID, ys)]
        if h != "backbone":
            ys = [top1(r["power_fixed_head"][h][str(s)]) for s in S_GRID]
            ax.plot(S_GRID, ys, color=col, lw=1.2, ls=":",
                    label=f"{SIMS[h]} (trained at s = 1) " + r"$\odot$ $S_{loc}^{\,s}$")
            rows += [{"dataset": d, "backbone": bb, "panel": "s", "similarity": h, "series": "trained at s = 1",
                      "s": sv, "top1": y, **seed_top1(r["power_fixed_head"][h][str(sv)])} for sv, y in zip(S_GRID, ys)]
    ax.axvline(1, color="0.6", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(S_GRID, [f"{s:g}" for s in S_GRID])
    ax.minorticks_off()
    ax.set_xlabel("s (paper: 1)")
    ax.grid(True, color="0.9")
    return rows


def plot_and_table(backbones: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(HERE.parent))
    from plot_export import fresh, savefig, write_rows
    plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 12})
    colours = {"backbone": "#e377c2", "R0": "k", "D2k": "#9467bd"}
    md = []
    for bb in backbones:
        res = {d: json.loads((OUT / f"{d}_{bb}.json").read_text()) for d in DATASETS if (OUT / f"{d}_{bb}.json").exists()}
        if not res:
            continue
        name = f"fusion_s{SUFFIX}_{bb}"
        fig, axes = plt.subplots(2, len(res), figsize=(6.5 * len(res), 9), squeeze=False)
        rows = []
        for c, (d, r) in enumerate(res.items()):
            rows += panel_w(axes[0, c], r, d, bb, colours)
            axes[0, c].set_title(d, fontsize=14)
            rows += panel_s(axes[1, c], r, d, bb, colours)
            if c == 0:
                axes[0, 0].set_ylabel("top-1 (dashed: product, the paper's fusion)")
                axes[1, 0].set_ylabel("top-1")
        for a in axes[:, -1]:
            a.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=10)
        fig.suptitle(f"{BACKBONES[bb]}: weighted fusion (top) and sensitivity to s (bottom); top-1, paper protocol, "
                     f"multi-animal crops left out; heads {len(SEEDS)} seeds"
                     + (", hyperparameters selected on the other two datasets" if SUFFIX else ""), fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        savefig(fig, out / name, dpi=110)
        plt.close(fig)
        write_rows(out / f"{name}_data.csv", rows)
        for c, (d, r) in enumerate(res.items()):
            for row, (key, draw, ylabel) in enumerate((
                    ("additive_w", panel_w, "top-1 (dashed: product, the paper's fusion)"),
                    ("s", panel_s, "top-1"))):
                fig, ax = plt.subplots(figsize=(6.4, 4.6))
                prow = draw(ax, r, d, bb, colours)
                ax.set_title(f"{BACKBONES[bb]}, {d}", fontsize=12)
                ax.set_ylabel(ylabel)
                ax.legend(loc="best", frameon=False, fontsize=8)
                fig.tight_layout()
                stem = out / f"{name}_panels" / f"{name}_r{row}c{c}_{d}_{key}"
                savefig(fig, stem)
                plt.close(fig)
                write_rows(stem.parent / f"{stem.name}_data.csv", prow)
        # table: product vs best additive (oracle w, and w chosen on the other two datasets)
        md += [f"\n### {bb}: top-1, product (paper) vs additive fusion\n",
               "| dataset | similarity | product | best additive (w) | additive, w chosen on the other datasets (w) |",
               "|---|---|---|---|---|"]
        for d, r in res.items():
            for h in SIMS:
                add = {w: top1(r["additive"][h][str(w)]) for w in W_GRID}
                best = max(add, key=add.get)
                others = [o for o in res if o != d]
                lodo = max(W_GRID, key=lambda w: np.mean([top1(res[o]["additive"][h][str(w)]) for o in others])) \
                    if others else best
                md.append(f"| {d} | {SIMS[h]} | {top1(r['product'][h]):.3f} | {add[best]:.3f} ({best:g}) | "
                          f"{add[lodo]:.3f} ({lodo:g}) |")
        md += [f"\n### {bb}: top-1 against s (heads retrained at each s)\n",
               "| dataset | similarity | " + " | ".join(f"s={s:g}" for s in S_GRID) + " |",
               "|---|---|" + "---|" * len(S_GRID)]
        for d, r in res.items():
            for h in SIMS:
                md.append(f"| {d} | {SIMS[h]} | " + " | ".join(f"{top1(r['s_retrained'][str(s)][h]):.3f}"
                                                            for s in S_GRID) + " |")
    fresh(out / f"fusion_s{SUFFIX}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backbones", default="megad,miewid,dinov2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plot", action="store_true", help="only plot / tabulate finished results")
    parser.add_argument("--heads", choices=["default", "lodo"], default="default")
    parser.add_argument("--out", type=Path, default=None, help="new folder for figures, data and table "
                        "(default figures_fusion_s[_lodo]_export); existing files are never overwritten")
    args = parser.parse_args()
    global OUT, SUFFIX, SEEDS, SIMS
    if args.heads == "lodo":
        OUT, SUFFIX, SEEDS = HERE / "results" / "fusion_s_lodo", "_lodo", [0, 1, 2, 3, 4]
        SIMS = {"backbone": "backbone", "R0": r"Spotted$_\mathrm{cam}$", "D2k": r"Spotted$_\mathrm{enc}$"}
    backbones = args.backbones.split(",")
    if not args.plot:
        cfg = load_config()
        OUT.mkdir(parents=True, exist_ok=True)
        for bb in backbones:
            for d in DATASETS:
                path = OUT / f"{d}_{bb}.json"
                if path.exists():
                    continue
                path.write_text(json.dumps(run(cfg, d, bb, args.device, lodo=args.heads == "lodo")))
    plot_and_table(backbones, args.out or HERE / f"figures_fusion_s{SUFFIX}_export")


if __name__ == "__main__":
    main()
