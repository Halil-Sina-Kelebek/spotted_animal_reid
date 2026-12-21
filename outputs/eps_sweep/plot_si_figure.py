"""Supplementary figure of the DBSCAN eps sweep (user, 2026-12-20): Fig. 6-style annotation curves across eps, plus
the summary metric against the eps factor, with an explicit legend (one entry per method and backbone).

Redrawn from the saved plotted data of analyse.py (nothing is recomputed):
  <analysis>/envelope/overview_data.csv   mean curve at the paper's eps (factor 1) and the range of the mean curves
                                          over the factors 0.5, 0.75, 1, 1.25, 1.5
  <analysis>/summary.csv                  q80 (queries to 80 % of the matches, mean curve; seed range) and the share
                                          of the matches found within the budget, per factor

Layout: (a) rows 1-2: share of the matches found against queries (line: paper eps; band: range over eps x 0.5-1.5);
(b) rows 3-4: q80 against the eps factor (LeopardID102, SpottedHyenaID109) and the share found within the budget
(SpottedHyenaID415, where the image-only backbones never reach 80 %). Colours as in Fig. 6 of the paper.

    run_in_docker.sh outputs/eps_sweep/plot_si_figure.py [--analysis DIR] [--out DIR]

Writes (new folder, nothing is overwritten; outputs/plot_export.py) <out>/rev_eps_sensitivity.{png,pdf}, its plotted
data (_data.csv), the legend entries (_legend.csv) and every panel with its own legend and data (_panels/).
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # outputs/plot_export.py

DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BUDGET_DATASET = "SpottedHyenaID415"
BACKBONES = {"megad": ("MegaDescriptor", "#d62728"), "miewid": ("MiewID", "#2ca02c")}
# method: (label with {bb} for the backbone name, colour or None = backbone colour, line style, marker)
METHODS = {"cam": (r"Spotted$_\mathrm{cam}$ ({bb})", "#1f77b4", "-", "o"),
           "enc": (r"Spotted$_\mathrm{enc}$ ({bb})", "#9467bd", "-", "s"),
           "fused": (r"{bb} $\odot$ $S_\mathrm{loc}$", "#e377c2", "-", "^"),
           "backbone": ("{bb} (image only)", None, "--", "D")}
FACTORS = [0.5, 0.75, 1.0, 1.25, 1.5]


def style(m, bb):
    label, colour, ls, marker = METHODS[m]
    return label.replace("{bb}", BACKBONES[bb][0]), colour or BACKBONES[bb][1], ls, marker


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--analysis", type=Path, default=HERE / "analysis" / "final_20261218_1938")
    parser.add_argument("--out", type=Path, default=None,
                        help="default: <analysis>/si_figure (with --curves-only: <analysis>/si_figure_envelope)")
    parser.add_argument("--curves-only", action="store_true",
                        help="only block (a), the annotation curves with the band over eps (rev_eps_envelope; the "
                             "version used in the SI, user 2026-12-20)")
    args = parser.parse_args()
    out = args.out or args.analysis / ("si_figure_envelope" if args.curves_only else "si_figure")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import StrMethodFormatter

    from plot_export import savefig, write_rows

    plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 12})
    env = defaultdict(list)
    for r in csv.DictReader(open(args.analysis / "envelope" / "overview_data.csv")):
        env[(r["dataset"], r["backbone"], r["method"])].append(r)
    summ = {}
    for r in csv.DictReader(open(args.analysis / "summary.csv")):
        summ[(r["dataset"], r["backbone"], r["method"], float(r["factor"]))] = r

    def num(x):
        return float(x) if x not in ("", None, "None") else None

    def draw_curves(ax, d, bb, fontsize):
        rows = []
        total = float(summ[(d, bb, "cam", 1.0)]["total_matches"])
        xe = max(int(r["queries"]) for m in METHODS for r in env[(d, bb, m)])
        for m in METHODS:
            _, colour, ls, _ = style(m, bb)
            c = env[(d, bb, m)]
            q = [int(r["queries"]) for r in c]
            ax.fill_between(q, [float(r["band_min"]) / total for r in c], [float(r["band_max"]) / total for r in c],
                            color=colour, alpha=0.16, lw=0)
            ax.plot(q, [float(r["paper_eps_mean"]) / total for r in c], color=colour, ls=ls, lw=1.8)
            rows += [{"panel": "curves", "total_matches": int(total), **r} for r in c]
        ax.set_xlim(0, xe)
        ax.set_ylim(0, 1.02)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(True, color="0.92")
        ax.tick_params(labelsize=fontsize - 1)
        ax.set_xlabel("queries to the expert", fontsize=fontsize)
        ax.set_ylabel("share of true matches found", fontsize=fontsize)
        return rows

    def draw_factor(ax, d, bb, fontsize):
        rows = []
        budget = d == BUDGET_DATASET
        key = ("found_at_end", "found_at_end_min", "found_at_end_max") if budget else \
              ("q80_mean_curve", "q80_min", "q80_max")
        for m in METHODS:
            _, colour, ls, marker = style(m, bb)
            xs, ys, lo, hi = [], [], [], []
            for f in FACTORS:
                r = summ.get((d, bb, m, f))
                if r is None or num(r[key[0]]) is None:
                    continue
                y = num(r[key[0]])
                ymin, ymax = num(r[key[1]]), num(r[key[2]])
                xs.append(f)
                ys.append(y)
                lo.append(max(0.0, y - ymin) if int(r["n_seeds"]) > 1 and ymin is not None else 0.0)
                hi.append(max(0.0, ymax - y) if int(r["n_seeds"]) > 1 and ymax is not None else 0.0)
                rows.append({"panel": "factor", "dataset": d, "backbone": bb, "method": m, "factor": f,
                             "eps": r["eps"], "n_seeds": r["n_seeds"], "metric": key[0], "value": y,
                             "seed_min": ymin, "seed_max": ymax})
            ax.errorbar(xs, ys, yerr=[lo, hi], color=colour, ls=ls, lw=1.6, marker=marker, ms=6.5,
                        elinewidth=1.0, capsize=3, mec="white", mew=0.8)
        ax.axvline(1.0, color="0.55", ls=":", lw=1)
        ax.set_xticks(FACTORS)
        ax.set_xticklabels([f"{f:g}" for f in FACTORS])
        ax.set_xlim(0.42, 1.58)
        ax.grid(True, color="0.92")
        ax.tick_params(labelsize=fontsize - 1)
        ax.set_xlabel(r"$\varepsilon$ / $\varepsilon$ used in the paper", fontsize=fontsize)
        if budget:
            ax.set_ylim(0, 1.02)
            ax.set_ylabel("share of true matches found\nwithin 30,000 queries", fontsize=fontsize)
        else:
            ax.set_ylim(0, None)
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.set_ylabel("queries to find 80%\nof the true matches", fontsize=fontsize)
        return rows

    def handles(bbs, markers=True):
        """One entry per method and backbone: band + line + marker, so the entry explains both blocks."""
        hs, labels, rows = [], [], []
        for m in METHODS:
            for bb in bbs:
                label, colour, ls, marker = style(m, bb)
                hs.append((Patch(color=colour, alpha=0.16, lw=0),
                           Line2D([], [], color=colour, ls=ls, lw=1.8, marker=marker if markers else None, ms=6, mec="white",
                                  mew=0.8)))
                labels.append(label)
                rows.append({"method": m, "backbone": bb, "label": label, "colour": colour, "linestyle": ls,
                             "marker": marker})
        return hs, labels, rows

    bbs = list(BACKBONES)
    if args.curves_only:
        return curves_only(args, out, bbs, draw_curves, handles, plt, HandlerTuple, savefig, write_rows)
    fig, axes = plt.subplots(4, 3, figsize=(14, 17.2), squeeze=False)
    all_rows = []
    for i, bb in enumerate(bbs):
        for j, d in enumerate(DATASETS):
            ax = axes[i, j]
            all_rows += draw_curves(ax, d, bb, 12)
            ax.set_title(f"{d}, {BACKBONES[bb][0]}", fontsize=13)
            ax = axes[2 + i, j]
            all_rows += draw_factor(ax, d, bb, 12)
            ax.set_title(f"{d}, {BACKBONES[bb][0]}", fontsize=13)
    for row, letter in ((0, "a"), (2, "b")):
        axes[row, 0].annotate(f"({letter})", xy=(-0.2, 1.1), xycoords="axes fraction", fontsize=16,
                              fontweight="bold", va="bottom")
    hs, labels, legend_rows = handles(bbs)
    # ncol=4 with entries ordered method by method: each column is one method, each row one backbone.
    fig.legend(hs, labels, loc="lower center", ncol=4, frameon=False, fontsize=11.5, handlelength=3.2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, columnspacing=1.8,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=2.2)
    name = "rev_eps_sensitivity"
    savefig(fig, out / name)
    plt.close(fig)
    write_rows(out / f"{name}_data.csv", all_rows)
    write_rows(out / f"{name}_legend.csv", legend_rows)

    for bb in bbs:
        hs, labels, _ = handles([bb])
        for d in DATASETS:
            for kind, draw in (("curves", draw_curves), ("factor", draw_factor)):
                fig, ax = plt.subplots(figsize=(6.4, 5.8))
                rows = draw(ax, d, bb, 11)
                ax.set_title(f"{d}, {BACKBONES[bb][0]}", fontsize=12)
                fig.legend(hs, labels, loc="lower center", ncol=2, frameon=False, fontsize=9.5, handlelength=3.0,
                           handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, bbox_to_anchor=(0.5, 0.0))
                fig.tight_layout(rect=(0, 0.14, 1, 1))
                stem = out / f"{name}_panels" / f"{name}_{kind}_{d}_{bb}"
                savefig(fig, stem)
                plt.close(fig)
                write_rows(stem.parent / f"{stem.name}_data.csv", rows)
    print(f"written to {out}")


def curves_only(args, out, bbs, draw_curves, handles, plt, HandlerTuple, savefig, write_rows):
    """Block (a) alone: 2 x 3 panels (rows: backbones, columns: datasets), explicit legend below."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.4), squeeze=False)
    all_rows = []
    for i, bb in enumerate(bbs):
        for j, d in enumerate(DATASETS):
            all_rows += draw_curves(axes[i, j], d, bb, 12)
            axes[i, j].set_title(f"{d}, {BACKBONES[bb][0]}", fontsize=13)
    hs, labels, legend_rows = handles(bbs, markers=False)
    fig.legend(hs, labels, loc="lower center", ncol=4, frameon=False, fontsize=11.5, handlelength=3.2,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, columnspacing=1.8,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=1.5)
    name = "rev_eps_envelope"
    savefig(fig, out / name)
    plt.close(fig)
    write_rows(out / f"{name}_data.csv", all_rows)
    write_rows(out / f"{name}_legend.csv", legend_rows)
    for bb in bbs:
        hs, labels, _ = handles([bb], markers=False)
        for d in DATASETS:
            fig, ax = plt.subplots(figsize=(6.4, 5.8))
            rows = draw_curves(ax, d, bb, 11)
            ax.set_title(f"{d}, {BACKBONES[bb][0]}", fontsize=12)
            fig.legend(hs, labels, loc="lower center", ncol=2, frameon=False, fontsize=9.5, handlelength=3.0,
                       handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, bbox_to_anchor=(0.5, 0.0))
            fig.tight_layout(rect=(0, 0.14, 1, 1))
            stem = out / f"{name}_panels" / f"{name}_{d}_{bb}"
            savefig(fig, stem)
            plt.close(fig)
            write_rows(stem.parent / f"{stem.name}_data.csv", rows)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
