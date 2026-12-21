"""Top-k panels (revised Fig. 3) with the leave-one-dataset-out tuned heads and the usual baselines.

Curves per dataset x backbone:
  Spotted_cam, Spotted_enc   head S_im x S_loc, hyperparameters chosen on the other two datasets (LODO), mean
                             per-query hit rate over 5 seeds: outputs/head_tuning/results/lodo_curves/*.npz
                             ("held_out"; head_tuning/lodo_curves.py, trained with head_tuning/heads.py)
  S_loc, backbone, backbone x S_loc, HotSpotter, HotSpotter x S_loc
                             deterministic baselines: results_filtered/*.json (compute_curves.py)
Paper protocol throughout (every other image is the gallery, the query excluded; multi-animal crops left out).
HotSpotter curves are on the images that have HotSpotter output (all but 8 of the 1,816 in SpottedHyenaID415).
Plot style: the submitted paper's top-k plotting function (figures_cleaned.ipynb), legend fixed for 7 curves; text.usetex
is off, with Computer Modern Sans (cmss10) and CM mathtext standing in for the LaTeX sans-serif look.

    outputs/fig4_revision/run_in_docker.sh outputs/fig4_revision/plot_topk_lodo.py
Writes <out>/<dataset>_<backbone>_topk.{pdf,png} with the plotted curves (<...>_topk_data.csv: every curve, k = 1..20;
the per-query hit rates behind the head curves are in head_tuning/results/lodo_curves/*.npz), <out>/overview_{main,dinov2}.png and prints top-1/top-5. <out> (--out) defaults to
figures_lodo_export/ and is never overwritten (outputs/plot_export.py).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from plot_export import savefig, write_rows  # noqa: E402

RESULTS = HERE / "results_filtered"
LODO = HERE.parent / "head_tuning" / "results" / "lodo_curves"
FIGURES = HERE / "figures_lodo_export"
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BACKBONES = {"megad": ("MegaDescriptor", "MD", "#d62728"), "miewid": ("MiewID", "MI", "#2ca02c"),
             "dinov2": ("DINOv2", "DI", "#7f7f7f")}
FUSED_BACKBONE_COLOUR = "#e377c2"  # tab10 pink
FUSED_HOTSPOTTER_COLOUR = "#17becf"  # tab10 cyan

FONTSIZE = 21
plt.rcParams.update({
    "font.family": "cmss10",  # LaTeX's \sffamily (Computer Modern Sans)
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "legend.fontsize": FONTSIZE - 5,
    "legend.loc": "lower right",
    "text.usetex": False,
})


def plot_panel(curves, colours, styles, out_stem):
    """The submitted paper's plot_mixed_accuracy_curves with a legend that lists all curves (heads | baselines)."""
    k_values = np.arange(1, 21)
    accs_all = np.array(list(curves.values()))
    fs = FONTSIZE
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, ((label, accs), colour) in enumerate(zip(curves.items(), colours)):
        ax.plot(k_values, accs, label=label, color=colour, linewidth=2, linestyle=styles[i])
        for k_target in [1, 5, 10, 20]:
            x, y = k_target, accs[k_target - 1]
            y_diff = y - accs_all[:, k_target - 1]
            y_diff[y_diff < 0] = 1000
            y_diff[i] = 1000
            offset = 0.05 * (y_diff < 0.05).sum() if y_diff.min() < 0.06 else 0
            ax.text(x, y + offset - 0.08, f"{y:.2f}", color=colour, fontsize=fs, ha="center", va="bottom")
    ax.set_xlabel("Top-k", fontsize=fs)
    ax.set_ylabel("Accuracy", fontsize=fs)
    ax.set_ylim(0, 1)
    ax.minorticks_off()
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.tick_params(labelsize=fs)
    handles, labels = ax.get_legend_handles_labels()
    blank = matplotlib.lines.Line2D([], [], linestyle="none")
    order = [0, 1, 2, None, 3, 4, 5, 6]  # heads and S_loc | backbone, fused backbone, HotSpotter, fused HotSpotter
    ax.legend([handles[i] if i is not None else blank for i in order],
              [labels[i] if i is not None else "" for i in order],
              ncol=2, handlelength=1.5, columnspacing=0.8, borderaxespad=0.3, loc="lower right")
    ax.grid(True)
    plt.tight_layout()
    savefig(fig, out_stem, formats=("pdf", "png"), dpi=200, bbox_inches=None)  # as before: full canvas
    plt.close(fig)


def panel(dataset, backbone):
    res = json.loads((RESULTS / f"{dataset}_{backbone}.json").read_text())["curves"]
    name, short, colour = BACKBONES[backbone]
    heads = {h: np.load(LODO / f"{dataset}_{backbone}_{h}.npz") for h in ("spotted", "d2k")}
    # the LODO files and compute_curves.py score the same backbone x S_loc: check the protocols agree
    ref = heads["spotted"]["backbone_sloc"].mean(0)
    assert np.allclose(ref, res[f"{name} x S_loc"], atol=1e-6), (dataset, backbone, ref[:3], res[f"{name} x S_loc"][:3])
    curves = {
        rf"Spotted$_\mathrm{{cam}}$ ({short})": heads["spotted"]["held_out"].mean(0),
        rf"Spotted$_\mathrm{{enc}}$ ({short})": heads["d2k"]["held_out"].mean(0),
        r"$S_{loc}$": np.array(res["S_loc"]),
        name: np.array(res[name]),
        rf"{name} $\odot$ $S_{{loc}}$": np.array(res[f"{name} x S_loc"]),
        "HotSpotter": np.array(res["HotSpotter"]),
        r"HotSpotter $\odot$ $S_{loc}$": np.array(res["HotSpotter x S_loc"]),
    }
    colours = ["#1f77b4", "#17202a", "#8c564b", colour, FUSED_BACKBONE_COLOUR, "#9467bd", FUSED_HOTSPOTTER_COLOUR]
    styles = ["-", "-", "-", "-", "--", "-", "--"]
    stem = FIGURES / f"{dataset}_{backbone}_topk"
    plot_panel(curves, colours, styles, stem)
    rows = [{"dataset": dataset, "backbone": backbone, "curve": label, "colour": col, "linestyle": ls, "k": k + 1,
             "accuracy": float(accs[k])}
            for (label, accs), col, ls in zip(curves.items(), colours, styles) for k in range(20)]
    write_rows(stem.parent / f"{stem.name}_data.csv", rows)
    print(f"{dataset:18s} {short}: " + "  ".join(f"{lab.split(' (')[0].replace('$', '')}: "
                                                   f"{c[0] * 100:.1f}/{c[4] * 100:.1f}" for lab, c in curves.items()))
    return stem.with_suffix(".png")


def overview(pngs, backbones, path):
    fig, axes = plt.subplots(len(backbones), 3, figsize=(21, 5.8 * len(backbones)), squeeze=False)
    letters = iter("abcdefghi")
    for r, bb in enumerate(backbones):
        for c, d in enumerate(DATASETS):
            ax = axes[r, c]
            ax.imshow(plt.imread(pngs[(d, bb)]))
            ax.axis("off")
            ax.set_title(f"({next(letters)}) {d}", y=-0.08, fontsize=18)
    fig.tight_layout()
    savefig(fig, path, formats=("png",), dpi=110, bbox_inches=None)
    plt.close(fig)


def main():
    global FIGURES
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=FIGURES, help="new folder; existing files are never overwritten")
    FIGURES = parser.parse_args().out
    FIGURES.mkdir(parents=True, exist_ok=True)
    print("top-1 / top-5 (%)")
    pngs = {(d, b): panel(d, b) for b in BACKBONES for d in DATASETS}
    overview(pngs, ["megad", "miewid"], FIGURES / "overview_main")
    overview(pngs, ["dinov2"], FIGURES / "overview_dinov2")
    print(f"figures in {FIGURES}")


if __name__ == "__main__":
    main()
