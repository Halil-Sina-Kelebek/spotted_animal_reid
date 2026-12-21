"""Supplementary figures for the imperfect-expert experiment (MegaDescriptor, seed 0).

  figs/rev_noisy_topk.png    top-1 of the SPAL embedding during the SPAL stage, against the true labels
  figs/rev_noisy_labels.png  true matches found and wrong match labels against queries

Columns: LeopardID102 and SpottedHyenaID109 with missed matches, then with symmetric errors (labels figure:
symmetric errors with the merge check, the unchecked runs faint). Rows: the two heads and the backbone without
location. Replays of the query logs are cached in replay_cache/ (they take most of the time).

Run inside the docker image from the repository root:
    python outputs/noisy_oracle/plot_si.py               # default heads (runs/) -> figures_default_export/
    python outputs/noisy_oracle/plot_si.py --heads lodo  # LODO heads (runs_lodo/) -> figures_lodo_export/
Each figure is written as PNG and PDF with its plotted data (<name>_data.csv), and every panel on its own
(<name>_panels/<name>_r<row>c<col>_<head>_<dataset>_<errors>.{png,pdf} + _data.csv). Nothing is overwritten
(outputs/plot_export.py): an existing output folder must be removed or another --out given. The earlier figures
(figs/, figures_lodo/) are left as they are.
With --heads lodo the heads are those of the revised Fig. 6 (hyperparameters selected on the other two datasets;
Spotted_cam cap-rule eps, Spotted_enc the submitted eps); the backbone row is head-independent (runs/).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # outputs/plot_export.py
from analyse import replay  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS, CACHE = HERE / "runs", HERE / "replay_cache"
BACKBONE, SEED = "megad", 0
DATASETS = ["LeopardID102", "SpottedHyenaID109"]
VARIANTS = {"spotted": r"Spotted$_\mathrm{cam}$", "d2k": r"Spotted$_\mathrm{enc}$",
            "baseline": "backbone (no location)"}
RATES = [0.05, 0.1, 0.125]
COLOURS = {0.0: "k", 0.05: "#ff7f0e", 0.1: "#d62728", 0.125: "#9467bd"}
N_POINTS = 300  # label counts at this many query counts per run


RUNS_LODO = HERE / "runs_lodo"
LODO_VARIANTS = {"spotted_lodo": VARIANTS["spotted"], "d2k_lodo": VARIANTS["d2k"], "baseline": VARIANTS["baseline"]}
LODO_FILE = {"spotted_lodo": "spotted_lodo_rule", "d2k_lodo": "d2k_lodo_f1.000"}  # as written by run_eps.py


def run_path(setting: str, dataset: str, variant: str) -> Path:
    if variant in LODO_FILE:
        return RUNS_LODO / setting / f"{dataset}_{BACKBONE}_{LODO_FILE[variant]}_s{SEED}.json"
    return RUNS / setting / f"{dataset}_{BACKBONE}_{variant}_rule_s{SEED}.json"


def load(setting: str, dataset: str, variant: str) -> dict:
    return json.loads(run_path(setting, dataset, variant).read_text())


def label_curve(setting: str, dataset: str, variant: str, gt: np.ndarray) -> dict:
    cache = CACHE / setting / f"{dataset}_{BACKBONE}_{variant}_s{SEED}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    r = load(setting, dataset, variant)
    at = np.unique(np.linspace(0, len(r["queries"]), N_POINTS).round().astype(int)).tolist()
    steps = replay(r["queries"], gt, at=at)
    out = {"queries": at, "total_matches": r["total_matches"],
           "true": [s["true_matches"] for s in steps], "wrong": [s["wrong_matches"] for s in steps]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    print(f"replayed {setting} {dataset} {variant}", flush=True)
    return out


def columns(fig_kind: str):
    """(dataset, setting prefix suffix, column title) per column."""
    second = "sym" if fig_kind == "topk" else "sym_check"
    second_title = "symmetric errors" if fig_kind == "topk" else "symmetric errors, merge check"
    return ([(d, "miss", f"{d}\nmissed matches") for d in DATASETS]
            + [(d, second, f"{d}\n{second_title}") for d in DATASETS])


def topk_panel(ax, v: str, d: str, kind: str) -> list[dict]:
    """One panel of the top-k figure; returns the plotted data (top-1 and the whole top-k curve, k = 1..20)."""
    rows = []
    for p in [0.0] + RATES:
        setting = "p0_sym" if p == 0 else f"p{p:g}_{kind}"
        t = load(setting, d, v)["topk_trajectory"]
        ax.plot([x["epoch"] for x in t], [x["curve"][0] for x in t], color=COLOURS[p], lw=1.8)
        rows += [{"head": v, "dataset": d, "errors": kind, "p": p, "setting": setting, "backbone": BACKBONE,
                  "seed": SEED, "epoch": x["epoch"], "n_queries": x.get("n_queries"),
                  **{f"top{k + 1}": c for k, c in enumerate(x["curve"])}} for x in t]
    ax.grid(True, color="0.9")
    return rows


def label_panel(ax, v: str, d: str, kind: str, gt) -> list[dict]:
    """One panel of the labels figure; returns the plotted data (counts and shares of the true matches)."""
    rows = []
    curves = [("p0_sym", 0.0, "-", 1.0)]
    if kind == "sym_check":
        curves += [("p0_sym_check", 0.0, "--", 1.0)]
        curves += [(f"p{p:g}_sym", p, "-", 0.3) for p in RATES]
    curves += [(f"p{p:g}_{kind}", p, "-", 1.0) for p in RATES]
    for setting, p, ls, alpha in curves:
        c = label_curve(setting, d, v, gt)
        q, n = np.array(c["queries"]), c["total_matches"]
        col = "0.45" if setting == "p0_sym_check" else COLOURS[p]
        lw = 1.8 if alpha == 1.0 else 1.1
        ax.plot(q, np.array(c["true"]) / n, color=col, ls=ls, alpha=alpha, lw=lw)
        if any(c["wrong"]):
            ax.plot(q, np.array(c["wrong"]) / n, color=col, ls=":", alpha=alpha, lw=lw * 0.8)
        rows += [{"head": v, "dataset": d, "errors": kind, "p": p, "setting": setting, "backbone": BACKBONE,
                  "seed": SEED, "faint": alpha < 1, "queries": int(qq), "total_matches": n, "true_matches": int(t),
                  "wrong_match_labels": int(w), "true_share": t / n, "wrong_share": w / n}
                 for qq, t, w in zip(c["queries"], c["true"], c["wrong"])]
    ax.grid(True, color="0.9")
    ax.set_ylim(0, 1.5)  # unchecked symmetric errors reach several times the true matches: off the top
    return rows


def main():
    global VARIANTS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--heads", choices=["default", "lodo"], default="default")
    parser.add_argument("--out", type=Path, default=None,
                        help="new output folder (default figures_<heads>_export); existing files are never overwritten")
    args = parser.parse_args()
    if args.heads == "lodo":
        VARIANTS = LODO_VARIANTS
    out = args.out or HERE / f"figures_{args.heads}_export"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from plot_export import savefig, write_rows
    from spotted.config import load_config
    from spotted.pipeline import load_inputs

    plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 12})
    rate_handles = [Line2D([], [], color=COLOURS[0.0], lw=2, label="$p = 0$ (no errors)")] + [
        Line2D([], [], color=COLOURS[p], lw=2, label=f"$p = {p:g}$") for p in RATES]
    label_handles = rate_handles + [
        Line2D([], [], color="0.45", ls="--", lw=1.8, label="$p = 0$, merge check"),
        Line2D([], [], color="0.3", ls="-", lw=1.8, label="true matches found"),
        Line2D([], [], color="0.3", ls=":", lw=1.5, label="wrong match labels")]
    cfg = load_config()
    gts = {d: load_inputs(cfg, d, BACKBONE).gt for d in DATASETS}

    for name, fig_kind, xlabel, ylabel, handles in (
            ("rev_noisy_topk", "topk", "SPAL epoch", "top-1", rate_handles),
            ("rev_noisy_labels", "labels", "queries", "share of true matches", label_handles)):
        cols = columns(fig_kind)
        draw = (lambda ax, v, d, k: topk_panel(ax, v, d, k)) if fig_kind == "topk" else \
               (lambda ax, v, d, k: label_panel(ax, v, d, k, gts[d]))
        # full figure
        fig, axes = plt.subplots(len(VARIANTS), len(cols), figsize=(4.2 * len(cols), 3.3 * len(VARIANTS)),
                                 sharex=fig_kind == "topk", sharey="row" if fig_kind == "topk" else True,
                                 squeeze=False)
        all_rows = []
        for a, (v, vname) in enumerate(VARIANTS.items()):
            for b, (d, kind, title) in enumerate(cols):
                ax = axes[a, b]
                rows = draw(ax, v, d, kind)
                all_rows += [{"row": a, "col": b, **r} for r in rows]
                if a == 0:
                    ax.set_title(title, fontsize=12)
                if b == 0:
                    ax.set_ylabel(f"{vname}\n{ylabel}")
                if a == len(VARIANTS) - 1:
                    ax.set_xlabel(xlabel)
        ncol = len(handles) if fig_kind == "topk" else 4
        fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False,
                   bbox_to_anchor=(0.5, -0.01 if fig_kind == "topk" else -0.04))
        fig.tight_layout(rect=(0, 0.04 if fig_kind == "topk" else 0.07, 1, 1))
        written = savefig(fig, out / name)
        plt.close(fig)
        write_rows(out / f"{name}_data.csv", all_rows)
        print(f"wrote {written} and {name}_data.csv", flush=True)
        # every panel on its own, with its own data
        for a, (v, vname) in enumerate(VARIANTS.items()):
            for b, (d, kind, title) in enumerate(cols):
                fig, ax = plt.subplots(figsize=(5.2, 4.0))
                rows = draw(ax, v, d, kind)
                ax.set_title(f"{vname}, {title.replace(chr(10), ', ')}", fontsize=11)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.legend(handles=handles, fontsize=8, frameon=False,
                          loc="lower right" if fig_kind == "topk" else "upper left")
                fig.tight_layout()
                stem = out / f"{name}_panels" / f"{name}_r{a}c{b}_{v}_{d}_{kind}"
                savefig(fig, stem)
                plt.close(fig)
                write_rows(stem.parent / f"{stem.name}_data.csv", rows)
        print(f"wrote {len(VARIANTS) * len(cols)} panels to {out / (name + '_panels')}", flush=True)


if __name__ == "__main__":
    main()
