"""Annotation figure (matches found against queries; ConfSPAL, greedy and vanilla SPAL) and the SI sampler table.

Per dataset x backbone, four methods x three samplers, full budget:
  methods   Spotted_cam, Spotted_enc (hyperparameters selected on the other two datasets), backbone x S_loc, backbone
  ConfSPAL  the runs of the main-text annotation table (outputs/lodo_hitl/hitl_table.py sources), 3 seeds
  greedy    outputs/sampler_filtered/runs/greedy_lodo (heads, 3 seeds: head initialisation) and runs/greedy
            (backbone, backbone x S_loc: deterministic, 1 run)
  SPAL      outputs/sampler_filtered/runs/spal_lodo and runs/spal, 3 seeds; SPAL stops when the clusters stop
            proposing pairs: its curve ends there (marker), seeds that stopped earlier keep their final count.
Same eps and head settings as the ConfSPAL runs (checked when loading).

    outputs/fig4_revision/run_in_docker.sh outputs/sampler_filtered/plot_samplers.py

Writes to --out (new folder, never overwritten; outputs/plot_export.py):
  panels/<dataset>_<backbone>_samplers.{pdf,png} + _data.csv   paper panels (legend inside)
  panels_nolegend/<...>.{pdf,png} + legend_<backbone>.{pdf,png} same panels without legend, legend as its own file
  overview.{png,pdf} + overview_data.csv                       3 x 3 grid (backbones x datasets)
  table.csv, table.md                                          per method and sampler: queries to 50/80/90 % of the
                                                               matches (mean curve), to find all matches and to label
                                                               all pairs (mean of seeds), share found at the end, SPAL stop
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import StrMethodFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "outputs" / "lodo_hitl"))
sys.path.insert(0, str(ROOT / "outputs"))
import hitl_table as hitl  # noqa: E402
from plot_export import fresh, savefig, write_rows  # noqa: E402
from plot_full_hitl import FONTSIZE, STEP, first_reach, last_new_match, matches_after  # noqa: E402

DATASETS, BACKBONES, UNTRIMMED = hitl.DATASETS, hitl.BACKBONES, hitl.UNTRIMMED
RUNS = HERE / "runs"
SAMPLERS = [("confspal", "ConfSPAL", "-"), ("greedy", "Greedy", "--"), ("spal", "SPAL", ":")]
METHODS = ["cam", "enc", "fused", "backbone"]


def sources(d, bb):
    """(method, sampler) -> (folder, file stem prefix, tag)."""
    conf = hitl.sources(d, bb)
    out = {(m, "confspal"): conf[m] for m in METHODS}
    for sampler in ("greedy", "spal"):
        out[("cam", sampler)] = (RUNS / f"{sampler}_lodo", "spotted_lodo", "rule")
        out[("enc", sampler)] = (RUNS / f"{sampler}_lodo", "d2k_lodo", "f1.000")
        out[("fused", sampler)] = (RUNS / sampler, "backbone_sloc", "rule")
        out[("backbone", sampler)] = (RUNS / sampler, "baseline", "rule")
    return out


def style(bb):
    """method -> (label, colour)."""
    return {k: (label.replace(" + ConfSPAL", ""), colour) for k, label, colour, _ in hitl.methods(bb)}


def collect(d, bb):
    runs = {k: hitl.load(f, d, bb, s, t) for k, (f, s, t) in sources(d, bb).items()}
    missing = [k for k, v in runs.items() if not v]
    if missing:
        raise FileNotFoundError(f"{d} {bb}: no runs for {missing}")
    for m in METHODS:  # the three samplers must share eps (SPAL stages), head settings and the data
        ref = runs[(m, "confspal")][0]
        for s in ("greedy", "spal"):
            for r in runs[(m, s)]:
                assert r["total_matches"] == ref["total_matches"], (d, bb, m, s)
                assert r.get("head_hparams") == ref.get("head_hparams"), (d, bb, m, s)
                if s == "spal":
                    assert r["eps"] == ref["eps"], (d, bb, m, s, r["eps"], ref["eps"])
    Q = max(r["max_queries"] for v in runs.values() for r in v)
    total = runs[("cam", "confspal")][0]["total_matches"]
    b = np.unique(np.r_[np.arange(0, Q + 1, STEP), Q])
    ends = [last_new_match(r) for v in runs.values() for r in v]
    x_end = Q if d == UNTRIMMED else int(np.ceil(max(ends) / STEP) * STEP)
    curves, stop = {}, {}
    for k, v in runs.items():
        curves[k] = np.array([matches_after(r, b) for r in v])
        # SPAL ends when it proposes no new pair: last plotted point = the last seed's stop
        stop[k] = max(r["n_queries"][-1] for r in v) if k[1] == "spal" else x_end
    return {"b": b, "Q": Q, "total": total, "x_end": x_end, "curves": curves, "runs": runs, "stop": stop}


def draw(ax, bb, e, fontsize, legend=True, legend_fontsize=None):
    st = style(bb)
    for m in METHODS:
        label, colour = st[m]
        for s, _, ls in SAMPLERS:
            k = (m, s)
            keep = e["b"] <= min(e["x_end"], e["stop"][k])
            c = e["curves"][k][:, keep]
            x = e["b"][keep]
            ax.plot(x, c.mean(0), color=colour, ls=ls, lw=2 if s == "confspal" else 1.7)
            if len(c) > 1:
                ax.fill_between(x, c.min(0), c.max(0), color=colour, alpha=0.10, lw=0)
            if s == "spal" and e["stop"][k] < e["x_end"]:
                ax.plot(x[-1], c.mean(0)[-1], marker="o", ms=5, color=colour, mfc="white", mew=1.5)
    ax.plot([0, e["x_end"]], [e["total"]] * 2, color="k", ls="-.", lw=1.2)
    ax.set_xlim(0, e["x_end"])
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))
    ax.yaxis.get_offset_text().set_fontsize(fontsize)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.minorticks_off()
    ax.tick_params(labelsize=fontsize)
    handles = legend_handles(bb)
    if legend:
        ax.legend(handles=handles, loc="lower right", fontsize=legend_fontsize or fontsize - 8, ncol=2,
                  handlelength=2.2, columnspacing=1.0, framealpha=0.9)
    return handles


def legend_handles(bb):
    st = style(bb)
    h = [plt.Line2D([], [], color=st[m][1], lw=2.5, label=st[m][0]) for m in METHODS]
    h += [plt.Line2D([], [], color="0.3", ls=ls, lw=2, label=name,
                     marker="o" if s == "spal" else None, ms=5, mfc="white", mew=1.5) for s, name, ls in SAMPLERS]
    h.append(plt.Line2D([], [], color="k", ls="-.", lw=1.2, label="Total pairwise matches"))
    return h


def panel_rows(d, bb, e):
    """The plotted data of one panel: every method, sampler and seed per query count up to the panel's x limit."""
    st = style(bb)
    lss = {s: ls for s, _, ls in SAMPLERS}
    rows = []
    for (m, s), c in e["curves"].items():
        keep = e["b"] <= min(e["x_end"], e["stop"][(m, s)])
        seeds = [r["seed"] for r in e["runs"][(m, s)]]
        for j in np.flatnonzero(keep):
            col = c[:, j]
            rows.append({"dataset": d, "backbone": bb, "method": m, "sampler": s, "label": st[m][0],
                         "colour": st[m][1], "linestyle": lss[s], "queries": int(e["b"][j]),
                         "total_matches": e["total"], "mean": float(col.mean()), "min": float(col.min()),
                         "max": float(col.max()), "n_seeds": len(col),
                         **{f"seed{sd}": float(v) for sd, v in zip(seeds, col)}})
    return rows


def run_stats(r):
    T = r["total_matches"]
    q, m, u = r["n_queries"], r["matches_found"], r["unlabelled_pairs"]
    all_found = next((a for a, x in zip(q, m) if x >= T), None)
    labelled = next((a for a, x in zip(q, u) if x == 0), None)
    return all_found, labelled, m[-1] / T, q[-1]


def mean_or_none(xs):
    return None if any(x is None for x in xs) else float(np.mean(xs))


def table_rows(d, bb, e):
    rows = []
    for m in METHODS:
        for s, name, _ in SAMPLERS:
            k = (m, s)
            c = e["curves"][k].mean(0)
            st = [run_stats(r) for r in e["runs"][k]]
            rows.append({"dataset": d, "backbone": bb, "method": m, "sampler": s, "n_runs": len(st),
                         "eps": e["runs"][k][0]["eps"] if s != "greedy" else None,
                         **{f"q{int(100 * f)}": first_reach(c, e["b"], f * e["total"]) for f in (0.5, 0.8, 0.9)},
                         "q_all_found": mean_or_none([x[0] for x in st]),
                         "q_all_found_min": min((x[0] for x in st if x[0] is not None), default=None),
                         "q_all_found_max": max((x[0] for x in st if x[0] is not None), default=None),
                         "q_all_labelled": mean_or_none([x[1] for x in st]),
                         "found_at_end": float(np.mean([x[2] for x in st])),
                         "last_query": float(np.mean([x[3] for x in st])),
                         "total_matches": e["total"]})
    return rows


def fmt(x, pct=False):
    if x is None:
        return "--"
    return f"{100 * x:.1f}%" if pct else f"{x:,.0f}"


def table_md(rows):
    md = ["Queries to 50 / 80 / 90 % of the matches (mean curve over seeds, step 5); queries until every match is "
          "found and until every pair is labelled (mean over seeds; -- if a run never gets there); share of the "
          "matches found at the end (budget, or where SPAL stops) and the last query. ConfSPAL and SPAL: 3 seeds; "
          "greedy: 3 seeds for the heads, 1 run for the backbone and backbone x S_loc (deterministic).\n",
          "| dataset | backbone | method | sampler | q50 | q80 | q90 | all found | all labelled | found at end | last query |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['dataset']} | {BACKBONES[r['backbone']][1]} | {r['method']} | {r['sampler']} | "
                  f"{fmt(r['q50'])} | {fmt(r['q80'])} | {fmt(r['q90'])} | {fmt(r['q_all_found'])} | "
                  f"{fmt(r['q_all_labelled'])} | {fmt(r['found_at_end'], True)} | {fmt(r['last_query'])} |")
    return "\n".join(md) + "\n"


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=HERE / "figures_export",
                        help="new folder; existing files are never overwritten")
    out = parser.parse_args().out
    plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False})
    data = {(d, bb): collect(d, bb) for d in DATASETS for bb in BACKBONES}

    for (d, bb), e in data.items():
        rows = panel_rows(d, bb, e)
        for sub, legend in (("panels", True), ("panels_nolegend", False)):
            fig = plt.figure()
            ax = plt.subplot(111)
            draw(ax, bb, e, FONTSIZE, legend=legend)
            ax.set_ylabel("Number of Matches Found", fontsize=FONTSIZE)
            ax.set_xlabel("Number of Queries", fontsize=FONTSIZE)
            stem = out / sub / f"{d}_{bb}_samplers"
            savefig(fig, stem, formats=("pdf", "png"), dpi=200)
            plt.close(fig)
            write_rows(stem.parent / f"{stem.name}_data.csv", rows)
    for bb in BACKBONES:  # legend strip for the panels without legend
        fig = plt.figure(figsize=(14, 0.6))
        fig.legend(handles=legend_handles(bb), loc="center", ncol=8, frameon=False, fontsize=13,
                   handlelength=2.6, columnspacing=1.4)
        savefig(fig, out / "panels_nolegend" / f"legend_{bb}", formats=("pdf", "png"), dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(22, 15))
    for r, bb in enumerate(BACKBONES):
        for c, d in enumerate(DATASETS):
            ax = axes[r, c]
            h = draw(ax, bb, data[(d, bb)], 12, legend=False)
            ax.grid(True, color="0.92")
            if r == 0:
                ax.set_title(d, fontsize=15)
            if c == 0:
                ax.set_ylabel(f"{BACKBONES[bb][0]}\nNumber of Matches Found", fontsize=13)
            if r == 2:
                ax.set_xlabel("Number of Queries", fontsize=13)
        axes[r, -1].legend(handles=h, loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=12)
    fig.suptitle("Samplers on the cleaned data (mean of 3 seeds, band: min-max; greedy backbone and "
                 r"backbone $\odot$ $S_{loc}$: one deterministic run). SPAL ends where it stops proposing pairs (o).",
                 fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    savefig(fig, out / "overview", dpi=110)
    plt.close(fig)
    write_rows(out / "overview_data.csv", [r for (d, bb), e in data.items() for r in panel_rows(d, bb, e)])

    rows = [r for (d, bb), e in data.items() for r in table_rows(d, bb, e)]
    write_rows(out / "table.csv", rows)
    fresh(out / "table.md").write_text(table_md(rows))
    print(table_md(rows))


if __name__ == "__main__":
    main()
