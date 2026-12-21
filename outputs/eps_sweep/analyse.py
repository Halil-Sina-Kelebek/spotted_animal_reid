"""DBSCAN eps sweep on the paper's current setup: analysis, tables and figures (works on partial results).

Runs: eps = factor x the eps of the paper's own runs (make_eps_files.py), ConfSPAL, full budget, filtered data,
hyperparameters selected on the other two datasets. Factor 1 = the paper's annotation runs (lodo_hitl/hitl_table.py
sources); factors 0.5 / 0.75 / 1.25 / 1.5 = outputs/eps_sweep/runs/x<factor> (launch.sh).
Methods (paper colours): cam = Spotted_cam, enc = Spotted_enc, fused = backbone x S_loc, backbone = image-only backbone.

    docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -e MPLCONFIGDIR=/tmp -v "$PWD":/work -w /work \
        ghcr.io/astral-sh/uv:python3.12-bookworm /work/.venv-docker/bin/python outputs/eps_sweep/analyse.py

Writes to --out (default analysis/<date_time>; a new folder each time, nothing is overwritten):
  per_run.csv           one row per run: eps, queries to 50/80/90 % of the matches, until every match is found and
                        every pair labelled, share found at 1k/2k/5k/10k queries and at the end, seconds, device, path
  summary.csv / .md     per dataset, backbone, method, factor: q80 of the mean curve (as Table 4), seed min-max of
                        the per-run q80, queries until every pair is labelled, share found at the end of the budget
  vs_baselines.csv/.md  each head against backbone x S_loc and the image-only backbone: at the same factor, and the
                        head's worst eps against the baseline's best eps
  curves.csv            every run's matches-found curve at a 25-query step (full resolution: the run JSONs)
  sensitivity/<metric>/ metric against the eps factor: overview (backbones x datasets) + one file per panel, each with
                        its _data.csv (metric: q80, q_all_labelled, found_at_end)
  by_eps/<method>/      Fig. 6-style matches-found curves, one line per factor (mean of seeds, band min-max):
                        overview + panels + _data.csv
  envelope/             Fig. 6-style panels with all four methods: band = range of the mean curves over the five
                        factors, line = factor 1: overview + panels + _data.csv
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.ticker import StrMethodFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "outputs" / "lodo_hitl"))
sys.path.insert(0, str(ROOT / "outputs"))
import hitl_table as hitl  # noqa: E402
from plot_export import savefig, write_rows  # noqa: E402
from plot_full_hitl import FONTSIZE, STEP, first_reach, last_new_match, matches_after  # noqa: E402

DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BACKBONES = ["megad", "miewid"]
METHODS = ["cam", "enc", "fused", "backbone"]
VARIANT = {"cam": "spotted_lodo", "enc": "d2k_lodo", "fused": "backbone_sloc", "backbone": "baseline"}
MARKER = {"cam": "o", "enc": "s", "fused": "^", "backbone": "D"}
FACTORS = [0.5, 0.75, 1.0, 1.25, 1.5]
BASE = json.loads((HERE / "eps" / "x1.00_base.json").read_text())
CURVE_STEP = 25


def style(bb):
    """method -> (label without sampler, colour, line style)."""
    return {k: (label.replace(" + ConfSPAL", ""), colour, ls) for k, label, colour, ls in hitl.methods(bb)}


def devices():
    """run file stem (x<factor>/<name>) -> cpu|gpu, from launch.sh's events.tsv."""
    out = {}
    p = HERE / "logs" / "events.tsv"
    if p.exists():
        for line in p.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) == 5 and parts[1] == "start":
                out[f"{parts[3]}/{parts[4]}"] = parts[2]
    return out


def load_runs():
    """(dataset, backbone, method, factor) -> [(path, run)]; checks eps, data and head settings against factor 1."""
    dev = devices()
    runs = {}
    for d in DATASETS:
        for bb in BACKBONES:
            src = hitl.sources(d, bb)
            for m in METHODS:
                folder, stem, tag = src[m]
                ref = [(p, json.loads(p.read_text()))
                       for p in sorted(folder.glob(f"{d}_{bb}_{stem}_{tag}_s[0-9].json"))]
                assert len(ref) == 3, (d, bb, m, len(ref))
                base = BASE[d][bb][VARIANT[m]]
                for p, r in ref:
                    assert abs(r["eps"] - base) < 1e-6, (p, r["eps"], base)
                    r["_device"] = "gpu"
                runs[(d, bb, m, 1.0)] = ref
                for f in FACTORS:
                    if f == 1.0:
                        continue
                    got = []
                    for p in sorted((HERE / "runs" / f"x{f:.2f}").glob(f"{d}_{bb}_{VARIANT[m]}_rule_s[0-9].json")):
                        r = json.loads(p.read_text())
                        assert abs(r["eps"] - round(f * base, 4)) < 1e-6, (p, r["eps"], f, base)
                        assert r["total_matches"] == ref[0][1]["total_matches"], p
                        assert r.get("head_hparams") == ref[0][1].get("head_hparams"), p
                        assert r["max_queries"] == ref[0][1]["max_queries"], p
                        r["_device"] = dev.get(f"x{f:.2f}/{p.stem}", "?")
                        got.append((p, r))
                    if got:
                        runs[(d, bb, m, f)] = got
    return runs


def run_metrics(r):
    T = r["total_matches"]
    q, mf, u = r["n_queries"], r["matches_found"], r["unlabelled_pairs"]
    b = np.unique(np.r_[np.arange(0, r["max_queries"] + 1, STEP), r["max_queries"]])
    c = matches_after(r, b)
    out = {f"q{int(100 * x)}": first_reach(c, b, x * T) for x in (0.5, 0.8, 0.9)}
    out["q_all_found"] = next((a for a, x in zip(q, mf) if x >= T), None)
    out["q_all_labelled"] = next((a for a, x in zip(q, u) if x == 0), None)
    for n in (1000, 2000, 5000, 10000):
        out[f"found@{n}"] = float(matches_after(r, np.array([n]))[0] / T)
    out["found_at_end"] = mf[-1] / T
    out["last_query"] = q[-1]
    out["last_new_match"] = last_new_match(r)
    return out


def mean_or_none(xs):
    return None if not xs or any(x is None for x in xs) else float(np.mean(xs))


def summarise(runs):
    rows = []
    for (d, bb, m, f), v in sorted(runs.items()):
        T = v[0][1]["total_matches"]
        Q = v[0][1]["max_queries"]
        b = np.unique(np.r_[np.arange(0, Q + 1, STEP), Q])
        mean_curve = np.mean([matches_after(r, b) for _, r in v], axis=0)
        per = [run_metrics(r) for _, r in v]
        q80s = [x["q80"] for x in per]
        rows.append({"dataset": d, "backbone": bb, "method": m, "factor": f, "eps": v[0][1]["eps"],
                     "n_seeds": len(v), "seeds": " ".join(str(r["seed"]) for _, r in v),
                     "q80_mean_curve": first_reach(mean_curve, b, 0.8 * T),
                     "q80_min": min((x for x in q80s if x is not None), default=None),
                     "q80_max": None if any(x is None for x in q80s) else max(q80s),
                     "q80_reached": sum(x is not None for x in q80s),
                     "q_all_labelled": mean_or_none([x["q_all_labelled"] for x in per]),
                     "q_all_labelled_min": min((x["q_all_labelled"] for x in per
                                                if x["q_all_labelled"] is not None), default=None),
                     "q_all_labelled_max": None if any(x["q_all_labelled"] is None for x in per)
                     else max(x["q_all_labelled"] for x in per),
                     "found_at_end": float(np.mean([x["found_at_end"] for x in per])),
                     "found_at_end_min": min(x["found_at_end"] for x in per),
                     "found_at_end_max": max(x["found_at_end"] for x in per),
                     "found@5000": float(np.mean([x["found@5000"] for x in per])),
                     "budget": Q, "total_matches": T})
    return rows


def fmt(x, pct=False):
    if x is None:
        return "--"
    return f"{100 * x:.1f}%" if pct else f"{x:,.0f}"


def summary_md(rows):
    md = ["eps sweep, ConfSPAL, full budget. q80: queries to 80 % of the matches on the mean curve over seeds "
          "(as Table 4), seed range of the per-run values in brackets; labelled: queries until every pair is "
          "labelled (mean of seeds; -- if a run never gets there); found: share of the matches found at the end of "
          "the budget (15,000 queries; 30,000 on SpottedHyenaID415). Factor 1 = the paper's runs (3 seeds); "
          "0.75 and 1.25: 3 seeds; 0.5 and 1.5: seed 0.\n",
          "| dataset | backbone | method | factor | eps | seeds | q80 | labelled | found |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rng = f" ({fmt(r['q80_min'])}-{fmt(r['q80_max'])})" if r["n_seeds"] > 1 else ""
        md.append(f"| {r['dataset']} | {r['backbone']} | {r['method']} | {r['factor']:.2f} | {r['eps']:.4g} | "
                  f"{r['n_seeds']} | {fmt(r['q80_mean_curve'])}{rng} | {fmt(r['q_all_labelled'])} | "
                  f"{fmt(r['found_at_end'], True)} |")
    return "\n".join(md) + "\n"


def headline(r, d):
    """(value, smaller-is-better) of the paper's headline metric: q80 (LeopardID102, SpottedHyenaID109) or the share
    found within the budget (SpottedHyenaID415)."""
    if d == hitl.UNTRIMMED:
        return r["found_at_end"], False
    return r["q80_mean_curve"], True


def better_than(hv, bv, small):
    """Is the head value hv better than the baseline value bv? For q80 (small is better) None means 80 % was never
    reached, which is worse than any number; None if neither reached it."""
    if small:
        if hv is None:
            return None if bv is None else False
        return True if bv is None else hv < bv
    return hv > bv


def vs_baselines(rows):
    idx = {(r["dataset"], r["backbone"], r["method"], r["factor"]): r for r in rows}
    out = []
    for d in DATASETS:
        for bb in BACKBONES:
            for head in ("cam", "enc"):
                for base in ("fused", "backbone"):
                    pairs = []
                    for f in FACTORS:
                        h, b = idx.get((d, bb, head, f)), idx.get((d, bb, base, f))
                        if h is None or b is None:
                            continue
                        (hv, small), (bv, _) = headline(h, d), headline(b, d)
                        pairs.append((f, hv, bv, better_than(hv, bv, small)))
                    if not pairs:
                        continue
                    small = d != hitl.UNTRIMMED
                    hvals = [p[1] for p in pairs]
                    bvals = [p[2] for p in pairs]
                    worst_head = (None if any(x is None for x in hvals) else max(hvals)) if small else min(hvals)
                    best_base = min((x for x in bvals if x is not None), default=None) if small else max(bvals)
                    worst_beats_best = better_than(worst_head, best_base, small)
                    out.append({"dataset": d, "backbone": bb, "head": head, "baseline": base,
                                "metric": "q80" if small else "found_at_end", "n_factors": len(pairs),
                                "head_better_at_same_factor": sum(p[3] is True for p in pairs),
                                "factors": " ".join(f"{p[0]:.2f}" for p in pairs),
                                "head_values": " ".join(fmt(p[1], not small) for p in pairs),
                                "baseline_values": " ".join(fmt(p[2], not small) for p in pairs),
                                "head_worst_eps": worst_head, "baseline_best_eps": best_base,
                                "head_worst_beats_baseline_best": worst_beats_best})
    return out


def vs_md(rows):
    md = ["Each head against each baseline. Metric: q80 (queries to 80 % of the matches, mean curve; lower is "
          "better) on LeopardID102 / SpottedHyenaID109, share of the matches found within the budget (higher is "
          "better) on SpottedHyenaID415. 'same factor': factors where the head is better, both at factor x their own "
          "paper eps; 'worst vs best': the head at its worst factor against the baseline at its best factor.\n",
          "| dataset | backbone | head | baseline | same factor | head (by factor) | baseline (by factor) | "
          "worst vs best |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        small = r["metric"] == "q80"
        wb = {True: "yes", False: "no", None: "--"}[r["head_worst_beats_baseline_best"]]
        md.append(f"| {r['dataset']} | {r['backbone']} | {r['head']} | {r['baseline']} | "
                  f"{r['head_better_at_same_factor']}/{r['n_factors']} | {r['head_values']} | {r['baseline_values']} | "
                  f"{wb} ({fmt(r['head_worst_eps'], not small)} vs {fmt(r['baseline_best_eps'], not small)}) |")
    return "\n".join(md) + "\n"


def shade(colour, f):
    """Sequential ramp of one hue for the factors: light (0.5) to dark (1.5), factor 1 = the paper colour."""
    c = np.array(to_rgb(colour))
    t = (f - 1.0) / 0.5  # -1 .. 1
    return tuple(c + (1 - c) * (-t) * 0.6) if t < 0 else tuple(c * (1 - 0.45 * t))


def x_end(runs, d, bb):
    Q = runs[(d, bb, "cam", 1.0)][0][1]["max_queries"]
    if d == hitl.UNTRIMMED:
        return Q
    ends = [last_new_match(r) for (dd, b, _, _), v in runs.items() if (dd, b) == (d, bb) for _, r in v]
    return int(np.ceil(max(ends) / STEP) * STEP)


def finish_axes(ax, total, xe, fontsize):
    ax.plot([0, xe], [total] * 2, color="k", ls="-.", lw=1.2)
    ax.set_xlim(0, xe)
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))
    ax.yaxis.get_offset_text().set_fontsize(fontsize)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.minorticks_off()
    ax.tick_params(labelsize=fontsize)


def draw_by_eps(ax, runs, d, bb, m, fontsize, legend=True):
    st = style(bb)
    label, colour, _ = st[m]
    xe = x_end(runs, d, bb)
    b = np.unique(np.r_[np.arange(0, xe + 1, STEP), xe])
    rows = []
    for f in FACTORS:
        v = runs.get((d, bb, m, f))
        if not v:
            continue
        c = np.array([matches_after(r, b) for _, r in v])
        col = shade(colour, f)
        ax.plot(b, c.mean(0), color=col, lw=2.6 if f == 1.0 else 1.8,
                label=rf"$\varepsilon \times {f:g}$" + (" (paper)" if f == 1.0 else "") + f" [{len(v)}]")
        if len(v) > 1:
            ax.fill_between(b, c.min(0), c.max(0), color=col, alpha=0.12, lw=0)
        for i, q in enumerate(b):
            rows.append({"dataset": d, "backbone": bb, "method": m, "factor": f, "eps": v[0][1]["eps"],
                         "n_seeds": len(v), "queries": int(q), "mean": float(c[:, i].mean()),
                         "min": float(c[:, i].min()), "max": float(c[:, i].max())})
    total = runs[(d, bb, "cam", 1.0)][0][1]["total_matches"]
    finish_axes(ax, total, xe, fontsize)
    ax.set_title(f"{label}", fontsize=fontsize)
    if legend:
        ax.legend(loc="lower right", fontsize=fontsize - 6, title="[seeds]", title_fontsize=fontsize - 7)
    return rows


def draw_envelope(ax, runs, d, bb, fontsize, legend=True):
    st = style(bb)
    xe = x_end(runs, d, bb)
    b = np.unique(np.r_[np.arange(0, xe + 1, STEP), xe])
    rows = []
    for m in METHODS:
        label, colour, ls = st[m]
        means = {f: np.mean([matches_after(r, b) for _, r in runs[(d, bb, m, f)]], axis=0)
                 for f in FACTORS if (d, bb, m, f) in runs}
        stack = np.array(list(means.values()))
        ax.fill_between(b, stack.min(0), stack.max(0), color=colour, alpha=0.18, lw=0)
        ax.plot(b, means[1.0], color=colour, ls=ls, lw=2, label=label)
        for i, q in enumerate(b):
            rows.append({"dataset": d, "backbone": bb, "method": m, "queries": int(q),
                         "paper_eps_mean": float(means[1.0][i]), "band_min": float(stack[:, i].min()),
                         "band_max": float(stack[:, i].max()),
                         "band_min_factor": list(means)[int(stack[:, i].argmin())],
                         "band_max_factor": list(means)[int(stack[:, i].argmax())],
                         "factors": " ".join(f"{f:g}" for f in means)})
    total = runs[(d, bb, "cam", 1.0)][0][1]["total_matches"]
    finish_axes(ax, total, xe, fontsize)
    if legend:
        from matplotlib.patches import Patch
        h, _ = ax.get_legend_handles_labels()
        h.append(Patch(color="0.5", alpha=0.25, label=r"range over $\varepsilon \times 0.5$-$1.5$ (line: paper $\varepsilon$)"))
        ax.legend(handles=h, loc="lower right", fontsize=fontsize - 8)
    return rows


SENS = {"q80": ("q80_mean_curve", "q80_min", "q80_max", "Queries to 80% of the matches", DATASETS),
        "q_all_labelled": ("q_all_labelled", "q_all_labelled_min", "q_all_labelled_max",
                           "Queries until every pair is labelled", DATASETS[:2]),
        "found_at_end": ("found_at_end", "found_at_end_min", "found_at_end_max",
                         "Share of matches found within the budget", DATASETS[2:])}


def draw_sensitivity(ax, rows, d, bb, metric, fontsize, legend=True):
    key, lo, hi, _, _ = SENS[metric]
    st = style(bb)
    out = []
    for m in METHODS:
        label, colour, ls = st[m]
        pts = sorted((r for r in rows if (r["dataset"], r["backbone"], r["method"]) == (d, bb, m)),
                     key=lambda r: r["factor"])
        pts = [r for r in pts if r[key] is not None]
        if not pts:
            continue
        x = [r["factor"] for r in pts]
        y = np.array([r[key] for r in pts], float)
        ax.plot(x, y, color=colour, ls=ls, lw=1.8, marker=MARKER[m], ms=7, label=label)
        for r in pts:
            if r["n_seeds"] > 1 and r[lo] is not None and r[hi] is not None:
                ax.plot([r["factor"]] * 2, [r[lo], r[hi]], color=colour, lw=1.2, alpha=0.6)
            out.append({"dataset": d, "backbone": bb, "method": m, "factor": r["factor"], "eps": r["eps"],
                        "n_seeds": r["n_seeds"], metric: r[key], f"{metric}_min": r[lo], f"{metric}_max": r[hi]})
    ax.axvline(1.0, color="0.6", ls=":", lw=1)
    ax.set_xticks(FACTORS)
    ax.set_xticklabels([f"{f:g}" for f in FACTORS])
    ax.tick_params(labelsize=fontsize)
    if metric == "found_at_end":
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0%}"))
    else:
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    if legend:
        ax.legend(fontsize=fontsize - 6)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=HERE / "analysis" / datetime.now().strftime("%Y%m%d_%H%M"))
    out = p.parse_args().out
    plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False})
    runs = load_runs()
    expected = sum(1 for f in ("jobs_s415.txt", "jobs_small.txt") for _ in open(HERE / f))
    have = sum(len(v) for (_, _, _, f), v in runs.items() if f != 1.0)
    print(f"{have} of {expected} sweep runs found")

    per = []
    for (d, bb, m, f), v in sorted(runs.items()):
        for path, r in v:
            per.append({"dataset": d, "backbone": bb, "method": m, "variant": VARIANT[m], "factor": f,
                        "seed": r["seed"], "eps": r["eps"], **run_metrics(r), "total_matches": r["total_matches"],
                        "budget": r["max_queries"], "seconds": r.get("seconds"), "device": r["_device"],
                        "path": str(path.relative_to(ROOT))})
    write_rows(out / "per_run.csv", per)
    rows = summarise(runs)
    write_rows(out / "summary.csv", rows)
    (out / "summary.md").write_text(summary_md(rows))
    vs = vs_baselines(rows)
    write_rows(out / "vs_baselines.csv", vs)
    (out / "vs_baselines.md").write_text(vs_md(vs))
    curves = []
    for (d, bb, m, f), v in sorted(runs.items()):
        b = np.unique(np.r_[np.arange(0, v[0][1]["max_queries"] + 1, CURVE_STEP), v[0][1]["max_queries"]])
        for _, r in v:
            for q, x in zip(b, matches_after(r, b)):
                curves.append({"dataset": d, "backbone": bb, "method": m, "factor": f, "seed": r["seed"],
                               "queries": int(q), "matches_found": int(x)})
    write_rows(out / "curves.csv", curves)
    if expected - have:
        (out / "MISSING.txt").write_text(f"partial: {have} of {expected} sweep runs\n")

    # sensitivity: metric against the factor
    for metric, (_, _, _, ylabel, dsets) in SENS.items():
        fig, axes = plt.subplots(len(BACKBONES), len(dsets), figsize=(6.5 * len(dsets), 5 * len(BACKBONES)),
                                 squeeze=False)
        allrows = []
        for i, bb in enumerate(BACKBONES):
            for j, d in enumerate(dsets):
                ax = axes[i, j]
                allrows += draw_sensitivity(ax, rows, d, bb, metric, 13, legend=(j == 0))
                ax.set_title(f"{d}, {hitl.BACKBONES[bb][0]}", fontsize=14)
                ax.set_xlabel(r"$\varepsilon$ / paper $\varepsilon$", fontsize=13)
                ax.set_ylabel(ylabel, fontsize=13)
                f1 = plt.figure()
                a1 = f1.add_subplot(111)
                prow = draw_sensitivity(a1, rows, d, bb, metric, FONTSIZE - 4)
                a1.set_xlabel(r"$\varepsilon$ / paper $\varepsilon$", fontsize=FONTSIZE - 4)
                a1.set_ylabel(ylabel, fontsize=FONTSIZE - 4)
                savefig(f1, out / "sensitivity" / metric / "panels" / f"{d}_{bb}")
                write_rows(out / "sensitivity" / metric / "panels" / f"{d}_{bb}_data.csv", prow)
                plt.close(f1)
        fig.tight_layout()
        savefig(fig, out / "sensitivity" / metric / "overview")
        write_rows(out / "sensitivity" / metric / "overview_data.csv", allrows)
        plt.close(fig)

    # Fig. 6-style curves per factor, one figure family per method
    for m in METHODS:
        fig, axes = plt.subplots(len(BACKBONES), len(DATASETS), figsize=(19, 10), squeeze=False)
        allrows = []
        for i, bb in enumerate(BACKBONES):
            for j, d in enumerate(DATASETS):
                allrows += draw_by_eps(axes[i, j], runs, d, bb, m, 12, legend=True)
                axes[i, j].set_title(f"{d}: {style(bb)[m][0]}", fontsize=13)
                f1 = plt.figure()
                a1 = f1.add_subplot(111)
                prow = draw_by_eps(a1, runs, d, bb, m, FONTSIZE - 4)
                a1.set_ylabel("Number of Matches Found", fontsize=FONTSIZE - 4)
                a1.set_xlabel("Number of Queries", fontsize=FONTSIZE - 4)
                savefig(f1, out / "by_eps" / m / "panels" / f"{d}_{bb}")
                write_rows(out / "by_eps" / m / "panels" / f"{d}_{bb}_data.csv", prow)
                plt.close(f1)
        fig.tight_layout()
        savefig(fig, out / "by_eps" / m / "overview")
        write_rows(out / "by_eps" / m / "overview_data.csv", allrows)
        plt.close(fig)

    # all methods, band over the factors
    fig, axes = plt.subplots(len(BACKBONES), len(DATASETS), figsize=(19, 10), squeeze=False)
    allrows = []
    for i, bb in enumerate(BACKBONES):
        for j, d in enumerate(DATASETS):
            allrows += draw_envelope(axes[i, j], runs, d, bb, 11, legend=True)
            axes[i, j].set_title(f"{d}, {hitl.BACKBONES[bb][0]}", fontsize=13)
            f1 = plt.figure()
            a1 = f1.add_subplot(111)
            prow = draw_envelope(a1, runs, d, bb, FONTSIZE - 4)
            a1.set_ylabel("Number of Matches Found", fontsize=FONTSIZE - 4)
            a1.set_xlabel("Number of Queries", fontsize=FONTSIZE - 4)
            savefig(f1, out / "envelope" / "panels" / f"{d}_{bb}")
            write_rows(out / "envelope" / "panels" / f"{d}_{bb}_data.csv", prow)
            plt.close(f1)
    fig.tight_layout()
    savefig(fig, out / "envelope" / "overview")
    write_rows(out / "envelope" / "overview_data.csv", allrows)
    plt.close(fig)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
