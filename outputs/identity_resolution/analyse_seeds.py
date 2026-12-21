"""Identities resolved against questions asked, LODO heads, all logged seeds (seeds 1 and 2 requested 2026-12-14).

Same replay as analyse.py (spotted.annotation.propagate over each run's question log; snapshot every 50 questions;
an identity with >= 2 images is resolved when all its images are in one must-link group), for the runs of
analyse.py --heads lodo and their seeds 1 and 2 (launch_seeds12.sh):
  Spotted_cam (spotted_lodo), Spotted_enc (d2k_lodo)   outputs/lodo_annotation/runs_identity
  backbone x S_loc (backbone_sloc), backbone alone     outputs/identity_resolution/runs (+ noisy_oracle/runs/p0_sym)
"Confirmed" (resolved and every pair to the other images labelled) is still computed and saved in the data, but not
plotted (user, 2026-12-14: it only happens once every pair is labelled, Table 4).

    run_in_docker.sh outputs/identity_resolution/analyse_seeds.py --cache-only   # replay + cache whatever exists
    run_in_docker.sh outputs/identity_resolution/analyse_seeds.py                # tables + figures -> lodo_seeds/

Replays are cached per run in replay_cache/ (raw curves; a cached run is never replayed again), in parallel
(--procs). Outputs (new folder, nothing is overwritten; outputs/plot_export.py):
  curves.csv              every run, every checkpoint: q, found, resolved, confirmed (counts and shares)
  per_run.csv             per run: questions to reach 50/80/90/100 % of matches / resolved / confirmed, resolved share
                          at 90 % of the matches and at the end of the run
  summary.{csv,md}        mean, min and max over seeds of per_run.csv
  <figure>.{png,pdf} + <figure>_data.csv (plotted mean, min, max per q) + <figure>_panels/ (every panel, with data):
    resolved_by_backbone  rows datasets, columns backbones, the 4 methods: seed mean and min-max band
    found_by_backbone     the same for the share of true matches found
    found_resolved        rows datasets, columns found / resolved, all methods and backbones (seed means): the paper
                          figure's layout without the confirmed column
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # outputs/plot_export.py
from analyse import BACKBONES, DATASETS, LODO_VARIANTS, SHARES, STYLES, first, replay  # noqa: E402

SOURCES = [HERE.parent / "lodo_annotation" / "runs_identity", HERE.parent / "noisy_oracle" / "runs" / "p0_sym",
           HERE / "runs"]
CACHE = HERE / "replay_cache"
METHODS = LODO_VARIANTS  # variant -> (label, colour)
_INPUTS = {}


def run_files() -> list[Path]:
    """The logged, error-free runs of the four methods, one per (dataset, backbone, method, seed)."""
    seen, files = {}, []
    for folder in SOURCES:
        for p in sorted(folder.glob("*.json")):
            r = json.loads(p.read_text())
            if "queries" not in r or r.get("oracle_noise", {}).get("p", 0) or r["variant"] not in METHODS:
                continue
            key = (r["dataset"], r["backbone"], r["variant"], r["seed"])
            assert key not in seen, f"two runs for {key}: {seen[key]} and {p}"
            seen[key] = p
            files.append(p)
    return files


def cache_path(p: Path) -> Path:
    return CACHE / f"{p.parent.name}__{p.stem}.json"


def replay_one(p: Path) -> str:
    out = cache_path(p)
    if out.exists():
        return f"cached {out.name}"
    from spotted.config import load_config
    from spotted.pipeline import load_inputs
    r = json.loads(p.read_text())
    key = (r["dataset"], r["backbone"])
    if key not in _INPUTS:
        inp = load_inputs(load_config(), *key)
        _INPUTS[key] = (np.asarray(inp.gt), np.asarray(inp.dataset.labels))
    gt, labels = _INPUTS[key]
    res = replay(r, gt, labels)
    assert res["steps"][-1]["found"] == r["matches_found"][-1], p  # the replay reproduces the run
    rec = {"source": str(p.relative_to(HERE.parents[1])), "dataset": r["dataset"], "backbone": r["backbone"],
           "variant": r["variant"], "seed": r["seed"], "eps": r["eps"], "n_queries": len(r["queries"]),
           "max_queries": r.get("max_queries"), **res}
    CACHE.mkdir(exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, out)
    return f"replayed {out.name}"


def per_run(rec: dict) -> dict:
    steps, n_id, tm = rec["steps"], rec["identities"], rec["total_matches"]
    row = {k: rec[k] for k in ("dataset", "backbone", "variant", "seed", "eps", "n_queries")}
    row.update(identities=n_id, total_matches=tm)
    for s in SHARES:
        pc = f"{s:.0%}"
        row[f"matches {pc}"] = first(steps, "found", tm, s)
        row[f"resolved {pc}"] = first(steps, "resolved", n_id, s)
        row[f"confirmed {pc}"] = first(steps, "confirmed", n_id, s)
    q90 = row["matches 90%"]
    at90 = next(s for s in steps if s["q"] >= q90) if q90 is not None else None
    row["resolved share at 90% of matches"] = at90["resolved"] / n_id if at90 else None
    row["resolved share at end"] = steps[-1]["resolved"] / n_id
    row["found share at end"] = steps[-1]["found"] / tm
    return row


def seed_band(recs: list[dict], metric: str):
    """Common q grid (every 50 questions up to the longest run); a finished run keeps its last value."""
    q_max = max(r["steps"][-1]["q"] for r in recs)
    grid = np.arange(0, q_max + 1, 50)
    if grid[-1] != q_max:
        grid = np.append(grid, q_max)
    ys = []
    for r in recs:
        total = r["total_matches"] if metric == "found" else r["identities"]
        q = np.array([s["q"] for s in r["steps"]])
        y = np.array([s[metric] for s in r["steps"]]) / total
        ys.append(y[np.clip(np.searchsorted(q, grid, side="right") - 1, 0, len(y) - 1)])
    ys = np.array(ys)
    return grid, ys.mean(0), ys.min(0), ys.max(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cache-only", action="store_true", help="only replay and cache the runs that exist")
    parser.add_argument("--procs", type=int, default=12)
    parser.add_argument("--out", type=Path, default=HERE / "lodo_seeds")
    args = parser.parse_args()

    files = run_files()
    todo = [p for p in files if not cache_path(p).exists()]
    print(f"{len(files)} logged runs, {len(todo)} to replay", flush=True)
    # longest first (SpottedHyenaID415), so the pool is not left waiting on one long replay at the end
    todo.sort(key=lambda p: (not p.name.startswith("SpottedHyenaID415"), p.name))
    with Pool(args.procs) as pool:
        for msg in pool.imap_unordered(replay_one, todo):
            print(msg, flush=True)
    if args.cache_only:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from plot_export import savefig, write_rows

    plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 12})
    out = args.out
    if out.exists():
        raise FileExistsError(f"{out} exists: outputs are never overwritten, give another --out")
    recs = [json.loads(cache_path(p).read_text()) for p in files]
    groups = defaultdict(list)
    for r in recs:
        groups[(r["dataset"], r["backbone"], r["variant"])].append(r)
    for g in groups.values():
        g.sort(key=lambda r: r["seed"])
    order = lambda k: (DATASETS.index(k[0]), list(BACKBONES).index(k[1]), list(METHODS).index(k[2]))  # noqa: E731

    # raw curves
    curves = []
    for r in recs:
        for s in r["steps"]:
            curves.append({"dataset": r["dataset"], "backbone": r["backbone"], "method": r["variant"],
                           "seed": r["seed"], "q": s["q"], "found": s["found"], "resolved": s["resolved"],
                           "confirmed": s["confirmed"], "total_matches": r["total_matches"],
                           "identities": r["identities"], "found_share": s["found"] / r["total_matches"],
                           "resolved_share": s["resolved"] / r["identities"],
                           "confirmed_share": s["confirmed"] / r["identities"]})
    write_rows(out / "curves.csv", curves)

    # per run and seed summary
    runs = [per_run(r) for k in sorted(groups, key=order) for r in groups[k]]
    write_rows(out / "per_run.csv", runs)
    keys = ["matches 90%", "resolved 50%", "resolved 90%", "resolved 100%", "resolved share at 90% of matches",
            "resolved share at end", "confirmed 100%"]
    summary, md = [], [
        "# Identities resolved against questions asked (LODO heads, mean [min, max] over seeds)\n",
        "Perfect expert, full budget (SpottedHyenaID415: 30,000 questions), ConfSPAL, multi-animal crops left out. "
        "Identities with at least 2 images. Questions to reach the share; '-': not reached within the budget by any "
        "seed, '(k/n)': reached by k of n seeds (mean over those). Resolved share at 90 % of matches: '-' where 90 % "
        "of the matches is not reached.\n",
        "| dataset | backbone | method | seeds | matches 90% | resolved 50% | resolved 90% | resolved 100% | "
        "resolved at 90% of matches | resolved at end |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(groups, key=order):
        rows = [x for x in runs if (x["dataset"], x["backbone"], x["variant"]) == k]
        srow = {"dataset": k[0], "backbone": k[1], "method": k[2], "seeds": " ".join(str(x["seed"]) for x in rows)}
        cells = []
        for key in keys:
            vals = [x[key] for x in rows if x[key] is not None]
            srow[f"{key} n"] = len(vals)
            srow[f"{key} mean"] = float(np.mean(vals)) if vals else None
            srow[f"{key} min"] = min(vals) if vals else None
            srow[f"{key} max"] = max(vals) if vals else None
            if key == "confirmed 100%":
                continue
            if not vals:
                cells.append("-")
                continue
            share = "share" in key
            f = (lambda v: f"{100 * v:.0f}%") if share else (lambda v: f"{v:,.0f}")  # noqa: E731
            cell = f"{f(np.mean(vals))} [{f(min(vals))}, {f(max(vals))}]"
            if len(vals) < len(rows):
                cell += f" ({len(vals)}/{len(rows)})"
            cells.append(cell)
        summary.append(srow)
        md.append(f"| {k[0]} | {BACKBONES[k[1]]} | {METHODS[k[2]][0].replace('$', '')} | {len(rows)} | "
                  + " | ".join(cells) + " |")
    write_rows(out / "summary.csv", summary)
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    datasets = [d for d in DATASETS if any(k[0] == d for k in groups)]
    backbones = [b for b in BACKBONES if any(k[1] == b for k in groups)]
    ylabels = {"found": "share of true matches found", "resolved": "share of identities resolved"}

    def panel(ax, ds, bbs, metric, band):
        rows = []
        for bb in bbs:
            for v, (name, colour) in METHODS.items():
                g = groups.get((ds, bb, v))
                if not g:
                    continue
                q, mean, lo, hi = seed_band(g, metric)
                ls = STYLES[bb] if len(bbs) > 1 else "-"
                label = f"{name}, {BACKBONES[bb]}" if len(bbs) > 1 else name
                ax.plot(q, mean, color=colour, ls=ls, lw=1.8, label=label)
                if band and len(g) > 1:
                    ax.fill_between(q, lo, hi, color=colour, alpha=0.18, lw=0)
                rows += [{"dataset": ds, "backbone": bb, "method": v, "metric": metric, "seeds": len(g), "q": int(a),
                          "mean": float(m), "min": float(l), "max": float(h)} for a, m, l, h in zip(q, mean, lo, hi)]
        ax.set_ylim(0, 1.02)
        ax.grid(True, color="0.92")
        return rows

    n_seeds = sorted({len(g) for g in groups.values()})
    seeds_txt = f"{n_seeds[0]} seeds" if len(n_seeds) == 1 else f"{n_seeds[0]}-{n_seeds[-1]} seeds"
    layouts = [("resolved_by_backbone", "resolved"), ("found_by_backbone", "found")]
    for name, metric in layouts:
        fig, axes = plt.subplots(len(datasets), len(backbones), figsize=(5.2 * len(backbones), 4.0 * len(datasets)),
                                 squeeze=False)
        rows = []
        for a, ds in enumerate(datasets):
            for b, bb in enumerate(backbones):
                ax = axes[a, b]
                rows += panel(ax, ds, [bb], metric, band=True)
                ax.set_title(f"{ds}, {BACKBONES[bb]}", fontsize=12)
                if b == 0:
                    ax.set_ylabel(ylabels[metric])
                if a == len(datasets) - 1:
                    ax.set_xlabel("questions to the expert")
        axes[0, 0].legend(loc="lower right", frameon=False, fontsize=9)
        fig.suptitle(f"ConfSPAL, perfect expert, {seeds_txt}: mean (line) and min-max over seeds (band)", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        savefig(fig, out / name)
        plt.close(fig)
        write_rows(out / f"{name}_data.csv", rows)
        for a, ds in enumerate(datasets):
            for b, bb in enumerate(backbones):
                fig, ax = plt.subplots(figsize=(5.4, 4.2))
                prow = panel(ax, ds, [bb], metric, band=True)
                ax.set_title(f"{ds}, {BACKBONES[bb]} ({seeds_txt})", fontsize=11)
                ax.set_xlabel("questions to the expert")
                ax.set_ylabel(ylabels[metric])
                ax.legend(loc="lower right", frameon=False, fontsize=9)
                fig.tight_layout()
                stem = out / f"{name}_panels" / f"{name}_r{a}c{b}_{ds}_{bb}"
                savefig(fig, stem)
                plt.close(fig)
                write_rows(stem.parent / f"{stem.name}_data.csv", prow)

    name = "found_resolved"
    fig, axes = plt.subplots(len(datasets), 2, figsize=(11.5, 4.6 * len(datasets)), squeeze=False)
    rows = []
    for a, ds in enumerate(datasets):
        for b, metric in enumerate(["found", "resolved"]):
            ax = axes[a, b]
            rows += panel(ax, ds, backbones, metric, band=False)
            ax.set_title(f"{ds}: {ylabels[metric]}", fontsize=12)
            ax.set_xlabel("questions to the expert")
        axes[a, 0].legend(loc="lower right", frameon=False, fontsize=7)
    fig.suptitle(f"ConfSPAL, perfect expert, mean of {seeds_txt}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    savefig(fig, out / name)
    plt.close(fig)
    write_rows(out / f"{name}_data.csv", rows)
    for a, ds in enumerate(datasets):
        for b, metric in enumerate(["found", "resolved"]):
            fig, ax = plt.subplots(figsize=(6.0, 4.6))
            prow = panel(ax, ds, backbones, metric, band=False)
            ax.set_title(f"{ds}: {ylabels[metric]} (mean of {seeds_txt})", fontsize=11)
            ax.set_xlabel("questions to the expert")
            ax.legend(loc="lower right", frameon=False, fontsize=7)
            fig.tight_layout()
            stem = out / f"{name}_panels" / f"{name}_r{a}c{b}_{ds}_{metric}"
            savefig(fig, stem)
            plt.close(fig)
            write_rows(stem.parent / f"{stem.name}_data.csv", prow)
    print(f"written to {out}", flush=True)


if __name__ == "__main__":
    main()
