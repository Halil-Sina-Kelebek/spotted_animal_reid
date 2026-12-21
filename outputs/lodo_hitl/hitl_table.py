"""Annotation table of the main text (ConfSPAL) and the annotation runs behind it.

Per dataset x backbone, ConfSPAL, full budget, 3 seeds:
  Spotted_cam       head with the hyperparameters selected on the other two datasets, cap-rule eps
                    (rule_eps_lodo.json). Where that setting equals the one selected on all three datasets
                    (head_tuning/selected.json), the runs are outputs/full_hitl_filtered/runs/*_spotted_tuned_rule_*,
                    otherwise outputs/lodo_hitl/runs/*_spotted_lodo_rule_*
  Spotted_enc       same head selection, the submitted paper's eps: outputs/lodo_hitl/runs_paper_eps/*_d2k_lodo_f1.000_*
  backbone x S_loc, backbone   cap-rule eps: outputs/full_hitl_filtered/runs
The same runs are the ConfSPAL curves of the annotation figure (sampler_filtered/plot_samplers.py), the factor-1
runs of the eps sensitivity (eps_sweep/analyse.py) and the eps table (si_eps_lodo.py), which import them from here.

    outputs/fig4_revision/run_in_docker.sh outputs/lodo_hitl/hitl_table.py [--out DIR]
Writes <out>/table.md (queries to 80 % of the matches | queries to label all pairs, or the share found within the
budget on SpottedHyenaID415; eps in brackets) and <out>/table.csv (the same numbers). <out> defaults to
table_export/ and is never overwritten (outputs/plot_export.py).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "outputs" / "full_hitl"))
sys.path.insert(0, str(ROOT / "outputs" / "head_tuning"))
from plot_full_hitl import STEP, first_reach, matches_after  # noqa: E402
from heads import SELECTED  # noqa: E402

sys.path.insert(0, str(ROOT / "outputs"))
from plot_export import fresh, write_rows  # noqa: E402

CAP = ROOT / "outputs/full_hitl_filtered/runs"
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
UNTRIMMED = "SpottedHyenaID415"
BACKBONES = {"megad": ("MegaDescriptor", "MD", "#d62728"), "miewid": ("MiewID", "MI", "#2ca02c"),
             "dinov2": ("DINOv2", "DI", "#7f7f7f")}
SEL = json.loads(SELECTED.read_text())


def lodo_equals_pooled(bb, head, d):
    s = SEL[bb][head]
    return s["lodo_seed0"][d]["chosen_on_others"] == s["hparams"]


def sources(d, bb):
    """key -> (folder, file stem prefix, tag)."""
    cam = ((CAP, "spotted_tuned", "rule") if lodo_equals_pooled(bb, "spotted", d)
           else (HERE / "runs", "spotted_lodo", "rule"))
    return {"cam": cam, "enc": (HERE / "runs_paper_eps", "d2k_lodo", "f1.000"),
            "fused": (CAP, "backbone_sloc", "rule"), "backbone": (CAP, "baseline", "rule")}


def methods(bb):
    """(key, label, colour, line style) of the four methods, as in the annotation figure."""
    name, short, colour = BACKBONES[bb]
    return [("cam", rf"Spotted$_\mathrm{{cam}}$ ({short}) + ConfSPAL", "#1f77b4", "-"),
            ("enc", rf"Spotted$_\mathrm{{enc}}$ ({short}) + ConfSPAL", "#9467bd", "-"),
            ("fused", rf"{name} $\odot$ $S_{{loc}}$ + ConfSPAL", "#e377c2", "-"),
            ("backbone", f"{name} + ConfSPAL", colour, "--")]


def load(folder, d, bb, stem, tag):
    return [json.loads(p.read_text()) for p in sorted(folder.glob(f"{d}_{bb}_{stem}_{tag}_s[0-9].json"))]


def collect(d, bb):
    runs = {k: load(f, d, bb, s, t) for k, (f, s, t) in sources(d, bb).items()}
    runs = {k: v for k, v in runs.items() if v}
    Q = max(r["max_queries"] for v in runs.values() for r in v)
    total = next(iter(runs.values()))[0]["total_matches"]
    b = np.unique(np.r_[np.arange(0, Q + 1, STEP), Q])
    curves = {k: np.array([matches_after(r, b) for r in v]) for k, v in runs.items()}
    return {"b": b, "Q": Q, "total": total, "curves": curves, "runs": runs}


def stats(e, key):
    """(queries to 80 % of the matches on the mean curve, mean queries to label all pairs or None, share found at the
    budget, eps, number of seeds)."""
    runs, c = e["runs"][key], e["curves"][key].mean(0)
    done = [r["n_queries"][-1] for r in runs if r["unlabelled_pairs"][-1] == 0]
    return (first_reach(c, e["b"], 0.8 * e["total"]), float(np.mean(done)) if len(done) == len(runs) else None,
            c[-1] / e["total"], runs[0]["eps"], len(runs))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=HERE / "table_export",
                        help="new folder; existing files are never overwritten")
    out = parser.parse_args().out
    md = ["Queries to 80 % of matches (mean curve, step 5) | queries to label all pairs (mean of seeds) or share "
          "found at the budget (SpottedHyenaID415). eps in brackets.\n",
          "| dataset | backbone | backbone | backbone x S_loc | Spotted_cam | Spotted_enc |",
          "|---|---|---|---|---|---|"]
    rows = []
    for d in DATASETS:
        for bb in BACKBONES:
            e = collect(d, bb)
            cells = []
            for k in ("backbone", "fused", "cam", "enc"):
                if k not in e["runs"]:
                    cells.append("(missing)")
                    continue
                q80, done, found, eps, n = stats(e, k)
                last = f"{done:,.0f}" if d != UNTRIMMED and done else f"{100 * found:.1f}%"
                cells.append(f"{'--' if q80 is None else f'{q80:,}'} / {last} ({eps:.2f})"
                             + ("" if n == 3 else f" [{n}/3]"))
                rows.append({"dataset": d, "backbone": bb, "method": k, "queries_to_80pct": q80,
                             "queries_to_label_all": done, "share_found_at_budget": float(found),
                             "budget": e["Q"], "total_matches": e["total"], "eps": eps, "n_seeds": n})
            md.append(f"| {d} | {BACKBONES[bb][1]} | " + " | ".join(cells) + " |")
    fresh(out / "table.md").write_text("\n".join(md) + "\n")
    write_rows(out / "table.csv", rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
