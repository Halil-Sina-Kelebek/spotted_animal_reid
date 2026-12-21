"""Identities resolved as questions are asked (reviewer 2: "the primary metric counts discovered positive pairs but
does not confirm every identity is correctly resolved").

Perfect expert, full budget, label-free eps (outputs/full_hitl_filtered/rule_eps_original.json), seed 0, each run
logging its questions (run_eps.py --topk-every 10):
  * MegaDescriptor: outputs/noisy_oracle/runs/p0_sym (the error-free runs of the imperfect-expert pilot);
  * MiewID and DINOv2: outputs/identity_resolution/runs (launched with eps_ablation/launch.sh, same settings).
The questions are replayed with spotted.annotation.propagate (the propagation the annotation uses). At every
checkpoint, for each identity with at least 2 images:
  resolved   all its images are in one must-link group (with a perfect expert the group holds no other identity);
  confirmed  resolved, and every pair between its images and all other images is labelled, so the annotator also
             knows the group is complete (no unasked pair could still add an image to it).
Also the share of true matches found, the paper's main curve, for comparison.

    outputs/fig4_revision/run_in_docker.sh outputs/identity_resolution/analyse.py
Writes identity_resolution.{md,csv} and figures/resolved_vs_queries.png here.

--heads lodo: the two heads with the leave-one-dataset-out hyperparameters as in the revised Fig. 6 / Table 4
(Spotted_cam cap-rule eps, Spotted_enc the submitted eps; outputs/lodo_annotation/runs_identity, seed 0), with the
logged image-only and fused runs that exist (head-independent). Writes lodo/identity_resolution.{md,csv} and
lodo/figures/resolved_vs_queries.png.
"""
import argparse

import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from spotted.annotation import MATCH, NON_MATCH, new_pairwise, propagate

HERE = Path(__file__).resolve().parent
SOURCES = [HERE.parent / "noisy_oracle" / "runs" / "p0_sym", HERE / "runs"]
FIG = HERE / "figures"
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BACKBONES = {"megad": "MegaDescriptor", "miewid": "MiewID", "dinov2": "DINOv2"}
VARIANTS = {"spotted": ("Spotted", "k"), "d2k": ("D2k", "#9467bd"), "baseline": ("backbone alone", "#1f77b4"),
            "backbone_sloc": (r"backbone $\odot$ $S_\mathrm{loc}$", "#e377c2")}
LODO_VARIANTS = {"spotted_lodo": (r"Spotted$_\mathrm{cam}$", "k"), "d2k_lodo": (r"Spotted$_\mathrm{enc}$", "#9467bd"),
                 "baseline": ("backbone alone", "#1f77b4"),
                 "backbone_sloc": (r"backbone $\odot$ $S_\mathrm{loc}$", "#e377c2")}
OUT = HERE
STYLES = {"megad": "-", "miewid": "--", "dinov2": ":"}
STEP = 50  # checkpoint every STEP questions
SHARES = [0.5, 0.8, 0.9, 1.0]


def load_runs() -> list[dict]:
    runs = []
    for folder in SOURCES:
        for p in sorted(folder.glob("*.json")):
            r = json.loads(p.read_text())
            if "queries" in r and not r.get("oracle_noise", {}).get("p", 0) and r["variant"] in VARIANTS:
                runs.append(r)
    return runs


def snapshot(pairwise: np.ndarray, labels: np.ndarray, multi: np.ndarray, off: np.ndarray, gt: np.ndarray) -> dict:
    match = pairwise == MATCH
    _, comp = connected_components(match, directed=False)
    labelled = (pairwise != -1) | ~off
    resolved = confirmed = 0
    for idv in multi:
        members = np.flatnonzero(labels == idv)
        if len(np.unique(comp[members])) == 1:
            resolved += 1
            confirmed += bool(labelled[members].all())
    return {"resolved": resolved, "confirmed": confirmed,
            "found": int((match & off & (gt == 1)).sum() // 2)}


def replay(r: dict, gt: np.ndarray, labels: np.ndarray) -> dict:
    n = len(gt)
    off = ~np.eye(n, dtype=bool)
    ids, counts = np.unique(labels, return_counts=True)
    multi = ids[counts >= 2]
    pairwise = new_pairwise(n)
    qs = r["queries"]
    at = list(range(0, len(qs), STEP)) + [len(qs)]
    out, t = [], 0
    for q in range(len(qs) + 1):
        if q > 0:
            i, j, a = qs[q - 1][:3]
            if pairwise[i, j] == -1:
                propagate(pairwise, i, j, MATCH if a == 1 else NON_MATCH)
        if t < len(at) and at[t] == q:
            out.append({"q": q, **snapshot(pairwise, labels, multi, off, gt)})
            t += 1
    return {"steps": out, "identities": len(multi), "total_matches": r["total_matches"]}


def first(steps, key, total, share):
    return next((s["q"] for s in steps if s[key] >= share * total - 1e-9), None)


def main():
    global SOURCES, VARIANTS, OUT, FIG
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--heads", choices=["default", "lodo"], default="default")
    if parser.parse_args().heads == "lodo":
        SOURCES = [HERE.parents[0] / "lodo_annotation" / "runs_identity", HERE.parent / "noisy_oracle" / "runs" / "p0_sym",
                   HERE / "runs"]
        VARIANTS, OUT = LODO_VARIANTS, HERE / "lodo"
        FIG = OUT / "figures"
        OUT.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from spotted.config import load_config
    from spotted.pipeline import load_inputs

    plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 12})
    runs = load_runs()
    cfg = load_config()
    cache, rows, curves = {}, [], {}
    for r in runs:
        key = (r["dataset"], r["backbone"])
        if key not in cache:
            inp = load_inputs(cfg, *key)
            cache[key] = (np.asarray(inp.gt), np.asarray(inp.dataset.labels))
        gt, labels = cache[key]
        res = replay(r, gt, labels)
        steps, n_id, tm = res["steps"], res["identities"], res["total_matches"]
        assert steps[-1]["found"] == r["matches_found"][-1], (r["dataset"], r["backbone"], r["variant"])
        curves[(r["dataset"], r["backbone"], r["variant"])] = res
        row = {"dataset": r["dataset"], "backbone": r["backbone"], "variant": r["variant"], "seed": r["seed"],
               "eps": r["eps"], "questions": len(r["queries"]), "identities": n_id}
        for s in SHARES:
            pc = f"{s:.0%}"
            row[f"matches {pc}"] = first(steps, "found", tm, s)
            row[f"resolved {pc}"] = first(steps, "resolved", n_id, s)
            row[f"confirmed {pc}"] = first(steps, "confirmed", n_id, s)
        q90 = row["matches 90%"]
        at90 = next(s for s in steps if s["q"] >= q90) if q90 is not None else steps[-1]
        row["resolved at 90% of matches"] = at90["resolved"] / n_id
        row["confirmed at 90% of matches"] = at90["confirmed"] / n_id
        rows.append(row)
        print(row, flush=True)

    rows.sort(key=lambda x: (DATASETS.index(x["dataset"]), list(BACKBONES).index(x["backbone"]),
                             list(VARIANTS).index(x["variant"])))
    with open(OUT / "identity_resolution.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fmt = lambda v: "-" if v is None else (f"{v:.0%}" if isinstance(v, float) else str(v))  # noqa: E731
    md = ["# Identities resolved against questions asked\n",
          "Perfect expert, full budget, label-free eps, seed 0, multi-animal crops left out. Identities with at least "
          "2 images. Resolved: all of an identity's images in one must-link group. Confirmed: resolved, and every pair "
          "between its images and the other images labelled (the annotator knows the group is complete). Cells: "
          "questions needed to reach the share ('-': not reached within the budget).\n",
          "| dataset | backbone | method | identities | matches 90% | resolved 50% | resolved 90% | resolved 100% | "
          "confirmed 90% | confirmed 100% | resolved / confirmed at 90% of matches |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        md.append(f"| {x['dataset']} | {BACKBONES[x['backbone']]} | {VARIANTS[x['variant']][0].replace('$', '')} | "
                  f"{x['identities']} | {fmt(x['matches 90%'])} | {fmt(x['resolved 50%'])} | {fmt(x['resolved 90%'])} | "
                  f"{fmt(x['resolved 100%'])} | {fmt(x['confirmed 90%'])} | {fmt(x['confirmed 100%'])} | "
                  f"{fmt(x['resolved at 90% of matches'])} / {fmt(x['confirmed at 90% of matches'])} |")
    (OUT / "identity_resolution.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    datasets = [d for d in DATASETS if any(k[0] == d for k in curves)]
    FIG.mkdir(parents=True, exist_ok=True)
    metrics = [("found", "share of true matches found"), ("resolved", "share of identities resolved"),
               ("confirmed", "share of identities confirmed complete")]
    fig, axes = plt.subplots(len(datasets), 3, figsize=(16, 4.6 * len(datasets)), squeeze=False)
    for a, ds in enumerate(datasets):
        for b, (m, title) in enumerate(metrics):
            ax = axes[a, b]
            for (d, bb, v), res in sorted(curves.items()):
                if d != ds:
                    continue
                total = res["total_matches"] if m == "found" else res["identities"]
                q = [s["q"] for s in res["steps"]]
                y = [s[m] / total for s in res["steps"]]
                name, colour = VARIANTS[v]
                ax.plot(q, y, color=colour, ls=STYLES[bb], lw=1.8, label=f"{name}, {BACKBONES[bb]}")
            ax.set_title(f"{ds}: {title}", fontsize=12)
            ax.set_xlabel("questions to the expert")
            ax.set_ylim(0, 1.02)
            ax.grid(True, color="0.92")
        axes[a, 0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("Perfect expert, label-free eps, seed 0: matches found vs identities resolved and confirmed complete",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "resolved_vs_queries.png", dpi=110)
    print("written", FIG / "resolved_vs_queries.png")


if __name__ == "__main__":
    main()
