"""Imperfect expert (reviewer 2): ConfSPAL with a simulated expert that answers wrongly with probability p.

Runs: outputs/eps_ablation/run_eps.py --oracle-noise p --topk-every 10 (launch.sh here), one folder per noise
setting under runs/. Each run logs every query (i, j, answer given) and the SPAL embedding's top-k curve every
10 epochs. Wrong answers do two kinds of damage, and both are measured against the true labels:
  * the similarity the SPAL stage learns (top-k of the SPAL embedding, as SPAL scores it, over the SPAL epochs;
    the greedy stage that follows does not change it);
  * the labels themselves, through propagation: a wrong "same" merges two groups of images (every cross pair
    becomes a wrong match label); a wrong "different" separates two groups of one animal (every cross pair
    becomes a wrong non-match, never asked again). The queries are replayed with spotted.annotation.propagate,
    the propagation the greedy stage uses, to count true matches found, wrong match labels and true matches
    blocked after every query, and to score the final labels per identity.

    outputs/fig4_revision/run_in_docker.sh outputs/noisy_oracle/analyse.py
Writes figures/topk_trajectory.png, figures/labels.png, summary.csv and prints the table.
--heads lodo: the runs with the LODO heads of the revised Fig. 6 (runs_lodo/; the backbone runs are
head-independent and stay in runs/); writes figures_lodo/analyse/ and summary_lodo.{csv,md}.
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from spotted.annotation import MATCH, NON_MATCH, new_pairwise, propagate

HERE = Path(__file__).resolve().parent
RUNS, FIG = HERE / "runs", HERE / "figures"
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
VARIANTS = {"spotted": "Spotted", "d2k": "D2k", "spotted_lodo": r"Spotted$_\mathrm{cam}$",
            "d2k_lodo": r"Spotted$_\mathrm{enc}$", "backbone_sloc": r"backbone $\odot$ $S_{loc}$",
            "baseline": "backbone (no location)"}
BACKBONES = {"megad": "MegaDescriptor", "miewid": "MiewID", "dinov2": "DINOv2"}


def label_counts(pairwise: np.ndarray, gt: np.ndarray) -> dict:
    off = ~np.eye(len(gt), dtype=bool)
    match, non = (pairwise == MATCH) & off, (pairwise == NON_MATCH)
    same = (gt == 1) & off
    return {"labelled_matches": int(match.sum() // 2), "true_matches": int((match & same).sum() // 2),
            "wrong_matches": int((match & ~same & off).sum() // 2), "blocked": int((non & same).sum() // 2)}


def replay(queries, gt: np.ndarray, at=None, final: bool = False):
    """Replay the logged queries; label counts after query counts `at` (non-decreasing), and optionally
    the final pairwise matrix."""
    pairwise = new_pairwise(len(gt))
    at = list(at) if at is not None else []
    out, t = [], 0
    while t < len(at) and at[t] <= 0:
        out.append(label_counts(pairwise, gt))
        t += 1
    for q, entry in enumerate(queries, start=1):
        i, j, a = entry[:3]
        applied = entry[3] if len(entry) > 3 else a  # older logs: (i, j, answer); -1: a check question
        if applied != -1 and pairwise[i, j] == -1:  # asked pairs are always unlabelled; guard against a bad log
            propagate(pairwise, i, j, MATCH if applied == 1 else NON_MATCH)
        while t < len(at) and at[t] <= q:
            out.append(label_counts(pairwise, gt))
            t += 1
    while t < len(at):  # records past the log
        out.append(label_counts(pairwise, gt))
        t += 1
    return (out, pairwise) if final else out


def identity_scores(pairwise: np.ndarray, labels: np.ndarray) -> dict:
    """Identities fully resolved: all of the identity's images in one must-link group holding no other identity
    (identities with >= 2 images); plus precision / recall of the match labels."""
    _, comp = connected_components(pairwise == MATCH, directed=False)
    ids, counts = np.unique(labels, return_counts=True)
    resolved = 0
    for idv in ids[counts >= 2]:
        members = np.flatnonzero(labels == idv)
        c = np.unique(comp[members])
        resolved += len(c) == 1 and (labels[comp == c[0]] == idv).all()
    return {"identities": int((counts >= 2).sum()), "resolved": int(resolved)}


FAMILIES = ["symmetric", "missed matches only", "symmetric + merge check"]


def family(r: dict) -> str:
    kind = {"sym": "symmetric", "miss": "missed matches only"}[r["oracle_noise"]["kind"]]
    return kind + (" + merge check" if r.get("verify_merges") else "")


def load_runs() -> list[dict]:
    runs = []
    for p in sorted(RUNS.glob("*/*.json")):
        r = json.loads(p.read_text())
        if "queries" in r:
            r["setting"] = p.parent.name
            runs.append(r)
    return runs


SUMMARY = "summary"


def main():
    import argparse
    global RUNS, FIG, SUMMARY
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--heads", choices=["default", "lodo"], default="default")
    if parser.parse_args().heads == "lodo":
        RUNS, FIG, SUMMARY = HERE / "runs_lodo", HERE / "figures_lodo" / "analyse", "summary_lodo"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from spotted.config import load_config
    from spotted.pipeline import load_inputs

    plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 12})
    runs = load_runs()
    if not runs:
        print("no instrumented runs yet")
        return
    cfg = load_config()
    FIG.mkdir(parents=True, exist_ok=True)
    inputs = {}
    rows = []
    for r in runs:
        key = (r["dataset"], r["backbone"])
        if key not in inputs:
            inp = load_inputs(cfg, *key)
            inputs[key] = (inp.gt, np.asarray(inp.dataset.labels))
        gt, labels = inputs[key]
        steps, pairwise = replay(r["queries"], gt, at=r["n_queries"], final=True)
        r["label_steps"] = steps
        r["family"] = family(r)
        ident = identity_scores(pairwise, labels)
        last = steps[-1]
        traj = r["topk_trajectory"]
        tm = [s_["true_matches"] for s_ in steps]
        q90 = next((q for q, m in zip(r["n_queries"], tm) if m >= 0.9 * r["total_matches"]), None)
        rows.append({
            "dataset": r["dataset"], "backbone": r["backbone"], "variant": r["variant"], "family": r["family"],
            "p": r["oracle_noise"]["p"], "seed": r["seed"], "queries": r["n_queries"][-1],
            "check_questions": r.get("n_check_questions", 0), "all_labelled": r["unlabelled_pairs"][-1] == 0,
            "spal_queries": r["spal_queries"], "flipped_asked": r["n_flipped_asked"],
            "total_matches": r["total_matches"], "true_matches": last["true_matches"],
            "share_found": last["true_matches"] / r["total_matches"], "queries_to_90pc": q90,
            "wrong_matches": last["wrong_matches"], "blocked": last["blocked"],
            "label_precision": last["true_matches"] / max(1, last["labelled_matches"]),
            "label_recall": last["true_matches"] / r["total_matches"],
            "identities": ident["identities"], "resolved": ident["resolved"],
            "share_resolved": ident["resolved"] / ident["identities"],
            "top1_start": traj[0]["curve"][0], "top1_end": traj[-1]["curve"][0],
            "topk_auc_start": float(np.mean(traj[0]["curve"])), "topk_auc_end": float(np.mean(traj[-1]["curve"])),
        })
    with open(HERE / f"{SUMMARY}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # table (also as summary.md)
    cols = ["queries", "check_questions", "flipped_asked", "share_found", "queries_to_90pc", "wrong_matches",
            "label_precision", "share_resolved", "top1_end"]
    md = ["| run | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for row in sorted(rows, key=lambda x: (DATASETS.index(x["dataset"]), x["backbone"], x["variant"],
                                           FAMILIES.index(x["family"]), x["p"], x["seed"])):
        name = f"{row['dataset']} {row['backbone']} {row['variant']} {row['family']} p={row['p']:g} s{row['seed']}"
        md.append(f"| {name} | " + " | ".join("-" if row[c] is None else f"{row[c]:.3f}" if isinstance(row[c], float)
                                              else f"{row[c]}" for c in cols) + " |")
    (HERE / f"{SUMMARY}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # figures: per backbone and error model, rows = methods, columns = datasets, one colour per error rate; the
    # error-free reference (p = 0, plain) in black in every figure; for "symmetric + merge check", the plain
    # symmetric runs at the same rates drawn faint for comparison
    colours = {0.0: "k", 0.05: "#ff7f0e", 0.1: "#d62728", 0.125: "#9467bd", 0.02: "#bcbd22", 0.01: "#17becf"}
    for bb in sorted({r["backbone"] for r in runs}):
        sub = [r for r in runs if r["backbone"] == bb]
        variants = [v for v in VARIANTS if any(r["variant"] == v for r in sub)]
        datasets = [d for d in DATASETS if any(r["dataset"] == d for r in sub)]
        for fam in [f for f in FAMILIES if any(r["family"] == f for r in sub)]:
            def shown(r):
                if r["family"] == fam or (r["family"] == "symmetric" and r["oracle_noise"]["p"] == 0):
                    return "main"
                if fam == "symmetric + merge check" and r["family"] == "symmetric":
                    return "faint"
                return None
            for what in ("topk", "labels"):
                fig, axes = plt.subplots(len(variants), len(datasets),
                                         figsize=(6.5 * len(datasets), 4 * len(variants)), squeeze=False)
                for a, v in enumerate(variants):
                    for b, d in enumerate(datasets):
                        ax = axes[a, b]
                        cell = [r for r in sub if r["variant"] == v and r["dataset"] == d and shown(r)]
                        for r in sorted(cell, key=lambda r: (shown(r) == "main", r["oracle_noise"]["p"], r["seed"])):
                            pv, main_ = r["oracle_noise"]["p"], shown(r) == "main"
                            col = colours.get(pv, "#9467bd")
                            if main_ and r["family"] != fam:
                                lab = "p = 0 (no errors, no check)"
                            elif main_:
                                lab = f"p = {pv:g}, {fam}"
                            else:
                                lab = f"p = {pv:g}, {r['family']} (faint)"
                            lab = lab if r["seed"] == 0 else None
                            kw = {"alpha": 1.0 if main_ else 0.35, "lw": 2 if main_ else 1.2}
                            ls = "-"
                            if main_ and fam != "symmetric" and r["family"] == fam and pv == 0:
                                col, ls = "0.45", "--"
                            if what == "topk":
                                e = [t["epoch"] for t in r["topk_trajectory"]]
                                ax.plot(e, [t["curve"][0] for t in r["topk_trajectory"]], color=col, ls=ls,
                                        label=lab, **kw)
                            else:
                                q = np.array(r["n_queries"])
                                tm = np.array([s_["true_matches"] for s_ in r["label_steps"]])
                                wm = np.array([s_["wrong_matches"] for s_ in r["label_steps"]])
                                ax.plot(q, tm / r["total_matches"], color=col, ls=ls, label=lab, **kw)
                                if wm.any():
                                    ax.plot(q, wm / r["total_matches"], color=col, ls=":",
                                            **{**kw, "lw": kw["lw"] * 0.7})
                        ax.grid(True, color="0.9")
                        if a == 0:
                            ax.set_title(d, fontsize=14)
                        if b == 0:
                            ax.set_ylabel(VARIANTS[v] + ("\ntop-1" if what == "topk" else "\nshare of true matches"))
                        if a == len(variants) - 1:
                            ax.set_xlabel("SPAL epoch" if what == "topk" else "queries (check questions included)")
                axes[0, -1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
                title = ("Top-1 of the SPAL embedding against the true labels during the SPAL stage (fused with "
                         "$S_{loc}$ as SPAL scores it)" if what == "topk" else
                         "True matches found (solid) and wrong match labels (dotted), as shares of all true matches")
                fig.suptitle(f"{BACKBONES.get(bb, bb)}: simulated expert, error model: {fam}.\n{title}", fontsize=13)
                fig.tight_layout(rect=(0, 0, 1, 0.93))
                slug = {"symmetric": "sym", "missed matches only": "miss", "symmetric + merge check": "sym_check"}[fam]
                path = FIG / f"{what}_{bb}_{slug}.png"
                fig.savefig(path, dpi=110, bbox_inches="tight")
                plt.close(fig)
                print(f"wrote {path}")


if __name__ == "__main__":
    main()
