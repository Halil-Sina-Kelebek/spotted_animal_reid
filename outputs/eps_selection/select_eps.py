"""DBSCAN radius selection without identity labels (paper, Experimental Settings): the largest eps on a grid with step
0.01 for which the largest initial cluster contains at most --cap (50) images.

For every eps on the grid, DBSCAN (min_samples 2, precomputed distances 1 - clip(score, 0, 1)) is run on the score
ConfSPAL clusters before any annotation, and the cluster sizes are recorded: largest cluster, number of single-element
clusters (DBSCAN noise), number of clusters. With min_samples = 2 every image with a neighbour within eps is a core
point, so the clusters are exactly the connected components of the "distance <= eps" graph; all eps are therefore
computed from one minimum spanning tree per score (checked against sklearn's DBSCAN on the first configuration).

Score per variant (as in run_eps.py):
  baseline             raw backbone cosine
  backbone_sloc        backbone x S_loc
  backbone_sloc_add    (1 - w) backbone + w S_loc, w from outputs/fusion_hitl/fusion_w.json
  *_tuned / *_lodo     the head's S_im x S_loc (hyperparameters from outputs/head_tuning/selected.json)

    GPU=0 outputs/fig4_revision/run_in_docker.sh outputs/eps_selection/select_eps.py [--backbones dinov2]

Writes <out-dir>/{results/<dataset>_<backbone>.json, summary.csv, figures/<backbone>_*.png} and rule_eps.json (the
rule's eps), which run_eps.py --eps-file reads. README.md lists every set of eps and which runs use it.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.sparse.csgraph import minimum_spanning_tree  # noqa: E402
from sklearn.cluster import DBSCAN  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eps_ablation"))
sys.path.insert(0, str(HERE.parent / "pretrain_ablation"))
from run_eps import DINOV2_EPS, EPS_REFERENCE, FUSION_W_FILE  # noqa: E402

from spotted.config import load_config  # noqa: E402
from spotted.head import adapted_similarity  # noqa: E402
from spotted.pipeline import load_inputs  # noqa: E402
from spotted.spal import fuse_scores  # noqa: E402

DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
VARIANTS = ["baseline", "backbone_sloc"]  # also: spotted_tuned, d2k_tuned, spotted_lodo, d2k_lodo, backbone_sloc_add
OUT = HERE  # --out-dir
GRID = np.round(np.arange(0.01, 0.96, 0.01), 2)


def configured_eps(cfg, dataset: str, backbone: str, variant: str) -> float:
    ref = EPS_REFERENCE[variant]
    if backbone == "dinov2":  # datasets without a DINOv2 reference: MiewID's configured eps
        return DINOV2_EPS[ref].get(dataset, cfg.dataset(dataset).dbscan_eps["miewid"][ref])
    return cfg.dataset(dataset).dbscan_eps[backbone][ref]


def scores_for(variant: str, inp, cfg, dataset: str, backbone: str, seed: int, device: str) -> dict:
    """score name -> (N, N) similarity: the score ConfSPAL clusters ("fused")."""
    if variant == "baseline":
        return {"fused": inp.s_backbone}
    if variant == "backbone_sloc":
        return {"fused": inp.s_backbone * inp.s_loc}
    if variant == "backbone_sloc_add":
        w = float(json.loads(FUSION_W_FILE.read_text())[dataset][backbone])
        return {"fused": fuse_scores(inp.s_backbone, inp.s_loc, w)}
    if not variant.endswith(("_tuned", "_lodo")):
        raise ValueError(f"unknown variant {variant}")
    sys.path.insert(0, str(HERE.parent / "head_tuning"))  # *_tuned / *_lodo: selected.json, as run_eps.py
    from heads import train_tuned
    head, _ = train_tuned(variant, cfg, inp, dataset, backbone, seed, device)
    return {"fused": adapted_similarity(head, inp.features) * inp.s_loc}


def distances(score: torch.Tensor) -> np.ndarray:
    d = (1 - score.double().numpy().clip(0, 1))
    np.fill_diagonal(d, 0)
    return d


def sweep(d: np.ndarray, grid: np.ndarray) -> list[dict]:
    """Cluster-size statistics of DBSCAN(eps, min_samples=2) at every eps on the grid, via the minimum spanning tree."""
    n = len(d)
    # csgraph treats 0 as "no edge"; shift every off-diagonal distance so zero-distance pairs stay edges
    w = d + 1e-9
    np.fill_diagonal(w, 0)
    mst = minimum_spanning_tree(w).tocoo()
    order = np.argsort(mst.data)
    edges = [(mst.data[k] - 1e-9, mst.row[k], mst.col[k]) for k in order]
    parent, size = np.arange(n), np.ones(n, dtype=int)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    out, e = [], 0
    for eps in grid:
        while e < len(edges) and edges[e][0] <= eps + 1e-12:
            a, b = find(edges[e][1]), find(edges[e][2])
            if a != b:
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]
            e += 1
        roots = np.array([find(i) for i in range(n)])
        sizes = np.bincount(roots)[np.unique(roots)]
        clusters = sizes[sizes >= 2]
        out.append({"eps": float(eps), "n_singletons": int((sizes == 1).sum()), "n_clusters": int(len(clusters)),
                    "max_cluster": int(clusters.max()) if len(clusters) else 1,
                    "median_cluster": float(np.median(clusters)) if len(clusters) else 0.0,
                    "frac_in_clusters_over_50": float(clusters[clusters > 50].sum() / n),
                    "cluster_sizes": np.bincount(clusters).tolist() if len(clusters) else []})
    return out


def check_against_sklearn(d: np.ndarray, stats: list[dict]) -> None:
    for row in stats[::10]:
        labels = DBSCAN(eps=row["eps"], min_samples=2, metric="precomputed").fit(d).labels_
        sizes = np.bincount(labels[labels >= 0]) if (labels >= 0).any() else np.array([1])
        assert (labels == -1).sum() == row["n_singletons"] and sizes.max() == row["max_cluster"], row["eps"]
    print("spanning-tree sweep matches sklearn DBSCAN")


def rule_eps(stats: list[dict], cap: int):
    ok = [r["eps"] for r in stats if r["max_cluster"] <= cap]
    return max(ok) if ok else None


def at(stats: list[dict], eps: float) -> dict:
    return min(stats, key=lambda r: abs(r["eps"] - eps))


def plot(backbone: str, results: dict, variants: list[str], args):
    out = OUT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for key, ylabel, log in (("max_cluster", "largest cluster (images)", True),
                             ("n_singletons", "single-element clusters", False)):
        fig, axes = plt.subplots(len(DATASETS), len(variants), figsize=(4.6 * len(variants), 10), squeeze=False)
        for r, d in enumerate(DATASETS):
            for c, v in enumerate(variants):
                ax = axes[r, c]
                entry = results.get(d, {}).get(v)
                if entry is None:
                    ax.set_axis_off()
                    continue
                stats = entry["scores"]["fused"]
                ax.plot([s["eps"] for s in stats], [s[key] for s in stats], color="#1f77b4", lw=1.8, label=key)
                if key == "max_cluster":
                    ax.axhline(args.cap, color="0.5", lw=1, label=f"cap {args.cap}")
                    ax.set_yscale("log")
                ax.axvline(entry["configured_eps"], color="k", ls="--", lw=1, label="configured eps")
                ax.set_xlim(0, 0.95)
                ax.grid(True, color="0.92")
                if r == 0:
                    ax.set_title(v)
                if c == 0:
                    ax.set_ylabel(f"{d}\n{ylabel}")
                if r == len(DATASETS) - 1:
                    ax.set_xlabel(r"DBSCAN $\varepsilon$")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False)
        fig.suptitle(f"{backbone}: {ylabel} vs eps (DBSCAN, min_samples 2, before any annotation)", x=0.4)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out / f"{backbone}_{key}.png", dpi=120)
        plt.close(fig)


def write_rule_eps(rows: list[dict], column: str, score: str = "fused") -> None:
    """rule_eps.json: {dataset: {backbone: {variant: eps}}}, the rule's eps on the clustered score (merged into an
    existing file, so a run over some backbones keeps the others). Read by run_eps.py --eps-file, possibly while
    annotation runs are reading it, hence the atomic replace."""
    path = OUT / "rule_eps.json"
    rule = json.loads(path.read_text()) if path.exists() else {}
    for x in rows:
        if x["score"] == score:
            assert x[column] is not None, f"no eps on the grid meets the cap: {x}"
            rule.setdefault(x["dataset"], {}).setdefault(x["backbone"], {})[x["variant"]] = float(x[column])
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rule, indent=1))
    tmp.replace(path)


def main():
    global OUT, DATASETS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backbones", default="megad,miewid,dinov2")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cap", type=int, default=50, help="largest initial cluster allowed (images)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--datasets", default=",".join(DATASETS),
                        help="comma-separated (other datasets need SPOTTED_CONFIG, see spotted/config.py)")
    parser.add_argument("--out-dir", type=Path, default=HERE,
                        help="where results/, figures/, summary.csv and rule_eps.json go (default: this folder); "
                             "results of other variants already there are kept")
    args = parser.parse_args()
    OUT = args.out_dir
    DATASETS = args.datasets.split(",")
    variants = args.variants.split(",")
    cfg = load_config()
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    rows, checked = [], False
    for bb in args.backbones.split(","):
        results = {}
        for d in DATASETS:
            inp = load_inputs(cfg, d, bb)
            old = OUT / "results" / f"{d}_{bb}.json"
            results[d] = json.loads(old.read_text()) if old.exists() else {}
            for v in variants:
                eps_cfg = configured_eps(cfg, d, bb, v)
                entry = {"configured_eps": eps_cfg, "scores": {}}
                for score, s in scores_for(v, inp, cfg, d, bb, args.seed, args.device).items():
                    dist = distances(s)
                    stats = sweep(dist, GRID)
                    if not checked:
                        check_against_sklearn(dist, stats)
                        checked = True
                    entry["scores"][score] = stats
                    c, hi = at(stats, eps_cfg), rule_eps(stats, args.cap)
                    rows.append({"dataset": d, "backbone": bb, "variant": v, "score": score,
                                 "configured_eps": eps_cfg, "max_cluster_at_configured": c["max_cluster"],
                                 "singletons_at_configured": c["n_singletons"], "clusters_at_configured": c["n_clusters"],
                                 f"rule_eps_cap{args.cap}": hi,
                                 "singletons_at_rule": at(stats, hi)["n_singletons"] if hi else None,
                                 "n_images": len(dist)})
                results[d][v] = entry
            (OUT / "results" / f"{d}_{bb}.json").write_text(json.dumps(results[d]))
        plot(bb, results, [v for v in VARIANTS + ["spotted_tuned", "d2k_tuned", "spotted_lodo", "d2k_lodo",
                                                   "backbone_sloc_add"]
                           if any(v in results[d] for d in DATASETS)], args)
    summary = OUT / "summary.csv"
    new = {(x["dataset"], x["backbone"], x["variant"], x["score"]) for x in rows}
    if summary.exists():  # keep the rows of other variants / backbones
        with open(summary, newline="") as fh:
            kept = [r for r in csv.DictReader(fh) if (r["dataset"], r["backbone"], r["variant"], r["score"]) not in new]
    else:
        kept = []
    with open(summary, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(kept + rows)
    hi = f"rule_eps_cap{args.cap}"
    write_rule_eps(rows, hi)
    print(f"\n{'':<44}{'cfg eps':>8}{'max@cfg':>8}{'single@cfg':>11}{'rule ' + str(args.cap):>9}{'single@rule':>12}")
    for x in rows:
        print(f"{x['dataset'] + ' ' + x['backbone'] + ' ' + x['variant'] + ' ' + x['score']:<44}{x['configured_eps']:>8.3f}"
              f"{x['max_cluster_at_configured']:>8}{x['singletons_at_configured']:>6}/{x['n_images']:<4}"
              f"{str(x[hi]):>9}{str(x['singletons_at_rule']):>12}")


if __name__ == "__main__":
    main()
