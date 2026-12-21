"""Top-k table with 95 % bootstrap confidence intervals (reviewers 1 and 2), multi-animal crops left out.

Per dataset and backbone, top-1 / top-5 (the paper's protocol: every other image is the gallery, the query
itself is excluded, queries without a match count as misses) of
  backbone                raw backbone cosine
  S_loc                   the location prior alone
  backbone x S_loc        the prior fused with the raw backbone (no pre-training)
  Spotted S_im, Spotted   the paper's head (R0, negatives not clipped, as in Fig. 4) alone and fused with S_loc
  D2k S_im, D2k           the D2k head alone and fused
  Spotted tuned, D2k tuned  the heads with the per-backbone hyperparameters of outputs/head_tuning (fused)
With --heads lodo (results_lodo/): both heads with the leave-one-dataset-out hyperparameters (chosen on the other two
datasets, head_tuning/heads.selected_lodo), alone (S_im) and fused, and with the default hyperparameters (fused) for
comparison; every head trained with head_tuning/heads.py, i.e. Spotted with clipped negatives as in the annotation runs.
Heads: 5 seeds; a query's score is its hit rate over the seeds. CIs: 2000 bootstrap resamples of the queries
(percentile), for each method and for paired differences (same resampled queries), so they cover the choice of
images, not only the seeds.

    outputs/fig4_revision/run_in_docker.sh outputs/revision_cheap/topk_table.py [--backbones megad,miewid,dinov2]
Writes results/topk_table/<dataset>_<backbone>.npz (per-query hits), results/topk_table.json and
results/topk_table.{md,tex}.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pretrain_ablation"))
sys.path.insert(0, str(HERE.parent / "head_tuning"))
from disagreement_ablation import build_context, head_variants, train_variant  # noqa: E402
from heads import DEFAULTS, selected, selected_lodo, train_d2k, train_spotted  # noqa: E402

from spotted.config import load_config  # noqa: E402
from spotted.head import adapted_similarity  # noqa: E402

OUT = HERE / "results"
SEEDS = [0, 1, 2, 3, 4]
MAX_K = 20
N_BOOT = 2000
METHODS = ["backbone", "S_loc", "backbone x S_loc", "Spotted S_im", "Spotted", "D2k S_im", "D2k", "Spotted tuned",
           "D2k tuned"]
DIFFS = [("Spotted", "backbone x S_loc"), ("D2k", "backbone x S_loc"), ("D2k", "Spotted"),
         ("Spotted tuned", "Spotted"), ("D2k tuned", "D2k")]
METHODS_LODO = ["backbone", "S_loc", "backbone x S_loc", "Spotted S_im", "Spotted", "D2k S_im", "D2k",
                "Spotted default", "D2k default"]
DIFFS_LODO = [("Spotted", "backbone x S_loc"), ("D2k", "backbone x S_loc"), ("D2k", "Spotted"),
              ("Spotted", "backbone"), ("D2k", "backbone"), ("Spotted", "Spotted default"), ("D2k", "D2k default")]


def per_query_hits(scores: torch.Tensor, gt: torch.Tensor) -> np.ndarray:
    """(N, MAX_K) bool: query i has a true match among its k highest-scoring other images (one topk per k, as
    spotted.similarity.topk_accuracy)."""
    s = scores.clone().double()
    s.fill_diagonal_(-float("inf"))
    g = gt.clone().bool()
    g.fill_diagonal_(False)
    return np.stack([g.gather(1, s.topk(k, dim=1).indices).any(1).numpy() for k in range(1, MAX_K + 1)], axis=1)


def ci(boot: np.ndarray) -> list[float]:
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def summarise(hits: dict[str, np.ndarray], rng) -> dict:
    n = len(next(iter(hits.values())))
    idx = rng.integers(0, n, size=(N_BOOT, n))
    out = {"n_queries": n, "methods": {}, "diffs": {}}
    for k_name, k in (("top1", 0), ("top5", 4)):
        boots = {m: h[:, k][idx].mean(1) for m, h in hits.items()}
        for m, h in hits.items():
            out["methods"].setdefault(m, {})[k_name] = {"mean": float(h[:, k].mean()), "ci": ci(boots[m])}
        for a, b in DIFFS:
            if a in hits and b in hits:
                d = hits[a][:, k].mean() - hits[b][:, k].mean()
                out["diffs"].setdefault(f"{a} - {b}", {})[k_name] = {"mean": float(d), "ci": ci(boots[a] - boots[b])}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backbones", default="megad,miewid,dinov2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=OUT, help="default: outputs/revision_cheap/results")
    parser.add_argument("--seeds", type=int, default=len(SEEDS), help="number of head seeds (default 5)")
    parser.add_argument("--heads", choices=["default", "lodo"], default="default",
                        help="lodo: leave-one-dataset-out tuned heads as the main heads (default out dir results_lodo/)")
    args = parser.parse_args()
    global METHODS, DIFFS
    if args.heads == "lodo":
        METHODS, DIFFS = METHODS_LODO, DIFFS_LODO
        if args.out_dir == OUT:
            args.out_dir = HERE / "results_lodo"
    out = args.out_dir
    seeds = SEEDS[:args.seeds] if args.seeds <= len(SEEDS) else list(range(args.seeds))
    cfg = load_config()
    (out / "topk_table").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    table = {}
    for dataset in cfg.datasets:
        for bb in args.backbones.split(","):
            ctx = build_context(cfg, dataset, bb)
            gt, s_loc = ctx.gt, ctx.s_loc
            hits = {"backbone": per_query_hits(ctx.s_backbone, gt).astype(float),
                    "S_loc": per_query_hits(s_loc, gt).astype(float),
                    "backbone x S_loc": per_query_hits(ctx.s_backbone * s_loc, gt).astype(float)}
            pos, neg, kind, _ = head_variants(ctx)["D2k"]
            hp_s, hp_d = selected(bb, "spotted"), selected(bb, "d2k")
            runs = {m: [] for m in METHODS[3:]}
            for seed in seeds:
                if args.heads == "lodo":
                    hl_s, hl_d = selected_lodo(bb, "spotted", dataset), selected_lodo(bb, "d2k", dataset)
                    s_s = adapted_similarity(train_spotted(ctx.features, s_loc, seed, args.device, hl_s), ctx.features)
                    s_d = adapted_similarity(train_d2k(ctx, seed, args.device, hl_d), ctx.features)
                    s_s0 = adapted_similarity(train_spotted(ctx.features, s_loc, seed, args.device, DEFAULTS["spotted"]),
                                              ctx.features)
                    s_d0 = adapted_similarity(train_d2k(ctx, seed, args.device, DEFAULTS["d2k"]), ctx.features)
                    for m, s in (("Spotted S_im", s_s), ("Spotted", s_s * s_loc), ("D2k S_im", s_d), ("D2k", s_d * s_loc),
                                 ("Spotted default", s_s0 * s_loc), ("D2k default", s_d0 * s_loc)):
                        runs[m].append(per_query_hits(s, gt))
                    continue
                s_r0 = adapted_similarity(train_variant("paper", ctx, None, None, seed, args.device), ctx.features)
                s_d2k = adapted_similarity(train_variant(kind, ctx, pos, neg, seed, args.device), ctx.features)
                s_st = adapted_similarity(train_spotted(ctx.features, s_loc, seed, args.device, hp_s), ctx.features)
                s_dt = adapted_similarity(train_d2k(ctx, seed, args.device, hp_d), ctx.features)
                for m, s in (("Spotted S_im", s_r0), ("Spotted", s_r0 * s_loc), ("D2k S_im", s_d2k),
                             ("D2k", s_d2k * s_loc), ("Spotted tuned", s_st * s_loc), ("D2k tuned", s_dt * s_loc)):
                    runs[m].append(per_query_hits(s, gt))
            for m, r in runs.items():
                hits[m] = np.mean(r, axis=0)  # per query: share of seeds with a hit
            np.savez_compressed(out / "topk_table" / f"{dataset}_{bb}.npz", **{m: hits[m] for m in METHODS})
            table[f"{dataset} {bb}"] = summarise(hits, rng)
            t = table[f"{dataset} {bb}"]["methods"]
            print(f"{dataset} {bb}: " + ", ".join(f"{m} {t[m]['top1']['mean']:.3f}" for m in METHODS), flush=True)
    (out / "topk_table.json").write_text(json.dumps(table, indent=1))
    write_tables(table, out, len(seeds))


def write_tables(table: dict, out: Path, n_seeds: int = 5) -> None:
    def cell(x):
        return f"{x['mean']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"

    md, tex = [], []
    for k_name in ("top1", "top5"):
        md += [f"\n### {k_name} (95 % bootstrap CI over queries; heads: {n_seeds} seeds)\n",
               "| | " + " | ".join(METHODS) + " |", "|---" * (len(METHODS) + 1) + "|"]
        for row, t in table.items():
            md.append(f"| {row} | " + " | ".join(cell(t["methods"][m][k_name]) for m in METHODS) + " |")
        diffs = [f"{a} - {b}" for a, b in DIFFS]
        md += [f"\n#### {k_name}: paired differences\n", "| | " + " | ".join(diffs) + " |",
               "|---" * (len(diffs) + 1) + "|"]
        for row, t in table.items():
            md.append(f"| {row} | " + " | ".join(cell(t["diffs"][d][k_name]) for d in diffs) + " |")
        tex += [f"% {k_name}", r"\begin{tabular}{ll" + "c" * len(METHODS) + "}", r"\toprule",
                "Dataset & Backbone & " + " & ".join(m.replace(" x ", r" $\odot$ ").replace("S_loc", r"$S_{loc}$")
                                                     .replace("S_im", r"$S_{im}$") for m in METHODS) + r" \\",
                r"\midrule"]
        for row, t in table.items():
            d, bb = row.split()
            tex.append(f"{d} & {bb} & " + " & ".join(
                f"{t['methods'][m][k_name]['mean']:.3f} {{\\scriptsize [{t['methods'][m][k_name]['ci'][0]:.2f}, "
                f"{t['methods'][m][k_name]['ci'][1]:.2f}]}}" for m in METHODS) + r" \\")
        tex += [r"\bottomrule", r"\end{tabular}", ""]
    (out / "topk_table.md").write_text("\n".join(md) + "\n")
    (out / "topk_table.tex").write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
