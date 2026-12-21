"""HotSpotter rows for Supplementary Table S3: top-1 / top-5 with 95 % bootstrap CIs, alone and fused with S_loc.

Same protocol as topk_table.py (per_query_hits, 2000 percentile bootstrap resamples of the queries) and the same
HotSpotter scores and image alignment as fig4_revision/compute_curves.py (images without a HotSpotter row are left
out: 28 of SpottedHyenaID415's images; none of the others). HotSpotter does not depend on the backbone; S_loc and
the ground truth are taken from the MegaDescriptor inputs (identical for every backbone). CPU only, no training.

    docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v "$PWD":/work -w /work \
        ghcr.io/astral-sh/uv:python3.12-bookworm /work/.venv-docker/bin/python outputs/revision_cheap/hotspotter_ci.py
Writes results_hotspotter/hotspotter_topk.json (means, CIs, n_queries) and hotspotter_topk.csv; never overwrites.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "fig4_revision"))
sys.path.insert(0, str(HERE.parent))
from hotspotter_align import hotspotter_index, remap_scores  # noqa: E402
from plot_export import fresh, write_rows  # noqa: E402
from topk_table import N_BOOT, ci, per_query_hits  # noqa: E402

from spotted.config import load_config  # noqa: E402
from spotted.pipeline import load_inputs  # noqa: E402

OUT = HERE / "results_hotspotter"


def main():
    cfg = load_config()
    rng = np.random.default_rng(0)
    table, rows = {}, []
    for dataset in cfg.datasets:
        hs = np.load(cfg.dataset(dataset).hotspotter)
        inputs = load_inputs(cfg, dataset, "megad")
        idx = hotspotter_index(inputs.dataset, hs["gt_matrix"])
        ok = idx >= 0
        scores = remap_scores(hs["score_matrix"], idx)
        finite = np.isfinite(scores)
        fused = np.where(finite, scores * inputs.s_loc.numpy(), -np.inf)
        sub = np.ix_(ok, ok)
        gt = torch.from_numpy(inputs.gt[sub])
        hits = {"HotSpotter": per_query_hits(torch.from_numpy(scores[sub]), gt),
                "HotSpotter x S_loc": per_query_hits(torch.from_numpy(fused[sub]), gt)}
        n = int(ok.sum())
        boot = rng.integers(0, n, size=(N_BOOT, n))
        table[dataset] = {"n_queries": n, "n_images": int(len(ok)), "methods": {}}
        for m, h in hits.items():
            for k_name, k in (("top1", 0), ("top5", 4)):
                res = {"mean": float(h[:, k].mean()), "ci": ci(h[:, k][boot].mean(1))}
                table[dataset]["methods"].setdefault(m, {})[k_name] = res
                rows.append({"dataset": dataset, "method": m, "k": k_name, "mean": res["mean"],
                             "ci_low": res["ci"][0], "ci_high": res["ci"][1], "n_queries": n, "n_images": len(ok)})
        print(dataset, n, {m: {k: round(100 * v["mean"], 1) for k, v in x.items()}
                           for m, x in table[dataset]["methods"].items()})
    fresh(OUT / "hotspotter_topk.json").write_text(json.dumps(table, indent=1))
    write_rows(OUT / "hotspotter_topk.csv", rows)


if __name__ == "__main__":
    main()
