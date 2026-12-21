"""Pseudo-label sets of the Spotted head (reviewer 2: exact S_loc = 1 / S_loc = 0 conditions).

S_loc = exp(-s * dx~ / dt~) with min-max normalised camera distance dx~ and time gap dt~ (spotted/location.py),
stored as float32 (spotted/pipeline.py). The head is trained on P+ = {S_loc == 1} and P- = {S_loc == 0}
(spotted/head.py location_loss). For each dataset:
  * |P+|, |P-| and the pairs in neither set;
  * which pairs those are: P+ is exactly the pairs at the same camera (dx = 0); P- are pairs at different cameras
    whose normalised speed ratio makes exp(-s * ratio) underflow to 0 in float32, plus different-camera pairs
    with an identical timestamp (dt = 0, ratio = inf);
  * the reference speed v0 = (dx_max - dx_min) / (dt_max - dt_min) / s, so that S_loc = exp(-v / v0) up to the
    min offsets (both minima are 0 here), and the physical speed above which a pair is in P-;
  * purity against the true identities: share of P+ pairs that are the same animal, share of P- pairs that are
    different animals, share of all true matches that fall in P+ / P-.

    outputs/fig4_revision/run_in_docker.sh outputs/revision_cheap/pseudo_label_stats.py
Writes results/pseudo_label_stats.md.
"""

import argparse
from pathlib import Path

import numpy as np

from spotted.config import load_config
from spotted.location import camera_distances, load_camera_positions
from spotted.pipeline import load_inputs

OUT = Path(__file__).resolve().parent / "results" / "pseudo_label_stats.md"
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    cfg = load_config()
    rows = []
    for ds in args.datasets:
        inp = load_inputs(cfg, ds, "megad")
        d = inp.dataset
        n = len(d)
        off = ~np.eye(n, dtype=bool)
        iu = np.triu_indices(n, 1)
        dist = camera_distances(d.cameras, load_camera_positions(cfg.dataset(ds).locations))
        dt_days = np.abs(d.timestamps[:, None] - d.timestamps[None, :])
        s_loc = inp.s_loc.numpy()
        gt = np.asarray(inp.gt).astype(bool) & off
        cam = np.array(d.cameras)
        same_cam = cam[:, None] == cam[None, :]
        pos, neg = (s_loc == 1)[iu], (s_loc == 0)[iu]
        g, sc, dx, dt = gt[iu], same_cam[iu], dist[iu], dt_days[iu]
        dx_rng = dist[off].max() - dist[off].min()
        dt_rng = dt_days[off].max() - dt_days[off].min()
        v0 = dx_rng / dt_rng  # km/day at s = 1
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (dx / dx_rng) / (dt / dt_rng)
        neg_finite = neg & np.isfinite(ratio)
        thr = ratio[neg_finite].min() if neg_finite.any() else float("nan")
        below = ratio[~neg & ~sc & np.isfinite(ratio)]
        # D2k pseudo-labels: P+ same camera within 1 h (one encounter); P- implausible (S_loc < 1e-3) and look-alike
        # (in either image's top-10 by raw backbone cosine), outputs/pretrain_ablation/disagreement_ablation.py
        enc = sc & (dt * 86400 <= 3600)
        sb = inp.s_backbone.numpy().copy()
        np.fill_diagonal(sb, -np.inf)
        near = np.zeros((n, n), dtype=bool)
        np.put_along_axis(near, np.argsort(-sb, axis=1)[:, :10], True, axis=1)
        near = (near | near.T)[iu]
        hard = (s_loc < 1e-3)[iu] & ~sc & near
        rows.append({
            "dataset": ds, "images": n, "pairs": len(g), "true matches": int(g.sum()),
            "dx min / max (km)": f"{dist[off].min():.2f} / {dist[off].max():.1f}",
            "dt min / max (days)": f"{dt_days[off].min():.4f} / {dt_days[off].max():.1f}",
            "v0 at s = 1 (km/day)": f"{v0:.2f}",
            "P+ pairs": int(pos.sum()), "P+ = same camera": bool((pos == sc).all()),
            "P+ same animal": f"{g[pos].mean():.1%}", "true matches in P+": f"{g[pos].sum() / g.sum():.1%}",
            "same camera, identical timestamp": int((sc & (dt == 0)).sum()),
            "P- pairs": int(neg.sum()), "P- with identical timestamp": int((neg & (dt == 0)).sum()),
            "P- different animals": f"{1 - g[neg].mean():.2%}" if neg.any() else "-",
            "true matches in P-": int(g[neg].sum()),
            "P- threshold: normalised ratio": f"{thr:.1f} (largest outside P-: {below.max():.1f})" if below.size else f"{thr:.1f}",
            "P- threshold: speed (km/h)": f"{thr * v0 / 24:.0f}",
            "neither set": int((~pos & ~neg).sum()),
            "D2k P+ (same encounter) pairs": int(enc.sum()), "D2k P+ same animal": f"{g[enc].mean():.1%}",
            "true matches in D2k P+": f"{g[enc].sum() / g.sum():.1%}",
            "D2k P- (implausible look-alikes) pairs": int(hard.sum()),
            "D2k P- different animals": f"{1 - g[hard].mean():.2%}", "true matches in D2k P-": int(g[hard].sum()),
            "median S_loc of the rest": f"{np.median(s_loc[iu][~pos & ~neg]):.3f}",
        })
        print(rows[-1], flush=True)
    keys = list(rows[0])[1:]
    md = ["# Pseudo-label sets of the Spotted head\n",
          "Pairs of distinct images (i < j), multi-animal crops left out, S_loc stored as float32 as in training. "
          "v0 = (largest - smallest camera distance) / (largest - smallest time gap); with s = 1, "
          "S_loc = exp(-v / v0) for the physical minimum speed v (both minima are 0).\n",
          "| | " + " | ".join(r["dataset"] for r in rows) + " |", "|---|" + "---|" * len(rows)]
    for k in keys:
        md.append(f"| {k} | " + " | ".join(str(r[k]) for r in rows) + " |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
