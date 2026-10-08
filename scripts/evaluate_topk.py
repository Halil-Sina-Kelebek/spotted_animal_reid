"""Top-k identification accuracy of Spotted and the baselines (paper, Fig. 4).

    python scripts/evaluate_topk.py --dataset LeopardID102 --backbone megad
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from spotted.config import load_config
from spotted.features import BACKBONES
from spotted.head import adapted_similarity, train_location_head
from spotted.pipeline import load_inputs
from spotted.similarity import topk_curve

BACKBONE_NAMES = {"megad": "MegaDescriptor", "miewid": "MiewID"}
REPORT_K = (1, 5, 10, 20)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=None, help="dataset config (default: configs/datasets.yaml)")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--backbone", required=True, choices=BACKBONES)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    inputs = load_inputs(cfg, args.dataset, args.backbone)
    gt = torch.from_numpy(inputs.gt)

    head = train_location_head(inputs.features, inputs.s_loc, device=args.device, seed=args.seed)
    s_im = adapted_similarity(head, inputs.features)

    curves = {
        "Spotted": topk_curve(s_im * inputs.s_loc, gt),
        "S_im": topk_curve(s_im, gt),
        "S_loc": topk_curve(inputs.s_loc, gt),
        BACKBONE_NAMES[args.backbone]: topk_curve(inputs.s_backbone, gt),
    }
    hotspotter = cfg.dataset(args.dataset).hotspotter
    if hotspotter is not None and hotspotter.exists():
        hs = np.load(hotspotter)
        scores = torch.from_numpy(np.nan_to_num(hs["score_matrix"], nan=-np.inf))
        curves["HotSpotter"] = topk_curve(scores, torch.from_numpy(hs["gt_matrix"]))

    out_dir = cfg.output_root / "topk"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{args.dataset}_{args.backbone}"
    stem.with_suffix(".json").write_text(json.dumps(curves, indent=2))

    print(f"{args.dataset} / {BACKBONE_NAMES[args.backbone]} ({len(inputs.dataset)} images)")
    print(f"{'':<16}" + "".join(f"top-{k:<5}" for k in REPORT_K))
    for name, accs in curves.items():
        print(f"{name:<16}" + "".join(f"{accs[k - 1]:<10.2f}" for k in REPORT_K))

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, accs in curves.items():
        ax.plot(range(1, len(accs) + 1), accs, label=name, linewidth=2)
    ax.set(xlabel="Top-k", ylabel="Accuracy", ylim=(0, 1), xticks=[1, 5, 10, 15, 20], title=args.dataset)
    ax.grid(True)
    ax.legend(loc="lower right")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    print(f"saved {stem}.json and {stem}.pdf")


if __name__ == "__main__":
    main()
