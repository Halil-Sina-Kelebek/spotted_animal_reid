"""Simulate human-in-the-loop annotation (paper, Figs. 6 and 7).

    python scripts/run_annotation.py --dataset LeopardID102 --backbone megad --sampler confspal
    python scripts/run_annotation.py --dataset LeopardID102 --backbone megad --sampler greedy --baseline

Without --baseline the scores are Spotted's (location head + S_loc); with it, the raw
backbone similarities are used, as for the MegaDescriptor / MiewID rows in the paper.
"""

import argparse
import json

from spotted.annotation import greedy_annotation
from spotted.config import load_config
from spotted.features import BACKBONES
from spotted.head import adapted_similarity, train_location_head
from spotted.pipeline import load_inputs
from spotted.spal import SpalSettings, run_spal

SAMPLERS = ("greedy", "spal", "confspal")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=None, help="dataset config (default: configs/datasets.yaml)")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--backbone", required=True, choices=BACKBONES)
    parser.add_argument("--sampler", required=True, choices=SAMPLERS)
    parser.add_argument("--baseline", action="store_true", help="use raw backbone similarities, no location information")
    parser.add_argument("--max-queries", type=int, default=None, help="default: the dataset's max_queries in the config")
    parser.add_argument("--eps", type=float, default=None, help="constrained DBSCAN radius (default: from the config)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    dc = cfg.dataset(args.dataset)
    max_queries = args.max_queries or dc.max_queries
    inputs = load_inputs(cfg, args.dataset, args.backbone)
    variant = "baseline" if args.baseline else "spotted"

    if not args.baseline:
        head = train_location_head(inputs.features, inputs.s_loc, clip_negatives=True,
                                   device=args.device, seed=args.seed)

    spal_queries = None
    if args.sampler == "greedy":
        scores = inputs.s_backbone if args.baseline else adapted_similarity(head, inputs.features) * inputs.s_loc
        curves, _ = greedy_annotation(scores.numpy(), inputs.gt, max_queries)
    else:
        if args.baseline:
            spal_inputs, s_loc = inputs.features, None
        else:
            spal_inputs, s_loc = head(inputs.features.float().to(args.device)).detach(), inputs.s_loc
        settings = SpalSettings(eps=args.eps or dc.dbscan_eps[args.backbone][variant], seed=args.seed)
        out_name = f"{args.dataset}_{args.backbone}_{args.sampler}_{variant}"
        curves, spal_queries = run_spal(spal_inputs, inputs.gt, s_loc, max_queries, settings,
                                        confidence_stage=args.sampler == "confspal", device=args.device,
                                        checkpoint=cfg.output_root / "checkpoints" / f"{out_name}.pt")

    out_dir = cfg.output_root / "annotation"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.dataset}_{args.backbone}_{args.sampler}_{variant}.json"
    total = int((inputs.gt.sum() - len(inputs.gt)) // 2)
    path.write_text(json.dumps({
        "n_queries": curves.n_queries,
        "matches_found": curves.matches_found,
        "unlabelled_pairs": curves.unlabelled_pairs,
        "spal_queries": spal_queries,
        "total_matches": total,
    }))
    print(f"{curves.matches_found[-1]}/{total} matches after {curves.n_queries[-1]} queries; saved {path}")


if __name__ == "__main__":
    main()
