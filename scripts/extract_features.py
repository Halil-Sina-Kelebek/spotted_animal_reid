"""Extract frozen backbone features for a dataset.

    python scripts/extract_features.py --dataset LeopardID102 --backbone megad
"""

import argparse

from spotted.config import load_config
from spotted.data import load_dataset
from spotted.features import BACKBONES, extract_features, save_features


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=None, help="dataset config (default: configs/datasets.yaml)")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--backbone", required=True, choices=BACKBONES)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    # Every labelled image, multi-animal crops included: load_features picks the subset load_inputs uses.
    dataset = load_dataset(cfg.dataset(args.dataset).images)
    print(f"{args.dataset}: {len(dataset)} images of {len(dataset.identities)} individuals")
    features = extract_features(dataset, args.backbone, device=args.device, batch_size=args.batch_size)
    path = cfg.features_path(args.dataset, args.backbone)
    save_features(path, dataset, features)
    print(f"saved {features.shape} to {path}")


if __name__ == "__main__":
    main()
