"""Crop, mask and colour-equalise a dataset with GroundingDINO + SAM2.

    python scripts/preprocess.py --src raw/SpottedHyenaID415 --dst preprocessed/Preprocessed_masked_SpottedHyenaID415 \\
        --reference assets/ref_img.jpg --dino-config GroundingDINO_SwinT_OGC.py --dino-checkpoint groundingdino_swint_ogc.pth

``--src`` must already use one folder per individual and the standard
``<camera>_<yyyymmdd>_<hhmmss>_...`` filenames.
"""

import argparse
from pathlib import Path

from spotted.preprocess import GroundedSam, preprocess_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=None, help="reference image for histogram matching")
    parser.add_argument("--target", default="hyena", help="GroundingDINO prompt, as in 'all <target>s'")
    parser.add_argument("--dino-config", type=Path, required=True)
    parser.add_argument("--dino-checkpoint", type=Path, required=True)
    args = parser.parse_args()

    model = GroundedSam(args.dino_config, args.dino_checkpoint, target=args.target)
    preprocess_dataset(args.src, args.dst, model, reference=args.reference)


if __name__ == "__main__":
    main()
