"""Top-k curves of the baselines in Fig. 3 (the Spotted curves come from head_tuning/lodo_curves.py).

For every dataset x backbone:
  S_loc                the spatio-temporal feasibility score alone
  <backbone>           raw backbone cosine similarity
  <backbone> x S_loc   raw backbone cosine similarity fused with S_loc in the same way as Spotted
  HotSpotter           precomputed HotSpotter scores, remapped to the dataset's images
  HotSpotter x S_loc   the same, fused with S_loc

HotSpotter was run on slightly different image sets (see hotspotter_align.py); its curves
are computed on the images that have a HotSpotter row (all of them except 8 of the 1,816 in
SpottedHyenaID415).

    outputs/fig4_revision/run_in_docker.sh outputs/fig4_revision/compute_curves.py [--out DIR] [--backbones ...]
Writes <out>/<dataset>_<backbone>.json (default results_filtered/), read by plot_topk_lodo.py.
Multi-animal crops follow configs/datasets.yaml (left out, as everywhere in the paper).
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from hotspotter_align import hotspotter_index, remap_scores  # noqa: E402

from spotted.config import load_config  # noqa: E402
from spotted.pipeline import load_inputs  # noqa: E402
from spotted.similarity import topk_curve  # noqa: E402

BACKBONE_NAMES = {"megad": "MegaDescriptor", "miewid": "MiewID", "dinov2": "DINOv2"}
OUT = Path(__file__).parent / "results_filtered"


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=OUT, help="default: results_filtered/")
    parser.add_argument("--backbones", default="megad,miewid,dinov2")
    args = parser.parse_args()
    out = args.out
    cfg = load_config()
    out.mkdir(parents=True, exist_ok=True)
    for dataset in cfg.datasets:
        dc = cfg.dataset(dataset)
        hs = np.load(dc.hotspotter)
        for backbone in args.backbones.split(","):
            inputs = load_inputs(cfg, dataset, backbone)
            gt = torch.from_numpy(inputs.gt)
            s_loc = inputs.s_loc

            bb = BACKBONE_NAMES[backbone]
            curves = {
                "S_loc": topk_curve(s_loc, gt),
                bb: topk_curve(inputs.s_backbone, gt),
                f"{bb} x S_loc": topk_curve(inputs.s_backbone * s_loc, gt),
            }

            # HotSpotter, remapped to the dataset's image order (hotspotter_align.py).
            idx = hotspotter_index(inputs.dataset, hs["gt_matrix"])
            ok = idx >= 0
            hs_scores = remap_scores(hs["score_matrix"], idx)
            finite = np.isfinite(hs_scores)
            assert (hs_scores[finite] >= 0).all(), "negative HotSpotter scores: product with S_loc would invert them"
            hs_fused = np.where(finite, hs_scores * s_loc.numpy(), -np.inf)
            sub = np.ix_(ok, ok)
            gt_sub = torch.from_numpy(inputs.gt[sub])
            curves["HotSpotter"] = topk_curve(torch.from_numpy(hs_scores[sub]), gt_sub)
            curves["HotSpotter x S_loc"] = topk_curve(torch.from_numpy(hs_fused[sub]), gt_sub)

            meta = {
                "dataset": dataset,
                "backbone": backbone,
                "n_images": int(len(ok)),
                "n_images_hotspotter": int(ok.sum()),
                "drop_multi_animal_crops": cfg.drop_multi_animal_crops,
            }
            (out / f"{dataset}_{backbone}.json").write_text(json.dumps({"meta": meta, "curves": curves}, indent=2))

            print(f"\n{dataset} / {bb}: {meta['n_images']} images, HotSpotter on {meta['n_images_hotspotter']}")
            print(f"  {'':<30}" + "".join(f"top-{k:<5}" for k in (1, 5, 10, 20)))
            for name, accs in curves.items():
                print(f"  {name:<30}" + "".join(f"{accs[k - 1]:<10.3f}" for k in (1, 5, 10, 20)))


if __name__ == "__main__":
    main()
