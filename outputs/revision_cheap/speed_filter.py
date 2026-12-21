"""Hard speed-threshold filtering vs the soft spatio-temporal score (reviewer 2: "simple spatial filtering",
"calibrated speed thresholds").

For each dataset and backbone (top-k protocol of the paper: every other image is the gallery, the query is
excluded, multi-animal crops left out):
  backbone                  raw cosine similarity
  backbone x [v <= v_max]   pairs whose minimum straight-line speed exceeds v_max (km/h) are set to 0
                            (different cameras with an identical timestamp count as infinite speed)
  backbone x S_loc          the paper's soft score (s = 1)
v_max in km/h; the minimum speed is camera distance / time gap.

    outputs/fig4_revision/run_in_docker.sh outputs/revision_cheap/speed_filter.py
Writes results/speed_filter.md.
"""

from pathlib import Path

import numpy as np
import torch

from spotted.config import load_config
from spotted.location import camera_distances, load_camera_positions
from spotted.pipeline import load_inputs
from spotted.similarity import topk_accuracy

OUT = Path(__file__).resolve().parent / "results" / "speed_filter.md"
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BACKBONES = {"megad": "MegaDescriptor", "miewid": "MiewID", "dinov2": "DINOv2"}
V_MAX = [0.25, 0.5, 1, 2, 5, 10]


def main():
    cfg = load_config()
    md = ["# Hard speed threshold vs soft S_loc\n",
          "Top-1 / top-5 (paper protocol, multi-animal crops left out). Speed = camera distance / time gap; pairs "
          "above v_max (km/h) are set to 0.\n",
          "| dataset | backbone | backbone | " + " | ".join(f"v <= {v:g} km/h" for v in V_MAX) + " | backbone x S_loc |",
          "|---|---|---|" + "---|" * (len(V_MAX) + 1)]
    for ds in DATASETS:
        for bb, name in BACKBONES.items():
            inp = load_inputs(cfg, ds, bb)
            d = inp.dataset
            dist = camera_distances(d.cameras, load_camera_positions(cfg.dataset(ds).locations))
            hours = np.abs(d.timestamps[:, None] - d.timestamps[None, :]) * 24
            with np.errstate(divide="ignore", invalid="ignore"):
                speed = np.where(dist == 0, 0.0, dist / hours)  # dist > 0 and hours == 0 -> inf
            gt = torch.from_numpy(np.asarray(inp.gt))
            sb = inp.s_backbone

            def cell(scores):
                return f"{topk_accuracy(scores, gt, 1):.3f} / {topk_accuracy(scores, gt, 5):.3f}"

            cells = [cell(sb)]
            for v in V_MAX:
                cells.append(cell(sb * torch.from_numpy(speed <= v).float()))
            cells.append(cell(sb * inp.s_loc))
            md.append(f"| {ds} | {name} | " + " | ".join(cells) + " |")
            print(md[-1], flush=True)
    OUT.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
