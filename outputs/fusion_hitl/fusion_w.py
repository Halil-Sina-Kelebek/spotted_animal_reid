"""Weight w of the additive fusion (1 - w) * S + w * S_loc for the annotation runs with the weighted-sum fused baseline
(reviewer 2: "weighted fusion of pretrained visual similarities"; approved 2026-12-14).

w is chosen for each held-out dataset on the other two: the w on the grid 0, 0.1, ..., 1 with the best mean top-k AUC
(top-k accuracy averaged over k = 1..20, the criterion of the head hyperparameter search, outputs/head_tuning/grid.py)
of the raw backbone similarity fused with S_loc over the other two datasets (results of
outputs/revision_cheap/fusion_s.py). No labels of the held-out dataset are used. The backbone row does not depend on
the heads, so the default and LODO results give the same w (checked below). Until 2026-12-14 w was chosen by top-1
(MegaDescriptor 0.8 / 0.7 / 0.8, MiewID 0.1 / 0.2 / 0.2); switched to the top-k AUC for consistency with the heads.

    outputs/fig4_revision/run_in_docker.sh outputs/fusion_hitl/fusion_w.py

Writes outputs/fusion_hitl/fusion_w.json {dataset: {backbone: w}}, read by run_eps.py --variant backbone_sloc_add and
select_eps.py.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "revision_cheap" / "results"
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BACKBONES = ["megad", "miewid", "dinov2"]
W_GRID = [round(w, 1) for w in np.linspace(0, 1, 11)]


def auc(runs) -> float:
    """top-k AUC: the top-k curve (k = 1..20) averaged over k, then over seeds."""
    return float(np.mean([np.mean(c) for c in runs]))


def lodo_w(results_dir: Path, bb: str) -> dict:
    res = {d: json.loads((results_dir / f"{d}_{bb}.json").read_text())["additive"]["backbone"] for d in DATASETS}
    out = {}
    for d in DATASETS:
        others = [o for o in DATASETS if o != d]
        out[d] = max(W_GRID, key=lambda w: np.mean([auc(res[o][str(w)]) for o in others]))
    return out


def main():
    w = {d: {} for d in DATASETS}
    for bb in BACKBONES:
        chosen = lodo_w(RES / "fusion_s_lodo", bb)
        if (RES / "fusion_s" / f"LeopardID102_{bb}.json").exists():
            assert chosen == lodo_w(RES / "fusion_s", bb), f"{bb}: default and LODO results give different w"
        for d in DATASETS:
            w[d][bb] = chosen[d]
    (HERE / "fusion_w.json").write_text(json.dumps(w, indent=1))
    print(json.dumps(w, indent=1))


if __name__ == "__main__":
    main()
