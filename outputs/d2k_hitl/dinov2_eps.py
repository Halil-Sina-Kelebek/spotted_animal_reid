"""Reference DBSCAN eps for DINOv2 (no configured value): the eps giving the same neighbourhood density (share of
image pairs within eps) as MiewID at its configured eps, for both references:
  spotted:  Backbone x S_loc distances, MiewID's configured Spotted eps   (used by spotted / backbone_sloc / d2k)
  baseline: raw backbone distances,     MiewID's configured baseline eps  (used by baseline)
The values are copied into outputs/eps_ablation/run_eps.py (DINOV2_EPS)."""
import numpy as np
from spotted.config import load_config
from spotted.pipeline import load_inputs

cfg = load_config()
for reference, use_sloc in (("spotted", True), ("baseline", False)):
    for name in cfg.datasets:
        d = {}
        for bb in ("miewid", "dinov2"):
            inp = load_inputs(cfg, name, bb)
            s = (inp.s_backbone * inp.s_loc if use_sloc else inp.s_backbone).numpy()
            off = ~np.eye(len(s), dtype=bool)
            d[bb] = (1 - np.clip(s, 0, 1))[off]
        eps_mi = cfg.dataset(name).dbscan_eps["miewid"][reference]
        q = (d["miewid"] < eps_mi).mean()
        eps_di = float(np.quantile(d["dinov2"], q))
        print(f"{reference:<9}{name}: MiewID eps {eps_mi} -> {q:.4%} of pairs within eps -> DINOv2 eps {eps_di:.4f}")
