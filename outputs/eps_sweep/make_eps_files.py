"""DBSCAN eps sweep on the paper's current setup (filtered data, hyperparameters selected on the other two
datasets, full query budget): eps = factor x the eps of the paper's own runs, factors 0.5, 0.75, 1.25, 1.5.

The base eps (factor 1) is read from the existing x1 runs, so the sweep is centred on exactly what the paper uses:
  spotted_lodo   (Spotted_cam)         cap rule, outputs/lodo_hitl/runs (or full_hitl_filtered *_spotted_tuned when
                                       the selected hyperparameters equal the pooled ones, see lodo_hitl/pipeline.sh)
  d2k_lodo       (Spotted_enc)         submitted eps, outputs/lodo_hitl/runs_paper_eps
  baseline       (image-only backbone) cap rule, outputs/full_hitl_filtered/runs
  backbone_sloc  (backbone x S_loc)    cap rule, outputs/full_hitl_filtered/runs
Writes eps/x<factor>.json ({dataset: {backbone: {variant: eps}}}, the format of run_eps.py --eps-file) and
refs.csv (the x1 reference runs per setting and seed). Stdlib only.
"""
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATASETS = ("SpottedHyenaID415", "LeopardID102", "SpottedHyenaID109")
BACKBONES = ("megad", "miewid")
VARIANTS = ("spotted_lodo", "d2k_lodo", "baseline", "backbone_sloc")
FACTORS = (0.5, 0.75, 1.25, 1.5)


def ref_path(ds, bb, var, seed):
    o = ROOT / "outputs"
    if var == "spotted_lodo":
        p = o / f"lodo_hitl/runs/{ds}_{bb}_spotted_lodo_rule_s{seed}.json"
        return p if p.exists() else o / f"full_hitl_filtered/runs/{ds}_{bb}_spotted_tuned_rule_s{seed}.json"
    if var == "d2k_lodo":
        return o / f"lodo_hitl/runs_paper_eps/{ds}_{bb}_d2k_lodo_f1.000_s{seed}.json"
    return o / f"full_hitl_filtered/runs/{ds}_{bb}_{var}_rule_s{seed}.json"


base, refs = {}, []
for ds in DATASETS:
    for bb in BACKBONES:
        for var in VARIANTS:
            eps = set()
            for seed in (0, 1, 2):
                p = ref_path(ds, bb, var, seed)
                d = json.loads(p.read_text())
                assert d["dataset"] == ds and d["backbone"] == bb, p
                eps.add(round(float(d["eps"]), 4))
                refs.append({"dataset": ds, "backbone": bb, "variant": var, "seed": seed, "eps": d["eps"],
                             "total_matches": d["total_matches"], "path": str(p.relative_to(ROOT))})
            assert len(eps) == 1, (ds, bb, var, eps)
            base.setdefault(ds, {}).setdefault(bb, {})[var] = eps.pop()

(OUT / "eps").mkdir(exist_ok=True)
(OUT / "eps" / "x1.00_base.json").write_text(json.dumps(base, indent=1))
for f in FACTORS:
    e = {ds: {bb: {v: round(f * x, 4) for v, x in vs.items()} for bb, vs in bbs.items()} for ds, bbs in base.items()}
    assert all(0 < x < 1 for bbs in e.values() for vs in bbs.values() for x in vs.values())
    (OUT / "eps" / f"x{f:.2f}.json").write_text(json.dumps(e, indent=1))
with open(OUT / "refs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(refs[0]))
    w.writeheader(); w.writerows(refs)
print(json.dumps(base, indent=1))
