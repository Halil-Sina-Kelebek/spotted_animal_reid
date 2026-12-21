"""Top-k curves of the two heads with the hyperparameters chosen on the other two datasets (selected.json
lodo_seed0[dataset].chosen_on_others, picked on stage 1, seed 0, of the other two datasets), for the top-k figure.

Each head is trained as in heads.train_spotted / heads.train_d2k with 5 seeds (a query's value is its hit rate over the
seeds), its S_im fused with the paper's S_loc, paper protocol (every other image is the gallery, the query excluded),
multi-animal crops left out. backbone x S_loc is stored alongside for reference.

    GPU=2 outputs/fig4_revision/run_in_docker.sh outputs/head_tuning/lodo_curves.py
Writes results/lodo_curves/<dataset>_<backbone>_<head>.npz (held_out, backbone_sloc: per-query hit rates, k = 1..20),
read by fig4_revision/plot_topk_lodo.py.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "revision_cheap"))
from heads import SELECTED, train_d2k, train_spotted  # noqa: E402
from topk_table import per_query_hits  # noqa: E402

from disagreement_ablation import build_context  # noqa: E402  (path added by heads)
from spotted.config import load_config  # noqa: E402
from spotted.head import adapted_similarity  # noqa: E402

OUT = HERE / "results" / "lodo_curves"
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BACKBONES = ["megad", "miewid", "dinov2"]
HEADS = ["spotted", "d2k"]  # Spotted_cam, Spotted_enc
SEEDS = [0, 1, 2, 3, 4]


def compute(device: str) -> None:
    cfg = load_config()
    assert cfg.drop_multi_animal_crops
    sel = json.loads(SELECTED.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        for bb in BACKBONES:
            paths = {h: OUT / f"{ds}_{bb}_{h}.npz" for h in HEADS}
            if all(p.exists() for p in paths.values()):
                continue
            ctx = build_context(cfg, ds, bb)
            ref = per_query_hits(ctx.s_backbone * ctx.s_loc, ctx.gt).astype(float)
            for head, path in paths.items():
                if path.exists():
                    continue
                hp = sel[bb][head]["lodo_seed0"][ds]["chosen_on_others"]
                runs = []
                for seed in SEEDS:
                    model = (train_spotted(ctx.features, ctx.s_loc, seed, device, hp) if head == "spotted"
                             else train_d2k(ctx, seed, device, hp))
                    runs.append(per_query_hits(adapted_similarity(model, ctx.features) * ctx.s_loc, ctx.gt))
                held_out = np.mean(runs, axis=0)
                np.savez_compressed(path, backbone_sloc=ref, held_out=held_out, settings=json.dumps({"held_out": hp}))
                print(f"{ds} {bb} {head}: top-1 {held_out[:, 0].mean():.3f}, top-k AUC {held_out.mean():.3f} "
                      f"(backbone x S_loc {ref[:, 0].mean():.3f}, {ref.mean():.3f})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cuda")
    compute(parser.parse_args().device)


if __name__ == "__main__":
    main()
