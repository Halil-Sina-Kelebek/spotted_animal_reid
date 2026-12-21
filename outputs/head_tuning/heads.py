"""The two pre-training heads with explicit hyperparameters, and the per-backbone settings chosen by grid.py.

Heads, pseudo-label pairs and losses are those used so far; only hyperparameters are passed in:
  spotted  spotted.head.train_location_head with clipped negatives (as in the annotation runs):
           P+ = S_loc == 1 (every same-camera pair), P- = S_loc == 0, weighted MSE
  d2k      outputs/pretrain_ablation/disagreement_ablation.train_head_rank on the D2k pairs:
           P+ = same camera <= 1 h, P- = S_loc < 1e-3 and look-alike (top-10 raw backbone), ranking loss
           around the k-th neighbour + keep-close-to-backbone L2
DEFAULTS are the settings of every result so far.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pretrain_ablation"))
from disagreement_ablation import build_context, head_variants, train_head_rank  # noqa: E402

from spotted.head import train_location_head  # noqa: E402

SELECTED = HERE / "selected.json"
DEFAULTS = {
    "spotted": {"lr": 1e-3, "epochs": 300, "rank": 32, "lambda_pos": 1.0, "lambda_neg": 2.0, "positive_target": 0.7},
    "d2k": {"lr": 1e-3, "epochs": 300, "rank": 32, "lambda_keep": 10.0, "margin": 0.05, "k": 10},
}


def train_spotted(features, s_loc, seed: int, device: str, hp: dict):
    return train_location_head(features, s_loc, clip_negatives=True, device=device, seed=seed, progress=False, **hp)


def train_d2k(ctx, seed: int, device: str, hp: dict):
    pos, neg, _, _ = head_variants(ctx)["D2k"]
    return train_head_rank(ctx.features, pos, neg, seed, device, **hp)


def selected(backbone: str, head: str, path: Path = SELECTED) -> dict:
    """Pooled choice: best mean over all three datasets (it sees the labels of the dataset it is then used on)."""
    return json.loads(Path(path).read_text())[backbone][head]["hparams"]


def selected_lodo(backbone: str, head: str, dataset: str, path: Path = SELECTED) -> dict:
    """Leave-one-dataset-out choice for `dataset`: chosen on the other two datasets only (grid.py --select,
    seed-0 grid results), so no label of `dataset` is used."""
    return json.loads(Path(path).read_text())[backbone][head]["lodo_seed0"][dataset]["chosen_on_others"]


def train_tuned(variant: str, cfg, inp, dataset: str, backbone: str, seed: int, device: str, path: Path = SELECTED):
    """(head, hyperparameters) for the variants of run_eps.py and select_eps.py: spotted_tuned / d2k_tuned (pooled
    choice) and spotted_lodo / d2k_lodo (leave-one-dataset-out choice for `dataset`)."""
    if variant.endswith("_lodo"):
        name = variant.removesuffix("_lodo")
        hp = selected_lodo(backbone, name, dataset, path)
    else:
        name = variant.removesuffix("_tuned")
        hp = selected(backbone, name, path)
    if name == "spotted":
        return train_spotted(inp.features, inp.s_loc, seed, device, hp), hp
    return train_d2k(build_context(cfg, dataset, backbone), seed, device, hp), hp
