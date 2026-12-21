"""Shared code for the two pre-trained heads of the paper and the top-k evaluation.

Heads (residual rank-32 head, Adam, 300 full-batch epochs; names as used by the experiment scripts):
  R0   Spotted_cam: P+ = all same-camera pairs, P- = S_loc == 0, weighted MSE
       (spotted.head.train_location_head)
  D2k  Spotted_enc: P+ = same camera and at most 1 h apart (one encounter),
       P- = implausible look-alikes: S_loc < 1e-3 and in either image's top-10 by raw backbone cosine.
       Ranking loss + keep-close-to-backbone regulariser (lambda_keep = 10), train_head_rank.

evaluate() gives the paper's top-k curve (every other image in the gallery, k = 1..20). Ground truth is used
only for scoring. Imported by the experiment scripts (head_tuning, eps_ablation, eps_selection, fig4_revision,
revision_cheap); not run on its own.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from spotted.data import Dataset
from spotted.head import ResidualHead, train_location_head
from spotted.pipeline import load_inputs

MAX_K = 20
BURST_S = 3600  # same camera within 1 h = one encounter
INFEASIBLE = 1e-3  # S_loc below this counts as implausible
NEAR_K = 10  # "look-alike": in either image's top-10 by raw backbone cosine


@dataclass
class Context:
    dataset: str
    features: torch.Tensor
    gt: torch.Tensor  # bool, diagonal False
    s_backbone: torch.Tensor  # clipped cosine (as the paper)
    s_loc: torch.Tensor
    same_cam: np.ndarray  # off-diagonal
    secs: np.ndarray
    burst: np.ndarray
    infeasible: np.ndarray
    near: np.ndarray


def top_k_mask(sim: np.ndarray, k: int) -> np.ndarray:
    s = sim.astype(np.float64, copy=True)
    np.fill_diagonal(s, -np.inf)
    nn = np.argpartition(-s, k, axis=1)[:, :k]
    m = np.zeros(s.shape, dtype=bool)
    m[np.repeat(np.arange(len(s)), k), nn.ravel()] = True
    return m


def build_context(cfg, dataset: str, backbone: str) -> Context:
    inp = load_inputs(cfg, dataset, backbone)
    ds: Dataset = inp.dataset
    n = len(ds)
    off = ~np.eye(n, dtype=bool)
    cam = np.array(ds.cameras)
    same_cam = (cam[:, None] == cam[None, :]) & off
    secs = np.abs(ds.timestamps[:, None] - ds.timestamps[None, :]) * 86400
    s_loc = inp.s_loc.numpy()
    near_one = top_k_mask(inp.s_backbone.numpy(), NEAR_K)
    return Context(
        dataset=dataset, features=inp.features, gt=torch.from_numpy(inp.gt.astype(bool) & off),
        s_backbone=inp.s_backbone, s_loc=inp.s_loc,
        same_cam=same_cam, secs=secs, burst=same_cam & (secs <= BURST_S),
        infeasible=(s_loc < INFEASIBLE) & off, near=near_one | near_one.T,
    )


def evaluate(scores: torch.Tensor, ctx: Context) -> dict:
    """Top-k curve, k = 1..MAX_K: share of queries with a true match among their k highest-scoring images."""
    s = scores.double().clone()
    s.fill_diagonal_(-float("inf"))
    hits = ctx.gt.gather(1, s.topk(MAX_K, dim=1).indices)
    return {"curve": [hits[:, :k].any(1).float().mean().item() for k in range(1, MAX_K + 1)]}


def train_head_rank(features: torch.Tensor, pos: np.ndarray, neg: np.ndarray, seed: int, device: str,
                    lambda_keep: float = 1.0, k: int = NEAR_K, margin: float = 0.05, epochs: int = 300,
                    lr: float = 1e-3, rank: int = 32) -> ResidualHead:
    """Same head / optimiser / epochs as the paper; a different loss.

    For anchor i, let r_i be the cosine of i's k-th nearest neighbour under the current head (no
    gradient). Each pseudo-positive (i, j) is pushed above r_i + margin (into i's top-k) and each
    pseudo-negative below r_i - margin (out of it). An L2 term keeps all pairwise cosines close to
    the raw backbone's, so pairs without a pseudo-label are left as the backbone ranks them.
    """
    torch.manual_seed(seed)
    head = ResidualHead(features.shape[1], rank=rank).to(device)
    x = features.float().to(device)
    xb = F.normalize(x, dim=1)
    s_bb = xb @ xb.T
    pos_t, neg_t = torch.from_numpy(pos).to(device), torch.from_numpy(neg).to(device)
    eye = torch.eye(len(x), dtype=torch.bool, device=device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    for _ in range(epochs):
        out = F.normalize(head(x), dim=1)
        sim = out @ out.T
        r = sim.detach().masked_fill(eye, -float("inf")).topk(k, dim=1).values[:, -1:]  # (N, 1)
        loss_pos = F.relu(r + margin - sim)[pos_t].mean()
        loss_neg = F.relu(sim - (r - margin))[neg_t].mean()
        loss_keep = (sim - s_bb).pow(2).masked_fill(eye, 0).mean()
        loss = loss_pos + loss_neg + lambda_keep * loss_keep
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return head.eval()


def head_variants(ctx: Context) -> dict:
    """name -> (positives, negatives, trainer, pair-set description)."""
    return {
        "R0": (None, None, "paper", "Spotted_cam: P+ all same camera, P- S_loc == 0, MSE"),
        "D2k": (ctx.burst, ctx.infeasible & ctx.near, "rank10",
                "Spotted_enc: P+ same camera <= 1 h, P- S_loc < 1e-3 & look-alike, ranking + keep-close (lambda 10)"),
    }


def train_variant(kind: str, ctx: Context, pos, neg, seed: int, device: str) -> ResidualHead:
    if kind == "paper":
        return train_location_head(ctx.features, ctx.s_loc, device=device, seed=seed)
    if kind.startswith("rank"):
        return train_head_rank(ctx.features, pos, neg, seed, device, lambda_keep=float(kind[4:]))
    raise ValueError(kind)
