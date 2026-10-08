"""Pairwise similarities and top-k identification accuracy."""

import torch
import torch.nn.functional as F


def cosine_similarity(features: torch.Tensor) -> torch.Tensor:
    """(N, N) cosine similarity with negative values clipped to 0."""
    x = F.normalize(features.float(), dim=1)
    return (x @ x.T).clamp(min=0)


def topk_accuracy(scores: torch.Tensor, gt: torch.Tensor, k: int) -> float:
    """Fraction of query images with at least one true match among their k highest-scoring pairs.

    Self-pairs are excluded. Images whose individual was only seen once can never be
    correct and still count towards the total.
    """
    scores = scores.clone().double()
    scores.fill_diagonal_(-float("inf"))
    gt = gt.clone().bool()
    gt.fill_diagonal_(False)
    topk = scores.topk(k, dim=1).indices
    return gt.gather(1, topk).any(dim=1).float().mean().item()


def topk_curve(scores: torch.Tensor, gt: torch.Tensor, max_k: int = 20) -> list[float]:
    return [topk_accuracy(scores, gt, k) for k in range(1, max_k + 1)]
