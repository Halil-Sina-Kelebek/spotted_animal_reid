"""Location-informed pre-training of a lightweight head on frozen features (paper, Eq. 4)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from spotted.similarity import cosine_similarity


class ResidualHead(nn.Module):
    """x + up(relu(down(x))), with linear down/up projections through a rank-``rank`` bottleneck."""

    def __init__(self, dim: int, rank: int = 32):
        super().__init__()
        self.down = nn.Linear(dim, rank)
        self.up = nn.Linear(rank, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(F.relu(self.down(x)))


def location_loss(
    sim: torch.Tensor,
    s_loc: torch.Tensor,
    lambda_pos: float = 1.0,
    lambda_neg: float = 2.0,
    positive_target: float = 0.7,
) -> torch.Tensor:
    """Weighted MSE pulling S_loc = 1 pairs towards ``positive_target`` and S_loc = 0 pairs towards 0.

    Eq. 4 in the paper uses a positive target of 1; the code that produced the
    paper's results used 0.7, which is kept as the default.
    """
    pos, neg = s_loc == 1, s_loc == 0
    loss_pos = F.mse_loss(sim[pos], torch.full_like(sim[pos], positive_target))
    loss_neg = F.mse_loss(sim[neg], torch.zeros_like(sim[neg]))
    return lambda_pos * loss_pos + lambda_neg * loss_neg


def train_location_head(
    features: torch.Tensor,
    s_loc: torch.Tensor,
    clip_negatives: bool = False,
    epochs: int = 300,
    lr: float = 1e-3,
    rank: int = 32,
    device: str = "cuda",
    seed: int = 0,
    lambda_pos: float = 1.0,
    lambda_neg: float = 2.0,
    positive_target: float = 0.7,
    progress: bool = True,
) -> ResidualHead:
    """Full-batch training of a :class:`ResidualHead` on location pseudo-labels.

    ``clip_negatives`` clips negative similarities to 0 inside the loss, as the
    annotation experiments did; the top-k results were trained without it.
    """
    torch.manual_seed(seed)
    head = ResidualHead(features.shape[1], rank=rank).to(device)
    x, s_loc = features.float().to(device), s_loc.to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    for _ in tqdm(range(epochs), desc="location head", disable=not progress):
        out = F.normalize(head(x), dim=1)
        sim = out @ out.T
        if clip_negatives:
            sim = sim.clamp(min=0)
        loss = location_loss(sim, s_loc, lambda_pos=lambda_pos, lambda_neg=lambda_neg,
                             positive_target=positive_target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return head.eval()


@torch.no_grad()
def adapted_similarity(head: ResidualHead, features: torch.Tensor) -> torch.Tensor:
    """S_im: cosine similarity of the head's output, negatives clipped to 0."""
    device = next(head.parameters()).device
    return cosine_similarity(head(features.float().to(device))).cpu()
