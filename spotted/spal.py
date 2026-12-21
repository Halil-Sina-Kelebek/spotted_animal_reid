"""SPAL-style active pair sampling, and ConfSPAL (paper, Active Pair Sampling).

Each epoch clusters the current embeddings with constrained DBSCAN, asks the expert
about the least similar pair inside every cluster and the most similar pair leaving
it, then trains a head with an instance-memory contrastive loss plus a triplet loss
on the answers. SPAL stops once the cluster boundaries stop producing new pairs;
ConfSPAL spends a fixed SPAL budget and then switches to greedy sampling.

Adapted from SPAL (Jin & Li, "Towards fewer labels: Support pair active learning for
person re-identification", 2022).
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

from spotted.annotation import MATCH, NON_MATCH, UNLABELLED, Curves, greedy_annotation, vote_on_merge
from spotted.head import ResidualHead


class ConstrainedDBSCAN:
    """DBSCAN on a precomputed distance matrix that respects must-link and cannot-link sets."""

    def __init__(self, eps: float, min_samples: int = 2):
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, dists: np.ndarray, must_link: dict[int, set], cannot_link: dict[int, set]) -> np.ndarray:
        """Cluster labels per point; -1 for points left unclustered."""
        neighbours = NearestNeighbors(radius=self.eps, metric="precomputed", n_jobs=-1).fit(dists)
        neighbourhoods = neighbours.radius_neighbors(dists, return_distance=False)
        labels = np.full(len(dists), -1, dtype=np.intp)
        cid = 0
        for point in range(len(dists)):
            if labels[point] == -1 and self._expand(labels, cid, point, neighbourhoods, must_link, cannot_link):
                cid += 1
        return labels

    def _expand(self, labels, cid, point, neighbourhoods, must_link, cannot_link) -> bool:
        if len(neighbourhoods[point]) < self.min_samples:
            return False
        seeds = []
        if must_link[point]:
            for p in must_link[point]:
                if labels[p] == -1:
                    labels[p] = cid
                    seeds.append(p)
        else:
            labels[point] = cid
            seeds.append(point)

        while seeds:
            seed = seeds.pop(0)
            for p in must_link[seed]:
                if labels[p] == -1:
                    labels[p] = cid
                    seeds.append(p)
            if len(neighbourhoods[seed]) >= self.min_samples:
                for p in neighbourhoods[seed]:
                    if labels[p] == -1 and not any(labels[c] == cid for c in cannot_link[p]):
                        labels[p] = cid
                        seeds.append(p)
        return True


class ConstraintGraph:
    """Must-link and cannot-link sets per image, closed under the answers seen so far."""

    def __init__(self, n: int):
        self.n = n
        self.must_link = {i: set() for i in range(n)}
        self.cannot_link = {i: set() for i in range(n)}

    @staticmethod
    def _link(graph, i, j):
        graph[i].add(j)
        graph[j].add(i)

    def add_match(self, i: int, j: int) -> None:
        self._link(self.must_link, i, j)
        component = self._component(i)
        for a in component:
            for b in component:
                if a != b:
                    self.must_link[a].add(b)
                    for c in self.cannot_link[b]:
                        self._link(self.cannot_link, a, c)

    def add_non_match(self, i: int, j: int) -> None:
        self._link(self.cannot_link, i, j)
        for a in self.must_link[i]:
            self._link(self.cannot_link, a, j)
        for b in self.must_link[j]:
            self._link(self.cannot_link, i, b)
        for a in self.must_link[i]:
            for b in self.must_link[j]:
                self._link(self.cannot_link, a, b)

    def _component(self, start: int) -> list[int]:
        seen, stack = {start}, [start]
        while stack:
            for j in self.must_link[stack.pop()]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        return list(seen)

    def is_labelled(self, i: int, j: int) -> bool:
        return i == j or j in self.must_link[i] or j in self.cannot_link[i]

    def masks(self) -> torch.Tensor:
        """(N, N) with 1 for must-link, -1 for cannot-link and 0 otherwise."""
        masks = torch.zeros(self.n, self.n, dtype=torch.int)
        for i in range(self.n):
            masks[i, list(self.must_link[i])] = 1
            masks[i, list(self.cannot_link[i])] = -1
        return masks

    def pairwise(self) -> np.ndarray:
        """The constraints as a pairwise label matrix (see spotted.annotation)."""
        pairwise = np.full((self.n, self.n), UNLABELLED, dtype=np.int8)
        for i in range(self.n):
            pairwise[i, list(self.must_link[i])] = MATCH
            pairwise[i, list(self.cannot_link[i])] = NON_MATCH
        np.fill_diagonal(pairwise, MATCH)
        return pairwise


def uncertain_pairs(clusters: np.ndarray, dists: np.ndarray) -> list[tuple[int, int]]:
    """Per cluster: its most distant internal pair and its closest pair to any other image."""
    pairs = []
    for cid in sorted(set(clusters) - {-1}):
        inside = np.flatnonzero(clusters == cid)
        outside = np.flatnonzero(clusters != cid)
        intra = dists[np.ix_(inside, inside)].copy()
        np.fill_diagonal(intra, -np.inf)
        if np.isfinite(intra).any():
            r, c = np.unravel_index(np.argmax(intra), intra.shape)
            pairs.append((inside[r], inside[c]))
        if len(outside):
            inter = dists[np.ix_(inside, outside)]
            r, c = np.unravel_index(np.argmin(inter), inter.shape)
            pairs.append((inside[r], outside[c]))
    return pairs


class _MemoryLookup(torch.autograd.Function):
    """inputs @ memory.T, with a momentum update of the memory in the backward pass."""

    @staticmethod
    def forward(ctx, inputs, indexes, memory, momentum):
        ctx.memory, ctx.momentum = memory, momentum
        ctx.save_for_backward(inputs, indexes)
        return inputs.mm(memory.t())

    @staticmethod
    def backward(ctx, grad_outputs):
        inputs, indexes = ctx.saved_tensors
        grad_inputs = grad_outputs.mm(ctx.memory) if ctx.needs_input_grad[0] else None
        for x, y in zip(inputs, indexes):
            ctx.memory[y] = ctx.momentum * ctx.memory[y] + (1.0 - ctx.momentum) * x
            ctx.memory[y] /= ctx.memory[y].norm()
        return grad_inputs, None, None, None


class InstanceMemory(nn.Module):
    """Per-image feature memory with a cluster-level contrastive loss."""

    def __init__(self, features: torch.Tensor, temp: float = 1.0, momentum: float = 0.2):
        super().__init__()
        self.temp, self.momentum = temp, momentum
        self.register_buffer("features", F.normalize(features, dim=1))
        self.register_buffer("labels", torch.zeros(len(features), dtype=torch.long))

    def forward(self, inputs: torch.Tensor, indexes: torch.Tensor) -> torch.Tensor:
        logits = _MemoryLookup.apply(inputs, indexes, self.features, self.momentum) / self.temp
        n_clusters = int(self.labels.max()) + 1
        # Mean similarity of each input to the memory of every cluster.
        sim = torch.zeros(n_clusters, len(inputs), device=inputs.device)
        sim.index_add_(0, self.labels, logits.t().contiguous())
        counts = torch.zeros(n_clusters, 1, device=inputs.device)
        counts.index_add_(0, self.labels, torch.ones(len(self.labels), 1, device=inputs.device))
        present = counts > 0
        sim = sim / torch.where(present, counts, torch.ones_like(counts))
        sim = sim.t().masked_fill(~present.t(), -1e9)
        return F.nll_loss(F.log_softmax(sim, dim=1), self.labels[indexes])


def _squared_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.pow(2).sum(1, keepdim=True) + b.pow(2).sum(1)[None, :]).addmm(a, b.t(), beta=1, alpha=-2)


def _train_epoch(head, memory, features, masks, optimizer, margin=1.0, lmda=1.0):
    """One pass over the images in order, one image per step (as in the original code)."""
    head.train()
    ranking = nn.MarginRankingLoss(margin=margin)
    for k in range(len(features)):
        out = head(features[k:k + 1])
        index = torch.tensor([k], device=features.device)
        loss = memory(out, index)
        row = masks[k]
        if (row == 1).any() and (row == -1).any():
            dist = _squared_distances(out, memory.features.clone())[0]
            d_ap = dist[row == 1].max().unsqueeze(0)
            d_an = dist[row == -1].min().unsqueeze(0)
            loss = loss + lmda * ranking(d_an, d_ap, torch.ones_like(d_an))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def _with_singletons(clusters: np.ndarray) -> torch.Tensor:
    """Give every unclustered point (-1) its own label after the real clusters."""
    labels = clusters.copy()
    noise = labels == -1
    labels[noise] = labels.max() + 1 + np.arange(noise.sum())
    return torch.from_numpy(labels).long()


def fuse_scores(scores: torch.Tensor, s_loc: torch.Tensor | None, fusion_w: float | None = None) -> torch.Tensor:
    """Combine image similarities with S_loc: the product (the paper; ``fusion_w=None``) or the additive fusion
    ``(1 - w) * scores + w * s_loc`` (``fusion_w=w``; the weighted-sum fused baseline). No S_loc: unchanged."""
    if s_loc is None:
        return scores
    if fusion_w is None:
        return scores * s_loc
    return (1 - fusion_w) * scores + fusion_w * s_loc


@dataclass
class SpalSettings:
    eps: float
    budget_per_image: float = 5.0  # ConfSPAL: SPAL queries before switching to greedy, per image
    epochs: int = 300  # ConfSPAL: at most this many SPAL epochs
    patience: int = 25  # SPAL: epochs without new queries (counted over the whole run) before stopping
    lr: float = 3e-4
    seed: int = 0


def run_spal(
    features: torch.Tensor,
    gt: np.ndarray,
    s_loc: torch.Tensor | None,
    max_queries: int,
    settings: SpalSettings,
    confidence_stage: bool = True,
    device: str = "cuda",
    checkpoint: Path | None = None,
    on_epoch: Callable[[int, int, torch.Tensor], None] | None = None,
    query_log: list | None = None,
    verify_merges: bool = False,
    fusion_w: float | None = None,
) -> tuple[Curves, int]:
    """Run SPAL (``confidence_stage=False``) or ConfSPAL until ``max_queries`` queries.

    ``features`` are the inputs to the SPAL head: location-head outputs for Spotted,
    raw backbone features for the baselines, which also pass ``s_loc=None``.
    ``gt`` is only used as the expert's answers, so a noisy expert is simulated by passing a
    corrupted matrix. Optional, read-only instrumentation: ``on_epoch(epoch, n_queries, memory)``
    is called before the first SPAL epoch (epoch 0) and after each one, with the instance memory
    that the next clustering uses; ``query_log`` receives ``(i, j, answer, applied)`` for every
    query, in order, SPAL and greedy stage alike (``applied``: the label propagated for the pair,
    -1 for a verification question).
    ``verify_merges`` (an error-tolerant variant, for the noisy-expert experiment): a "same" answer
    that would merge two groups with another pair between them is checked by asking about the most
    similar other pair across the groups (and a third on disagreement); the groups are merged on a
    majority of "same" answers and cannot-linked otherwise. See ``vote_on_merge``.
    ``fusion_w``: None (default) multiplies the SPAL similarities by ``s_loc``; a float w uses the additive fusion
    ``(1 - w) * similarity + w * s_loc`` instead (``fuse_scores``), also for the greedy stage.
    Returns the curves (one entry per SPAL epoch, then per greedy query) and the
    number of queries spent in the SPAL stage.
    """
    torch.manual_seed(settings.seed)
    n = len(features)
    features = features.float().to(device)
    if confidence_stage:
        # Capped at max_queries so a short run (e.g. the eps ablation) can stop inside the
        # SPAL stage. Full runs are unaffected: their budget is below max_queries.
        budget = min(int(settings.budget_per_image * n), max_queries)
        max_epochs = settings.epochs
    else:
        # Never the limiting factor: SPAL stops on max_queries, checked between epochs.
        budget = (max_queries // n + 1) * n
        max_epochs = None

    head = ResidualHead(features.shape[1]).to(device)
    with torch.no_grad():
        memory = InstanceMemory(head(features)).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=settings.lr)
    dbscan = ConstrainedDBSCAN(eps=settings.eps, min_samples=2)
    graph = ConstraintGraph(n)

    curves = Curves()
    n_queries = idle_epochs = epoch = 0
    if on_epoch is not None:
        on_epoch(0, 0, memory.features)
    pbar = tqdm(total=max_epochs, desc="SPAL epochs")
    while max_epochs is None or epoch < max_epochs:
        with torch.no_grad():
            emb = F.normalize(memory.features, dim=1)
            scores = (emb @ emb.T).cpu()
        scores = fuse_scores(scores, s_loc, fusion_w)
        scores = scores.clamp(min=0).numpy()
        dists = (1 - scores).clip(0, 1)

        clusters = dbscan.fit(dists, graph.must_link, graph.cannot_link)
        queried = 0
        for i, j in uncertain_pairs(clusters, dists):
            if n_queries >= budget or graph.is_labelled(i, j):
                continue
            answer = int(gt[i, j] == 1)
            decision, extra = answer, []
            if answer == 1 and verify_merges:
                comp_i, comp_j = graph._component(i), graph._component(j)
                decision, extra = vote_on_merge(comp_i, comp_j, i, j, -dists, gt)
            if decision == 1:
                graph.add_match(i, j)
            else:
                graph.add_non_match(i, j)
            if query_log is not None:
                query_log.append((int(i), int(j), answer, decision))
                query_log.extend((a, b, ans, -1) for a, b, ans in extra)
            n_queries += 1 + len(extra)
            queried += 1 + len(extra)

        memory.labels = _with_singletons(clusters).to(device)
        _train_epoch(head, memory, features, graph.masks().to(device), optimizer)

        pairwise = graph.pairwise()
        curves.record(n_queries, pairwise)
        epoch += 1
        if on_epoch is not None:
            on_epoch(epoch, n_queries, memory.features)
        pbar.update(1)
        pbar.set_postfix(queries=n_queries, matches=curves.matches_found[-1])
        # ConfSPAL keeps training for all its epochs even once the budget is spent,
        # unless max_queries itself was reached (then there is no greedy stage left).
        if not confidence_stage:
            idle_epochs += queried == 0
            if not (pairwise == UNLABELLED).any() or n_queries >= max_queries or idle_epochs >= settings.patience:
                break
        elif n_queries >= max_queries:
            break
    pbar.close()
    spal_queries = n_queries

    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"head": head.state_dict(), "memory": memory.state_dict(),
                    "must_link": graph.must_link, "cannot_link": graph.cannot_link}, checkpoint)

    if confidence_stage:
        greedy, _ = greedy_annotation(scores, gt, max_queries, pairwise=pairwise, n_queries=n_queries,
                                      query_log=query_log, verify_merges=verify_merges)
        curves.extend(greedy)
    return curves, spal_queries
