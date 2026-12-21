"""Simulated human-in-the-loop annotation: constraint propagation and greedy pair sampling.

The pairwise label matrix holds MATCH (must-link), NON_MATCH (cannot-link) or
UNLABELLED for every image pair. After each expert answer the label is propagated
to every pair it implies (paper, Active Pair Sampling).
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

MATCH, NON_MATCH, UNLABELLED = 1, 0, -1


@dataclass
class Curves:
    """Annotation progress, one entry per recorded step."""

    n_queries: list[int] = field(default_factory=list)
    matches_found: list[int] = field(default_factory=list)
    unlabelled_pairs: list[int] = field(default_factory=list)

    def record(self, n_queries: int, pairwise: np.ndarray) -> None:
        self.n_queries.append(int(n_queries))
        self.matches_found.append(count_matches(pairwise))
        self.unlabelled_pairs.append(count_unlabelled(pairwise))

    def extend(self, other: "Curves") -> None:
        self.n_queries += other.n_queries
        self.matches_found += other.matches_found
        self.unlabelled_pairs += other.unlabelled_pairs


def new_pairwise(n: int) -> np.ndarray:
    pairwise = np.full((n, n), UNLABELLED, dtype=np.int8)
    np.fill_diagonal(pairwise, MATCH)
    return pairwise


def count_matches(pairwise: np.ndarray) -> int:
    """Number of distinct matching pairs, excluding self-pairs."""
    return int(((pairwise == MATCH).sum() - len(pairwise)) // 2)


def count_unlabelled(pairwise: np.ndarray) -> int:
    return int((pairwise == UNLABELLED).sum() // 2)


def propagate(pairwise: np.ndarray, i: int, j: int, label: int) -> None:
    """Apply the expert's ``label`` for pair (i, j) and every pair it implies, in place.

    A match merges the must-link components of i and j, and each side inherits the
    other's cannot-links. A non-match cannot-links the two components entirely.
    """
    _, components = connected_components(pairwise == MATCH, directed=False)
    nodes_i = np.flatnonzero(components == components[i])
    nodes_j = np.flatnonzero(components == components[j])
    if label == MATCH:
        pairwise[np.ix_(nodes_i, nodes_j)] = MATCH
        pairwise[np.ix_(nodes_j, nodes_i)] = MATCH
        excluded = np.flatnonzero((pairwise[nodes_i[0]] == NON_MATCH) | (pairwise[nodes_j[0]] == NON_MATCH))
        merged = np.concatenate([nodes_i, nodes_j])
        pairwise[np.ix_(merged, excluded)] = NON_MATCH
        pairwise[np.ix_(excluded, merged)] = NON_MATCH
    else:
        pairwise[np.ix_(nodes_i, nodes_j)] = NON_MATCH
        pairwise[np.ix_(nodes_j, nodes_i)] = NON_MATCH
    np.fill_diagonal(pairwise, MATCH)


def vote_on_merge(nodes_i, nodes_j, i: int, j: int, similarity: np.ndarray, gt: np.ndarray):
    """Check an expert's "same" for (i, j) before merging the groups ``nodes_i`` and ``nodes_j``.

    Asks about the most similar other pair across the two groups, and on disagreement the next one;
    returns (decision, [(a, b, answer), ...]) with decision 1 (merge) on a majority of "same" answers,
    including the first, and 0 (cannot-link the groups) otherwise; a 1-1 tie is decided "different", as a
    missed match costs less than a false merge. Groups with no other pair between them are merged unchecked.
    """
    nodes_i, nodes_j = np.asarray(nodes_i), np.asarray(nodes_j)
    if len(nodes_i) * len(nodes_j) < 2:
        return 1, []
    cross = similarity[np.ix_(nodes_i, nodes_j)].astype(np.float64, copy=True)
    cross[np.flatnonzero(nodes_i == i)[:, None], np.flatnonzero(nodes_j == j)[None, :]] = -np.inf
    order = np.argsort(-cross, axis=None, kind="stable")[:min(2, cross.size - 1)]  # never (i, j) itself
    extra, votes = [], [1]
    for flat in order:
        a, b = np.unravel_index(flat, cross.shape)
        a, b = int(nodes_i[a]), int(nodes_j[b])
        ans = int(gt[a, b] == 1)
        extra.append((a, b, ans))
        votes.append(ans)
        if len(votes) == 2 and ans == 1:
            break
    return int(sum(votes) * 2 > len(votes)), extra


def greedy_annotation(
    scores: np.ndarray,
    gt: np.ndarray,
    max_queries: int,
    pairwise: np.ndarray | None = None,
    n_queries: int = 0,
    query_log: list | None = None,
    verify_merges: bool = False,
) -> tuple[Curves, np.ndarray]:
    """Repeatedly ask the expert about the highest-scoring unlabelled pair.

    Starts from ``pairwise`` and ``n_queries`` when continuing an earlier stage, and
    stops after ``max_queries`` queries in total or once every pair is labelled.
    ``gt`` gives the expert's answers; ``query_log``, if given, receives ``(i, j, answer, applied)``
    for every query (-1: a verification question). ``verify_merges``: see ``vote_on_merge``.
    """
    if pairwise is None:
        pairwise = new_pairwise(len(scores))
    curves = Curves()
    pbar = tqdm(total=max_queries, initial=n_queries, desc="greedy")
    while n_queries < max_queries and (pairwise == UNLABELLED).any():
        masked = np.where(pairwise == UNLABELLED, scores, -1.0)
        i, j = np.unravel_index(np.argmax(masked), masked.shape)
        label = int(gt[i, j])
        decision, extra = label, []
        if label == MATCH and verify_merges:
            _, components = connected_components(pairwise == MATCH, directed=False)
            decision, extra = vote_on_merge(np.flatnonzero(components == components[i]),
                                            np.flatnonzero(components == components[j]), i, j, scores, gt)
        if query_log is not None:
            query_log.append((int(i), int(j), label, decision))
            query_log.extend((a, b, ans, -1) for a, b, ans in extra)
        n_queries += 1 + len(extra)
        propagate(pairwise, i, j, MATCH if decision == 1 else NON_MATCH)
        curves.record(n_queries, pairwise)
        pbar.update(1 + len(extra))
    pbar.close()
    return curves, pairwise
