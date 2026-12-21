"""Map the precomputed HotSpotter score matrices onto the images of spotted.data.load_dataset.

The HotSpotter .npz files carry no filenames. Their gt_matrix is block-diagonal by identity
folder (sorted), so we align identity blocks with the dataset's identity folders:
  * LeopardID102: HotSpotter includes the 125-image No_ID folder as one block -> dropped.
  * SpottedHyenaID109: identical image set.
  * SpottedHyenaID415: computed on an older folder version; 5 identity folders differ in size
    or are missing. Their images get no HotSpotter row (index -1).
Within an identity block, images are assumed to be in sorted-filename order (as load_dataset);
check_alignment() tests that assumption against backbone similarity.
HotSpotter was run on every image, multi-animal crops included, so the alignment is done on the full image
list and then restricted to the images of the given dataset (which may leave the crops out).
"""
import difflib

import numpy as np

from spotted.data import load_dataset

UNLABELLED = {"unidentifiable", "no_id"}


def _blocks(gt: np.ndarray) -> list[int]:
    i, out = 0, []
    while i < len(gt):
        n = int(gt[i].sum())
        assert np.array_equal(np.where(gt[i])[0], np.arange(i, i + n)), "gt_matrix not contiguous block-diagonal"
        out.append(n)
        i += n
    return out


def hotspotter_index(ds, hs_gt: np.ndarray) -> np.ndarray:
    """(N,) row of each dataset image in the HotSpotter matrix, -1 if it has none."""
    full = load_dataset(ds.root)  # every labelled image
    idx = _full_index(full, hs_gt)
    pos = {f: i for i, f in enumerate(full.files)}
    return idx[[pos[f] for f in ds.files]]


def _full_index(ds, hs_gt: np.ndarray) -> np.ndarray:
    hs_blocks = _blocks(hs_gt.astype(bool))
    hs_start = np.concatenate([[0], np.cumsum(hs_blocks)[:-1]])
    all_dirs = sorted(d.name for d in ds.root.iterdir() if d.is_dir())
    labelled = [d for d in all_dirs if d.lower() not in UNLABELLED]
    assert labelled == ds.identities
    counts = np.bincount(ds.labels, minlength=len(ds.identities)).tolist()
    ds_start = np.concatenate([[0], np.cumsum(counts)[:-1]])

    idx = np.full(len(ds), -1)
    if len(hs_blocks) == len(all_dirs):  # HotSpotter also has the unlabelled folder(s) as blocks
        unl = {i for i, d in enumerate(all_dirs) if d.lower() in UNLABELLED}
        hs_lab = [b for i, b in enumerate(hs_start) if i not in unl]
        hs_lab_n = [b for i, b in enumerate(hs_blocks) if i not in unl]
        pairs = [(j, j) for j in range(len(labelled))]
        hs_start, hs_blocks = hs_lab, hs_lab_n
    else:  # align identity sequences on block sizes
        sm = difflib.SequenceMatcher(a=hs_blocks, b=counts, autojunk=False)
        pairs = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                pairs += list(zip(range(i1, i2), range(j1, j2)))
    for a, b in pairs:
        if hs_blocks[a] == counts[b]:
            idx[ds_start[b]: ds_start[b] + counts[b]] = np.arange(hs_start[a], hs_start[a] + counts[b])
    return idx


def remap_scores(score_matrix: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(N, N) HotSpotter scores in dataset order; -inf where HotSpotter has no score or no row."""
    s = np.where(np.isfinite(score_matrix), score_matrix, -np.inf).astype(np.float64)
    out = np.full((len(idx), len(idx)), -np.inf)
    ok = idx >= 0
    out[np.ix_(ok, ok)] = s[np.ix_(idx[ok], idx[ok])]
    return out


def check_alignment(hs_scores: np.ndarray, gt: np.ndarray, labels: np.ndarray, backbone_sim: np.ndarray,
                    n_shuffles: int = 50, seed: int = 0):
    """Spearman corr. of HotSpotter score vs backbone similarity on same-identity pairs,
    as aligned vs with images shuffled within each identity (the null)."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(seed)
    same = gt.astype(bool) & ~np.eye(len(gt), dtype=bool)

    def corr(perm):
        s = hs_scores[np.ix_(perm, perm)]
        m = same & np.isfinite(s)
        return spearmanr(s[m], backbone_sim[m]).statistic

    ident = np.arange(len(gt))
    null = []
    for _ in range(n_shuffles):
        perm = ident.copy()
        for lab in np.unique(labels):
            ii = np.where(labels == lab)[0]
            perm[ii] = rng.permutation(ii)
        null.append(corr(perm))
    return corr(ident), float(np.mean(null)), float(np.std(null))
