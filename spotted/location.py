"""Spatio-temporal feasibility score S_loc (paper, Spatio-Temporal Model, Eq. 1-3)."""

from pathlib import Path

import geopy.distance
import numpy as np
import pandas as pd


def load_camera_positions(path: str | Path) -> dict[str, tuple[float, float]]:
    """Camera code -> (lat, lon), from a CSV with ``site``, ``lat`` and ``lon`` columns."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    return {row.site: (row.lat, row.lon) for row in df.itertuples()}


def camera_distances(cameras: list[str], positions: dict[str, tuple[float, float]]) -> np.ndarray:
    """(N, N) geodesic distance in km between the cameras that took each pair of images."""
    missing = sorted(set(cameras) - positions.keys())
    if missing:
        raise KeyError(f"no position for cameras {missing}")
    unique = sorted(set(cameras))
    index = {c: i for i, c in enumerate(unique)}
    dm = np.zeros((len(unique), len(unique)))
    for i, a in enumerate(unique):
        for j in range(i + 1, len(unique)):
            dm[i, j] = dm[j, i] = geopy.distance.geodesic(positions[a], positions[unique[j]]).km
    idx = np.array([index[c] for c in cameras])
    return dm[np.ix_(idx, idx)]


def _min_max(x: np.ndarray) -> np.ndarray:
    return (x - x.min()) / (x.max() - x.min())


def location_score(distances: np.ndarray, timestamps: np.ndarray, s: float = 1.0) -> np.ndarray:
    """S_loc(i, j) = exp(-s * dx_ij / dt_ij) on min-max normalised distance and time gap.

    1 for pairs from the same camera, and close to 0 for pairs taken far apart at
    nearly the same time. A pair at the same camera and the same instant is 1.
    """
    dx = _min_max(distances)
    dt = _min_max(np.abs(timestamps[:, None] - timestamps[None, :]))
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.exp(-s * dx / dt)
    score[(dx == 0) & (dt == 0)] = 1.0
    return score
