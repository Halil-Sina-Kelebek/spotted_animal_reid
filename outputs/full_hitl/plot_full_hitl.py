"""Shared helpers and plot style for the annotation-curve figures (matches found against queries).

Imported by lodo_hitl/hitl_table.py, sampler_filtered/plot_samplers.py and eps_sweep/analyse.py. Importing it
sets the figures' rcParams (Computer Modern Sans + CM mathtext; text.usetex is off).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STEP = 5
FONTSIZE = 21
plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                     "axes.unicode_minus": False, "legend.fontsize": FONTSIZE - 5})


def matches_after(run: dict, budgets: np.ndarray) -> np.ndarray:
    q, m = np.asarray(run["n_queries"]), np.asarray(run["matches_found"])
    idx = np.searchsorted(q, budgets, side="right") - 1
    return np.where(idx >= 0, m[np.clip(idx, 0, None)], 0)


def last_new_match(run: dict) -> int:
    """Queries at which the run found its last new match (the paper trims the flat tail after it)."""
    m = np.asarray(run["matches_found"])
    return int(np.asarray(run["n_queries"])[np.argmax(m == m[-1])])


def first_reach(curve: np.ndarray, budgets: np.ndarray, target: float):
    hit = np.nonzero(curve >= target)[0]
    return int(budgets[hit[0]]) if len(hit) else None
