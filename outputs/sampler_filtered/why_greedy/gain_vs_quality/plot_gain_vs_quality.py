"""Supplementary figure: ConfSPAL's speed-up over greedy sampling against the top-1 accuracy of the score it starts from.

One point per dataset x backbone x score (backbone, backbone x S_loc, Spotted_cam, Spotted_enc) whose ConfSPAL and greedy
runs both reach 80 % of the matches (33 of 36; the three SpottedHyenaID415 image-only backbones never do). y: greedy
queries / ConfSPAL queries to 80 % of the matches (log scale; > 1: ConfSPAL faster). Colour and marker: score type
(Fig. 6 colours). Input: gain_vs_quality.csv (gain_vs_quality.py). Output (new folder, never overwritten):
figure/gain_vs_top1.{png,pdf} and figure/gain_vs_top1_data.csv (the plotted points)."""
import csv, math, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # outputs/
from plot_export import fresh, savefig, write_rows  # noqa: E402

STYLE = {"cam": (r"Spotted$_\mathrm{cam}$", "#1f77b4", "o"), "enc": (r"Spotted$_\mathrm{enc}$", "#9467bd", "s"),
         "fused": (r"Backbone $\odot$ $S_{loc}$", "#e377c2", "D"), "backbone": ("Image-only backbone", "#555555", "^")}
DS = {"LeopardID102": "Leopard", "SpottedHyenaID109": "H109", "SpottedHyenaID415": "H415"}
BB = {"megad": "MD", "miewid": "MI", "dinov2": "DINOv2"}

rows = [r for r in csv.DictReader(open(HERE / "gain_vs_quality.csv")) if r["gain_q80"]]
plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                     "axes.unicode_minus": False})
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.axhline(1, color="0.35", lw=1.2, ls="--", zorder=1)
ax.grid(True, color="0.92", zorder=0)
plotted = []
for key in ["backbone", "fused", "cam", "enc"]:
    label, colour, marker = STYLE[key]
    pts = [r for r in rows if r["score"] == key]
    ax.scatter([float(r["top1"]) * 100 for r in pts], [float(r["gain_q80"]) for r in pts], s=70, marker=marker,
               color=colour, edgecolor="white", linewidth=1.2, label=label, zorder=3)
    for r in pts:
        plotted.append(dict(dataset=r["dataset"], backbone=r["backbone"], score=key, top1_percent=round(float(r["top1"]) * 100, 1),
                            gain_q80=r["gain_q80"], q80_confspal=r["q80_confspal"], q80_greedy=r["q80_greedy"]))
# Selective labels (placed by hand): the three largest gains and the three largest losses (the two LeopardID102 MiewID
# points that coincide share one label).
LABELS = {("SpottedHyenaID415", "dinov2", "fused"): ((0, 9), "center"), ("SpottedHyenaID415", "dinov2", "enc"): ((9, -3), "left"),
          ("SpottedHyenaID109", "dinov2", "backbone"): ((9, -3), "left"), ("LeopardID102", "miewid", "cam"): ((9, -4), "left"),
          ("LeopardID102", "miewid", "enc"): ((-9, -4), "right")}
for p in plotted:
    k = (p["dataset"], p["backbone"], p["score"])
    if k in LABELS:
        (dx, dy), ha = LABELS[k]
        ax.annotate(f"{DS[p['dataset']]} {BB[p['backbone']]}", (p["top1_percent"], float(p["gain_q80"])), xytext=(dx, dy),
                    textcoords="offset points", fontsize=9, color="0.25", ha=ha)
ax.set_yscale("log", base=2)
ticks = [0.25, 0.5, 1, 2, 4]
ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_major_formatter(FixedFormatter([r"$\frac{1}{4}\times$", r"$\frac{1}{2}\times$", r"$1\times$", r"$2\times$", r"$4\times$"]))
ax.yaxis.set_minor_locator(NullLocator())
ax.set_ylim(0.28, 3.2)
ax.set_xlim(10, 100)
ax.text(12, 2.75, "ConfSPAL faster", fontsize=11, color="0.3", va="top")
ax.text(12, 0.31, "Greedy faster", fontsize=11, color="0.3", va="bottom")
ax.set_xlabel("Top-1 accuracy of the starting score (%)", fontsize=13)
ax.set_ylabel("Speed-up of ConfSPAL over greedy\n(queries to 80% of the matches)", fontsize=12)
ax.tick_params(labelsize=11)
ax.legend(loc="upper right", fontsize=10, frameon=True, framealpha=0.95)
out = HERE / "figure_v2"  # figure/: first version, overlapping labels
savefig(fig, out / "gain_vs_top1", dpi=250)
write_rows(out / "gain_vs_top1_data.csv", plotted)
print("wrote", out)
