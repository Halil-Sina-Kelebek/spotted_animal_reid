"""Explicit legend strips for Fig. 6 rows (a-f): one entry per method x sampler, laid out like the identity-row legend
(columns: Spotted_cam, Spotted_enc, backbone x S_loc, image-only backbone; rows: ConfSPAL, greedy, SPAL), plus the
total-matches line (user, 2026-12-21).

Colours, line styles and line widths are those of the panels (plot_samplers.style / SAMPLERS / draw), so the strips
replace figs/rev_samplers_legend_{megad,miewid}.pdf without touching the panels.

    outputs/fig4_revision/run_in_docker.sh outputs/sampler_filtered/plot_legend_explicit.py [--out DIR]

Writes to <out> (new folder; nothing is overwritten, outputs/plot_export.py):
  legend_<backbone>.{pdf,png} + legend_<backbone>_data.csv
  widths.csv     LaTeX width of each strip so that its text has the size of the paper's current legends
  preview_fig6_v2_explicit_legends.png   Fig. 6 (V2) with these strips and the identity row (preview only)
Copies the PDFs to paper/figs/rev_samplers_legend_explicit_<backbone>.pdf (new names; refuses to overwrite).
"""
import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "outputs"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import plot_samplers as ps  # noqa: E402
from plot_export import savefig, write_rows  # noqa: E402

BACKBONES = ["megad", "miewid"]
PAPER_FIGS = ROOT / "paper" / "figs"
OLD = HERE / "figures_export" / "panels_nolegend"      # = figs/rev_samplers_* (panels and current legends)
IDENTITY = ROOT / "outputs" / "identity_resolution" / "fig6_with_identity" / "identity_fig6col"
SAMPLER_LABEL = {"confspal": "ConfSPAL", "greedy": "greedy", "spal": "SPAL"}


def entries(bb):
    """Handles in column order (ncol=5 fills column by column): one column per method, rows = samplers."""
    st = ps.style(bb)
    hs, rows = [], []
    for m in ps.METHODS:
        name, colour = st[m]
        for s, _, ls in ps.SAMPLERS:
            label = f"{name} + {SAMPLER_LABEL[s]}"
            lw = 2 if s == "confspal" else 1.7
            marker = "o" if s == "spal" else None
            hs.append(plt.Line2D([], [], color=colour, ls=ls, lw=lw, marker=marker, ms=5, mfc="white", mew=1.5,
                                 markevery=[1] if marker else None, label=label))
            rows.append({"backbone": bb, "method": m, "sampler": s, "label": label, "colour": colour,
                         "linestyle": ls, "linewidth": lw, "marker": marker or ""})
    blank = plt.Line2D([], [], ls="none", label=" ")
    hs += [plt.Line2D([], [], color="k", ls="-.", lw=1.2, label="Total pairwise matches"), blank, blank]
    rows.append({"backbone": bb, "method": "total", "sampler": "", "label": "Total pairwise matches", "colour": "k",
                 "linestyle": "-.", "linewidth": 1.2, "marker": ""})
    return hs, rows


def tile(rows, path):
    """Fig. 6 (V2) tiled as in LaTeX: rows (a-f) with the new strips, row (g-i) with the identity legend."""
    W, cap = 15.0, 0.32
    imgs = [([mpimg.imread(p) for p in panels], mpimg.imread(leg), w) for panels, leg, w in rows]
    hs = []
    for panels, leg, w in imgs:
        hs += [W / 3 * panels[0].shape[0] / panels[0].shape[1] + cap, W * w * leg.shape[0] / leg.shape[1] + 0.12]
    H = sum(hs) + 0.2
    fig = plt.figure(figsize=(W, H))
    y = H - 0.1
    letters = iter("abcdefghi")
    for panels, leg, w in imgs:
        ph = W / 3 * panels[0].shape[0] / panels[0].shape[1]
        y -= ph
        for j, im in enumerate(panels):
            ax = fig.add_axes((j / 3, y / H, 1 / 3, ph / H))
            ax.imshow(im)
            ax.axis("off")
            fig.text((j + 0.5) / 3, (y - cap / 2) / H, f"({next(letters)}) {ps.DATASETS[j]}", ha="center",
                     va="center", fontsize=12)
        y -= cap
        lh = W * w * leg.shape[0] / leg.shape[1]
        y -= lh + 0.12
        ax = fig.add_axes(((1 - w) / 2, y / H, w, lh / H))
        ax.imshow(leg)
        ax.axis("off")
    savefig(fig, path, formats=("png",), dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=HERE / "figures_export" / "legend_explicit")
    parser.add_argument("--no-paper-copy", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False})
    for bb in BACKBONES:
        hs, rows = entries(bb)
        fig = plt.figure(figsize=(18, 1.1))
        fig.legend(handles=hs, loc="center", ncol=5, frameon=False, fontsize=13, handlelength=2.6,
                   columnspacing=1.4)
        savefig(fig, args.out / f"legend_{bb}", formats=("pdf", "png"), dpi=200)
        plt.close(fig)
        write_rows(args.out / f"legend_{bb}_data.csv", rows)

    # widths: the paper's current strips are at .98\textwidth; same pixels per textwidth = same font size
    ref = mpimg.imread(OLD / "legend_megad.png").shape[1]
    px = {f"explicit_{bb}": mpimg.imread(args.out / f"legend_{bb}.png").shape[1] for bb in BACKBONES}
    px["identity"] = mpimg.imread(IDENTITY / "legend.png").shape[1]
    scale = 0.98 / max(ref, *px.values())  # never wider than .98\textwidth
    widths = {k: round(v * scale, 3) for k, v in px.items()}
    write_rows(args.out / "widths.csv", [{"legend": k, "pixels": px[k], "reference_pixels": ref,
                                          "latex_width_textwidth": w,
                                          "font_scale_vs_current": round(w / (0.98 * px[k] / ref), 3)}
                                         for k, w in widths.items()])
    rows = [([OLD / f"{d}_{bb}_samplers.png" for d in ps.DATASETS], args.out / f"legend_{bb}.png",
             widths[f"explicit_{bb}"]) for bb in BACKBONES]
    rows.append(([IDENTITY / f"{d}_identities.png" for d in ps.DATASETS], IDENTITY / "legend.png", widths["identity"]))
    tile(rows, args.out / "preview_fig6_v2_explicit_legends")
    if not args.no_paper_copy:
        PAPER_FIGS.mkdir(parents=True, exist_ok=True)
        for bb in BACKBONES:
            dst = PAPER_FIGS / f"rev_samplers_legend_explicit_{bb}.pdf"
            if dst.exists():
                raise FileExistsError(dst)
            shutil.copy2(args.out / f"legend_{bb}.pdf", dst)
    print(widths)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
