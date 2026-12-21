"""Fig. 6 (annotation curves) with one extra row: the identities-resolved panels of Fig. 7 (user, 2026-12-20).

Three versions, so that the colour schemes can be compared:
  v1_fig7_colours    every panel in Fig. 7's scheme (Spotted_cam black, Spotted_enc purple, backbone x S_loc pink,
                     image-only backbone blue); the Fig. 6 panels are redrawn with these colours
  v2_fig6_colours    every panel in Fig. 6's scheme (Spotted_cam blue, Spotted_enc purple, backbone x S_loc pink,
                     image-only MegaDescriptor red / MiewID green / DINOv2 grey); the Fig. 6 panels are the paper's
  v3_current_colours the paper's Fig. 6 panels unchanged, the identity row in Fig. 7's scheme

Nothing is recomputed:
  Fig. 6 panels    outputs/sampler_filtered/plot_samplers.py (draw/collect from the saved run files; same function,
                   only the colours are swapped for v1)
  identity row     lodo_seeds012/found_resolved_data.csv (analyse_seeds.py: seed means over 3 seeds of the ConfSPAL
                   runs with logged queries; metric "resolved")
The identity panels are drawn in the Fig. 6 panel style (same size, fonts and axes), with one line per method and
backbone as in Fig. 7 (solid: MegaDescriptor, dashed: MiewID, dotted: DINOv2) and an explicit legend strip.

    outputs/fig4_revision/run_in_docker.sh outputs/identity_resolution/plot_fig6_identity_row.py [--out DIR]

Writes (new folder, nothing is overwritten; outputs/plot_export.py) to <out>:
  samplers_fig7col/<dataset>_<backbone>_samplers.{pdf,png} + _data.csv, legend_<backbone>.{pdf,png}
  identity_<fig6col|fig7col>/<dataset>_identities.{pdf,png} + _data.csv, legend.{pdf,png} + legend_data.csv
  preview_<version>.{png,pdf}   the three rows tiled as in the paper (preview only; the paper uses the PDF panels)
  latex_<version>.tex           the figure environment for the version
  (--skip-render --preview-dir DIR: only the previews and LaTeX, into DIR, from the panels in <out>)
The identity legend strip is set at the scale of Fig. 6's strips (same fonts), not stretched to the full width.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "outputs" / "sampler_filtered"))
sys.path.insert(0, str(ROOT / "outputs"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import StrMethodFormatter  # noqa: E402

import plot_samplers as ps  # noqa: E402  (Fig. 6 panels)
from plot_export import fresh, savefig, write_rows  # noqa: E402

FONTSIZE = ps.FONTSIZE
DATASETS = ps.DATASETS
FIG6_BACKBONES = ["megad", "miewid"]
PAPER_FIGS = ROOT / "paper" / "figs"
METHODS = ["cam", "enc", "fused", "backbone"]
DATA_METHOD = {"cam": "spotted_lodo", "enc": "d2k_lodo", "fused": "backbone_sloc", "backbone": "baseline"}
ID_BACKBONES = {"megad": ("MegaDescriptor", "-"), "miewid": ("MiewID", "--"), "dinov2": ("DINOv2", ":")}
SCHEMES = {
    "fig7col": {"cam": "k", "enc": "#9467bd", "fused": "#e377c2",
                "backbone": {"megad": "#1f77b4", "miewid": "#1f77b4", "dinov2": "#1f77b4"}},
    "fig6col": {"cam": "#1f77b4", "enc": "#9467bd", "fused": "#e377c2",
                "backbone": {"megad": "#d62728", "miewid": "#2ca02c", "dinov2": "#7f7f7f"}},
}
VERSIONS = {  # version -> (Fig. 6 panels, identity row scheme)
    "v1_fig7_colours": ("fig7col", "fig7col"),
    "v2_fig6_colours": ("paper", "fig6col"),
    "v3_current_colours": ("paper", "fig7col"),
}


def colour(scheme, m, bb):
    c = SCHEMES[scheme][m]
    return c[bb] if isinstance(c, dict) else c


def id_label(m, bb):
    """Fig. 6's legend labels (Spotted_cam (MD), MegaDescriptor (.) S_loc, MegaDescriptor), so the rows read alike."""
    return ps.fig6.methods(bb)[METHODS.index(m)][1].replace(" + ConfSPAL", "")


def load_identity(path):
    curves = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["metric"] == "resolved":
            curves[(r["dataset"], r["backbone"], r["method"])].append(r)
    return curves


def draw_identity(ax, curves, d, scheme, fontsize):
    rows = []
    xmax = max(int(r["q"]) for (dd, _, _), c in curves.items() if dd == d for r in c)
    for bb, (_, ls) in ID_BACKBONES.items():
        for m in METHODS:
            c = curves[(d, bb, DATA_METHOD[m])]
            ax.plot([int(r["q"]) for r in c], [float(r["mean"]) for r in c], color=colour(scheme, m, bb), ls=ls,
                    lw=2)
            rows += [{"label": id_label(m, bb), "colour": colour(scheme, m, bb), "linestyle": ls, **r} for r in c]
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.minorticks_off()
    ax.tick_params(labelsize=fontsize)
    return rows


def identity_legend(scheme):
    hs, rows = [], []
    for m in METHODS:  # ncol=4 fills column by column: one column per method, one row per backbone
        for bb, (_, ls) in ID_BACKBONES.items():
            hs.append(plt.Line2D([], [], color=colour(scheme, m, bb), ls=ls, lw=2, label=id_label(m, bb)))
            rows.append({"method": m, "backbone": bb, "label": id_label(m, bb), "colour": colour(scheme, m, bb),
                         "linestyle": ls})
    return hs, rows


def render_identity(curves, scheme, out):
    folder = out / f"identity_{scheme}"
    for d in DATASETS:
        fig = plt.figure()
        ax = plt.subplot(111)
        rows = draw_identity(ax, curves, d, scheme, FONTSIZE)
        ax.set_ylabel("Share of Identities Resolved", fontsize=FONTSIZE)
        ax.set_xlabel("Number of Queries", fontsize=FONTSIZE)
        savefig(fig, folder / f"{d}_identities", formats=("pdf", "png"), dpi=200)
        plt.close(fig)
        write_rows(folder / f"{d}_identities_data.csv", rows)
    hs, rows = identity_legend(scheme)
    fig = plt.figure(figsize=(14, 1.1))
    fig.legend(handles=hs, loc="center", ncol=4, frameon=False, fontsize=13, handlelength=2.6, columnspacing=1.4)
    savefig(fig, folder / "legend", formats=("pdf", "png"), dpi=200)
    plt.close(fig)
    write_rows(folder / "legend_data.csv", rows)


def render_fig6_fig7colours(out):
    """The paper's Fig. 6 panels (plot_samplers.draw on the saved runs), with Fig. 7's colours."""
    original = ps.style

    def style(bb):
        return {m: (label, colour("fig7col", m, bb)) for m, (label, _) in original(bb).items()}

    ps.style = style
    folder = out / "samplers_fig7col"
    try:
        for bb in FIG6_BACKBONES:
            for d in DATASETS:
                e = ps.collect(d, bb)
                fig = plt.figure()
                ax = plt.subplot(111)
                ps.draw(ax, bb, e, FONTSIZE, legend=False)
                ax.set_ylabel("Number of Matches Found", fontsize=FONTSIZE)
                ax.set_xlabel("Number of Queries", fontsize=FONTSIZE)
                stem = folder / f"{d}_{bb}_samplers"
                savefig(fig, stem, formats=("pdf", "png"), dpi=200)
                plt.close(fig)
                write_rows(stem.parent / f"{stem.name}_data.csv", ps.panel_rows(d, bb, e))
            fig = plt.figure(figsize=(14, 0.6))
            fig.legend(handles=ps.legend_handles(bb), loc="center", ncol=8, frameon=False, fontsize=13,
                       handlelength=2.6, columnspacing=1.4)
            savefig(fig, folder / f"legend_{bb}", formats=("pdf", "png"), dpi=200)
            plt.close(fig)
    finally:
        ps.style = original


def files(version, out):
    """version -> png files for the preview and pdf names for the paper, per row."""
    fig6, ident = VERSIONS[version]
    if fig6 == "paper":
        src = ROOT / "outputs" / "sampler_filtered" / "figures_export" / "panels_nolegend"
        f6 = {bb: ([src / f"{d}_{bb}_samplers.png" for d in DATASETS], src / f"legend_{bb}.png") for bb in FIG6_BACKBONES}
        tex6 = {bb: ([f"figs/rev_samplers_{d}_{bb}.pdf" for d in DATASETS], f"figs/rev_samplers_legend_{bb}.pdf")
                for bb in FIG6_BACKBONES}
    else:
        src = out / "samplers_fig7col"
        f6 = {bb: ([src / f"{d}_{bb}_samplers.png" for d in DATASETS], src / f"legend_{bb}.png") for bb in FIG6_BACKBONES}
        tex6 = {bb: ([f"figs/rev_samplers_fig7col_{d}_{bb}.pdf" for d in DATASETS],
                     f"figs/rev_samplers_fig7col_legend_{bb}.pdf") for bb in FIG6_BACKBONES}
    isrc = out / f"identity_{ident}"
    fid = ([isrc / f"{d}_identities.png" for d in DATASETS], isrc / "legend.png")
    texid = ([f"figs/rev_identity_row_{ident}_{d}.pdf" for d in DATASETS], f"figs/rev_identity_row_{ident}_legend.pdf")
    return [f6["megad"], f6["miewid"], fid], [tex6["megad"], tex6["miewid"], texid]


def legend_widths(version, out):
    """Width of each legend strip as a share of the row, at the scale of Fig. 6's legend strip (.98 textwidth)."""
    import matplotlib.image as mpimg
    rows, _ = files(version, out)
    px = [mpimg.imread(leg).shape[1] for _, leg in rows]
    return [0.98, 0.98, round(0.98 * px[2] / px[0], 3)]  # Fig. 6's two strips stay as in the paper


def preview(version, out, dest):
    import matplotlib.image as mpimg
    rows, _ = files(version, out)
    imgs = [([mpimg.imread(p) for p in panels], mpimg.imread(leg)) for panels, leg in rows]
    widths = legend_widths(version, out)
    W, cap = 15.0, 0.32
    heights = []
    for panels, leg in imgs:
        heights += [W / 3 * panels[0].shape[0] / panels[0].shape[1] + cap, W * leg.shape[0] / leg.shape[1] + 0.1]
    H = sum(heights) + 0.2
    fig = plt.figure(figsize=(W, H))
    y = H - 0.1
    letters = iter("abcdefghi")
    for (panels, leg), lw in zip(imgs, widths):
        ph = W / 3 * panels[0].shape[0] / panels[0].shape[1]
        y -= ph
        for j, im in enumerate(panels):
            ax = fig.add_axes((j / 3, y / H, 1 / 3, ph / H))
            ax.imshow(im)
            ax.axis("off")
            fig.text((j + 0.5) / 3, (y - cap / 2) / H, f"({next(letters)}) {DATASETS[j]}", ha="center", va="center",
                     fontsize=12, fontweight="bold")
        y -= cap
        lh = W * lw * leg.shape[0] / leg.shape[1]
        y -= lh + 0.1
        ax = fig.add_axes(((1 - lw) / 2, y / H, lw, lh / H))
        ax.imshow(leg)
        ax.axis("off")
    savefig(fig, dest / f"preview_{version}", formats=("png", "pdf"), dpi=110)
    plt.close(fig)


CAPTION = (r"\caption{Cumulative number of confirmed positive matches discovered as a function of annotation queries "
           r"for our three datasets. \fix{Solid: ConfSPAL; dashed: greedy sampling; dotted: vanilla SPAL, with a "
           r"circle where it stops proposing pairs. Mean over three seeds (greedy sampling with the image-only backbone "
           r"and the fused baseline is deterministic), shaded: range. Multi-animal crops left out.} (a-c) MegaDescriptor (MD) is used as the frozen "
           r"image backbone. (d-f) MiewID (MI) is used as the frozen image backbone. The \fix{dash-dotted} black line "
           r"indicates the total number of positive pairwise matches. \fix{(g-i) Share of the identities (with at "
           r"least two images) resolved, i.e.\ all of whose images are joined by ``same'' answers, with ConfSPAL and a "
           r"perfect expert (mean of three seeds, from repeat runs that log every query); here the line style denotes "
           r"the backbone (solid: MD; dashed: MI; dotted: DINOv2, DI). Numbers for every score, backbone "
           r"and sampler: Supplementary Table~S9.}}")


def latex(version, out, dest):
    _, tex = files(version, out)
    widths = legend_widths(version, out)
    lines = [r"\begin{figure}[!htbp]", r"    \centering"]
    letters = iter("abcdefghi")
    for (panels, leg), lw in zip(tex, widths):
        for j, p in enumerate(panels):
            end = r"\hfill" if j < 2 else ""
            next(letters)
            lines += [r"    \begin{subfigure}{.33\textwidth}", r"        \centering",
                      rf"        \includegraphics[width=1\textwidth]{{{p}}}{end}",
                      rf"        \caption{{{DATASETS[j]}}}", r"    \end{subfigure}"]
        lines += ["", rf"    \includegraphics[width={lw:g}\textwidth]{{{leg}}}", ""]
    lines += ["    " + CAPTION, r"    \label{fig:queryvmatches}", r"\end{figure}"]
    fresh(dest / f"latex_{version}.tex").write_text("\n".join(lines) + "\n")


def copy_to_paper(out):
    """New file names only; refuses to overwrite."""
    import shutil
    pairs = []
    for bb in FIG6_BACKBONES:
        for d in DATASETS:
            pairs.append((out / "samplers_fig7col" / f"{d}_{bb}_samplers.pdf", f"rev_samplers_fig7col_{d}_{bb}.pdf"))
        pairs.append((out / "samplers_fig7col" / f"legend_{bb}.pdf", f"rev_samplers_fig7col_legend_{bb}.pdf"))
    for scheme in SCHEMES:
        for d in DATASETS:
            pairs.append((out / f"identity_{scheme}" / f"{d}_identities.pdf", f"rev_identity_row_{scheme}_{d}.pdf"))
        pairs.append((out / f"identity_{scheme}" / "legend.pdf", f"rev_identity_row_{scheme}_legend.pdf"))
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    for src, name in pairs:
        dst = PAPER_FIGS / name
        if dst.exists():
            raise FileExistsError(dst)
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=HERE / "lodo_seeds012" / "found_resolved_data.csv")
    parser.add_argument("--out", type=Path, default=HERE / "fig6_with_identity")
    parser.add_argument("--no-paper-copy", action="store_true")
    parser.add_argument("--skip-render", action="store_true", help="reuse the panels already in --out")
    parser.add_argument("--preview-dir", type=Path, help="previews and LaTeX (default: --out)")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False})
    if not args.skip_render:
        curves = load_identity(args.data)
        for scheme in SCHEMES:
            render_identity(curves, scheme, args.out)
        render_fig6_fig7colours(args.out)
    dest = args.preview_dir or args.out
    for version in VERSIONS:
        preview(version, args.out, dest)
        latex(version, args.out, dest)
    if not args.no_paper_copy:
        copy_to_paper(args.out)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
