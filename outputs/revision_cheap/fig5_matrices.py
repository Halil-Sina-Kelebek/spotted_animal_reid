"""Revised Fig. 5 (reviewer 1): pairwise similarity matrices of SpottedHyenaID109 for MegaDescriptor and MiewID
(DINOv2 in a supplementary version), panels in the order the text discusses them:
  (a) backbone  (b) adapted image embeddings S_im  (c) spatio-temporal score S_loc  (d) S_im ⊙ S_loc  (e) ground truth
Images ordered by identity (then camera and time), as in the paper; viridis on [0, 1] with one colour bar.
Head (seed 0): --head cam_lodo / enc_lodo, the two heads of the revised Fig. 4 / Table 2 with the hyperparameters
selected on the other two datasets (head_tuning/heads.py); --head paper / d2k, the default hyperparameters (paper:
negatives not clipped, as the submitted Fig. 4). Multi-animal crops left out.

    outputs/fig4_revision/run_in_docker.sh outputs/revision_cheap/fig5_matrices.py --head cam_lodo
Writes into <out> (--out, default figures_fig5_export/; never overwritten, outputs/plot_export.py; figures/ holds the
earlier version):
  fig5_<head>_<backbone>.{png,pdf}      paper layout, one backbone
  fig5_<head>_<backbone>_data.npz       the five plotted matrices (backbone, s_im, s_loc, fused, gt)
  fig5_<head>_<backbone>_order.csv      image order of the matrices: file, identity, camera, timestamp
  fig5_<head>_<backbone>_panels/        each panel alone (png, pdf, with colour bar) and its matrix (.npz)
  fig5_<head>_overview.{png,pdf}        rows: backbones
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pretrain_ablation"))
from disagreement_ablation import build_context, head_variants, train_variant  # noqa: E402

sys.path.insert(0, str(HERE.parent / "head_tuning"))
from heads import selected_lodo, train_d2k, train_spotted  # noqa: E402

from spotted.config import load_config  # noqa: E402
from spotted.pipeline import load_inputs  # noqa: E402

sys.path.insert(0, str(HERE.parent))
from plot_export import fresh, savefig, write_rows  # noqa: E402
from spotted.head import adapted_similarity  # noqa: E402

FIG = HERE / "figures_fig5_export"
BACKBONES = {"megad": "MegaDescriptor", "miewid": "MiewID", "dinov2": "DINOv2"}
plt.rcParams.update({"font.family": "cmss10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                     "axes.unicode_minus": False, "font.size": 14})


def matrices(cfg, dataset: str, bb: str, head: str, device: str) -> dict:
    ctx = build_context(cfg, dataset, bb)
    if head == "cam_lodo":
        model = train_spotted(ctx.features, ctx.s_loc, 0, device, selected_lodo(bb, "spotted", dataset))
    elif head == "enc_lodo":
        model = train_d2k(ctx, 0, device, selected_lodo(bb, "d2k", dataset))
    elif head == "paper":
        model = train_variant("paper", ctx, None, None, 0, device)
    else:
        pos, neg, kind, _ = head_variants(ctx)["D2k"]
        model = train_variant(kind, ctx, pos, neg, 0, device)
    s_im = adapted_similarity(model, ctx.features)
    gt = ctx.gt.numpy().astype(float)
    np.fill_diagonal(gt, 1.0)
    return {"backbone": ctx.s_backbone.numpy(), "s_im": s_im.numpy(), "s_loc": ctx.s_loc.numpy(),
            "fused": (s_im * ctx.s_loc).numpy(), "gt": gt}


def titles(bb: str, head: str) -> list[str]:
    tag = {"paper": "Spotted", "d2k": "D2k", "cam_lodo": r"Spotted$_\mathrm{cam}$",
           "enc_lodo": r"Spotted$_\mathrm{enc}$"}[head]
    return [BACKBONES[bb], r"Adapted image embeddings - $S_{im}$", r"Spatio-temporal score - $S_{loc}$",
            rf"{tag} - $S_{{im}} \odot S_{{loc}}$", "Ground Truth"]


KEYS = ["backbone", "s_im", "s_loc", "fused", "gt"]


def paper_layout(m: dict, bb: str, head: str, stem: Path) -> None:
    """3 + 2 panels as the paper's Fig. 5, in the corrected order."""
    fig = plt.figure(figsize=(15, 10.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1])
    slots = [gs[0, 0:2], gs[0, 2:4], gs[0, 4:6], gs[1, 1:3], gs[1, 3:5]]
    for letter, key, title, slot in zip("abcde", KEYS, titles(bb, head), slots):
        ax = fig.add_subplot(slot)
        im = ax.imshow(m[key], cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"({letter}) {title}")
    cbar = fig.colorbar(im, ax=fig.axes, fraction=0.025, pad=0.02)
    cbar.set_label("Pairwise similarity score")
    savefig(fig, stem, formats=("png",), dpi=150)
    savefig(fig, stem, formats=("pdf",), dpi=None)
    plt.close(fig)
    np.savez_compressed(fresh(stem.parent / f"{stem.name}_data.npz"), **{k: m[k] for k in KEYS})
    for letter, key, title in zip("abcde", KEYS, titles(bb, head)):
        fig, ax = plt.subplots(figsize=(6.2, 5.4))
        im = ax.imshow(m[key], cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(f"({letter}) {title}")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("Pairwise similarity score")
        pstem = stem.parent / f"{stem.name}_panels" / f"{stem.name}_{letter}_{key}"
        savefig(fig, pstem, formats=("png",), dpi=150)
        savefig(fig, pstem, formats=("pdf",), dpi=None)
        plt.close(fig)
        np.savez_compressed(fresh(pstem.parent / f"{pstem.name}_data.npz"), **{key: m[key]})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", default="SpottedHyenaID109")
    parser.add_argument("--backbones", default="megad,miewid,dinov2")
    parser.add_argument("--head", choices=("cam_lodo", "enc_lodo", "paper", "d2k"), default="cam_lodo")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=FIG, help="new folder; existing files are never overwritten")
    args = parser.parse_args()
    cfg = load_config()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    bbs = args.backbones.split(",")
    all_m = {}
    for bb in bbs:
        all_m[bb] = matrices(cfg, args.dataset, bb, args.head, args.device)
        paper_layout(all_m[bb], bb, args.head, out / f"fig5_{args.head}_{bb}")
        ds = load_inputs(cfg, args.dataset, bb).dataset
        write_rows(out / f"fig5_{args.head}_{bb}_order.csv",
                   [{"index": i, "file": f, "identity": ds.identities[lab], "label": int(lab), "camera": cam,
                     "timestamp_days": float(t)} for i, (f, lab, cam, t) in
                    enumerate(zip(ds.files, ds.labels, ds.cameras, ds.timestamps))])
        assert len(ds.files) == len(all_m[bb]["gt"])
        gt = all_m[bb]["gt"].astype(bool)
        off = ~np.eye(len(gt), dtype=bool)
        print(f"{args.dataset} {bb}: mean score on matching / non-matching pairs  " + ", ".join(
            f"{k} {all_m[bb][k][gt & off].mean():.3f}/{all_m[bb][k][~gt].mean():.3f}" for k in KEYS[:4]))
    fig, axes = plt.subplots(len(bbs), 5, figsize=(25, 5.3 * len(bbs)), squeeze=False)
    for r, bb in enumerate(bbs):
        for c, (key, title) in enumerate(zip(KEYS, titles(bb, args.head))):
            im = axes[r, c].imshow(all_m[bb][key], cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            axes[r, c].set_xlabel(f"({'abcde'[c]}) {title}")
        axes[r, 0].set_ylabel(BACKBONES[bb], fontsize=18)
    cbar = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cbar.set_label("Pairwise similarity score")
    fig.suptitle(f"{args.dataset}: similarity matrices, ordered by identity", fontsize=18)
    savefig(fig, out / f"fig5_{args.head}_overview", dpi=90)
    plt.close(fig)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
