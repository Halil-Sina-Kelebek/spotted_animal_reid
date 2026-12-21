"""Supplementary Table S3 (a) top-1 and (b) top-5 without the default-hyperparameter columns, with HotSpotter rows
(user, 2026-12-18: main-text Table 3 moves to the SI, no "default" heads anywhere). Panel (c), the paired
differences, has no default columns and stays si_topk_diffs.tex.

Heads: hyperparameters selected on the other two datasets, 5 seeds (results_lodo/topk_table.json, topk_table.py
--heads lodo). HotSpotter: results_hotspotter/hotspotter_topk.json (hotspotter_ci.py), on the images with HotSpotter
output (all but 8 of SpottedHyenaID415's 1,816); it does not depend on the backbone, so its S_loc column is empty.

    python3 outputs/revision_cheap/si_topk_tex_selected.py      (stdlib only)
Writes paper/si_topk_sel_{top1,top5}.tex (new files; never overwrites) and prints the values.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "paper"
PAPER.mkdir(parents=True, exist_ok=True)
T = json.loads((HERE / "results_lodo" / "topk_table.json").read_text())
H = json.loads((HERE / "results_hotspotter" / "hotspotter_topk.json").read_text())
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BB = {"megad": "MD", "miewid": "MI", "dinov2": "DINOv2"}
COLS = [("backbone", "Backbone"), ("S_loc", r"$S_{loc}$"), ("backbone x S_loc", r"Backbone $\odot S_{loc}$"),
        ("Spotted S_im", r"\netcam{} $S_{im}$"), ("Spotted", r"\netcam"),
        ("D2k S_im", r"\netenc{} $S_{im}$"), ("D2k", r"\netenc")]


def acc(x):
    return f"{100 * x['mean']:.1f} {{\\scriptsize[{100 * x['ci'][0]:.1f}, {100 * x['ci'][1]:.1f}]}}"


for k in ("top1", "top5"):
    path = PAPER / f"si_topk_sel_{k}.tex"
    if path.exists():
        raise SystemExit(f"{path} exists: not overwriting")
    lines = [r"\begin{tabular}{ll" + "c" * len(COLS) + "}", r"\toprule",
             "Dataset & Backbone & " + " & ".join(c for _, c in COLS) + r" \\", r"\midrule"]
    for i, d in enumerate(DATASETS):
        if i:
            lines.append(r"\midrule")
        h = H[d]["methods"]
        lines.append(f"{d} & HotSpotter & {acc(h['HotSpotter'][k])} & -- & {acc(h['HotSpotter x S_loc'][k])}"
                     + " & --" * 4 + r" \\")
        for bb, short in BB.items():
            t = T[f"{d} {bb}"]["methods"]
            lines.append(f" & {short} & " + " & ".join(acc(t[m][k]) for m, _ in COLS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
