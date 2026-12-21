"""Supplementary Table S3 (si_topk_top1/top5/diffs.tex) and the rows of main-text Table 2 from
results_lodo/topk_table.json (topk_table.py --heads lodo): leave-one-dataset-out tuned heads, with the
default-hyperparameter heads as extra columns.

    python outputs/revision_cheap/si_topk_tex.py      (no GPU; plain python is enough)
Writes paper/si_topk_{top1,top5,diffs}.tex and prints the Table 2 body rows.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1] / "paper"
PAPER.mkdir(parents=True, exist_ok=True)
T = json.loads((HERE / "results_lodo" / "topk_table.json").read_text())
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BB = {"megad": "MD", "miewid": "MI", "dinov2": "DINOv2"}
COLS = [("backbone", "Backbone"), ("S_loc", r"$S_{loc}$"), ("backbone x S_loc", r"Backbone $\odot S_{loc}$"),
        ("Spotted S_im", r"\netcam{} $S_{im}$"), ("Spotted", r"\netcam"), ("Spotted default", r"\netcam{} default"),
        ("D2k S_im", r"\netenc{} $S_{im}$"), ("D2k", r"\netenc"), ("D2k default", r"\netenc{} default")]
DIFFS = [("Spotted - backbone x S_loc", r"\netcam{} $-$ B$\odot S_{loc}$"),
         ("D2k - backbone x S_loc", r"\netenc{} $-$ B$\odot S_{loc}$"), ("D2k - Spotted", r"\netenc{} $-$ \netcam")]


def acc(x):
    return f"{100 * x['mean']:.1f} {{\\scriptsize[{100 * x['ci'][0]:.1f}, {100 * x['ci'][1]:.1f}]}}"


def diff(x):
    return f"{100 * x['mean']:+.1f} {{\\scriptsize[{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]}}"


def rows(fn):
    out = []
    for i, d in enumerate(DATASETS):
        if i:
            out.append(r"\midrule")
        for j, (bb, short) in enumerate(BB.items()):
            out.append(f"{d if j == 0 else ''} & {short} & " + " & ".join(fn(T[f'{d} {bb}'])) + r" \\")
    return out


for k in ("top1", "top5"):
    lines = [r"\begin{tabular}{ll" + "c" * len(COLS) + "}", r"\toprule",
             "Dataset & Backbone & " + " & ".join(c for _, c in COLS) + r" \\", r"\midrule"]
    lines += rows(lambda t: [acc(t["methods"][m][k]) for m, _ in COLS])
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / f"si_topk_{k}.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{Top-1} & \multicolumn{3}{c}{Top-5} \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         "Dataset & Backbone & " + " & ".join(c for _, c in DIFFS) * 1 + " & " + " & ".join(c for _, c in DIFFS)
         + r" \\", r"\midrule"]
lines += rows(lambda t: [diff(t["diffs"][m][k]) for k in ("top1", "top5") for m, _ in DIFFS])
lines += [r"\bottomrule", r"\end{tabular}"]
(PAPER / "si_topk_diffs.tex").write_text("\n".join(lines) + "\n")

# main-text Table 2 body (MD and MI rows; HotSpotter rows are unchanged and kept in main.tex)
MAIN = ["backbone", "backbone x S_loc", "Spotted S_im", "Spotted", "Spotted default", "D2k S_im", "D2k", "D2k default"]
print("% Table 2 rows: image only, x S_loc | cam S_im, cam, cam default | enc S_im, enc, enc default (top-1 / top-5)")
for d in DATASETS:
    for bb in ("megad", "miewid"):
        m = T[f"{d} {bb}"]["methods"]
        print(f" & {BB[bb]} & " + " & ".join(f"{100 * m[c]['top1']['mean']:.1f} / {100 * m[c]['top5']['mean']:.1f}"
                                           for c in MAIN) + r" \\")
print("% paired differences (pp), top-1 | top-5, and LODO - default, LODO - image-only backbone")
for row, t in T.items():
    dd = t["diffs"]
    print(row, " | ".join(f"{k}: " + ", ".join(f"{a}={100 * dd[a][k]['mean']:+.1f} [{100 * dd[a][k]['ci'][0]:+.1f},"
                                              f"{100 * dd[a][k]['ci'][1]:+.1f}]" for a in dd) for k in ("top1", "top5")))
