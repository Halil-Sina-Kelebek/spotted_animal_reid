"""SI table of the leave-one-dataset-out hyperparameters (selected.json lodo_seed0[ds].chosen_on_others).
    python outputs/head_tuning/si_lodo_hparams.py   -> paper/si_lodo_hparams_sel.tex
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEL = json.loads((HERE / "selected.json").read_text())
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BB = {"megad": "MD", "miewid": "MI", "dinov2": "DINOv2"}
CAM = ["lr", "epochs", "rank", "lambda_neg", "positive_target"]
ENC = ["lr", "epochs", "rank", "lambda_keep", "margin", "k"]


def f(v):
    return f"{v:.0e}".replace("e-0", r"\cdot10^{-") + "}" if isinstance(v, float) and v < 0.01 else f"{v:g}"


lines = [r"\begin{tabular}{ll" + "c" * (len(CAM) + len(ENC)) + "}", r"\toprule",
         r" & & \multicolumn{5}{c}{\netcam} & \multicolumn{6}{c}{\netenc} \\",
         r"\cmidrule(lr){3-7}\cmidrule(lr){8-13}",
         r"Dataset & Backbone & lr & epochs & rank & $\lambda_n$ & $c^+$ & lr & epochs & rank & $\lambda_{keep}$ & $m$ & $k$ \\",
         r"\midrule"]
for i, d in enumerate(DATASETS):
    if i:
        lines.append(r"\midrule")
    for j, (bb, short) in enumerate(BB.items()):
        c = SEL[bb]["spotted"]["lodo_seed0"][d]["chosen_on_others"]
        e = SEL[bb]["d2k"]["lodo_seed0"][d]["chosen_on_others"]
        lines.append(f"{d if j == 0 else ''} & {short} & " + " & ".join(f"${f(c[k])}$" for k in CAM) + " & "
                     + " & ".join(f"${f(e[k])}$" for k in ENC) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
out = HERE.parents[1] / "paper" / "si_lodo_hparams_sel.tex"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print(out.read_text())
