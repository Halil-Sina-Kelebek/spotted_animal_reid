"""SI table of the DBSCAN radius (si_eps.tex): eps read from the annotation runs behind the main-text annotation table.
Spotted_cam, backbone x S_loc, backbone: cap rule; Spotted_enc: the submitted paper's value (hitl_table.sources).

    outputs/fig4_revision/run_in_docker.sh outputs/lodo_hitl/si_eps_lodo.py      # writes paper/si_eps.tex
"""
from hitl_table import BACKBONES, DATASETS, ROOT, load, sources

SHORT = {"megad": "MD", "miewid": "MI", "dinov2": "DINOv2"}


def eps(folder, d, bb, stem, tag):
    vals = {round(r["eps"], 4) for r in load(folder, d, bb, stem, tag)}
    assert len(vals) == 1, (d, bb, stem, vals)
    return vals.pop()


lines = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Dataset & Backbone & \netcam & \netenc & Backbone $\odot S_{loc}$ & Backbone \\",
         r"\midrule"]
for k, d in enumerate(DATASETS):
    if k:
        lines.append(r"\midrule")
    for i, bb in enumerate(BACKBONES):
        s = sources(d, bb)
        row = [eps(s[m][0], d, bb, *s[m][1:]) for m in ("cam", "enc", "fused", "backbone")]
        lines.append(f"{d if i == 0 else ''} & {SHORT[bb]} & " + " & ".join(f"{v:.2f}" for v in row) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
out = ROOT / "paper" / "si_eps.tex"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
