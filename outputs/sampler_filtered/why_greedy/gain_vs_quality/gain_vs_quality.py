"""ConfSPAL's gain over greedy against the top-1 of the score it starts from (stdlib only; no new runs).

Gain: greedy queries / ConfSPAL queries to find 80 % of the matches (>1: ConfSPAL faster), from
sampler_filtered/figures_export/table.csv (cleaned data, selected heads; ConfSPAL 3 seeds, greedy 3 seeds for heads,
1 deterministic run otherwise). Score top-1: revision_cheap/results_lodo/topk_table.json-equivalent markdown table
(backbone, backbone x S_loc, Spotted, D2k). SpottedHyenaID415 backbone-only runs never reach 80 %: left out of the
q80 gain, listed separately with the share found within 30,000 queries. Writes gain_vs_quality.csv.
"""
import csv, math, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
COL = {"backbone": "backbone", "fused": "backbone x S_loc", "cam": "Spotted", "enc": "D2k"}
BB = {"MD": "megad", "MI": "miewid", "DINOv2": "dinov2", "megad": "megad", "miewid": "miewid", "dinov2": "dinov2"}

lines = open(os.path.join(ROOT, "revision_cheap/results_lodo/topk_table.md")).read().split("#### top1: paired")[0].splitlines()
head = [c.strip() for c in next(l for l in lines if l.startswith("| | backbone")).strip("|").split("|")]
top1 = {}
for l in lines:
    m = re.match(r"\| (\S+) (\S+) \|", l)
    if not m or l.startswith("| |"): continue
    cells = [c.strip() for c in l.strip().strip("|").split("|")]
    for name, cell in zip(head[1:], cells[1:]):
        top1[(m.group(1), m.group(2), name)] = float(cell.split()[0])

rows = {(r["dataset"], r["backbone"], r["method"], r["sampler"]): r for r in csv.DictReader(open(os.path.join(ROOT, "sampler_filtered/figures_export/table.csv")))}
out = []
for (d, bb, m, s), r in sorted(rows.items()):
    if s != "confspal" or (d, bb, m, "greedy") not in rows: continue
    g = rows[(d, bb, m, "greedy")]
    qc, qg = r["q80"], g["q80"]
    gain = float(qg) / float(qc) if qc and qg else None
    out.append(dict(dataset=d, backbone=BB[bb], score=m, top1=top1[(d, BB[bb], COL[m])],
                    q80_confspal=qc, q80_greedy=qg, gain_q80=round(gain, 3) if gain else "",
                    found_end_confspal=round(float(r["found_at_end"]), 4), found_end_greedy=round(float(g["found_at_end"]), 4)))
with open(os.path.join(HERE, "gain_vs_quality.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)

def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
    for k, i in enumerate(o): r[i] = k
    return r
def spearman(x, y):
    rx, ry = rank(x), rank(y); n = len(x); mx, my = sum(rx) / n, sum(ry) / n
    c = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return c / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
pts = [(o["top1"], math.log(o["gain_q80"])) for o in out if o["gain_q80"]]
print(f"n={len(pts)}  Spearman(top-1, log gain) = {spearman(*zip(*pts)):.2f}")
for lo, hi in [(0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.01)]:
    g = sorted(round(math.exp(y), 2) for x, y in pts if lo <= x < hi)
    print(f"top-1 {lo:.2f}-{hi:.2f}: n={len(g):2d}  ConfSPAL faster in {sum(v > 1.05 for v in g)}, greedy faster in {sum(v < 0.95 for v in g)}  gains {g}")
for o in out:
    if not o["gain_q80"]:
        print("no q80:", o["dataset"], o["backbone"], o["score"], "found within budget", o["found_end_confspal"], "vs", o["found_end_greedy"])
