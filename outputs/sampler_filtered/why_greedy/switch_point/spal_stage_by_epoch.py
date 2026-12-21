"""How the ConfSPAL SPAL stage spends its epochs (stdlib only; no new runs).

For every identity run (outputs/lodo_annotation/runs_identity: ConfSPAL, selected heads, cleaned data, 3 seeds) and
each SPAL epoch in EPOCHS: queries asked so far, share of true matches found, the learned score's top-1 (all images,
true labels; logged every 10 epochs), and the share plain greedy (sampler_filtered/runs/greedy_lodo, same
dataset/backbone/head/seed) has found after the same number of queries. Also run time: ConfSPAL vs greedy seconds.
Writes per_run.csv (one row per run x epoch) and summary.csv / summary.md (mean over seeds).
"""
import bisect, csv, glob, json, os, statistics as st
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..")
OUT = os.path.dirname(os.path.abspath(__file__))
EPOCHS = [10, 25, 50, 100, 150, 200, 300]
HEAD = {"spotted_lodo": "cam", "d2k_lodo": "enc"}

rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "lodo_annotation/runs_identity/*.json"))):
    d = json.load(open(f))
    stem = os.path.basename(f)
    g = os.path.join(ROOT, "sampler_filtered/runs/greedy_lodo", stem)
    if not os.path.exists(g):
        print("no greedy run for", stem); continue
    g = json.load(open(g))
    T = d["total_matches"]
    n_ep = sum(1 for _ in d["topk_trajectory"]) and None
    # The curves hold one entry per SPAL epoch, then one per greedy query.
    spal_q = d["spal_queries"]
    ep_q = d["n_queries"][:300]
    ep_m = d["matches_found"][:300]
    top1 = {t["epoch"]: t["curve"][0] for t in d["topk_trajectory"]}
    for e in EPOCHS:
        q, m = ep_q[e - 1], ep_m[e - 1]
        i = bisect.bisect_right(g["n_queries"], q) - 1
        gm = g["matches_found"][i] if i >= 0 else 0
        rows.append(dict(dataset=d["dataset"], backbone=d["backbone"], head=HEAD[d["variant"]], seed=d["seed"], epoch=e,
                         queries=q, confspal_found=round(m / T, 4), greedy_found_same_queries=round(gm / T, 4),
                         learned_top1=round(top1.get(e, float("nan")), 4), top1_epoch0=round(top1[0], 4),
                         spal_queries_total=spal_q, confspal_seconds=d["seconds"], greedy_seconds=g["seconds"]))

with open(os.path.join(OUT, "per_run.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

grp = defaultdict(list)
for r in rows:
    grp[(r["dataset"], r["backbone"], r["head"], r["epoch"])].append(r)
summ = []
for k, rs in sorted(grp.items()):
    m = lambda c: st.mean(r[c] for r in rs)
    summ.append(dict(dataset=k[0], backbone=k[1], head=k[2], epoch=k[3], n_seeds=len(rs), queries=round(m("queries")),
                     confspal_found=round(m("confspal_found"), 3), greedy_found=round(m("greedy_found_same_queries"), 3),
                     learned_top1=round(m("learned_top1"), 3), top1_epoch0=round(m("top1_epoch0"), 3),
                     confspal_minutes=round(m("confspal_seconds") / 60, 1), greedy_minutes=round(m("greedy_seconds") / 60, 1)))
with open(os.path.join(OUT, "summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)

with open(os.path.join(OUT, "summary.md"), "w") as fh:
    fh.write("| dataset | bb | head | epoch | queries | ConfSPAL found | greedy found (same q) | learned top-1 (ep0) | min ConfSPAL / greedy |\n|---|---|---|---|---|---|---|---|---|\n")
    for s in summ:
        fh.write(f"| {s['dataset']} | {s['backbone']} | {s['head']} | {s['epoch']} | {s['queries']} | {s['confspal_found']*100:.0f}% | "
                 f"{s['greedy_found']*100:.0f}% | {s['learned_top1']*100:.1f} ({s['top1_epoch0']*100:.1f}) | {s['confspal_minutes']} / {s['greedy_minutes']} |\n")
print(open(os.path.join(OUT, "summary.md")).read())
