"""Every number quoted in the revised sampler text (main.tex Results, abstract, Supplementary sampler section,
reply to Reviewer 2), computed from sampler_filtered/figures_export/table.csv (cleaned data, selected heads,
ConfSPAL and SPAL 3 seeds; greedy 3 seeds for the heads, 1 deterministic run for backbone and backbone x S_loc) and
why_greedy/gain_vs_quality/gain_vs_quality.csv. Stdlib only. Writes text_numbers.md."""
import csv, os
HERE = os.path.dirname(os.path.abspath(__file__))
SF = os.path.join(HERE, "..")
T = {(r["dataset"], r["backbone"], r["method"], r["sampler"]): r for r in csv.DictReader(open(os.path.join(SF, "figures_export/table.csv")))}
K = {"LeopardID102": 101, "SpottedHyenaID109": 107, "SpottedHyenaID415": 411}
N = {"LeopardID102": 704, "SpottedHyenaID109": 680, "SpottedHyenaID415": 1816}
RATE = 5.78  # queries per minute
f = lambda x: float(x) if x not in ("", None) else None
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
SMALL = ["LeopardID102", "SpottedHyenaID109"]
HEADS = ["cam", "enc"]

P("## 1. Queries to 80 % of matches: Spotted vs image-only backbone, same sampler (MD, MI)")
red = []
for s in ["confspal", "greedy"]:
    for d in SMALL:
        for bb in ["megad", "miewid"]:
            b = f(T[(d, bb, "backbone", s)]["q80"])
            for h in HEADS:
                q = f(T[(d, bb, h, s)]["q80"]); r = 1 - q / b; red.append(r)
                P(f"- {s:8s} {d} {bb} {h}: {q:,.0f} vs {b:,.0f} -> {r*100:.0f}% fewer")
P(f"**range: {min(red)*100:.0f}-{max(red)*100:.0f}% fewer**")

P("\n## 2. Labelling every pair: minimum possible = (N-K) + K(K-1)/2; share of the queries above it that Spotted removes")
for d in SMALL:
    floor = (N[d] - K[d]) + K[d] * (K[d] - 1) // 2
    P(f"### {d}: minimum {floor:,}")
    for s in ["confspal", "greedy"]:
        for bb in ["megad", "miewid", "dinov2"]:
            b = f(T[(d, bb, "backbone", s)]["q_all_labelled"])
            if b is None: P(f"- {s} {bb}: backbone never labels all pairs within budget"); continue
            for h in HEADS:
                q = f(T[(d, bb, h, s)]["q_all_labelled"])
                P(f"- {s:8s} {bb:6s} {h}: {q:,.0f} ({q/floor:.2f}x min, {q-floor:,.0f} above) vs backbone {b:,.0f} ({b/floor:.2f}x min, {b-floor:,.0f} above): "
                  f"removes {(1-(q-floor)/(b-floor))*100:.0f}% of the queries above the minimum; {(1-q/b)*100:.0f}% fewer queries; ceiling {(1-floor/b)*100:.0f}%")

P("\n## 3. SpottedHyenaID415: share of matches found within 30,000 queries")
for bb in ["megad", "miewid", "dinov2"]:
    P(f"- {bb}: " + "; ".join(f"{m} {s} {f(T[('SpottedHyenaID415', bb, m, s)]['found_at_end'])*100:.1f}%"
                                  for m in ["backbone", "fused", "cam", "enc"] for s in ["confspal", "greedy"]))

P("\n## 4. ConfSPAL vs greedy, labelling every pair, Spotted heads (LeopardID102, SpottedHyenaID109, all backbones)")
diffs = []
for d in SMALL:
    for bb in ["megad", "miewid", "dinov2"]:
        for h in HEADS:
            c, g = f(T[(d, bb, h, "confspal")]["q_all_labelled"]), f(T[(d, bb, h, "greedy")]["q_all_labelled"])
            diffs.append(c / g - 1); P(f"- {d} {bb} {h}: ConfSPAL {c:,.0f} vs greedy {g:,.0f} ({(c/g-1)*100:+.1f}%)")
P(f"**range {min(diffs)*100:+.1f}% to {max(diffs)*100:+.1f}%**")

P("\n## 5. Vanilla SPAL: share of matches found when it stops proposing pairs")
for d in K:
    for bb in ["megad", "miewid", "dinov2"]:
        P(f"- {d} {bb}: " + "; ".join(f"{m} {f(T[(d, bb, m, 'spal')]['found_at_end'])*100:.0f}% at {f(T[(d, bb, m, 'spal')]['last_query']):,.0f}"
                                      for m in ["backbone", "fused", "cam", "enc"] if (d, bb, m, "spal") in T))

P("\n## 6. Spotted with greedy vs image-only backbone with ConfSPAL, queries to 80 % (all 9 settings)")
for d in K:
    for bb in ["megad", "miewid", "dinov2"]:
        b = T[(d, bb, "backbone", "confspal")]
        hs = [f(T[(d, bb, h, "greedy")]["q80"]) for h in HEADS]
        P(f"- {d} {bb}: Spotted greedy {hs} vs backbone ConfSPAL q80 {b['q80'] or 'not reached'} (found {f(b['found_at_end'])*100:.1f}%)")

P("\n## 7. ConfSPAL gain over greedy against the starting top-1 (why_greedy/gain_vs_quality)")
G = list(csv.DictReader(open(os.path.join(SF, "why_greedy/gain_vs_quality/gain_vs_quality.csv"))))
dq = []
for g in G:
    if g["gain_q80"]:
        qc, qg = f(g["q80_confspal"]), f(g["q80_greedy"]); dq.append((qg - qc, g))
dq.sort(key=lambda x: x[0])
P("largest losses (greedy faster):")
for v, g in dq[:4]: P(f"- {g['dataset']} {g['backbone']} {g['score']} top-1 {g['top1']}: {-v:,.0f} queries ({-v/RATE/60:.1f} h)")
P("largest gains (ConfSPAL faster):")
for v, g in dq[-6:][::-1]: P(f"- {g['dataset']} {g['backbone']} {g['score']} top-1 {g['top1']}: {v:,.0f} queries ({v/RATE/60:.1f} h), gain {g['gain_q80']}x")
strong = [g for _, g in dq if f(g["top1"]) >= 0.85]
P(f"top-1 >= 0.85: {len(strong)} settings, losses {[round(f(g['q80_confspal'])-f(g['q80_greedy'])) for g in strong]}")
weak = [g for _, g in dq if f(g["top1"]) < 0.5]
P(f"top-1 < 0.5: {len(weak)} settings, gains {[g['gain_q80'] for g in weak]}")
P("Leopard losses (queries):", sorted(round(f(g['q80_confspal']) - f(g['q80_greedy'])) for _, g in dq if g['dataset'] == 'LeopardID102' and f(g['q80_confspal']) > f(g['q80_greedy'])))

P("\n## 8. Every match found (the submitted metric), Spotted vs MiewID with greedy")
for d in SMALL:
    for bb in ["megad", "miewid"]:
        b = f(T[(d, bb, "backbone", "greedy")]["q_all_found"])
        P(f"- {d} {bb}: backbone greedy {b:,.0f}; " + "; ".join(
            f"{h} {s} {f(T[(d, bb, h, s)]['q_all_found']):,.0f} ({(1-f(T[(d, bb, h, s)]['q_all_found'])/b)*100:.0f}%)" for h in HEADS for s in ["confspal", "greedy"]))
open(os.path.join(HERE, "text_numbers.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
