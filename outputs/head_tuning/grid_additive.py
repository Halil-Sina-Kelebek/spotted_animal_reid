"""Head hyperparameters re-selected for the additive fusion (1 - w) * S_im + w * S_loc (approved 2026-12-14).

The heads' hyperparameters (grid.py, selected.json) were chosen on the product S_im x S_loc. Comparing the heads with
the fused backbone under the additive fusion with those hyperparameters favours the backbone, which has only w to
tune. Here every setting of grid.py's stage 1 (seed 0, same grids, same trainers heads.train_spotted /
heads.train_d2k) is scored under the additive fusion at every w = 0, 0.1, ..., 1, and the setting and w are chosen
together, leave-one-dataset-out, by the grid's criterion (METRIC "auc": top-k accuracy, paper protocol, averaged over
k = 1..20; mean over the two other datasets, seed 0), as selected.json "lodo_seed0" does for the product. The backbone
uses w chosen the same way (outputs/fusion_hitl/fusion_w.json).

    run_in_docker.sh outputs/head_tuning/grid_additive.py --backbones megad --heads spotted   # one process each
    run_in_docker.sh outputs/head_tuning/grid_additive.py --select     # LODO choice of (setting, w)
    run_in_docker.sh outputs/head_tuning/grid_additive.py --evaluate   # chosen heads, 5 seeds, held-out dataset

Writes results_additive/<backbone>_<head>.jsonl (one line per setting and dataset; finished lines are skipped on a
rerun; "product_auc" is the grid's own score, for a check against results/), results_additive/selected.json and
results_additive/eval.{json,md}.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from grid import DATASETS, HEADS, METRIC, key, settings  # noqa: E402
from grid import load as load_product  # noqa: E402
from heads import selected_lodo, train_d2k, train_spotted  # noqa: E402

sys.path.insert(0, str(HERE.parent / "pretrain_ablation"))
from disagreement_ablation import MAX_K, build_context, evaluate  # noqa: E402

from spotted.config import load_config  # noqa: E402
from spotted.head import adapted_similarity  # noqa: E402

OUT = HERE / "results_additive"
W_GRID = [round(w, 1) for w in np.linspace(0, 1, 11)]
EVAL_SEEDS = [0, 1, 2, 3, 4]
FUSION_W = HERE.parent / "fusion_hitl" / "fusion_w.json"
assert METRIC == "auc"


def curve(scores: torch.Tensor, gt: torch.Tensor, device: str) -> list[float]:
    """Standard top-k curve, k = 1..MAX_K, as disagreement_ablation.evaluate()["curve"] (checked in run())."""
    s = scores.to(device, torch.float64).clone()
    s.fill_diagonal_(-float("inf"))
    hits = gt.gather(1, s.topk(MAX_K, dim=1).indices).int()
    return hits.cummax(1).values.float().mean(0).tolist()


def additive(s_im: torch.Tensor, s_loc: torch.Tensor, w: float) -> torch.Tensor:
    return (1 - w) * s_im + w * s_loc


def load(bb: str, head: str, out: Path = OUT) -> list[dict]:
    p = out / f"{bb}_{head}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def run(bb: str, head: str, device: str, out: Path, limit: int | None) -> None:
    cfg = load_config()
    out.mkdir(parents=True, exist_ok=True)
    hps = settings(head)[:limit] if limit else settings(head)
    checked = False
    for d in DATASETS:
        done = {r["key"] for r in load(bb, head, out) if r["dataset"] == d}
        jobs = [hp for hp in hps if key(hp) not in done]
        if not jobs:
            continue
        ctx = build_context(cfg, d, bb)
        gt = ctx.gt.to(device)
        s_loc = ctx.s_loc  # float32 throughout, as grid.py and fusion_s.py
        t0 = time.time()
        with open(out / f"{bb}_{head}.jsonl", "a") as fh:
            for hp in jobs:
                start = time.time()
                model = (train_spotted(ctx.features, ctx.s_loc, 0, device, hp) if head == "spotted"
                         else train_d2k(ctx, 0, device, hp))
                s_im = adapted_similarity(model, ctx.features)
                prod = curve(s_im * s_loc, gt, device)
                if not checked:  # the fast curve is the grid's evaluate()["curve"]
                    ref = evaluate(s_im * s_loc, ctx)["curve"]
                    assert np.allclose(prod, ref, atol=1e-6), (prod[:3], ref[:3])
                    checked = True
                add = {}
                for w in W_GRID:
                    c = curve(additive(s_im, s_loc, w), gt, device)
                    add[str(w)] = {"auc": float(np.mean(c)), "top1": c[0], "top5": c[4]}
                fh.write(json.dumps({"key": key(hp), "hp": hp, "dataset": d, "seed": 0,
                                     "product_auc": float(np.mean(prod)), "add": add,
                                     "seconds": round(time.time() - start, 2)}) + "\n")
                fh.flush()
        print(f"{bb} {head} {d}: {len(jobs)} settings in {time.time() - t0:.0f}s", flush=True)


def select(backbones: list[str]) -> dict:
    """{bb: {head: {dataset: {"hp", "w", "held_out_seed0", "others_seed0"}}}}, chosen on the other two datasets."""
    sel, lines = {}, []
    for bb in backbones:
        for head in HEADS:
            rows = load(bb, head)
            t = {}
            for r in rows:
                t.setdefault(r["key"], {})[r["dataset"]] = r
            full = {k: v for k, v in t.items() if all(d in v for d in DATASETS)}
            if len(full) < len(settings(head)):
                lines.append(f"{bb} {head}: {len(full)}/{len(settings(head))} settings finished, skipped")
                continue
            # check against the product grid (seed 0): same trainer, same seed; GPU training is not bit-exact
            prod = {(r["key"], r["dataset"]): r[METRIC] for r in load_product(bb, head) if r["seed"] == 0}
            diff = [abs(v[d]["product_auc"] - prod[(k, d)]) for k, v in full.items() for d in DATASETS]
            sel.setdefault(bb, {})[head] = {}
            for d in DATASETS:
                others = [o for o in DATASETS if o != d]
                k, w = max(((k, w) for k in full for w in map(str, W_GRID)),
                           key=lambda kw: np.mean([full[kw[0]][o]["add"][kw[1]]["auc"] for o in others]))
                sel[bb][head][d] = {"hp": full[k][d]["hp"], "w": float(w),
                                    "held_out_seed0": full[k][d]["add"][w]["auc"],
                                    "others_seed0": float(np.mean([full[k][o]["add"][w]["auc"] for o in others]))}
                lines.append(f"{bb} {head} {d}: w {w}, {full[k][d]['hp']}")
            lines.append(f"{bb} {head}: product AUC vs grid.py seed 0: median |diff| {np.median(diff):.4f}, "
                         f"max {np.max(diff):.4f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selected.json").write_text(json.dumps(sel, indent=1))
    print("\n".join(lines))
    return sel


def evaluate_selected(backbones: list[str], device: str) -> None:
    """Held-out dataset, 5 seeds: heads with the (setting, w) chosen for the additive fusion, the backbone with its
    additive w, and for reference the product with the product-selected heads (revised Table 2)."""
    cfg = load_config()
    sel = json.loads((OUT / "selected.json").read_text())
    fw = json.loads(FUSION_W.read_text())
    res = {}
    for bb in backbones:
        for d in DATASETS:
            ctx = build_context(cfg, d, bb)
            gt = ctx.gt.to(device)
            s_loc, s_bb = ctx.s_loc, ctx.s_backbone
            r = {"backbone": {"additive": {"w": fw[d][bb], "curves": [curve(additive(s_bb, s_loc, fw[d][bb]), gt, device)]},
                              "product": {"curves": [curve(s_bb * s_loc, gt, device)]}}}
            for head in HEADS:
                a, hp_prod = sel[bb][head][d], selected_lodo(bb, head, d)
                train = (lambda hp, s: train_spotted(ctx.features, ctx.s_loc, s, device, hp)) if head == "spotted" \
                    else (lambda hp, s: train_d2k(ctx, s, device, hp))
                add_c, prod_c = [], []
                for seed in EVAL_SEEDS:
                    s_add = adapted_similarity(train(a["hp"], seed), ctx.features)
                    add_c.append(curve(additive(s_add, s_loc, a["w"]), gt, device))
                    s_prod = adapted_similarity(train(hp_prod, seed), ctx.features)
                    prod_c.append(curve(s_prod * s_loc, gt, device))
                r[head] = {"additive": {"w": a["w"], "hp": a["hp"], "curves": add_c},
                           "product": {"hp": hp_prod, "curves": prod_c}}
            res.setdefault(bb, {})[d] = r
            print(f"evaluated {bb} {d}", flush=True)
    (OUT / "eval.json").write_text(json.dumps(res))
    names = {"backbone": "backbone", "spotted": "Spotted_cam", "d2k": "Spotted_enc"}
    md = ["Held-out dataset, 5 seeds (backbone: deterministic). Additive: (1 - w) S + w S_loc with the setting and w",
          "chosen on the other two datasets for the additive fusion; product: S x S_loc with the product-selected",
          "heads (revised Table 2). top-1 / top-5 / top-k AUC (k = 1..20), %.", "",
          "| backbone | dataset | method | additive top-1 | top-5 | AUC | w | product top-1 | top-5 | AUC |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for bb, per in res.items():
        for d, r in per.items():
            for m, name in names.items():
                a, p = np.mean(r[m]["additive"]["curves"], 0), np.mean(r[m]["product"]["curves"], 0)
                md.append(f"| {bb} | {d} | {name} | {100 * a[0]:.1f} | {100 * a[4]:.1f} | {100 * a.mean():.1f} | "
                          f"{r[m]['additive']['w']:g} | {100 * p[0]:.1f} | {100 * p[4]:.1f} | {100 * p.mean():.1f} |")
    (OUT / "eval.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backbones", default="megad,miewid")
    parser.add_argument("--heads", default=",".join(HEADS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--select", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--limit", type=int, help="test: only the first N settings")
    parser.add_argument("--out", type=Path, default=OUT, help="test: results folder")
    args = parser.parse_args()
    bbs = args.backbones.split(",")
    if args.select:
        select(bbs)
    elif args.evaluate:
        evaluate_selected(bbs, args.device)
    else:
        for bb in bbs:
            for head in args.heads.split(","):
                run(bb, head, args.device, args.out, args.limit)


if __name__ == "__main__":
    main()
