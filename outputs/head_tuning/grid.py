"""Per-backbone grid search of the pre-training hyperparameters of the Spotted head and the D2k head.

One setting per backbone and head, shared by the three datasets. The heads, pseudo-label pairs and losses are
unchanged (heads.py); only the hyperparameters vary:
  spotted  lr x epochs x rank x lambda_neg (lambda_pos = 1) x positive target          324 settings
  d2k      lr x epochs x rank x lambda_keep x margin x k (the ranking boundary)        432 settings
Score of a setting on a dataset (METRIC): the head's similarity fused with the paper's S_loc, top-k accuracy with
every other image in the gallery (the paper's protocol) averaged over k = 1..20 ("top-k AUC"). This uses the
identity labels, so the choice is supervised: leave-one-dataset-out numbers (choose on two datasets, score on the
third) are reported alongside as the honest estimate of what tuning buys.

Stage 1: every setting, seed 0. Stage 2: per backbone and head, the 5 best settings (mean top-k AUC over the
datasets) and the default, seeds 1-4 as well. Selected: the best 5-seed mean over the three datasets.

    outputs/fig4_revision/run_in_docker.sh outputs/head_tuning/grid.py --backbones megad    # one per backbone
    outputs/fig4_revision/run_in_docker.sh outputs/head_tuning/grid.py --select             # when all are done

Writes results/<backbone>_<head>.jsonl (one line per setting, dataset and seed; finished lines are skipped on a
rerun), and with --select selected.json (read by heads.selected) and summary.txt.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from heads import DEFAULTS, SELECTED, train_d2k, train_spotted  # noqa: E402

sys.path.insert(0, str(HERE.parent / "pretrain_ablation"))
from disagreement_ablation import build_context, evaluate  # noqa: E402

from spotted.config import load_config  # noqa: E402
from spotted.head import adapted_similarity  # noqa: E402

RESULTS = HERE / "results"
DATASETS = ["LeopardID102", "SpottedHyenaID109", "SpottedHyenaID415"]
BACKBONES = ["megad", "miewid", "dinov2"]
HEADS = ["spotted", "d2k"]
GRIDS = {
    "spotted": {"lr": [3e-4, 1e-3, 3e-3], "epochs": [100, 300, 1000], "rank": [8, 32, 128],
                "lambda_pos": [1.0], "lambda_neg": [0.5, 1.0, 2.0, 4.0], "positive_target": [0.5, 0.7, 1.0]},
    "d2k": {"lr": [3e-4, 1e-3, 3e-3], "epochs": [300, 1000], "rank": [32, 128],
            "lambda_keep": [1.0, 3.0, 10.0, 30.0], "margin": [0.02, 0.05, 0.1], "k": [5, 10, 20]},
}
STAGE2_TOP, STAGE2_SEEDS = 5, [1, 2, 3, 4]
METRIC = "auc"  # top-k AUC


def settings(head: str) -> list[dict]:
    g = GRIDS[head]
    out = [dict(zip(g, v)) for v in itertools.product(*g.values())]
    assert DEFAULTS[head] in out
    return out


def key(hp: dict) -> str:
    return json.dumps(hp, sort_keys=True)


def load(backbone: str, head: str) -> list[dict]:
    p = RESULTS / f"{backbone}_{head}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def table(rows: list[dict]) -> dict:
    """setting key -> dataset -> seed -> METRIC."""
    t = {}
    for r in rows:
        t.setdefault(r["key"], {}).setdefault(r["dataset"], {})[r["seed"]] = r[METRIC]
    return t


def run(backbone: str, heads: list[str], device: str) -> None:
    cfg = load_config()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for stage in (1, 2):
        todo = {}
        for head in heads:
            done = table(load(backbone, head))
            if stage == 1:
                jobs = [(hp, 0) for hp in settings(head)]
            else:
                ranked = top_settings(done, head, STAGE2_TOP)
                jobs = [(hp, s) for hp in ranked for s in STAGE2_SEEDS]
            todo[head] = [(hp, s) for hp, s in jobs]
        for d in DATASETS:
            ctx = None
            for head in heads:
                done = table(load(backbone, head))
                jobs = [(hp, s) for hp, s in todo[head] if s not in done.get(key(hp), {}).get(d, {})]
                if not jobs:
                    continue
                ctx = ctx or build_context(cfg, d, backbone)
                t0 = time.time()
                with open(RESULTS / f"{backbone}_{head}.jsonl", "a") as fh:
                    for hp, seed in jobs:
                        start = time.time()
                        model = (train_spotted(ctx.features, ctx.s_loc, seed, device, hp) if head == "spotted"
                                 else train_d2k(ctx, seed, device, hp))
                        m = evaluate(adapted_similarity(model, ctx.features) * ctx.s_loc, ctx)
                        fh.write(json.dumps({
                            "key": key(hp), "hp": hp, "dataset": d, "seed": seed,
                            "auc": float(np.mean(m["curve"])), "top1": m["curve"][0], "top5": m["curve"][4],
                            "seconds": round(time.time() - start, 2),
                        }) + "\n")
                        fh.flush()
                print(f"stage {stage} {backbone} {head} {d}: {len(jobs)} runs in {time.time() - t0:.0f}s", flush=True)


def top_settings(done: dict, head: str, n: int) -> list[dict]:
    """The n best settings by seed-0 METRIC averaged over the datasets, plus the default."""
    hps = {key(hp): hp for hp in settings(head)}
    full = {k: v for k, v in done.items() if all(0 in v.get(d, {}) for d in DATASETS)}
    ranked = sorted(full, key=lambda k: -np.mean([full[k][d][0] for d in DATASETS]))[:n]
    out = [hps[k] for k in ranked]
    return out + ([DEFAULTS[head]] if DEFAULTS[head] not in out else [])


def select() -> None:
    sel = json.loads(SELECTED.read_text()) if SELECTED.exists() else {}
    lines = []
    for bb in BACKBONES:
        for head in HEADS:
            t = table(load(bb, head))
            hps = {key(hp): hp for hp in settings(head)}
            seeds = [0] + STAGE2_SEEDS
            five = {k: v for k, v in t.items() if all(s in v.get(d, {}) for d in DATASETS for s in seeds)}
            if not five:
                lines.append(f"{bb} {head}: no stage-2 results yet")
                continue

            def mean5(k, d):
                return float(np.mean([t[k][d][s] for s in seeds]))

            best = max(five, key=lambda k: np.mean([mean5(k, d) for d in DATASETS]))
            dk = key(DEFAULTS[head])
            # leave-one-dataset-out on stage 1 (seed 0, every setting)
            s1 = {k: v for k, v in t.items() if all(0 in v.get(d, {}) for d in DATASETS)}
            lodo = {}
            for d in DATASETS:
                others = [o for o in DATASETS if o != d]
                pick = max(s1, key=lambda k: np.mean([s1[k][o][0] for o in others]))
                lodo[d] = {"chosen_on_others": hps[pick], "held_out": s1[pick][d][0], "default": s1[dk][d][0],
                           "pooled_choice": s1[best][d][0]}
            sel.setdefault(bb, {})[head] = {
                "hparams": hps[best],
                "metric": METRIC,
                "score": {d: mean5(best, d) for d in DATASETS},
                "score_std": {d: float(np.std([t[best][d][s] for s in seeds])) for d in DATASETS},
                "default_score": {d: mean5(dk, d) for d in DATASETS},
                "lodo_seed0": lodo,
            }
            e = sel[bb][head]
            changed = {k: v for k, v in hps[best].items() if DEFAULTS[head][k] != v}
            lines.append(f"{bb} {head}: selected {changed or 'the default'}  ({METRIC})")
            for d in DATASETS:
                lines.append(f"    {d:<18} {e['score'][d]:.3f} (sd {e['score_std'][d]:.3f}) vs default "
                             f"{e['default_score'][d]:.3f};  LODO seed 0: held-out choice {lodo[d]['held_out']:.3f}, "
                             f"pooled {lodo[d]['pooled_choice']:.3f}, default {lodo[d]['default']:.3f}")
    SELECTED.write_text(json.dumps(sel, indent=1))
    (HERE / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backbones", default=",".join(BACKBONES))
    parser.add_argument("--heads", default=",".join(HEADS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--select", action="store_true", help="only pick the settings from finished results")
    args = parser.parse_args()
    if args.select:
        select()
        return
    for bb in args.backbones.split(","):
        run(bb, args.heads.split(","), args.device)


if __name__ == "__main__":
    main()
