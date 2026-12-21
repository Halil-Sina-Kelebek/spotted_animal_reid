"""One annotation run, as used for every annotation result in the paper.

As `scripts/run_annotation.py --sampler confspal [--baseline]`, with these options:
  * --variant: the method (see VARIANTS below): Spotted_cam / Spotted_enc (spotted_lodo / d2k_lodo), the image-only
    backbone (baseline) or the fused baseline (backbone_sloc, backbone_sloc_add);
  * eps from --eps-file (the label-free cluster-size rule, outputs/eps_selection/select_eps.py), or --factor x the
    configured eps (configs/datasets.yaml; Spotted_enc uses --factor 1, the submitted paper's eps), or --eps;
  * --max-queries: 0 (default) is the dataset's full budget (max_queries in configs/datasets.yaml);
  * --sampler greedy | spal | confspal (default confspal): greedy always asks about the highest-scoring unlabelled
    pair of the method's fused score (head S_im x S_loc, backbone x S_loc, or the raw backbone); spal is ConfSPAL
    without the confidence stage, so it stops when SPAL stops proposing pairs (after its 300 epochs). eps is unused
    by greedy;
  * --oracle-noise, --noise-kind, --verify-merges (imperfect expert, outputs/noisy_oracle) and --topk-every (logs
    every query and the SPAL embedding's top-k curve against the true labels every few epochs). Without these
    options nothing changes;
  * no checkpoint is written, and the size distribution of the first-epoch clusters is recorded.

    python outputs/eps_ablation/run_eps.py --dataset LeopardID102 --backbone megad --variant spotted_lodo \
        --eps-file outputs/lodo_hitl/rule_eps_lodo.json

Writes <out-dir>/<dataset>_<backbone>_<variant>_f<factor>_s<seed>.json (<...>_rule_s<seed>.json with --eps-file)
and skips runs whose file already exists.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from spotted.config import load_config
from spotted.features import BACKBONES
from spotted.annotation import greedy_annotation
from spotted.head import ResidualHead, adapted_similarity
from spotted.pipeline import load_inputs
from spotted.spal import ConstrainedDBSCAN, InstanceMemory, SpalSettings, fuse_scores, run_spal
from spotted.similarity import topk_curve

RUNS = Path(__file__).resolve().parent / "runs"

# baseline:      raw backbone features, no location information
# backbone_sloc: raw backbone features + S_loc (the fused baseline). It has no configured eps of its own; factors are
#                relative to Spotted's configured eps.
# spotted_lodo / d2k_lodo: Spotted_cam (location head, outputs/head_tuning/heads.py "spotted") and Spotted_enc
#                (encounter-level head, heads.py "d2k") + S_loc, with the hyperparameters chosen on the other two
#                datasets (outputs/head_tuning/selected.json "lodo_seed0"). outputs/lodo_hitl.
# spotted_tuned / d2k_tuned: the same heads with the setting chosen on all three datasets (selected.json "hparams").
#                Where it equals the setting chosen on the other two, these runs are the spotted_lodo / d2k_lodo runs
#                (outputs/lodo_hitl/pipeline.sh).
# backbone_sloc_add: as backbone_sloc, but with the additive fusion (1 - w) * S + w * S_loc (spotted.spal.fuse_scores),
#                w per dataset and backbone from --fusion-w-file (outputs/fusion_hitl/fusion_w.py: chosen on the other
#                two datasets by top-k AUC). Use with --eps-file (outputs/fusion_hitl/eps/rule_eps.json). outputs/fusion_hitl.
VARIANTS = ("baseline", "backbone_sloc", "spotted_tuned", "d2k_tuned", "spotted_lodo", "d2k_lodo", "backbone_sloc_add")
# configured eps (configs/datasets.yaml dbscan_eps) that --factor multiplies: the baseline's or Spotted's
EPS_REFERENCE = {"baseline": "baseline", "backbone_sloc": "spotted", "spotted_tuned": "spotted", "d2k_tuned": "spotted",
                 "spotted_lodo": "spotted", "d2k_lodo": "spotted", "backbone_sloc_add": "spotted"}
FUSION_W_FILE = Path(__file__).resolve().parents[1] / "fusion_hitl" / "fusion_w.json"
# DINOv2 has no configured eps: the reference is the eps with the same neighbourhood density (share of pairs
# within eps) as MiewID at its configured eps (outputs/d2k_hitl/dinov2_eps.py): under Backbone x S_loc vs MiewID's
# Spotted eps for the "spotted" reference, under the raw backbone vs MiewID's baseline eps for "baseline".
DINOV2_EPS = {"spotted": {"LeopardID102": 0.1398, "SpottedHyenaID109": 0.0828, "SpottedHyenaID415": 0.0732},
              "baseline": {"LeopardID102": 0.0519, "SpottedHyenaID109": 0.0427, "SpottedHyenaID415": 0.0349}}


def run_path(dataset: str, backbone: str, variant: str, factor: float, seed: int, runs: Path = RUNS) -> Path:
    return runs / f"{dataset}_{backbone}_{variant}_f{factor:.3f}_s{seed}.json"


def noisy_answers(gt: np.ndarray, p: float, kind: str, seed: int) -> np.ndarray:
    """The simulated expert's answers: gt with each off-diagonal pair flipped with probability p.

    One symmetric flip mask per run, so a pair always gets the same (possibly wrong) answer; each pair is
    asked at most once anyway. kind "sym": matches and non-matches alike are flipped; "miss": only true
    matches are (the expert misses a match but never declares a false one).
    """
    rng = np.random.default_rng(seed)
    flip = np.triu(rng.random(gt.shape) < p, 1)
    flip |= flip.T
    if kind == "miss":
        flip &= gt == 1
    return np.where(flip, 1 - gt, gt).astype(gt.dtype)


def topk_logger(s_loc: torch.Tensor | None, gt: np.ndarray, every: int, out: list, fusion_w: float | None = None):
    """on_epoch callback for run_spal: top-k curve (k = 1..20, the paper protocol) every `every` SPAL epochs,
    scored against the true gt on the scores SPAL clusters on (memory cosine, x S_loc for the location variants)."""
    gt_t = torch.from_numpy(gt)

    def log(epoch: int, n_queries: int, memory: torch.Tensor) -> None:
        if epoch % every:
            return
        with torch.no_grad():
            emb = F.normalize(memory, dim=1)
            scores = (emb @ emb.T).cpu()
        scores = fuse_scores(scores, s_loc, fusion_w)
        out.append({"epoch": epoch, "n_queries": n_queries, "curve": topk_curve(scores.clamp(min=0), gt_t)})
    return log


def first_epoch_clusters(spal_inputs: torch.Tensor, s_loc: torch.Tensor | None, eps: float, seed: int,
                         device: str, fusion_w: float | None = None) -> dict:
    """Cluster-size statistics of ConfSPAL's first epoch (no constraints yet).

    Reproduces the start of spotted.spal.run_spal: same seed, same freshly initialised head,
    same distances.
    """
    torch.manual_seed(seed)
    features = spal_inputs.float().to(device)
    head = ResidualHead(features.shape[1]).to(device)
    with torch.no_grad():
        memory = InstanceMemory(head(features)).to(device)
        emb = F.normalize(memory.features, dim=1)
        scores = (emb @ emb.T).cpu()
    scores = fuse_scores(scores, s_loc, fusion_w)
    dists = (1 - scores.clamp(min=0).numpy()).clip(0, 1)
    n = len(dists)
    no_links = {i: set() for i in range(n)}
    labels = ConstrainedDBSCAN(eps=eps, min_samples=2).fit(dists, no_links, {i: set() for i in range(n)})
    sizes = np.bincount(labels[labels >= 0]) if (labels >= 0).any() else np.array([], dtype=int)
    return {
        "n_images": n,
        "n_clusters": int(len(sizes)),
        "n_unclustered": int((labels == -1).sum()),
        "n_singleton_clusters": int((sizes == 1).sum()),
        "max_cluster_size": int(sizes.max()) if len(sizes) else 0,
        "median_cluster_size": float(np.median(sizes)) if len(sizes) else 0.0,
        "frac_in_clusters_over_50": float(sizes[sizes > 50].sum() / n) if len(sizes) else 0.0,
        "cluster_sizes": sorted(sizes.tolist(), reverse=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--backbone", required=True, choices=(*BACKBONES, "dinov2"))
    parser.add_argument("--variant", required=True, choices=VARIANTS,
                        help="spotted_lodo / d2k_lodo: Spotted_cam / Spotted_enc; baseline: raw backbone features; "
                             "backbone_sloc: raw backbone features + S_loc")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--factor", type=float, help="eps = factor x the configured eps")
    group.add_argument("--eps", type=float, help="absolute eps (stored with factor = eps / configured eps)")
    group.add_argument("--eps-file", type=Path,
                       help="JSON {dataset: {backbone: {variant: eps}}}, e.g. outputs/eps_selection/rule_eps.json; "
                            "the run is saved as <dataset>_<backbone>_<variant>_rule_s<seed>.json")
    parser.add_argument("--max-queries", type=int, default=0,
                        help="0 (default): the dataset's full budget (max_queries in configs/datasets.yaml)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=RUNS, help="default: outputs/eps_ablation/runs")
    parser.add_argument("--head-config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "head_tuning" / "selected.json",
                        help="hyperparameters of the *_tuned / *_lodo variants (outputs/head_tuning/grid.py --select)")
    parser.add_argument("--oracle-noise", type=float, default=0.0,
                        help="simulated expert error rate: each asked pair's answer flipped with this probability")
    parser.add_argument("--noise-kind", choices=("sym", "miss"), default="sym",
                        help="sym: matches and non-matches flipped alike; miss: only true matches answered 'no'")
    parser.add_argument("--noise-seed", type=int, default=None, help="default: --seed")
    parser.add_argument("--verify-merges", action="store_true",
                        help="check each 'same' answer that would merge two groups with a second (and third) question")
    parser.add_argument("--sampler", choices=("confspal", "spal", "greedy"), default="confspal",
                        help="confspal (default), spal (no confidence stage) or greedy (highest fused score first)")
    parser.add_argument("--topk-every", type=int, default=0,
                        help="log the SPAL embedding's top-k curve every this many epochs, and every query (0: off)")
    parser.add_argument("--fusion-w-file", type=Path, default=FUSION_W_FILE,
                        help="backbone_sloc_add: JSON {dataset: {backbone: w}} (outputs/fusion_hitl/fusion_w.py)")
    args = parser.parse_args()

    cfg = load_config()
    max_queries = args.max_queries or cfg.dataset(args.dataset).max_queries
    if args.backbone == "dinov2":  # no DINOv2 reference for other datasets: MiewID's configured eps (factor only)
        eps_config = DINOV2_EPS[EPS_REFERENCE[args.variant]].get(
            args.dataset, cfg.dataset(args.dataset).dbscan_eps["miewid"][EPS_REFERENCE[args.variant]])
    else:
        eps_config = cfg.dataset(args.dataset).dbscan_eps[args.backbone][EPS_REFERENCE[args.variant]]
    if args.eps_file is not None:
        eps = float(json.loads(args.eps_file.read_text())[args.dataset][args.backbone][args.variant])
        factor = eps / eps_config
    elif args.eps is not None:
        eps, factor = args.eps, args.eps / eps_config
    else:
        eps, factor = round(args.factor * eps_config, 4), args.factor
    if not 0 < eps < 1:
        parser.error(f"eps = {eps} is outside (0, 1), the range of the SPAL distances")

    if args.eps_file is not None:
        path = args.out_dir / f"{args.dataset}_{args.backbone}_{args.variant}_rule_s{args.seed}.json"
    else:
        path = run_path(args.dataset, args.backbone, args.variant, factor, args.seed, args.out_dir)
    if path.exists() and not args.overwrite:
        print(f"skip {path.name} (exists)")
        return

    inputs = load_inputs(cfg, args.dataset, args.backbone)
    head_hparams = None
    fusion_w = None  # None: the product with S_loc
    if args.variant.endswith(("_tuned", "_lodo")):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "head_tuning"))
        from heads import train_tuned
        head, head_hparams = train_tuned(args.variant, cfg, inputs, args.dataset, args.backbone, args.seed,
                                         args.device, args.head_config)
        spal_inputs, s_loc = head(inputs.features.float().to(args.device)).detach(), inputs.s_loc
    elif args.variant == "backbone_sloc":
        spal_inputs, s_loc = inputs.features, inputs.s_loc
    elif args.variant == "backbone_sloc_add":
        spal_inputs, s_loc = inputs.features, inputs.s_loc
        fusion_w = float(json.loads(args.fusion_w_file.read_text())[args.dataset][args.backbone])
    else:
        spal_inputs, s_loc = inputs.features, None
    if args.variant not in ("baseline", "backbone_sloc", "backbone_sloc_add"):
        greedy_head = head

    clusters = (None if args.sampler == "greedy"
                else first_epoch_clusters(spal_inputs, s_loc, eps, args.seed, args.device, fusion_w))
    noise_seed = args.seed if args.noise_seed is None else args.noise_seed
    answers = (noisy_answers(inputs.gt, args.oracle_noise, args.noise_kind, noise_seed) if args.oracle_noise > 0
               else inputs.gt)
    instrumented = args.topk_every > 0 or args.oracle_noise > 0 or args.verify_merges
    topk_traj = []
    queries = [] if instrumented else None
    on_epoch = topk_logger(s_loc, inputs.gt, args.topk_every, topk_traj, fusion_w) if args.topk_every > 0 else None
    start = time.time()
    if args.sampler == "greedy":
        if args.topk_every > 0:
            parser.error("--topk-every needs a SPAL sampler")
        if args.variant == "baseline":
            scores = inputs.s_backbone
        elif args.variant == "backbone_sloc":
            scores = inputs.s_backbone * inputs.s_loc
        elif args.variant == "backbone_sloc_add":
            scores = fuse_scores(inputs.s_backbone, inputs.s_loc, fusion_w)
        else:  # the same fused score as the top-k results: clipped cosine of the head's output x S_loc
            scores = adapted_similarity(greedy_head, inputs.features) * inputs.s_loc
        curves, _ = greedy_annotation(scores.numpy(), answers, max_queries, query_log=queries,
                                      verify_merges=args.verify_merges)
        spal_queries = None
    else:
        curves, spal_queries = run_spal(spal_inputs, answers, s_loc, max_queries,
                                        SpalSettings(eps=eps, seed=args.seed),
                                        confidence_stage=args.sampler == "confspal",
                                        device=args.device, checkpoint=None,
                                        on_epoch=on_epoch, query_log=queries, verify_merges=args.verify_merges,
                                        fusion_w=fusion_w)
    total = int((inputs.gt.sum() - len(inputs.gt)) // 2)
    noise_info = {}
    if instrumented:
        q = np.array(queries, dtype=np.int64).reshape(-1, 4)  # i, j, answer given, label applied (-1: check)
        noise_info = {
            "oracle_noise": {"p": args.oracle_noise, "kind": args.noise_kind, "seed": noise_seed},
            "n_flipped_asked": int((q[:, 2] != inputs.gt[q[:, 0], q[:, 1]]).sum()),
            "verify_merges": args.verify_merges,
            "n_check_questions": int((q[:, 3] == -1).sum()),
            "topk_every": args.topk_every,
            "topk_trajectory": topk_traj,
            "queries": q.tolist(),
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "dataset": args.dataset,
        "backbone": args.backbone,
        "variant": args.variant,
        "sampler": args.sampler,
        "eps": eps,
        "eps_config": eps_config,
        "eps_reference": EPS_REFERENCE[args.variant],
        "eps_file": str(args.eps_file) if args.eps_file is not None else None,
        "head_hparams": head_hparams,
        **({"fusion": {"kind": "additive", "w": fusion_w, "w_file": str(args.fusion_w_file)}}
           if fusion_w is not None else {}),
        "n_images": len(inputs.dataset),
        "drop_multi_animal_crops": cfg.drop_multi_animal_crops,
        "factor": factor,
        "seed": args.seed,
        "max_queries": max_queries,
        "seconds": round(time.time() - start, 1),
        "first_epoch_clusters": clusters,
        "n_queries": curves.n_queries,
        "matches_found": curves.matches_found,
        "unlabelled_pairs": curves.unlabelled_pairs,
        "spal_queries": spal_queries,
        "total_matches": total,
        **noise_info,
    }))
    print(f"{path.name}: eps={eps:.4f} ({factor:.3f} x {eps_config}) {curves.matches_found[-1]}/{total} matches "
          f"after {curves.n_queries[-1]} queries ({spal_queries} in SPAL, sampler {args.sampler}), "
          f"{time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
