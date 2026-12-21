"""Compute cost and scalability (reviewer 2), measured in isolation (one process on the GPU).

Per dataset (MegaDescriptor, Spotted, eps from the cluster-size rule, multi-animal crops left out):
  * loading features + S_loc; pre-training the paper head and the D2k head;
  * one ConfSPAL epoch split into its parts (scores, constrained DBSCAN, pair selection + propagation, constraint
    masks, head training), mean over EPOCHS epochs; one greedy query, mean over GREEDY queries;
  * peak GPU memory (torch) and peak host memory (max RSS);
  * an isolated estimate of a full run (300 SPAL epochs + the greedy queries the real run made), next to the
    measured wall time of the real runs (8 running at once on one RTX 4090, outputs/full_hitl_filtered).
Synthetic scaling: N = 1000 ... 8000 images (N / 4 identities of clustered random features), same measurements.

    GPU=1 outputs/fig4_revision/run_in_docker.sh outputs/revision_cheap/timing.py
Writes results/timing.{json,md}.
"""

import json
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from spotted.annotation import greedy_annotation
from spotted.config import load_config
from spotted.head import ResidualHead, train_location_head
from spotted.pipeline import load_inputs
from spotted.spal import (ConstrainedDBSCAN, ConstraintGraph, InstanceMemory, _train_epoch, _with_singletons,
                          uncertain_pairs)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pretrain_ablation"))
from disagreement_ablation import build_context, head_variants, train_variant  # noqa: E402

OUT = HERE / "results"
RUNS = HERE.parent / "full_hitl_filtered"
EPOCHS, GREEDY = 3, 200
SYNTH_N = [1000, 2000, 4000, 8000]
DEVICE = "cuda"


def sync():
    torch.cuda.synchronize()


def tic():
    sync()
    return time.perf_counter()


def max_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def spal_epochs(features: torch.Tensor, s_loc: torch.Tensor | None, gt: np.ndarray, eps: float, epochs: int,
                greedy: int) -> dict:
    """run_spal's loop body (spotted.spal), timed part by part."""
    torch.manual_seed(0)
    n = len(features)
    features = features.float().to(DEVICE)
    head = ResidualHead(features.shape[1]).to(DEVICE)
    with torch.no_grad():
        memory = InstanceMemory(head(features)).to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=3e-4)
    dbscan, graph = ConstrainedDBSCAN(eps=eps, min_samples=2), ConstraintGraph(n)
    t = {"scores": 0.0, "dbscan": 0.0, "queries": 0.0, "masks": 0.0, "train": 0.0}
    n_q = 0
    for _ in range(epochs):
        a = tic()
        with torch.no_grad():
            emb = F.normalize(memory.features, dim=1)
            scores = (emb @ emb.T).cpu()
        if s_loc is not None:
            scores = scores * s_loc
        scores = scores.clamp(min=0).numpy()
        dists = (1 - scores).clip(0, 1)
        b = tic()
        clusters = dbscan.fit(dists, graph.must_link, graph.cannot_link)
        c = tic()
        for i, j in uncertain_pairs(clusters, dists):
            if graph.is_labelled(i, j):
                continue
            graph.add_match(i, j) if gt[i, j] == 1 else graph.add_non_match(i, j)
            n_q += 1
        pairwise = graph.pairwise()
        d = tic()
        memory.labels = _with_singletons(clusters).to(DEVICE)
        masks = graph.masks().to(DEVICE)
        e = tic()
        _train_epoch(head, memory, features, masks, opt)
        f = tic()
        for k, v in zip(t, (b - a, c - b, d - c, e - d, f - e)):
            t[k] += v / epochs
    a = tic()
    greedy_annotation(scores, gt, n_q + greedy, pairwise=pairwise, n_queries=n_q)
    t["greedy_query"] = (tic() - a) / greedy
    t["spal_epoch"] = sum(t[k] for k in ("scores", "dbscan", "queries", "masks", "train"))
    t["n_clusters_first"] = int(clusters.max() + 1)
    return t


def real_runs() -> dict:
    """Wall time of the real full-budget runs (8 at once on one GPU), per dataset and method, and the SPAL /
    greedy split read from the progress bars of the logs."""
    out = {}
    for p in sorted((RUNS / "runs").glob("*.json")):
        r = json.loads(p.read_text())
        key = f"{r['dataset']} {r['variant']}"
        log = RUNS / "logs" / "runs" / p.with_suffix(".log").name
        spal = greedy = None
        if log.exists():
            text = log.read_text(errors="ignore").replace("\r", "\n")
            m = re.findall(r"SPAL epochs: 100%.*?\[(\S+)<", text)
            g = re.findall(r"greedy: 100%.*?\[(\S+)<", text)
            to_s = (lambda s: sum(float(x) * 60 ** i for i, x in enumerate(reversed(s.split(":")))))
            spal, greedy = (to_s(m[-1]) if m else None), (to_s(g[-1]) if g else None)
        out.setdefault(key, []).append({"seconds": r["seconds"], "spal_s": spal, "greedy_s": greedy,
                                        "queries": r["n_queries"][-1], "spal_queries": r["spal_queries"]})
    return out


def main():
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    eps_rule = json.loads((RUNS / "rule_eps_original.json").read_text())
    res = {"gpu": torch.cuda.get_device_name(0), "datasets": {}, "synthetic": {}}
    print(res["gpu"])
    for d in cfg.datasets:
        torch.cuda.reset_peak_memory_stats()
        a = time.perf_counter()
        inp = load_inputs(cfg, d, "megad")
        load_s = time.perf_counter() - a
        a = tic()
        head = train_location_head(inp.features, inp.s_loc, clip_negatives=True, device=DEVICE, seed=0, progress=False)
        head_s = tic() - a
        ctx = build_context(cfg, d, "megad")
        pos, neg, kind, _ = head_variants(ctx)["D2k"]
        a = tic()
        train_variant(kind, ctx, pos, neg, 0, DEVICE)
        d2k_s = tic() - a
        with torch.no_grad():
            spal_in = head(inp.features.float().to(DEVICE))
        t = spal_epochs(spal_in, inp.s_loc, inp.gt, eps_rule[d]["megad"]["spotted"], EPOCHS, GREEDY)
        max_q = cfg.dataset(d).max_queries
        res["datasets"][d] = {"n_images": len(inp.dataset), "load_s": load_s, "head_paper_s": head_s,
                              "head_d2k_s": d2k_s, **t, "max_queries": max_q,
                              "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1024 ** 3, "host_peak_gb": max_rss_gb()}
        print(d, {k: round(v, 3) if isinstance(v, float) else v for k, v in res["datasets"][d].items()}, flush=True)
    dim = inp.features.shape[1]
    for n in SYNTH_N:
        torch.cuda.reset_peak_memory_stats()
        g = torch.Generator().manual_seed(0)
        ids = torch.arange(n) % (n // 4)
        feats = torch.randn(n // 4, dim, generator=g)[ids] + 0.5 * torch.randn(n, dim, generator=g)
        gt = (ids[:, None] == ids[None, :]).numpy().astype(np.float32)
        t = spal_epochs(feats, torch.ones(n, n), gt, 0.3, 1, 20)
        res["synthetic"][n] = {**t, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
                               "host_peak_gb": max_rss_gb()}
        print("synthetic", n, {k: round(v, 3) if isinstance(v, float) else v for k, v in res["synthetic"][n].items()},
              flush=True)
    res["real_runs"] = real_runs()
    (OUT / "timing.json").write_text(json.dumps(res, indent=1))
    write_md(res)


def write_md(res: dict) -> None:
    md = [f"Measured in isolation on {res['gpu']} (one process). Real runs: 8 at once on one RTX 4090.\n",
          "| | " + " | ".join(res["datasets"]) + " |", "|---" * (len(res["datasets"]) + 1) + "|"]
    rows = [("n_images", "Images", "{:d}"), ("load_s", "Load features + S_loc (s)", "{:.1f}"),
            ("head_paper_s", "Pre-train paper head (s)", "{:.1f}"), ("head_d2k_s", "Pre-train D2k head (s)", "{:.1f}"),
            ("spal_epoch", "One SPAL epoch (s)", "{:.2f}"), ("scores", "  scores", "{:.2f}"),
            ("dbscan", "  constrained DBSCAN", "{:.2f}"), ("queries", "  pair selection + propagation", "{:.2f}"),
            ("masks", "  constraint masks", "{:.2f}"), ("train", "  head training", "{:.2f}"),
            ("greedy_query", "One greedy query (ms)", "{:.1f}"), ("gpu_peak_gb", "Peak GPU memory (GB)", "{:.2f}"),
            ("host_peak_gb", "Peak host memory (GB, cumulative)", "{:.2f}")]
    for key, label, fmt in rows:
        md.append(f"| {label} | " + " | ".join(
            fmt.format(v[key] * (1000 if key == "greedy_query" else 1)) for v in res["datasets"].values()) + " |")
    est = []
    for d, v in res["datasets"].items():
        runs = res["real_runs"].get(f"{d} spotted", [])
        greedy_q = np.mean([r["queries"] - r["spal_queries"] for r in runs]) if runs else v["max_queries"]
        est.append(v["head_paper_s"] + 300 * v["spal_epoch"] + greedy_q * v["greedy_query"])
    md.append("| Full Spotted run, isolated estimate (min) | " + " | ".join(f"{e / 60:.0f}" for e in est) + " |")
    md.append("| Full Spotted run, measured, 8 at once (min, mean) | " + " | ".join(
        f"{np.mean([r['seconds'] for r in res['real_runs'].get(f'{d} spotted', [])]) / 60:.0f}"
        if res["real_runs"].get(f"{d} spotted") else "-" for d in res["datasets"]) + " |")
    md += ["\nSynthetic scaling (clustered random features, S_loc = 1, eps 0.3):\n",
           "| N | SPAL epoch (s) | DBSCAN (s) | head training (s) | greedy query (ms) | peak GPU (GB) | peak host (GB) |",
           "|---|---|---|---|---|---|---|"]
    for n, v in res["synthetic"].items():
        md.append(f"| {n} | {v['spal_epoch']:.2f} | {v['dbscan']:.2f} | {v['train']:.2f} | "
                  f"{v['greedy_query'] * 1000:.1f} | {v['gpu_peak_gb']:.2f} | {v['host_peak_gb']:.2f} |")
    (OUT / "timing.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
