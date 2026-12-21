# DBSCAN eps: where each value comes from

ConfSPAL clusters with constrained DBSCAN, min_samples 2, on the distance 1 - clip(score, 0, 1). The project has
several sets of eps values. This page lists each one, how it was chosen, and which runs use it.

## Sets of eps values

| Where | How the eps was chosen | Data | Used by |
|---|---|---|---|
| `configs/datasets.yaml`, `dbscan_eps` (MegaDescriptor, MiewID; `spotted` and `baseline`) | **Paper, hand-picked.** A grid of eps was run and the cluster-size histograms were inspected by eye, aiming for a largest cluster of about 10-50 images and few single images (`~/counting-clusters-private/figures_cleaned.ipynb`, cells 51-55). The Spotted value was picked on S_im x S_backbone x S_loc, which is not the score ConfSPAL clusters (S_im x S_loc). | with crops | the paper; `outputs/full_hitl` (old full-budget runs); `outputs/eps_ablation` (eps = factor x this value) |
| `outputs/eps_ablation/run_eps.py`, `EPS_REFERENCE` | D2k, backbone x S_loc and the tuned heads have no value of their own: they **reuse Spotted's hand-picked value**. | | as above |
| `outputs/eps_ablation/run_eps.py`, `DINOV2_EPS` | **DINOv2, density-matched** (not in the paper). The eps whose share of pairs within eps equals MiewID's at its hand-picked value (`outputs/d2k_hitl/dinov2_eps.py`). | with crops | as above, for DINOv2 |
| `outputs/eps_selection/rule_eps.json` (copy: `outputs/full_hitl_rule_eps/rule_eps.json`) | **Cap rule** (`select_eps.py`): the largest eps on a 0.01 grid whose largest cluster has at most 50 images, on the score ConfSPAL clusters. No labels. It formalises the paper's procedure, on the right score. | with crops | `outputs/full_hitl_rule_eps` |
| `outputs/eps_selection_filtered/rule_eps.json` | **Cap rule**, as above, for all six variants. | crops left out | source of the two copies below |
| `outputs/full_hitl_filtered/rule_eps_original.json` | **Cap rule**: copy of the file above, made by `full_hitl_filtered/pipeline.sh`. "original" means the original (untuned) heads, not the paper's eps. | crops left out | `outputs/full_hitl_filtered` (spotted, d2k, backbone_sloc, baseline); `outputs/noisy_oracle`; `outputs/revision_cheap/timing.py` |
| `outputs/full_hitl_filtered/rule_eps_tuned.json` | **Cap rule**: a later copy that adds the tuned heads. Only the `*_tuned` entries are used from it. | crops left out | `outputs/full_hitl_filtered` (spotted_tuned, d2k_tuned) |
| `outputs/eps_selection_filtered/eps_methods/` | **Comparison only**, not used by any run. The eps that standard selection methods would pick, next to the two above (`compare_eps_methods.py`, see below). | crops left out | - |

Every annotation run records its `eps` (and `eps_file`, when it read one) in its JSON.

## Selection methods compared (`compare_eps_methods.py`)

All on the score ConfSPAL clusters, with min_samples 2; none uses identity labels. The key names the eps in every
output file.

| Key | Method |
|---|---|
| `paper_handpicked` | The values in the first three rows above. |
| `cap_rule_le50` | The cap rule, used by the filtered runs. `cap_rule_le10`: the same with a cap of 10 (the paper's range is 10-50). |
| `kdist_knee` | k-distance knee (Ester et al. 1996, the DBSCAN paper): sort each image's distance to its nearest neighbour (k = min_samples - 1 = 1) and take the knee, i.e. the point farthest below the chord of the normalised curve (Kneedle, Satopaa et al. 2011). |
| `udap_mean_smallest` | Song et al. 2020 (UDAP, re-ID; arXiv 1807.11334, Sec. 4 and Algorithm 1): the mean of the smallest 0.16% (p = 1.6e-3) of all pairwise distances. |
| `silhouette_max` | The eps with the highest mean silhouette (Rousseeuw 1987); single images count as clusters of their own. |
| `dbcv_max` | The eps with the highest DBCV (Moulavi et al. 2014), the validity index for density clusters with noise. |
| `hdbscan_median`, `hdbscan_q25`, `hdbscan_q75` | HDBSCAN (Campello et al. 2013) has no single eps: it keeps each cluster at its own level. Median and interquartile range of its per-cluster eps. |

Outputs: `eps_methods.md` and `eps_methods.csv` (one row per dataset, backbone and variant), `figures/eps_by_method.png`
(the eps each method picks) and `figures/criteria_<backbone>.png` (the curves behind them).
