# Spotted

Location-informed, human-in-the-loop animal re-identification for camera-trap surveys.

Spotted helps an expert sort camera-trap images of individually patterned animals (leopards, spotted hyenas) into individuals with as few pairwise comparisons as possible. It combines two signals:

- **Appearance**: similarity between features from a frozen re-identification backbone ([MegaDescriptor-L-384](https://huggingface.co/BVRA/MegaDescriptor-L-384) or [MiewID-msv3](https://huggingface.co/conservationxlabs/miewid-msv3); the general-purpose [DINOv2 ViT-L/14](https://huggingface.co/timm/vit_large_patch14_dinov2.lvd142m) in the Supplementary Information), refined by a small head trained on spatio-temporal pseudo-labels.
- **Location**: whether two sightings are physically possible for one animal, given the distance between the two cameras and the time between the photos.

The fused score ranks image pairs for the expert to confirm or reject. Each answer is propagated to every pair it implies, so one "match" or "no match" can label many pairs at once.

## How it works

1. **Preprocess** (optional). GroundingDINO detects each animal and SAM2 segments it. The crop is histogram-equalised, matched to a reference image's colours, and masked.
2. **Extract features** with a frozen backbone, once per dataset and backbone.
3. **Spatio-temporal score** `S_loc(i, j) = exp(-s · Δx_ij / Δt_ij)`, using min-max normalised camera distance `Δx` and time gap `Δt`. It is 1 for pairs from the same camera and close to 0 for pairs taken far apart at nearly the same time ([spotted/location.py](spotted/location.py)).
4. **Head**. A residual bottleneck head (down- and up-projection, [spotted/head.py](spotted/head.py)) on the frozen features is trained without identity labels. Its cosine similarity is `S_im`. The paper has two versions:
   - **Spotted_cam** (camera-level pseudo-labels; `spotted` in the code): pulls same-camera pairs (`S_loc = 1`) towards a target similarity and pushes implausible pairs (`S_loc < τ`) towards 0 ([spotted/head.py](spotted/head.py), with the selected hyperparameters in [outputs/head_tuning/heads.py](outputs/head_tuning/heads.py)).
   - **Spotted_enc** (encounter-level pseudo-labels; `d2k` in the code): positives are same-camera pairs at most one hour apart, negatives are implausible pairs that are backbone nearest neighbours, trained with a ranking loss ([outputs/pretrain_ablation/disagreement_ablation.py](outputs/pretrain_ablation/disagreement_ablation.py), via [outputs/head_tuning/heads.py](outputs/head_tuning/heads.py)).
5. **Fused score** `S_im · S_loc`, used for:
   - **top-k identification**: for each image, is a true match among its k highest-scoring pairs?
   - **simulated annotation**: an oracle (the ground-truth labels) answers pair queries chosen by one of three samplers:
     - `greedy`: always ask about the highest-scoring unlabelled pair.
     - `spal`: SPAL-style active learning (Jin & Li, "Towards fewer labels: Support pair active learning for person re-identification", 2022). Each epoch clusters the embeddings with constrained DBSCAN, queries the least similar pair inside each cluster and the most similar pair leaving it, and retrains the head on the answers.
     - `confspal`: SPAL for a fixed budget (5 queries per image by default), then greedy.

The baselines use the raw backbone cosine similarity (`--baseline`) and, for top-k, precomputed HotSpotter scores.

## Repository layout

```
spotted/                 the library
  config.py              loads configs/datasets.yaml
  data.py                dataset loading (one folder per individual, camera + timestamp from filenames)
  location.py            camera distances and S_loc
  features.py            MegaDescriptor / MiewID feature extraction
  head.py                location-informed residual head and its loss
  similarity.py          cosine similarity, top-k accuracy
  pipeline.py            loads features, ground truth and S_loc for one dataset + backbone
  annotation.py          pairwise label matrix, constraint propagation, greedy sampling
  spal.py                constrained DBSCAN, SPAL and ConfSPAL
  preprocess.py          GroundingDINO + SAM2 crop/mask/equalise
scripts/                 command-line entry points (see "Running the pipeline")
configs/datasets.yaml    data paths and per-dataset settings
assets/                  reference image for colour matching (ref_img.jpg) and a masked example
outputs/                 the experiment code behind the paper's figures and tables (outputs/<experiment>/*.py, *.sh,
                         see "Reproducing the paper"); everything the scripts write there is git-ignored
```

## Installation

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/). A CUDA GPU is the default (`--device cuda`); every script also accepts `--device cpu`.

```bash
uv sync                      # core dependencies + spotted (editable)
uv sync --extra preprocess   # also OpenCV and scikit-image, for preprocessing
```

The backbones are downloaded from the Hugging Face Hub on first use. `transformers` is pinned below 5 because MiewID's remote code does not load under transformers 5.

Preprocessing also needs GroundingDINO and SAM2, which are not on PyPI and are installed separately into the same environment, following their own instructions:

- GroundingDINO: https://github.com/IDEA-Research/GroundingDINO (you need its `GroundingDINO_SwinT_OGC.py` config and `groundingdino_swint_ogc.pth` checkpoint)
- SAM2: https://github.com/facebookresearch/sam2 (the `facebook/sam2-hiera-large` weights are fetched from the Hub)

Run everything from the repository root with `uv run`, e.g. `uv run python scripts/extract_features.py ...`.

## Data

### Image folders

Each dataset is a directory with one sub-folder per individual:

```
Preprocessed_masked_LeopardID102/
  <individual_A>/
    <camera>_<yyyymmdd>_<hhmmss>_Leopard_<...>_X.jpg
    ...
  <individual_B>/
  unidentifiable/        # ignored
  no_id/                 # ignored
```

- Filenames must start with `<camera>_<yyyymmdd>_<hhmmss>_`. The camera code and timestamp come from the filename, not from EXIF.
- Folders named `unidentifiable` or `no_id` (any case) hold images without an identity and are skipped.
- `.jpg`, `.jpeg` and `.png` are loaded. Preprocessing only reads `.jpg`.

### Camera locations

A CSV with `site`, `lat` and `lon` columns, in any order; a UTF-8 BOM is fine. Every camera code that appears in a filename needs a row.

```
site,lon,lat
<camera>,<lon>,<lat>
```

### Configuration

[configs/datasets.yaml](configs/datasets.yaml) lists the datasets. Relative `images` and `locations` paths are resolved against `data_root`, and outputs go to `output_root` (relative to the repository root). **Set `data_root` to where your data is**; a relative path is resolved against the directory you run the scripts from.

| Key | Meaning |
|---|---|
| `images` | dataset folder (see above) |
| `locations` | camera location CSV |
| `hotspotter` | optional `.npz` with HotSpotter `score_matrix` and `gt_matrix`, used as a top-k baseline as-is |
| `max_queries` | annotation budget for `run_annotation.py` |
| `dbscan_eps.<backbone>.{spotted,baseline}` | constrained DBSCAN radius for SPAL/ConfSPAL, with and without location information |

The configured datasets are `LeopardID102`, `SpottedHyenaID109` and `SpottedHyenaID415`. To add another, give it an entry with the same keys. `--config path/to/other.yaml` points any script at a different file.

## Running the pipeline

Each step reads what the previous one wrote. The examples use `LeopardID102` and MegaDescriptor (`megad`); the other backbone is `miewid`.

### 1. Preprocess (optional)

```bash
uv run python scripts/preprocess.py \
    --src raw/LeopardID102 --dst preprocessed/Preprocessed_masked_LeopardID102 \
    --reference assets/ref_img.jpg --target leopard \
    --dino-config GroundingDINO_SwinT_OGC.py --dino-checkpoint groundingdino_swint_ogc.pth
```

- The output mirrors the input folder layout and keeps EXIF.
- Images with several detected animals produce one output per animal, suffixed `_HYENA1`, `_HYENA2`, … whatever the `--target`.
- Images already in `--dst` are skipped, so an interrupted run can be resumed.

### 2. Extract features

```bash
uv run python scripts/extract_features.py --dataset LeopardID102 --backbone megad
```

Writes `outputs/features/LeopardID102_megad.npz`, with the features and the image list. Features are extracted for every labelled image; later steps pick the images they use (multi-animal crops are left out when `drop_multi_animal_crops: true`) and refuse features that lack any of them, so re-run this step whenever the dataset folder changes. DINOv2 features (Supplementary Information): `uv run python scripts/extract_dinov2.py` (all datasets).

### 3. Top-k identification

```bash
uv run python scripts/evaluate_topk.py --dataset LeopardID102 --backbone megad
```

This script:
- trains the location head;
- prints top-1/5/10/20 accuracy for Spotted (`S_im · S_loc`), `S_im` alone, `S_loc` alone, the raw backbone, and HotSpotter if configured;
- writes `outputs/topk/LeopardID102_megad.{json,pdf}` (all curves up to k = 20, and their plot).

### 4. Simulated annotation

```bash
# Spotted scores (location head + S_loc)
uv run python scripts/run_annotation.py --dataset LeopardID102 --backbone megad --sampler confspal
# raw backbone baseline
uv run python scripts/run_annotation.py --dataset LeopardID102 --backbone megad --sampler greedy --baseline
```

| Option | Default |
|---|---|
| `--sampler` | `greedy`, `spal` or `confspal` (required) |
| `--max-queries` | the dataset's `max_queries` |
| `--eps` | DBSCAN radius from the config |
| `--seed` | 0 |

The script writes `outputs/annotation/<dataset>_<backbone>_<sampler>_<spotted|baseline>.json` with:
- the number of queries asked;
- the matching pairs found and the pairs still unlabelled after each step (one entry per query for greedy, one per epoch for the SPAL stage);
- the number of queries spent in the SPAL stage;
- the total number of matching pairs.

SPAL/ConfSPAL also save the trained head and the constraints to `outputs/checkpoints/`.

## Reproducing the paper

`scripts/evaluate_topk.py` and `scripts/run_annotation.py` run the method with default hyperparameters. The paper's numbers come from the experiment scripts under `outputs/<experiment>/`, which are kept exactly as they were run (only the folder they copy paper tables and figures to was changed to `paper/`). Each script's docstring gives its command line. They write their results next to themselves.

**Environment.** The launchers (`*.sh`) and `outputs/fig4_revision/run_in_docker.sh` run every step in the Docker image `ghcr.io/astral-sh/uv:python3.12-bookworm`, with the repository mounted at `/work` and the project environment in `.venv-docker` (create it once with `docker run --rm -u $(id -u):$(id -g) -v "$PWD":/work -w /work -e UV_PROJECT_ENVIRONMENT=.venv-docker ghcr.io/astral-sh/uv:python3.12-bookworm uv sync`). `GPU=<index>` selects the GPU. The Python scripts also run directly with `uv run python <script>`.

**Inputs.** The images and camera locations (Data Availability), `drop_multi_animal_crops: true` (the default here), and features for `megad`, `miewid` and `dinov2` (step 2 above). The HotSpotter baseline scores were computed outside this repository with ibeis 2.4.0 (HotSpotter `vsmany` pipeline), default settings except `K = 126` nearest neighbours per query feature (default 4). Set their `.npz` paths under `hotspotter` in the config.

**Pipeline**, in order:

| Step | Scripts | Results |
|---|---|---|
| Hyperparameter grid and selection (each dataset's setting is chosen on the other two datasets; the `*_lodo` variants in the code) | `head_tuning/grid.py`, then `grid.py --select` | `head_tuning/selected.json` (included) |
| DBSCAN radius (largest radius whose largest initial cluster has at most 50 images) | `eps_selection/select_eps.py`, run by `full_hitl_filtered/pipeline.sh` and `lodo_hitl/pipeline.sh` | `full_hitl_filtered/rule_eps_*.json`, `lodo_hitl/rule_eps_lodo.json` (included). Spotted_enc uses the submitted paper's radii (`dbscan_eps.<backbone>.spotted` in the config; DINOv2: `run_eps.DINOV2_EPS`) |
| Annotation runs (ConfSPAL, 3 seeds; all through `eps_ablation/launch.sh` → `eps_ablation/run_eps.py`) | `full_hitl_filtered/pipeline.sh` (baselines and `spotted_tuned`; it also starts the grid); `lodo_hitl/pipeline.sh` (heads; where a dataset's held-out setting equals the setting chosen on all three, the `*_tuned` runs of `full_hitl_filtered` are used) | `full_hitl_filtered/runs`, `lodo_hitl/runs`, `lodo_hitl/runs_paper_eps` |
| Greedy and vanilla SPAL, query logs, imperfect expert | `sampler_filtered/launch.sh`, `lodo_annotation/launch.sh`, `identity_resolution/launch_baselines.sh`, `launch_seeds12.sh`, `after_seeds12.sh`, `noisy_oracle/launch.sh` | `sampler_filtered/runs`, `lodo_annotation/runs_identity`, `identity_resolution/runs`, `noisy_oracle/runs*` |
| DBSCAN radius sensitivity | `eps_sweep/make_eps_files.py`, `eps_sweep/launch.sh`, `eps_sweep/after.sh` | `eps_sweep/runs`, `eps_sweep/analysis` |

**Figures and tables:**

| Paper item | Script |
|---|---|
| Dataset summary (main text and SI) | `revision_cheap/dataset_stats.py` |
| Top-k accuracy curves | `fig4_revision/compute_curves.py`, `head_tuning/lodo_curves.py`, `fig4_revision/plot_topk_lodo.py` |
| Top-k table (main text) and top-k with confidence intervals (SI) | `revision_cheap/topk_table.py --heads lodo`, `revision_cheap/hotspotter_ci.py`, `revision_cheap/si_topk_tex_selected.py`, `revision_cheap/si_topk_tex.py` |
| Similarity matrices (main text: Spotted_cam; SI: Spotted_enc) | `revision_cheap/fig5_matrices.py --head cam_lodo` / `--head enc_lodo` |
| Annotation curves and their legends (main text; DINOv2 in the SI) | `sampler_filtered/plot_samplers.py`, `sampler_filtered/plot_legend_explicit.py` |
| Identities resolved (bottom row of the annotation figure) | `identity_resolution/analyse_seeds.py --out lodo_seeds012`, `identity_resolution/plot_fig6_identity_row.py` |
| Annotation table (main text) | `lodo_hitl/hitl_table.py` |
| Pseudo-label quality (SI) | `revision_cheap/pseudo_label_stats.py` |
| Additive fusion and sensitivity to s (SI) | `head_tuning/grid_additive.sh`, `fusion_hitl/fusion_w.py`, `revision_cheap/fusion_s.py --heads lodo`, `revision_cheap/fusion_additive_retuned.py` |
| DBSCAN radius table and sensitivity (SI) | `lodo_hitl/si_eps_lodo.py`; `eps_sweep/analyse.py`, `eps_sweep/plot_si_figure.py --curves-only` |
| Selected hyperparameters and their sensitivity (SI) | `head_tuning/si_lodo_hparams.py`, `revision_cheap/plot_hparam_sensitivity_selected.py` |
| Hard speed threshold (SI) | `revision_cheap/speed_filter.py` |
| Imperfect expert (SI) | `noisy_oracle/plot_si.py --heads lodo` |
| Computational cost and scaling (SI) | `revision_cheap/timing.py` |
| Comparison of samplers (SI) | `sampler_filtered/text_numbers/si_samplers_table.py`, `sampler_filtered/why_greedy/gain_vs_quality/gain_vs_quality.py`, `plot_gain_vs_quality.py` |

Paths are relative to `outputs/`. Some tables in the paper were formatted by hand from these scripts' output.

## Practical notes

- Ground truth, `S_loc` and the similarity matrices are dense N×N arrays, so memory grows with the square of the number of images.
- Seeds fix the head initialisation and SPAL training. ConfSPAL runs can still differ between runs with the same seed and GPU (by up to about 10% of the matches found at a given budget), which is why the paper averages three seeds.
- Camera-level head (annotation): negative similarities are clipped to 0 in the loss; for top-k they are not.

## License

Apache 2.0, see [LICENSE](LICENSE).
