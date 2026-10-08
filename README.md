# Spotted

Location-informed, human-in-the-loop animal re-identification for camera-trap surveys.

Spotted helps an expert sort camera-trap images of individually patterned animals (leopards, spotted hyenas) into individuals with as few pairwise comparisons as possible. It combines two signals:

- **Appearance**: similarity between features from a frozen re-identification backbone ([MegaDescriptor-L-384](https://huggingface.co/BVRA/MegaDescriptor-L-384) or [MiewID-msv3](https://huggingface.co/conservationxlabs/miewid-msv3)), refined by a small head trained on location pseudo-labels.
- **Location**: whether two sightings are physically possible for one animal, given the distance between the two cameras and the time between the photos.

The fused score ranks image pairs for the expert to confirm or reject. Each answer is propagated to every pair it implies, so one "match" or "no match" can label many pairs at once.

## How it works

1. **Preprocess** (optional). GroundingDINO detects each animal and SAM2 segments it. The crop is histogram-equalised, matched to a reference image's colours, and masked.
2. **Extract features** with a frozen backbone, once per dataset and backbone.
3. **Spatio-temporal score** `S_loc(i, j) = exp(-s · Δx_ij / Δt_ij)`, using min-max normalised camera distance `Δx` and time gap `Δt`. It is 1 for pairs from the same camera and close to 0 for pairs taken far apart at nearly the same time ([spotted/location.py](spotted/location.py)).
4. **Location head**. A residual bottleneck head on the frozen features is trained to pull `S_loc = 1` pairs together and push `S_loc = 0` pairs apart. Its cosine similarity is `S_im` ([spotted/head.py](spotted/head.py)).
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
archive/                 the previous, pre-refactor code; not used by spotted/ or scripts/
outputs/                 everything the scripts write (git-ignored)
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

Writes `outputs/features/LeopardID102_megad.npz`, with the features and the image list. Later steps check the image list and refuse to use features extracted from a different set of images, so re-run this step whenever the dataset folder changes.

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

## Differences from the paper's text

- The location loss pulls positive pairs towards **0.7**, not 1 as in Eq. 4 (`positive_target` in [spotted/head.py](spotted/head.py)).
- For annotation, the location head is trained with negative similarities clipped to 0 in the loss; for top-k it is not.

## Practical notes

- Ground truth, `S_loc` and the similarity matrices are dense N×N arrays, so memory grows with the square of the number of images.
- Seeds fix the head initialisation and SPAL training. Results can still vary slightly between GPUs.
- The code in [archive/](archive/) is the previous version of the project and is kept for reference only.

## License

Apache 2.0, see [LICENSE](LICENSE).
