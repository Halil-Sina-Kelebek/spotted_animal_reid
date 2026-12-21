#!/usr/bin/env bash
# Annotation runs (run_eps.py) for every DATASETS x BACKBONES x VARIANTS x FACTORS x SEEDS combination, MAX_JOBS at a
# time in the uv container. eps = factor x configured eps (configs/datasets.yaml), or per setting from EPS_FILE.
# Finished runs are skipped, so the script can be re-run after an interruption. The experiment launchers
# (outputs/*/launch.sh, *pipeline*.sh) call it with their settings, e.g.
#
#   MAX_QUERIES=0 EPS_FILE=outputs/lodo_hitl/rule_eps_lodo.json VARIANTS=spotted_lodo bash outputs/eps_ablation/launch.sh
set -euo pipefail
cd "$(dirname "$0")/../.."  # repo root

IMAGE=ghcr.io/astral-sh/uv:python3.12-bookworm
GPU=${GPU:-2}
MAX_JOBS=${MAX_JOBS:-6}
MAX_QUERIES=${MAX_QUERIES:-0}  # 0: full budget
# SpottedHyenaID415 first: its runs are the longest.
DATASETS=${DATASETS:-"SpottedHyenaID415 LeopardID102 SpottedHyenaID109"}
BACKBONES=${BACKBONES:-"megad miewid"}
VARIANTS=${VARIANTS:-"baseline backbone_sloc"}
FACTORS=${FACTORS:-"1"}
# 3 seeds: ConfSPAL runs are not deterministic (same seed + GPU can differ by ~10% of matches
# found at a given budget), so single runs cannot separate eps effects from run-to-run noise.
SEEDS=${SEEDS:-"0 1 2"}
# The images are on local disk (configs/datasets.yaml data_root: outputs/local_data/preprocessed), so the CIFS share
# is not mounted by default: it hung runs on 2026-12-09 and was down on 2026-12-10, which made every docker run
# fail. MOUNT_SHARE=1 mounts it read-only (with group `ori`, which owns the files there) for runs that need it.
MOUNT_SHARE=${MOUNT_SHARE:-0}
share_args=()
if [[ $MOUNT_SHARE == 1 ]]; then
    DATA_GID=$(stat -c %g /mnt/scratchdata/halil/datasets/data/preprocessed/Preprocessed_masked_LeopardID102)
    share_args=(--group-add "$DATA_GID" -v /mnt/scratchdata:/mnt/scratchdata:ro)
fi
# Where results and logs go (relative to the repo root).
OUT_DIR=${OUT_DIR:-outputs/eps_ablation/runs}
LOG_DIR=${LOG_DIR:-outputs/eps_ablation/logs}
# SPOTTED_CONFIG: another dataset config (relative to the repo root), passed into the container if set.
EXTRA_ARGS=${EXTRA_ARGS:-}  # passed to run_eps.py, e.g. EXTRA_ARGS='--oracle-noise 0.05'
# Container names are <NAME_PREFIX><run name>; launchers running at the same time need different prefixes.
NAME_PREFIX=${NAME_PREFIX:-eps_}
# EPS_FILE: per-setting eps from a JSON (run_eps.py --eps-file) instead of the FACTORS grid; runs are named *_rule_s*.
EPS_FILE=${EPS_FILE:-}
[[ -n $EPS_FILE ]] && FACTORS=rule
mkdir -p "$LOG_DIR"

run() {
    docker run --rm --name "$NAME" --gpus "device=$GPU" -u "$(id -u):$(id -g)" "${share_args[@]}" \
        -e HOME=/tmp -e MPLCONFIGDIR=/tmp ${SPOTTED_CONFIG:+-e SPOTTED_CONFIG=$SPOTTED_CONFIG} \
        -v "$PWD":/work \
        -w /work "$IMAGE" /work/.venv-docker/bin/python "$@"
}

for dataset in $DATASETS; do
    for backbone in $BACKBONES; do
        for variant in $VARIANTS; do
            for factor in $FACTORS; do
                if [[ $factor == rule ]]; then
                    tag=rule; eps_args=(--eps-file "$EPS_FILE")
                else
                    factor=$(printf "%.3f" "$factor")  # matches run_eps.run_path
                    tag="f$factor"; eps_args=(--factor "$factor")
                fi
                for seed in $SEEDS; do
                    name="${dataset}_${backbone}_${variant}_${tag}_s${seed}"
                    [[ -f "$OUT_DIR/$name.json" ]] && { echo "skip  $name (exists)"; continue; }
                    [[ -n $(docker ps -q -f "name=^${NAME_PREFIX}${name}\$") ]] && { echo "skip  $name (running)"; continue; }
                    while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do wait -n || true; done
                    echo "start $name"
                    NAME="${NAME_PREFIX}$name" run outputs/eps_ablation/run_eps.py --dataset "$dataset" --backbone "$backbone" \
                        --variant "$variant" "${eps_args[@]}" --seed "$seed" --max-queries "$MAX_QUERIES" \
                        --out-dir "$OUT_DIR" $EXTRA_ARGS >"$LOG_DIR/$name.log" 2>&1 \
                        && echo "done  $name" || echo "FAIL  $name (see $LOG_DIR/$name.log)" &
                done
            done
        done
    done
done
wait
