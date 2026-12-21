#!/usr/bin/env bash
# Full-budget ConfSPAL runs of the two heads with the hyperparameters chosen on the other two datasets
# (outputs/head_tuning/selected.json, "lodo_seed0"), so no label of the annotated dataset is used:
#   1. eps: the cap rule (largest cluster <= 50, outputs/eps_selection/select_eps.py) on the Spotted_cam head
#      (spotted_lodo, seed 0), all datasets and backbones -> rule_eps_lodo.json
#   2. combos.txt: dataset/backbone combinations whose Spotted_cam setting differs from the one chosen on all three
#      datasets. The others have the same head as spotted_tuned, so their runs in outputs/full_hitl_filtered/runs
#      (full_hitl_filtered/pipeline.sh) are used (lodo_hitl/hitl_table.py sources).
#   3. Spotted_cam runs of combos.txt x seeds 0-2 -> runs/
#   4. Spotted_enc (d2k_lodo) at the submitted paper's eps (run_eps.py --factor 1: the configured Spotted eps; DINOv2:
#      the density-matched eps of outputs/d2k_hitl/dinov2_eps.py), 3 datasets x 3 backbones x seeds 0-2 -> runs_paper_eps/
# Perfect expert, multi-animal crops left out, full budget, as outputs/full_hitl_filtered.
#
#   setsid nohup bash outputs/lodo_hitl/pipeline.sh > outputs/lodo_hitl/logs/pipeline.out 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/../.."  # repo root
D=outputs/lodo_hitl
IMAGE=ghcr.io/astral-sh/uv:python3.12-bookworm
GPU=${GPU:-2}
MAX_JOBS=${MAX_JOBS:-8}
SEEDS=${SEEDS:-"0 1 2"}
mkdir -p "$D/eps/figures" "$D/runs" "$D/logs/runs" "$D/runs_paper_eps" "$D/logs/runs_paper_eps"
step() { echo "$(date '+%F %T') $*"; }
run() {
    docker run --rm --name "$NAME" --gpus "device=$GPU" -u "$(id -u):$(id -g)" -e HOME=/tmp -e MPLCONFIGDIR=/tmp \
        -v "$PWD":/work -w /work "$IMAGE" /work/.venv-docker/bin/python "$@"
}

if [[ ! -f $D/rule_eps_lodo.json ]]; then
    step "1. eps rule on the Spotted_cam heads"
    NAME=lodo_eps run outputs/eps_selection/select_eps.py --out-dir "$D/eps" --variants spotted_lodo \
        > "$D/logs/eps.out" 2>&1 || { step "eps selection failed, see $D/logs/eps.out"; exit 1; }
    cp "$D/eps/rule_eps.json" "$D/rule_eps_lodo.json"
fi

step "2. combinations whose held-out Spotted_cam setting differs from the one chosen on all three datasets"
python3 - > "$D/combos.txt" <<'EOF'
import json
s = json.load(open("outputs/head_tuning/selected.json"))
for ds in ("SpottedHyenaID415", "LeopardID102", "SpottedHyenaID109"):  # longest runs first
    for bb in ("megad", "miewid", "dinov2"):
        if s[bb]["spotted"]["lodo_seed0"][ds]["chosen_on_others"] != s[bb]["spotted"]["hparams"]:
            print(ds, bb, "spotted_lodo")
EOF
step "   $(wc -l < "$D/combos.txt") combinations: $(tr '\n' ';' < "$D/combos.txt")"

step "3. Spotted_cam runs ($MAX_JOBS at a time, GPU $GPU)"
while read -r dataset backbone variant; do
    for seed in $SEEDS; do
        name="${dataset}_${backbone}_${variant}_rule_s${seed}"
        [[ -f "$D/runs/$name.json" ]] && { echo "skip  $name (exists)"; continue; }
        [[ -n $(docker ps -q -f "name=^lodo_${name}\$") ]] && { echo "skip  $name (running)"; continue; }
        while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do wait -n || true; done
        echo "start $name"
        NAME="lodo_$name" run outputs/eps_ablation/run_eps.py --dataset "$dataset" --backbone "$backbone" \
            --variant "$variant" --eps-file "$D/rule_eps_lodo.json" --seed "$seed" --max-queries 0 \
            --out-dir "$D/runs" > "$D/logs/runs/$name.log" 2>&1 < /dev/null \
            && echo "done  $name" || echo "FAIL  $name (see $D/logs/runs/$name.log)" &
    done
done < "$D/combos.txt"
wait

step "4. Spotted_enc runs at the submitted eps"
GPU=$GPU MAX_JOBS=$MAX_JOBS MAX_QUERIES=0 DATASETS="SpottedHyenaID415 LeopardID102 SpottedHyenaID109" \
    BACKBONES="megad miewid dinov2" VARIANTS=d2k_lodo FACTORS=1 SEEDS="$SEEDS" OUT_DIR=$D/runs_paper_eps \
    LOG_DIR=$D/logs/runs_paper_eps NAME_PREFIX=lodop_ bash outputs/eps_ablation/launch.sh
step "done: $(ls "$D/runs" | wc -l) Spotted_cam runs, $(ls "$D/runs_paper_eps" | wc -l) Spotted_enc runs"
