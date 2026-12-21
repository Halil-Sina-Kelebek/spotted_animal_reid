#!/usr/bin/env bash
# Reruns with the multi-animal crops left out (configs/datasets.yaml: drop_multi_animal_crops: true), on one GPU:
#   1. grid search of the pre-training hyperparameters, Spotted head and D2k head, one setting per backbone
#      (outputs/head_tuning/grid.py; 6 processes: backbone x head), in the background
#   2. eps rule (label-free, largest cluster <= 50) for the fused baseline (backbone_sloc) and the backbone (baseline)
#      -> outputs/eps_selection_filtered, copied to rule_eps_original.json here
#   3. full-budget ConfSPAL runs of those two methods, 3 backbones x 3 datasets x 3 seeds, in the background
#   4. when the grid is done: select the settings, eps rule for spotted_tuned (Spotted_cam with the setting chosen on
#      all three datasets) and its full-budget runs; lodo_hitl/pipeline.sh adds the datasets whose held-out setting
#      differs, and the Spotted_enc runs
#   5. wait until all runs are done
# Nothing earlier is overwritten. Run it detached:
#
#   setsid nohup bash outputs/full_hitl_filtered/pipeline.sh > outputs/full_hitl_filtered/logs/pipeline.out 2>&1 < /dev/null &
#
# Stop everything: pkill -f full_hitl_filtered/pipeline.sh; pkill -f eps_ablation/launch.sh;
#                  docker ps -q -f name=^eps_ | xargs -r docker stop; pkill -f head_tuning/grid.py
set -uo pipefail
cd "$(dirname "$0")/../.."  # repo root
export GPU=${GPU:-2}
D=outputs/full_hitl_filtered
EPS=outputs/eps_selection_filtered
MAX_JOBS=${MAX_JOBS:-8}
mkdir -p "$D/logs/runs" "$EPS" outputs/head_tuning/logs
step() { echo "$(date '+%F %T') $*"; }
py() { outputs/fig4_revision/run_in_docker.sh "$@"; }
launch() {  # $1 variants, $2 eps file, $3 log name
    MAX_QUERIES=0 MAX_JOBS=$MAX_JOBS OUT_DIR=$D/runs LOG_DIR=$D/logs/runs EPS_FILE=$2 BACKBONES="megad miewid dinov2" \
        VARIANTS="$1" bash outputs/eps_ablation/launch.sh > "$D/logs/$3.out" 2>&1 &
}
grep -q "^drop_multi_animal_crops: true" configs/datasets.yaml || { step "drop_multi_animal_crops is not true"; exit 1; }

step "1. grid search (background)"
grid_pids=()
for bb in megad miewid dinov2; do
    for head in spotted d2k; do
        py outputs/head_tuning/grid.py --backbones "$bb" --heads "$head" > "outputs/head_tuning/logs/grid_${bb}_${head}.out" 2>&1 &
        grid_pids+=($!)
    done
done

step "2. eps rule: backbone_sloc, baseline"
py outputs/eps_selection/select_eps.py --out-dir "$EPS" --variants backbone_sloc,baseline \
    > "$D/logs/eps_original.out" 2>&1 || { step "eps selection failed, see $D/logs/eps_original.out"; exit 1; }
cp "$EPS/rule_eps.json" "$D/rule_eps_original.json"

step "3. full-budget runs: backbone_sloc, baseline (background)"
launch "backbone_sloc baseline" "$D/rule_eps_original.json" launcher_original

step "4. waiting for the grid search"
fail=0
for p in "${grid_pids[@]}"; do wait "$p" || fail=1; done
[[ $fail == 0 ]] || { step "a grid process failed, see outputs/head_tuning/logs (the baseline runs keep running)"; exit 1; }
py outputs/head_tuning/grid.py --select > outputs/head_tuning/logs/select.out 2>&1 \
    || { step "selection failed, see outputs/head_tuning/logs/select.out"; exit 1; }
py outputs/eps_selection/select_eps.py --out-dir "$EPS" --variants spotted_tuned \
    > "$D/logs/eps_tuned.out" 2>&1 || { step "eps selection (tuned) failed, see $D/logs/eps_tuned.out"; exit 1; }
cp "$EPS/rule_eps.json" "$D/rule_eps_tuned.json"
cp outputs/head_tuning/selected.json "$D/selected_hparams.json"
step "   full-budget runs: spotted_tuned (background)"
launch "spotted_tuned" "$D/rule_eps_tuned.json" launcher_tuned

step "5. waiting for all runs"
wait
step "done"
