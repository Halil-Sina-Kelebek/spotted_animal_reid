#!/usr/bin/env bash
# Head hyperparameters re-selected for the additive fusion (grid_additive.py; approved 2026-12-14), on the 4090 (GPU 2)
# once the LODO annotation queue there (outputs/lodo_annotation/launch.sh, PID given as $1) has finished:
# stage 1 of the grid for MegaDescriptor and MiewID x {Spotted_cam, Spotted_enc} (4 processes), then the
# leave-one-dataset-out choice of (setting, w), then the chosen heads on the held-out datasets with 5 seeds.
#   setsid nohup bash outputs/head_tuning/grid_additive.sh <pid> > outputs/head_tuning/logs/grid_additive.out 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/../.."  # repo root
grep -q "^drop_multi_animal_crops: true" configs/datasets.yaml || { echo "drop_multi_animal_crops is not true"; exit 1; }
export GPU=${GPU:-2}  # GPU=0 on 2026-12-14 (user: "start it now on the idle GPU")
L=outputs/head_tuning/logs
py() { outputs/fig4_revision/run_in_docker.sh "$@"; }
if [[ -n ${1:-} ]]; then
    echo "$(date '+%F %T') waiting for PID $1 (LODO annotation queue on GPU 2)"
    while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi
echo "$(date '+%F %T') stage 1 (4 processes)"
pids=()
for bb in megad miewid; do for head in spotted d2k; do
    py outputs/head_tuning/grid_additive.py --backbones $bb --heads $head > $L/grid_additive_${bb}_${head}.out 2>&1 &
    pids+=($!)
done; done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[[ $fail == 0 ]] || { echo "$(date '+%F %T') a grid process failed, see $L/grid_additive_*.out"; exit 1; }
echo "$(date '+%F %T') select"
py outputs/head_tuning/grid_additive.py --select || exit 1
echo "$(date '+%F %T') evaluate"
py outputs/head_tuning/grid_additive.py --evaluate || exit 1
echo "$(date '+%F %T') done"
