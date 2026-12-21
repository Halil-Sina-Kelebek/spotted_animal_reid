#!/usr/bin/env bash
# Logged baseline runs for the identity figure (approved 2026-12-14): image-only (baseline) and backbone x S_loc
# (backbone_sloc), ConfSPAL, seed 0, full budget, cap-rule eps (outputs/full_hitl_filtered/rule_eps_original.json,
# as the unlogged runs in outputs/full_hitl_filtered/runs), question log on (--topk-every 10).
# 16 runs: all 9 dataset x backbone settings of backbone_sloc, and baseline except MegaDescriptor on LeopardID102 and
# SpottedHyenaID109 (logged already: outputs/noisy_oracle/runs/p0_sym). GPU 1 (RTX PRO 6000; user OK 2026-12-14).
#   setsid nohup bash outputs/identity_resolution/launch_baselines.sh > outputs/identity_resolution/logs/launch_baselines.out 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/../.."  # repo root
grep -q "^drop_multi_animal_crops: true" configs/datasets.yaml || { echo "drop_multi_animal_crops is not true"; exit 1; }
D=outputs/identity_resolution
GPU=${GPU:-1}
JOBS=${JOBS:-8}
q=$D/queue_baselines.txt
: > $q
for ds in SpottedHyenaID415 LeopardID102 SpottedHyenaID109; do  # SpottedHyenaID415 first: longest
    for bb in megad miewid dinov2; do
        for var in backbone_sloc baseline; do
            [[ $var == baseline && $bb == megad && $ds != SpottedHyenaID415 ]] && continue
            echo "GPU=$GPU MAX_QUERIES=0 MAX_JOBS=1 EPS_FILE=outputs/full_hitl_filtered/rule_eps_original.json OUT_DIR=$D/runs LOG_DIR=$D/logs NAME_PREFIX=idb_ DATASETS=$ds BACKBONES=$bb VARIANTS=$var SEEDS=0 EXTRA_ARGS='--topk-every 10' bash outputs/eps_ablation/launch.sh" >> $q
        done
    done
done
echo "$(date '+%F %T') queued: $(wc -l < $q) runs on GPU $GPU"
xargs -P $JOBS -d '\n' -I{} bash -c '{}' < $q
echo "$(date '+%F %T') finished"
