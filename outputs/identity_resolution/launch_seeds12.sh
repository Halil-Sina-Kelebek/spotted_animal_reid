#!/usr/bin/env bash
# Identity figure, seeds 1 and 2 (requested 2026-12-14; seed 0 exists): ConfSPAL, full budget, question log on
# (--topk-every 10), exactly the settings of the seed-0 runs:
#   heads   spotted_lodo (cap-rule eps of its LODO head, outputs/lodo_hitl/rule_eps_lodo.json) and d2k_lodo (FACTORS=1,
#           the submitted eps) -> outputs/lodo_annotation/runs_identity   (as lodo_annotation/launch.sh "identity")
#   fused / image-only baselines backbone_sloc, baseline (outputs/full_hitl_filtered/rule_eps_original.json)
#           -> outputs/identity_resolution/runs                          (as launch_baselines.sh)
# 3 datasets x 3 backbones x 4 methods x 2 seeds = 72 runs on GPU 2 (the 4090), SpottedHyenaID415 first (longest).
# Finished runs are skipped (eps_ablation/launch.sh), so it can be restarted; seed-0 files are never touched.
#   setsid nohup bash outputs/identity_resolution/launch_seeds12.sh > outputs/identity_resolution/logs/launch_seeds12.out 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/../.."  # repo root
grep -q "^drop_multi_animal_crops: true" configs/datasets.yaml || { echo "drop_multi_animal_crops is not true"; exit 1; }
D=outputs/identity_resolution
GPU=${GPU:-2}
JOBS=${JOBS:-8}
SEEDS_TO_RUN=${SEEDS_TO_RUN:-"1 2"}
q=$D/queue_seeds12.txt
: > $q
for ds in SpottedHyenaID415 LeopardID102 SpottedHyenaID109; do
    for seed in $SEEDS_TO_RUN; do
        for bb in megad miewid dinov2; do
            echo "GPU=$GPU MAX_QUERIES=0 MAX_JOBS=1 EPS_FILE=outputs/lodo_hitl/rule_eps_lodo.json OUT_DIR=outputs/lodo_annotation/runs_identity LOG_DIR=outputs/lodo_annotation/runs_identity/logs NAME_PREFIX=lid_ DATASETS=$ds BACKBONES=$bb VARIANTS=spotted_lodo SEEDS=$seed EXTRA_ARGS='--topk-every 10' bash outputs/eps_ablation/launch.sh" >> $q
            echo "GPU=$GPU MAX_QUERIES=0 MAX_JOBS=1 FACTORS=1 OUT_DIR=outputs/lodo_annotation/runs_identity LOG_DIR=outputs/lodo_annotation/runs_identity/logs NAME_PREFIX=lid_ DATASETS=$ds BACKBONES=$bb VARIANTS=d2k_lodo SEEDS=$seed EXTRA_ARGS='--topk-every 10' bash outputs/eps_ablation/launch.sh" >> $q
            for var in backbone_sloc baseline; do
                echo "GPU=$GPU MAX_QUERIES=0 MAX_JOBS=1 EPS_FILE=outputs/full_hitl_filtered/rule_eps_original.json OUT_DIR=$D/runs LOG_DIR=$D/logs NAME_PREFIX=idb_ DATASETS=$ds BACKBONES=$bb VARIANTS=$var SEEDS=$seed EXTRA_ARGS='--topk-every 10' bash outputs/eps_ablation/launch.sh" >> $q
            done
        done
    done
done
echo "$(date '+%F %T') queued: $(wc -l < $q) runs on GPU $GPU"
xargs -P $JOBS -d '\n' -I{} bash -c '{}' < $q
echo "$(date '+%F %T') finished: $(ls outputs/lodo_annotation/runs_identity/*_s[12].json $D/runs/*_s[12].json 2>/dev/null | wc -l) seed-1/2 run files"
