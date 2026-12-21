#!/usr/bin/env bash
# Sampler comparison on the cleaned data (multi-animal crops left out): greedy and vanilla SPAL for the image-only
# backbone and the fused baseline (same label-free eps as their ConfSPAL runs in outputs/full_hitl_filtered, full
# budget). The two heads' greedy and SPAL runs are launched by outputs/lodo_annotation/launch.sh.
#
#   setsid nohup bash outputs/sampler_filtered/launch.sh > outputs/sampler_filtered/logs/launch.out 2>&1 &
#
# Greedy is deterministic given the scores, so the baseline and backbone x S_loc need one run. Vanilla SPAL is
# stochastic: three seeds.
# Greedy is mostly CPU (argmax over the unlabelled pairs), so it runs more jobs at once than SPAL.
set -uo pipefail
cd "$(dirname "$0")/../.."  # repo root

export GPU=${GPU:-2} MAX_QUERIES=0 EPS_FILE=outputs/full_hitl_filtered/rule_eps_original.json
export DATASETS=${DATASETS:-"SpottedHyenaID415 LeopardID102 SpottedHyenaID109"}
BB_MAIN=${BB_MAIN:-"megad miewid"}
BB_SI=${BB_SI:-"dinov2"}
OUT=outputs/sampler_filtered

greedy() {  # $1: backbones
    OUT_DIR=$OUT/runs/greedy LOG_DIR=$OUT/logs/greedy NAME_PREFIX=smpg_ EXTRA_ARGS="--sampler greedy" MAX_JOBS=8 \
        BACKBONES="$1" VARIANTS="baseline backbone_sloc" SEEDS=0 bash outputs/eps_ablation/launch.sh
}
spal() {  # $1: backbones
    OUT_DIR=$OUT/runs/spal LOG_DIR=$OUT/logs/spal NAME_PREFIX=smps_ EXTRA_ARGS="--sampler spal" MAX_JOBS=${SPAL_JOBS:-4} \
        BACKBONES="$1" VARIANTS="baseline backbone_sloc" SEEDS="0 1 2" bash outputs/eps_ablation/launch.sh
}

echo "== greedy, $BB_MAIN $BB_SI  $(date)"; greedy "$BB_MAIN $BB_SI"
echo "== SPAL, $BB_MAIN  $(date)";          spal "$BB_MAIN"
echo "== SPAL, $BB_SI  $(date)";            spal "$BB_SI"
echo "== all done  $(date)"
