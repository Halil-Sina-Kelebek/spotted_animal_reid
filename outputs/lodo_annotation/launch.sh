#!/usr/bin/env bash
# Annotation experiments with the leave-one-dataset-out (LODO) tuned heads (decision 2026-12-13): Spotted_cam
# (spotted_lodo) at the cap-rule eps of its LODO head (outputs/lodo_hitl/rule_eps_lodo.json), Spotted_enc (d2k_lodo)
# at the submitted paper's eps (FACTORS=1). The main ConfSPAL runs already exist (outputs/lodo_hitl). This adds:
#   identity  ConfSPAL, seed 0, query log (--topk-every 10), 3 datasets x 3 backbones -> runs_identity/  (identity figure)
#   noisy     imperfect expert, MegaDescriptor, LeopardID102 + SpottedHyenaID109, seed 0, 11 settings
#             -> outputs/noisy_oracle/runs_lodo/<setting>/
#   spal      vanilla SPAL, 3 seeds -> outputs/sampler_filtered/runs/spal_lodo/     (sampler comparison)
#   greedy    greedy, 3 seeds       -> outputs/sampler_filtered/runs/greedy_lodo/   (CPU-heavy: separate pool)
# One job per eps_ablation/launch.sh call (it skips finished runs), run from a queue with xargs.
#   setsid nohup bash outputs/lodo_annotation/launch.sh > outputs/lodo_annotation/logs/launch.out 2>&1 < /dev/null & disown
set -uo pipefail
cd "$(dirname "$0")/../.."  # repo root
grep -q "^drop_multi_animal_crops: true" configs/datasets.yaml || { echo "drop_multi_animal_crops is not true"; exit 1; }
D=outputs/lodo_annotation
GPU_JOBS=${GPU_JOBS:-8}
CPU_JOBS=${CPU_JOBS:-6}
DATASETS="SpottedHyenaID415 LeopardID102 SpottedHyenaID109"
BACKBONES="megad miewid dinov2"
eps_of() {  # variant -> launch.sh eps settings
    if [[ $1 == spotted_lodo ]]; then echo "EPS_FILE=outputs/lodo_hitl/rule_eps_lodo.json"; else echo "FACTORS=1"; fi
}
job() {  # out_dir prefix dataset backbone variant seed extra_args
    local out=$1 prefix=$2 ds=$3 bb=$4 var=$5 seed=$6 extra=$7
    echo "GPU=2 MAX_QUERIES=0 MAX_JOBS=1 $(eps_of $var) OUT_DIR=$out LOG_DIR=$out/logs NAME_PREFIX=$prefix DATASETS=$ds BACKBONES=$bb VARIANTS=$var SEEDS=$seed EXTRA_ARGS='$extra' bash outputs/eps_ablation/launch.sh"
}
gpu_q=$D/queue_gpu.txt cpu_q=$D/queue_cpu.txt
: > $gpu_q; : > $cpu_q
for ds in $DATASETS; do for bb in $BACKBONES; do for var in spotted_lodo d2k_lodo; do
    job $D/runs_identity lid_ $ds $bb $var 0 "--topk-every 10" >> $gpu_q
done; done; done
for setting in 0:sym 0:sym:check 0.05:sym 0.1:sym 0.125:sym 0.05:miss 0.1:miss 0.125:miss \
               0.05:sym:check 0.1:sym:check 0.125:sym:check; do
    IFS=: read -r p kind check <<< "$setting"
    s="p${p}_${kind}${check:+_check}"
    for ds in LeopardID102 SpottedHyenaID109; do for var in spotted_lodo d2k_lodo; do
        job outputs/noisy_oracle/runs_lodo/$s "lnoisy_${s}_" $ds megad $var 0 \
            "--oracle-noise $p --noise-kind $kind --topk-every 10${check:+ --verify-merges}" >> $gpu_q
    done; done
done
for ds in $DATASETS; do for bb in $BACKBONES; do for var in spotted_lodo d2k_lodo; do for seed in 0 1 2; do
    job outputs/sampler_filtered/runs/spal_lodo lsp_ $ds $bb $var $seed "--sampler spal" >> $gpu_q
    job outputs/sampler_filtered/runs/greedy_lodo lgr_ $ds $bb $var $seed "--sampler greedy" >> $cpu_q
done; done; done; done
mkdir -p $D/runs_identity/logs outputs/sampler_filtered/runs/spal_lodo/logs outputs/sampler_filtered/runs/greedy_lodo/logs
for s in outputs/noisy_oracle/runs_lodo; do :; done
grep -o "OUT_DIR=[^ ]*" $gpu_q | sort -u | sed 's/OUT_DIR=//' | while read o; do mkdir -p $o/logs; done
echo "$(date '+%F %T') queued: $(wc -l < $gpu_q) GPU jobs, $(wc -l < $cpu_q) greedy jobs"
xargs -P $CPU_JOBS -d '\n' -I{} bash -c '{}' < $cpu_q > $D/logs/greedy.out 2>&1 &
cpu_pid=$!
xargs -P $GPU_JOBS -d '\n' -I{} bash -c '{}' < $gpu_q > $D/logs/gpu.out 2>&1
wait $cpu_pid
echo "$(date '+%F %T') done: $(cat $D/logs/gpu.out $D/logs/greedy.out | grep -c '^done') done, $(cat $D/logs/gpu.out $D/logs/greedy.out | grep -c '^FAIL') failed"
