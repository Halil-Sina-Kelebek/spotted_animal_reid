#!/usr/bin/env bash
# Imperfect expert (reviewer 2): full-budget ConfSPAL runs with a simulated expert that answers wrongly with
# probability p (run_eps.py --oracle-noise), each run logging its queries and the SPAL embedding's top-k every
# 10 epochs. Multi-animal crops left out; eps from the cluster-size rule, as outputs/full_hitl_filtered.
# One launcher per noise level, in parallel (JOBS_PER_LEVEL runs each); finished runs are skipped. Then analyse.py.
#
#   setsid nohup bash outputs/noisy_oracle/launch.sh > outputs/noisy_oracle/logs/launch.out 2>&1 < /dev/null &
#
# This launches the image-only backbone (MegaDescriptor, LeopardID102 + SpottedHyenaID109, seed 0) -> runs/<setting>/.
# The two heads' runs, with the same settings, are launched by outputs/lodo_annotation/launch.sh -> runs_lodo/.
set -uo pipefail
cd "$(dirname "$0")/../.."  # repo root
export GPU=${GPU:-2}
# SETTINGS: error rate:kind[:check] per launcher; kind sym (both errors) or miss (missed matches only); check: verify
# merges (run_eps.py --verify-merges). Output folder runs/p<rate>_<kind>[_check].
SETTINGS=${SETTINGS:-"0:sym 0:sym:check 0.05:sym 0.1:sym 0.125:sym 0.05:miss 0.1:miss 0.125:miss 0.05:sym:check 0.1:sym:check 0.125:sym:check"}
JOBS_PER_LEVEL=${JOBS_PER_LEVEL:-3}
export DATASETS=${DATASETS:-"LeopardID102 SpottedHyenaID109"}
export BACKBONES=${BACKBONES:-megad}
export VARIANTS=${VARIANTS:-"baseline"}
export SEEDS=${SEEDS:-0}
D=outputs/noisy_oracle
grep -q "^drop_multi_animal_crops: true" configs/datasets.yaml || { echo "drop_multi_animal_crops is not true"; exit 1; }
step() { echo "$(date '+%F %T') $*"; }

pids=()
for setting in $SETTINGS; do
    IFS=: read -r p kind check <<< "$setting"
    s="p${p}_${kind}${check:+_check}"
    extra="--oracle-noise $p --noise-kind $kind --topk-every 10${check:+ --verify-merges}"
    mkdir -p "$D/runs/$s" "$D/logs/$s"
    step "launch $s ($extra)"
    MAX_QUERIES=0 MAX_JOBS=$JOBS_PER_LEVEL OUT_DIR=$D/runs/$s LOG_DIR=$D/logs/$s NAME_PREFIX="noisy_${s}_" \
        EPS_FILE=outputs/full_hitl_filtered/rule_eps_original.json EXTRA_ARGS="$extra" \
        bash outputs/eps_ablation/launch.sh > "$D/logs/launcher_$s.out" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
step "runs finished: $(grep -h -c '^done' $D/logs/launcher_*.out | paste -sd+ | bc) done, $(grep -h -c '^FAIL' $D/logs/launcher_*.out | paste -sd+ | bc) failed"
outputs/fig4_revision/run_in_docker.sh $D/analyse.py > "$D/logs/analyse.out" 2>&1 && step "analysis written" \
    || step "analysis failed, see $D/logs/analyse.out"
