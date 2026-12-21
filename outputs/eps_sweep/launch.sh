#!/usr/bin/env bash
# DBSCAN eps sweep on the paper's current setup (user OK 2026-12-18 ~07:30): ConfSPAL, full query budget, filtered
# data, hyperparameters selected on the other two datasets; eps = factor x the eps of the paper's own x1 runs
# (make_eps_files.py -> eps/x<factor>.json, refs.csv). The x1 runs already exist and are not rerun.
#   jobs_s415.txt / jobs_small.txt: "factor dataset backbone variant seed", in priority order: the two heads
#   (spotted_lodo = Spotted_cam, d2k_lodo = Spotted_enc; 96 runs), then the image-only backbone (baseline), then
#   backbone x S_loc (backbone_sloc). Factors 0.75 / 1.25: seeds 0-2; 0.5 / 1.5: seed 0.
# Workers: GPU_JOBS on GPU $GPU (the 4090) take SpottedHyenaID415 first, CPU_JOBS CPU workers (2 cores each) take
# LeopardID102 / SpottedHyenaID109 first; each falls back to the other queue when its own is empty.
# Output: runs/x<factor>/<dataset>_<backbone>_<variant>_rule_s<seed>.json (full curves, as every run_eps.py run),
# logs/runs/x<factor>/<name>.log, logs/events.tsv (start/end, device, status per run).
# Finished runs (json exists) and running ones (container epsw_x<factor>_<name>) are skipped, so re-launching resumes.
#   (setsid nohup bash outputs/eps_sweep/launch.sh > outputs/eps_sweep/logs/launch.out 2>&1 < /dev/null &)
# Stop: pkill -f eps_sweep/launch.sh; docker ps -q -f name=epsw_ | xargs -r docker stop
set -uo pipefail
cd "$(dirname "$0")/../.."  # repo root
D=outputs/eps_sweep
IMAGE=ghcr.io/astral-sh/uv:python3.12-bookworm
GPU=${GPU:-2}
GPU_JOBS=${GPU_JOBS:-8}
CPU_JOBS=${CPU_JOBS:-18}
mkdir -p "$D/logs/runs" "$D/queue"
# Fresh queues from the job lists on every launch (the skip checks make repeated lines harmless).
cp "$D/jobs_s415.txt" "$D/queue/s415.txt"
cp "$D/jobs_small.txt" "$D/queue/small.txt"

pop() {  # pop the first line of queue file $1 (atomic across workers)
    ( flock 9; line=$(head -n 1 "$1"); [[ -n $line ]] && sed -i '1d' "$1"; printf '%s' "$line" ) 9>"$1.lock"
}
event() { printf '%s\t%s\n' "$(date '+%F %T')" "$*" >> "$D/logs/events.tsv"; }

runone() {  # kind factor dataset backbone variant seed
    local kind=$1 f=$2 ds=$3 bb=$4 var=$5 seed=$6
    local name="${ds}_${bb}_${var}_rule_s${seed}" out="$D/runs/x$f" log="$D/logs/runs/x$f"
    local cname="epsw_x${f}_${name}"
    [[ -f $out/$name.json ]] && return
    [[ -n $(docker ps -q -f "name=^${cname}\$") ]] && return
    mkdir -p "$out" "$log"
    local dev_args=() py_dev=cuda
    if [[ $kind == cpu ]]; then
        dev_args=(--cpus 2 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2); py_dev=cpu
    else
        dev_args=(--gpus "device=$GPU")
    fi
    event "start	$kind	x$f	$name"
    if docker run --rm --name "$cname" "${dev_args[@]}" -u "$(id -u):$(id -g)" -e HOME=/tmp -e MPLCONFIGDIR=/tmp \
        -v "$PWD":/work -w /work "$IMAGE" /work/.venv-docker/bin/python outputs/eps_ablation/run_eps.py \
        --dataset "$ds" --backbone "$bb" --variant "$var" --eps-file "$D/eps/x$f.json" --seed "$seed" \
        --max-queries 0 --out-dir "$out" --sampler confspal --device "$py_dev" > "$log/$name.log" 2>&1 < /dev/null
    then event "done	$kind	x$f	$name"
    else event "FAIL	$kind	x$f	$name"
    fi
}

worker() {  # kind first-queue second-queue
    local kind=$1 job
    while :; do
        job=$(pop "$D/queue/$2.txt")
        [[ -z $job ]] && job=$(pop "$D/queue/$3.txt")
        [[ -z $job ]] && break
        # shellcheck disable=SC2086
        runone "$kind" $job
    done
}

echo "$(date '+%F %T') start: $GPU_JOBS GPU workers (GPU $GPU), $CPU_JOBS CPU workers"
for ((i = 0; i < GPU_JOBS; i++)); do worker gpu s415 small & sleep 2; done
for ((i = 0; i < CPU_JOBS; i++)); do worker cpu small s415 & sleep 2; done
wait
echo "$(date '+%F %T') finished: $(ls "$D"/runs/x*/*.json 2>/dev/null | wc -l) of $(cat "$D"/jobs_*.txt | wc -l) run files"
