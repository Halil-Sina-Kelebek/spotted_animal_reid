#!/usr/bin/env bash
# Runs analyse.py twice, unattended: once all 96 head runs (spotted_lodo, d2k_lodo) exist -> analysis/heads_<time>,
# and once launch.sh has finished (baselines included) -> analysis/final_<time>.
#   (setsid nohup bash outputs/eps_sweep/after.sh > outputs/eps_sweep/logs/after.out 2>&1 < /dev/null &)
set -uo pipefail
cd "$(dirname "$0")/../.."  # repo root
D=outputs/eps_sweep
analyse() {
    docker run --rm --cpus 4 -u "$(id -u):$(id -g)" -e HOME=/tmp -e MPLCONFIGDIR=/tmp -v "$PWD":/work -w /work \
        ghcr.io/astral-sh/uv:python3.12-bookworm /work/.venv-docker/bin/python "$D/analyse.py" --out "/work/$D/analysis/$1"
}
heads=$(grep -c -E "spotted_lodo|d2k_lodo" "$D"/jobs_*.txt | awk -F: '{s+=$2} END {print s}')
while (( $(ls "$D"/runs/x*/*_{spotted,d2k}_lodo_rule_s*.json 2>/dev/null | wc -l) < heads )); do
    pgrep -f eps_sweep/launch.sh > /dev/null || break
    sleep 300
done
echo "$(date '+%F %T') heads: $(ls "$D"/runs/x*/*_{spotted,d2k}_lodo_rule_s*.json 2>/dev/null | wc -l) of $heads"
analyse "heads_$(date +%Y%m%d_%H%M)"
while pgrep -f eps_sweep/launch.sh > /dev/null; do sleep 300; done
echo "$(date '+%F %T') sweep finished"
analyse "final_$(date +%Y%m%d_%H%M)"
echo "$(date '+%F %T') done"
