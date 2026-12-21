#!/usr/bin/env bash
# Waits for launch_seeds12.sh to finish, then replays seeds 1 and 2 (seed 0 is cached) and writes the 3-seed tables,
# curves, figures and panels to outputs/identity_resolution/lodo_seeds012/ (new folder; nothing is overwritten).
#   setsid nohup bash outputs/identity_resolution/after_seeds12.sh > outputs/identity_resolution/logs/after_seeds12.out 2>&1 < /dev/null & disown
cd "$(dirname "$0")/../.."
until grep -q "^.* finished:" outputs/identity_resolution/logs/launch_seeds12.out; do sleep 120; done
echo "$(date '+%F %T') runs finished: $(tail -1 outputs/identity_resolution/logs/launch_seeds12.out)"
grep -h "^FAIL" outputs/identity_resolution/logs/launch_seeds12.out && echo "some runs failed (see above)"
docker run --rm --name identity_replay_seeds012 -u "$(id -u):$(id -g)" -e HOME=/tmp -e MPLCONFIGDIR=/tmp \
    -v "$PWD":/work -w /work ghcr.io/astral-sh/uv:python3.12-bookworm \
    /work/.venv-docker/bin/python outputs/identity_resolution/analyse_seeds.py --procs 12 \
    --out outputs/identity_resolution/lodo_seeds012
echo "$(date '+%F %T') analysis done"
