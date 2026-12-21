#!/usr/bin/env bash
# Run a python script with the project .venv inside the uv container.
# The images are on local disk (configs/datasets.yaml data_root), so the CIFS share is not mounted by default (it hung
# and went down on 2026-12-09/10). MOUNT_SHARE=1 mounts it read-only with group `ori` (owner of the files there); needed
# for scripts that read the HotSpotter scores (configs/datasets.yaml `hotspotter` paths), e.g. compute_curves.py.
set -euo pipefail
cd "$(dirname "$0")/../.."
IMAGE=ghcr.io/astral-sh/uv:python3.12-bookworm
GPU=${GPU:-0}
share_args=()
if [[ ${MOUNT_SHARE:-0} == 1 ]]; then
    DATA_GID=$(stat -c %g /mnt/scratchdata/halil/datasets/data/preprocessed/Preprocessed_masked_LeopardID102)
    share_args=(--group-add "$DATA_GID" -v /mnt/scratchdata:/mnt/scratchdata:ro)
fi
exec docker run --rm --gpus "device=$GPU" -u "$(id -u):$(id -g)" "${share_args[@]}" \
    -e HOME=/tmp -e MPLCONFIGDIR=/tmp \
    -v "$PWD":/work \
    -w /work "$IMAGE" /work/.venv-docker/bin/python "$@"
