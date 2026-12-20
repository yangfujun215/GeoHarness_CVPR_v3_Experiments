#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source env.sh
mkdir -p cvpr/experiments/{raw,logs,images}
pids=()
for i in {0..7}; do
 CUDA_VISIBLE_DEVICES="$i" python -u cvpr/experiments/visual.py "$i" > "cvpr/experiments/logs/gpu$i.log" 2>&1 &
 pids+=("$!")
done
status=0;for p in "${pids[@]}";do wait "$p" || status=1;done;exit "$status"
