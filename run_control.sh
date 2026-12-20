#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
pids=()
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i python -u src/control.py "$i" 4 > "logs/control-$i.log" 2>&1 &
    pids+=($!)
done
err=0; for p in "${pids[@]}"; do wait "$p" || err=1; done;exit "$err"
