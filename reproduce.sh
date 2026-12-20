#!/usr/bin/env bash
# Keep original evidence immutable. A new directory is used even for a CPU-only run.
set -eo pipefail
base="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "$base"
mode="${1:-cached}"
case "$mode" in fresh|cached) ;; *) echo 'usage: ./reproduce.sh [cached|fresh]' >&2; exit 2 ;;esac
dst="$(mktemp -d "${ARIS_OUTPUT:-$base/..}/qwen-$mode-XXXXXXXX")"
echo "$dst"
cp -r src data idea-stage refine-logs env.sh aris-geo run_*.sh "$dst/"
mkdir -p "$dst"/{results,logs,review-stage,weights}
cp results/*.sha256 "$dst/results/"
if [[ "$mode" == cached ]]; then cp -r results weights "$dst/";fi
cd "$dst";source env.sh
ARIS_REPO="${ARIS_REPO:-$base/../../../Auto-claude-code-research-in-sleep}"
state(){
 if [[ -f "$ARIS_REPO/tools/run_state.py" ]];then
    python "$ARIS_REPO/tools/run_state.py" "$@" >/dev/null
 fi
}
state start . rerun --phases experiment-bridge,experiment-audit --executor Qwen/Qwen3.5-4B
state set . rerun experiment-bridge running
if [[ "$mode" == fresh ]]; then
    for split in dev test;do python src/candidates.py "$split";done
    python src/coalitions.py
    # The two sharded scripts use physical GPUs 0..3
    bash run_direct.sh
    bash run_control.sh
    export CUDA_VISIBLE_DEVICES="${GEOMETRY_GPU:-0}"
    for feature in 0 1;do python src/context.py "$feature";done
    for name in train choice_check vision perception rename canonical fit_canonical;do python "src/$name.py" > "logs/$name.log" 2>&1;done
fi
python src/eval.py > logs/eval.log
state set . rerun experiment-bridge done --artifact results/metrics.json
state set . rerun experiment-audit running
for name in audit budget stability;do python "src/$name.py" > "logs/$name.log";done
if [[ "$mode" == cached ]];then
    for file in metrics.json predictions.jsonl scores.csv audit.json budget.json stability.json;do cmp "results/$file" "$base/results/$file";done
    echo 'Cached predictions, scores, uncertainty, replay and interventions verified'
else
    python src/review.py >logs/review.log 2>&1
fi
state set . rerun experiment-audit done --artifact results/audit.json
state accept . rerun experiment-audit --reviewer deterministic --verdict-id "sha256-$(sha256sum results/audit.json|cut -d' ' -f1)"
