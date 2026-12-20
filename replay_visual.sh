#!/usr/bin/env bash
# Re-score the visual runs and redraw all figures in a separate working copy.
set -euo pipefail
cd "$(dirname "$0")"
srcdir="$PWD"
out="$(mktemp -d "${TMPDIR:-/tmp}/geoharness-visual-XXXXXXXX")"
echo "Output directory: $out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
cp -r src data cvpr results weights "$out/"
cd "$out"
mkdir -p cvpr/tables cvpr/figures logs
sha256sum --quiet -c cvpr/experiments/protocol.sha256
for task in count_control direct measure analyze layout; do
    echo "Running $task"
    python "cvpr/experiments/$task.py" >"logs/$task.log"
done
for f in atom.csv atom.json direct.json metrics.json visual_scores.csv diagnostic.json layout.json; do
    cmp "$srcdir/cvpr/experiments/$f" "cvpr/experiments/$f"
done
python cvpr/figures.py
python cvpr/visual_figures.py
for f in motivation pipeline effects examples repair budget renaming; do
    for ext in pdf png svg; do test -s "cvpr/figures/$f.$ext"; done
done
echo "Visual results verified. Figures and tables are in $out/cvpr"
