#!/usr/bin/env bash
# Reproduce every table, figure and number of the paper.  About 5 minutes on a 4-core VM.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # avoids thread oversubscription
export RISKGATE_DATA=${RISKGATE_DATA:-$PWD/data}
export RISKGATE_CACHE=${RISKGATE_CACHE:-$PWD/cache}
export RISKGATE_RESULTS=${RISKGATE_RESULTS:-$PWD/results}
OUT=${1:-$PWD/paper_generated}
bash scripts/download_data.sh "$RISKGATE_DATA"
cd scripts
python3 build_cache.py "$RISKGATE_DATA" "$RISKGATE_CACHE"
python3 run_experiments.py
python3 run_ncal.py
python3 run_online.py
python3 run_benchmark.py
python3 run_latency.py
python3 make_figures.py "$OUT/figures"
python3 make_tables.py "$OUT/generated"
python3 ../tests/test_core.py
echo "done: copy $OUT/figures and $OUT/generated next to main.tex"
