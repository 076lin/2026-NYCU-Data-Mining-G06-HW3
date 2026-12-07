#!/bin/bash
# Re-run every LightGCN / MF experiment on the NEW preprocessing (../eda = the SteamSpy-backfilled version). Results -> results_new/
#   1. filter the review cache with eda_new's drop list (must match train+valid+test row counts)
#   2. run_converge.sh  (valid: learning rate on the baseline, all negative-sampling variants, embeddings)
#   3. run_test.sh      (test: fixed lr / epochs from step 2, embeddings)
#   4. run_rerank.sh    (final reranker + ablations + baselines, valid CV and test; summary tables; case studies)
# Usage: nohup ./run_new.sh > logs/run_new.txt 2>&1 &
set -e
L="$(cd "$(dirname "$0")" && pwd)"
DEFAULT_PY=python3; [ -x "$L/.venv/bin/python" ] && DEFAULT_PY="$L/.venv/bin/python"
export PY="${PY:-$DEFAULT_PY}"
export EDA="${EDA:-$L/../eda}" CACHE="$L/data_new/cache" DATA="$L/data_new" RES="$L/results_new" FEAT="$L/features_new"
cd "$L"; mkdir -p logs "$RES"
[ -f "$CACHE/app_id.npy" ] || $PY src/filter_cache.py "$EDA" "$CACHE"
./run_converge.sh
./run_test.sh
./run_rerank.sh
echo "$(date +%H:%M) ALL NEW RUNS DONE"
