#!/bin/bash
# TEST stage for LightGCN, run once. Results -> $RES/lgcn_test/
#   history = everything before 2022-07-01 (train + valid), questions = test_questions.csv
#   No checkpoint selection on test: each model uses the learning rate and the number of epochs that were best
#   on VALID (read from $RES/valid_conv/, written by run_converge.sh), and is evaluated once at the end.
#   Embeddings are saved for the reranker (rerank_features.py --emb).
# Paths (env vars): EDA, CACHE, DATA, RES — same as run_converge.sh
# Usage: nohup ./run_test.sh > logs/run_test.txt 2>&1 &
set -e
L="$(cd "$(dirname "$0")" && pwd)"
E="${EDA:-$L/../eda}"; CACHE="${CACHE:-$E/splits/_cache}"; DATA="${DATA:-$L/data}"; RES="${RES:-$L/results}"
DEFAULT_PY=python3; [ -x "$L/.venv/bin/python" ] && DEFAULT_PY="$L/.venv/bin/python"
PY="${PY:-$DEFAULT_PY}"
OUT="$RES/lgcn_test"; LOGS="$RES/logs/test"; CONV="$RES/valid_conv"
COMMON=(--data "$DATA/test_data.npz" --cache "$CACHE" --splits "$E/splits" --evaldir "$E/scripts" --out "$OUT" --stage test)
cd "$L"; mkdir -p "$LOGS" "$OUT"
[ -f "$DATA/test_data.npz" ] || $PY src/prep_valid.py "$CACHE" "$E/splits" "$DATA/test_data.npz" 300000 test | tee "$LOGS/prep_test.txt"
LG=$($PY -c "print(open('$CONV/chosen_lr.txt').read().split('lgcn=')[1].split()[0])")
for b in random pop pop_recent; do $PY src/train_eval.py "${COMMON[@]}" --model $b; done
for v in L0 H S P; do
  ep=$($PY -c "import json; print(json.load(open('$CONV/lgcn_${v}_lr${LG}.json'))['best_epoch'])")
  echo "$(date +%H:%M) start lgcn $v lr=$LG epochs=$ep (best on valid)"
  $PY src/train_eval.py "${COMMON[@]}" --model lgcn --variant $v --lr "$LG" --bs 65536 --epochs "$ep" --save_emb \
      > "$LOGS/lgcn_$v.txt" 2>&1 &
done
wait
$PY src/summarize.py "$OUT" | tee "$OUT/summary.md"
echo "$(date +%H:%M) TEST DONE"
