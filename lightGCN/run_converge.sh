#!/bin/bash
# Train to convergence, VALID stage. Results -> $RES/valid_conv/
#   stage 0: baselines (random / pop / pop_recent)
#   stage 1: pick the learning rate on the BASELINE (L0) only, per model
#   stage 2: run every variant (H S P A B) with L0's learning rate   (conservative: tuned for the baseline)
# Each run keeps the checkpoint with the best valid NDCG@10 (same rule for every method).
# LightGCN runs also save their embeddings (used as reranking features).
# Paths (env vars): EDA (default ../eda), CACHE (default $EDA/splits/_cache), DATA (default ./data), RES (default ./results)
# Usage: nohup ./run_converge.sh > logs/run_converge.txt 2>&1 &
set -e
L="$(cd "$(dirname "$0")" && pwd)"
E="${EDA:-$L/../eda}"; CACHE="${CACHE:-$E/splits/_cache}"; DATA="${DATA:-$L/data}"; RES="${RES:-$L/results}"
DEFAULT_PY=python3; [ -x "$L/.venv/bin/python" ] && DEFAULT_PY="$L/.venv/bin/python"
PY="${PY:-$DEFAULT_PY}"
OUT="$RES/valid_conv"; LOGS="$RES/logs/conv"
PAR="${PAR:-3}"                                   # runs at the same time on the GPU
LGCN_LRS="${LGCN_LRS:-2e-3 5e-3 1e-2}"; LGCN_ARGS=(--epochs "${LGCN_EPOCHS:-80}" --bs 65536 --save_emb)
MF_LRS="${MF_LRS:-5e-3 1e-2 2e-2}";     MF_ARGS=(--epochs "${MF_EPOCHS:-80}" --bs 16384)
COMMON=(--data "$DATA/valid_data.npz" --cache "$CACHE" --splits "$E/splits" --evaldir "$E/scripts" --out "$OUT")
cd "$L"; mkdir -p "$LOGS" "$OUT"
[ -f "$DATA/valid_data.npz" ] || $PY src/prep_valid.py "$CACHE" "$E/splits" "$DATA/valid_data.npz" 300000 valid | tee "$LOGS/prep_valid.txt"

run() {   # run <model> <variant> <lr> : background job, at most $PAR at once
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n 2>/dev/null || wait; done
  local extra; [ "$1" = lgcn ] && extra=("${LGCN_ARGS[@]}") || extra=("${MF_ARGS[@]}")
  echo "$(date +%H:%M) start $1 $2 lr=$3"
  $PY src/train_eval.py "${COMMON[@]}" --model "$1" --variant "$2" --lr "$3" --tag "_lr$3" "${extra[@]}" \
      > "$LOGS/$1_$2_lr$3.txt" 2>&1 &
}
best_lr() {   # best_lr <model> <lrs...> : lr whose L0 run has the highest valid NDCG@10
  local m=$1; shift
  $PY -c "import json,sys; m=sys.argv[1]; lrs=sys.argv[2:]
s={lr: json.load(open(f'$OUT/{m}_L0_lr{lr}.json'))['NDCG@10'] for lr in lrs}
print(max(s, key=s.get))" "$m" "$@"
}

for b in random pop pop_recent; do $PY src/train_eval.py "${COMMON[@]}" --model $b; done

for lr in $LGCN_LRS; do run lgcn L0 "$lr"; done
for lr in $MF_LRS;   do run mf   L0 "$lr"; done
wait
LG=$(best_lr lgcn $LGCN_LRS); MF=$(best_lr mf $MF_LRS)
echo "lgcn=$LG mf=$MF" > "$OUT/chosen_lr.txt"; echo "$(date +%H:%M) chosen lr: lgcn=$LG mf=$MF"

for v in H S P A B; do run lgcn "$v" "$LG"; done
for v in H S P A B; do run mf   "$v" "$MF"; done
wait
$PY src/summarize.py "$OUT" | tee "$OUT/summary.md"
echo "$(date +%H:%M) CONVERGE DONE"
