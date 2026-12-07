#!/bin/bash
# Reranker: features (with LightGCN scores) -> 5-fold CV on valid -> single test run, for the final model,
# every ablation and the single-signal baselines. CPU only (~10 min). Needs run_converge.sh + run_test.sh first.
# Paths (env vars): EDA, CACHE, RES — same as run_converge.sh; FEAT (default ./features)
# Outputs: $RES/rerank_valid/, $RES/rerank_test/, $RES/models/final_lgbm.txt, $RES/rerank_summary.md, $RES/case_studies.txt
# Usage: nohup ./run_rerank.sh > logs/run_rerank.txt 2>&1 &
set -e
L="$(cd "$(dirname "$0")" && pwd)"
E="${EDA:-$L/../eda}"; CACHE="${CACHE:-$E/splits/_cache}"; RES="${RES:-$L/results}"; FEAT="${FEAT:-$L/features}"
DEFAULT_PY=python3; [ -x "$L/.venv/bin/python" ] && DEFAULT_PY="$L/.venv/bin/python"
PY="${PY:-$DEFAULT_PY}"
cd "$L"; mkdir -p "$FEAT" "$RES/rerank_valid" "$RES/rerank_test" "$RES/models"
LG=$($PY -c "print(open('$RES/valid_conv/chosen_lr.txt').read().split('lgcn=')[1].split()[0])")
EV=(lgcn_std="$RES/valid_conv/lgcn_L0_lr${LG}_emb.npz" lgcn_disliked="$RES/valid_conv/lgcn_S_lr${LG}_emb.npz" lgcn_own="$RES/valid_conv/lgcn_H_lr${LG}_emb.npz")
ET=(lgcn_std="$RES/lgcn_test/lgcn_L0_emb.npz" lgcn_disliked="$RES/lgcn_test/lgcn_S_emb.npz" lgcn_own="$RES/lgcn_test/lgcn_H_emb.npz")

echo "$(date +%H:%M) features"
$PY src/rerank_features.py --cache "$CACHE" --questions "$E/splits/valid_questions.csv" --t0 2022-01-01 --out "$FEAT/valid_emb.parquet" --emb "${EV[@]}"
$PY src/rerank_features.py --cache "$CACHE" --questions "$E/splits/test_questions.csv"  --t0 2022-07-01 --out "$FEAT/test_emb.parquet"  --emb "${ET[@]}"
TR=(--features "$FEAT/valid_emb.parquet" --out "$RES/rerank_valid")
TE=(--train_features "$FEAT/valid_emb.parquet" --test_features "$FEAT/test_emb.parquet" --out "$RES/rerank_test")

echo "$(date +%H:%M) single-signal baselines"
for f in random_dummy:random pop_cnt_all:mostpop pop_cnt180:recent180 pop_cnt30:recent30 knn_top20_sum:itemknn_top20 \
         emb_lgcn_std:lgcn_std_alone emb_lgcn_disliked:lgcn_disliked_alone; do
  feat=${f%%:*}; name=${f#*:}
  [ "$feat" = random_dummy ] && feat=user_n_365     # constant within a question -> random tie-break = Random
  $PY src/rerank_train.py "${TR[@]}" --name $name --only $feat | grep -v "^fold"
  $PY src/rerank_test.py  "${TE[@]}" --name $name --only $feat
done

echo "$(date +%H:%M) final model + ablations"
abl() {   # abl <name> [feature prefixes to drop...]
  local n=$1; shift
  if [ $# -gt 0 ]; then $PY src/rerank_train.py "${TR[@]}" --name $n --drop "$@" | grep -v "^fold"
  else $PY src/rerank_train.py "${TR[@]}" --name $n | grep -v "^fold"; fi
  local save=(); [ "$n" = final ] && save=(--save_model "$RES/models/final_lgbm.txt")
  $PY src/rerank_test.py "${TE[@]}" --name $n --cv_json "$RES/rerank_valid/$n.json" "${save[@]}"
}
abl final
abl final_no_emb emb_
abl final_no_lgcn_std emb_lgcn_std
abl final_no_lgcn_disliked emb_lgcn_disliked
abl final_no_lgcn_own emb_lgcn_own
abl final_no_pop pop_
abl final_no_knn knn_
abl final_no_knnr knnr_
abl final_no_seq seq_
abl final_no_neg neg_
abl final_no_user user_

$PY src/rerank_summary.py "$RES" "$E/scripts" | tee "$RES/rerank_summary.md"
$PY src/case_studies.py --train_features "$FEAT/valid_emb.parquet" --test_features "$FEAT/test_emb.parquet" \
    --cv_json "$RES/rerank_valid/final.json" --cache "$CACHE" --games "$E/processed/games_clean.csv" > "$RES/case_studies.txt" 2>&1
echo "$(date +%H:%M) RERANK DONE"
