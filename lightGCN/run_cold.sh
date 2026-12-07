#!/bin/bash
# COLD questions (answer + 99 candidates have 0 reviews before the period). Same pipeline as the warm questions
# (rerank_features.py: the same 56 features, incl. LightGCN scores), plus
#   age_days = answer date - date_release, and tag similarity (tag_cos_*: candidate tags vs the user's history).
# LightGBM: 5-fold CV on valid with folds grouped by ANSWER GAME (--group_answer; a few new games are most answers),
# then one test run. K = number of top tags kept per candidate (3 = main, 1 = strict check against tag-count leakage).
# CPU only, needs run_new.sh first (LightGCN embeddings). Paths (env vars): EDA, CACHE, RES, FEAT
# Usage: ./run_cold.sh
set -e
L="$(cd "$(dirname "$0")" && pwd)"
E="${EDA:-$L/../eda}"; CACHE="${CACHE:-$L/data_new/cache}"; RES="${RES:-$L/results_new}"; FEAT="${FEAT:-$L/features_cold}"
DEFAULT_PY=python3; [ -x "$L/.venv/bin/python" ] && DEFAULT_PY="$L/.venv/bin/python"
PY="${PY:-$DEFAULT_PY}"
cd "$L"; mkdir -p "$FEAT"
LG=$($PY -c "print(open('$RES/valid_conv/chosen_lr.txt').read().split('lgcn=')[1].split()[0])")
EV=(lgcn_std="$RES/valid_conv/lgcn_L0_lr${LG}_emb.npz" lgcn_disliked="$RES/valid_conv/lgcn_S_lr${LG}_emb.npz" lgcn_own="$RES/valid_conv/lgcn_H_lr${LG}_emb.npz")
ET=(lgcn_std="$RES/lgcn_test/lgcn_L0_emb.npz" lgcn_disliked="$RES/lgcn_test/lgcn_S_emb.npz" lgcn_own="$RES/lgcn_test/lgcn_H_emb.npz")
[ -f "$FEAT/valid_base.parquet" ] || $PY src/rerank_features.py --cache "$CACHE" --questions "$E/splits/valid_cold_questions.csv" --t0 2022-01-01 --out "$FEAT/valid_base.parquet" --emb "${EV[@]}"
[ -f "$FEAT/test_base.parquet" ]  || $PY src/rerank_features.py --cache "$CACHE" --questions "$E/splits/test_cold_questions.csv"  --t0 2022-07-01 --out "$FEAT/test_base.parquet"  --emb "${ET[@]}"
for K in ${KS:-3 1}; do
  V="$FEAT/valid_K$K.parquet"; T="$FEAT/test_K$K.parquet"; O="$RES/cold_K$K"
  [ -f "$V" ] || $PY src/cold_features.py --base "$FEAT/valid_base.parquet" --cache "$CACHE" --eda "$E" --questions "$E/splits/valid_cold_questions.csv" --t0 2022-01-01 --K $K --out "$V"
  [ -f "$T" ] || $PY src/cold_features.py --base "$FEAT/test_base.parquet"  --cache "$CACHE" --eda "$E" --questions "$E/splits/test_cold_questions.csv"  --t0 2022-07-01 --K $K --out "$T"
  TR=(--features "$V" --out "$O/valid"); TE=(--train_features "$V" --test_features "$T" --out "$O/test")
  for f in user_n_365:random only_newest:newest tag_cos_all:tag_alone only_mix_tau7:mix_tau7 only_mix_tau30:mix_tau30 \
           only_mix_tau90:mix_tau90 only_mix_tau365:mix_tau365 only_probe_ntags_k:probe_ntags_k only_probe_ntags_full:probe_ntags_full; do
    feat=${f%%:*}; name=${f#*:}        # user_n_365 is constant within a question -> random tie-break = Random
    $PY src/rerank_train.py "${TR[@]}" --name $name --only $feat > /dev/null
    $PY src/rerank_test.py  "${TE[@]}" --name $name --only $feat > /dev/null
  done
  abl() { local n=$1; shift
    $PY src/rerank_train.py "${TR[@]}" --name $n --group_answer --drop only_ "$@" | grep -v "^fold"
    $PY src/rerank_test.py  "${TE[@]}" --name $n --cv_json "$O/valid/$n.json" > /dev/null; }
  abl cold_final
  abl cold_no_tag tag_
  abl cold_no_age age_days
  abl cold_warm_only tag_ age_days
  abl cold_no_user user_
done
$PY src/cold_summary.py "$RES" "$E" ${KS:-3 1} | tee "$RES/cold_summary.md"
