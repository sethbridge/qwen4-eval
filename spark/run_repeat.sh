#!/usr/bin/env bash
# Repeat-run driver (requested 2026-12-20): wait until the first full suite
# (run_all + phase2 + any lm_eval) has completely finished, sleep 4 hours,
# archive run-1 outputs, then re-run the whole suite fresh (run-2 outputs
# use distinct filenames so resumable runners do not skip items).
set -u
cd "$HOME/exports/evals"
echo "[$(date -Is)] repeat driver waiting for first suite to finish"
while pgrep -f "scripts/run[_]all\.sh|scripts/run[_]phase2\.sh|scripts/run[_]guidellm\.sh|lm[_]eval run|scripts/run[_]benchmarks\.py|scripts/run[_]longcontext\.py|scripts/run[_]lm[_]eval" >/dev/null 2>&1; do
  sleep 60
done
echo "[$(date -Is)] first suite finished; sleeping 4 hours before repeat run"
sleep 14400
echo "[$(date -Is)] repeat run starting; archiving run-1 outputs"
ARCH="$HOME/exports/evals/run1_archive_$(date +%Y%m%dT%H%M%S)"
mkdir -p "$ARCH"
cp -a custom lm_eval guidellm longcontext "$ARCH/" 2>/dev/null || true
PY="$HOME/.venvs/eval/bin/python3"
bash scripts/run_guidellm.sh > logs/repeat_guidellm_driver.log 2>&1
echo "[$(date -Is)] repeat guidellm rc=$?"
bash scripts/run_lm_eval.sh > logs/repeat_lm_eval.log 2>&1
echo "[$(date -Is)] repeat lm_eval rc=$?"
"$PY" scripts/run_benchmarks.py gpqa --mode ll \
  --out "$HOME/exports/evals/custom/run2_gpqa_ll.jsonl" > logs/repeat_gpqa.log 2>&1
echo "[$(date -Is)] repeat gpqa rc=$?"
"$PY" scripts/run_benchmarks.py mmlu_pro --mode ll --limit 1000 \
  --out "$HOME/exports/evals/custom/run2_mmlu_pro_ll.jsonl" > logs/repeat_mmlu.log 2>&1
echo "[$(date -Is)] repeat mmlu_pro rc=$?"
"$PY" scripts/run_benchmarks.py aime25 --mode chat --max-tokens 8192 \
  --out "$HOME/exports/evals/custom/run2_aime25_chat.jsonl" > logs/repeat_aime.log 2>&1
echo "[$(date -Is)] repeat aime25 rc=$?"
"$PY" scripts/run_bfcl_pilot.py --limit 100 \
  --out "$HOME/exports/evals/custom/run2_bfcl_v4_simple_pilot.jsonl" > logs/repeat_bfcl.log 2>&1
echo "[$(date -Is)] repeat bfcl rc=$?"
"$PY" scripts/run_longcontext.py --tokens 32768,131072 \
  --out "$HOME/exports/evals/longcontext/run2_results.jsonl" > logs/repeat_longctx.log 2>&1
echo "[$(date -Is)] repeat longcontext rc=$?"
echo "[$(date -Is)] REPEAT_DONE"
