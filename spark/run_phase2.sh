#!/usr/bin/env bash
# Phase 2 driver: runs after run_all.sh finishes.
# 1) GPQA ll retry (3 import-race error rows are dropped and retried)
# 2) MMLU-Pro ll subset (1000, stratified)   [run_all attempt crashed on a loader bug]
# 3) Their lm_eval suite, clean rerun now that `tenacity` is installed
#    (first attempt failed instantly with ModuleNotFoundError: tenacity)
set -u
cd "$HOME/exports/evals"
echo "[$(date -Is)] phase2 waiting for run_all to finish"
while pgrep -f "scripts/run[_]all\.sh" >/dev/null 2>&1; do sleep 20; done
# also let any manually-started lm_eval smoke finish
while pgrep -f "lm[_]eval run" >/dev/null 2>&1; do sleep 20; done
echo "[$(date -Is)] phase2 starting"
PY="$HOME/.venvs/eval/bin/python3"
"$PY" scripts/run_benchmarks.py gpqa --mode ll > logs/phase2_gpqa.log 2>&1
echo "[$(date -Is)] gpqa retry rc=$?"
"$PY" scripts/run_benchmarks.py mmlu_pro --mode ll --limit 1000 > logs/custom_mmlu.log 2>&1
echo "[$(date -Is)] mmlu_pro ll rc=$?"
bash scripts/run_lm_eval.sh > logs/phase2_lm_eval.log 2>&1
echo "[$(date -Is)] lm_eval rerun rc=$?"
echo "[$(date -Is)] PHASE2_DONE"
