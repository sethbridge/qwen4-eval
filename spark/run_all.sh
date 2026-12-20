#!/usr/bin/env bash
# Sequential driver: wait for any running GuideLLM sweep to finish, then run
# probe -> lm_eval suite -> custom GPQA/MMLU-Pro (ll) -> AIME (chat) ->
# long-context ladder. Everything is logged under ~/exports/evals/logs/.
set -u
cd "$HOME/exports/evals"
echo "[$(date -Is)] run_all waiting for guidellm to finish"
while pgrep -f "run_guidellm\.sh" >/dev/null 2>&1; do sleep 20; done
echo "[$(date -Is)] guidellm done, starting benchmark suite"
PY="$HOME/.venvs/eval/bin/python3"
"$PY" scripts/run_benchmarks.py probe > logs/probe.log 2>&1
echo "[$(date -Is)] probe rc=$? (see logs/probe.log)"
bash scripts/run_lm_eval.sh > logs/driver_lm_eval.log 2>&1
echo "[$(date -Is)] lm_eval suite rc=$?"
"$PY" scripts/run_benchmarks.py gpqa --mode ll > logs/custom_gpqa.log 2>&1
echo "[$(date -Is)] gpqa ll rc=$?"
"$PY" scripts/run_benchmarks.py mmlu_pro --mode ll --limit 1000 > logs/custom_mmlu.log 2>&1
echo "[$(date -Is)] mmlu_pro ll rc=$?"
"$PY" scripts/run_benchmarks.py aime25 --mode chat --max-tokens 8192 > logs/custom_aime.log 2>&1
echo "[$(date -Is)] aime25 chat rc=$?"
"$PY" scripts/run_longcontext.py --tokens 32768,131072 > logs/longctx.log 2>&1
echo "[$(date -Is)] longcontext rc=$?"
echo "[$(date -Is)] ALL_DONE"
