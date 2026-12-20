#!/usr/bin/env bash
# Tier A lm_eval runs against the live Spark endpoint (FP8 stack under test).
# Runs each task as a separate invocation so one failure (e.g. a gated
# dataset) does not lose the others. API key is read from the key file into
# the environment only; it is never printed or passed on the command line.
set -u
export PATH="$HOME/.venvs/eval/bin:$PATH"
TARGET="http://127.0.0.1:18765/v1/completions"
MODEL="Qwen/Qwen4-35B-A3B-FP8"
KEYFILE="$HOME/.config/qwen4-eval/api_key"
export OPENAI_API_KEY="$(cat "$KEYFILE")"
OUT="$HOME/exports/evals/lm_eval"
LOGS="$HOME/exports/evals/logs"
mkdir -p "$OUT" "$LOGS"
MODEL_ARGS="model=${MODEL},base_url=${TARGET},batch_size=4,max_retries=3"

run_task() {
  local name="$1"; shift
  local stamp; stamp="$(date +%Y%m%dT%H%M%S)"
  echo "[$(date -Is)] lm_eval $name $*"
  lm_eval run \
    --model local-completions \
    --model_args "$MODEL_ARGS" \
    --batch_size 4 \
    --seed 42 \
    --output_path "$OUT/${name}_${stamp}" \
    "$@" > "$LOGS/lm_eval_${name}.log" 2>&1
  echo "[$(date -Is)] finished $name rc=$?"
}

# Smoke-sized first pass; drop --limit via FULL=1 for formal runs.
if [ "${FULL:-0}" = "1" ]; then
  run_task humaneval            --tasks humaneval
  run_task ifeval               --tasks leaderboard_instruction_following
  run_task gsm8k                --tasks gsm8k
  run_task aime25               --tasks aime25
  run_task gpqa                 --tasks leaderboard_gpqa
  run_task math                 --tasks leaderboard_math
  run_task bbh                  --tasks leaderboard_bbh
  run_task mmlu_pro             --tasks mmlu_pro
else
  run_task humaneval            --tasks humaneval
  run_task ifeval               --tasks leaderboard_instruction_following
  run_task gsm8k200             --tasks gsm8k            --limit 200
  run_task aime25               --tasks aime25
  run_task gpqa                 --tasks leaderboard_gpqa
  run_task math_sub             --tasks leaderboard_math --limit 25
  run_task bbh_sub              --tasks leaderboard_bbh  --limit 10
  run_task mmlu_pro_sub         --tasks mmlu_pro         --limit 70
fi
echo "[$(date -Is)] lm_eval suite done"
