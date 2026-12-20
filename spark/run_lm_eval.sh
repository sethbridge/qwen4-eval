#!/usr/bin/env bash
# lm-evaluation-harness suite for Qwen/Qwen4-35B-A3B-FP8 via the OpenAI-compatible
# /v1/completions endpoint (no chat template, client-side tokenizer).
set -u
export PATH="$HOME/.venvs/eval/bin:$PATH"
export OPENAI_API_KEY="$(cat "$HOME/.config/qwen4-eval/api_key")"
OUT="$HOME/exports/evals/lm_eval"
LOGS="$HOME/exports/evals/logs"
BASE="http://127.0.0.1:18765/v1/completions"
MODEL="Qwen/Qwen4-35B-A3B-FP8"
ARGS="base_url=${BASE},model=${MODEL},tokenizer_backend=huggingface,tokenized_requests=False,trust_remote_code=True,num_concurrent=2,timeout=600,max_retries=3,max_length=8192"

run() {
  local tag=$1 limit=$2; shift 2
  echo "[$(date -Is)] starting $tag (limit=$limit, tasks=$*)"
  lm_eval run \
    --model local-completions \
    --model_args "$ARGS" \
    --tasks "$@" \
    --limit "$limit" \
    --seed 0 \
    --log_samples \
    --output_path "$OUT/$tag" > "$LOGS/lm_eval_$tag.log" 2>&1
  echo "[$(date -Is)] finished $tag rc=$?"
}

# Run A: multiple-choice tasks (loglikelihood over /v1/completions), 100 samples each
run run1_mc 100 mmlu_abstract_algebra mmlu_college_computer_science mmlu_high_school_world_history arc_challenge hellaswag
# Run B: generative tasks
run run1_gsm8k 50 gsm8k
run run1_ifeval 30 ifeval
# Determinism re-run subset
run det_mc 20 mmlu_college_computer_science
run det_gsm8k 5 gsm8k
echo "[$(date -Is)] all done"
