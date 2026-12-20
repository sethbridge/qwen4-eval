#!/usr/bin/env bash
# lm-evaluation-harness quality suite for Qwen/Qwen4-35B-A3B-FP8 via the
# OpenAI-compatible /v1/completions endpoint (no chat template, client-side tokenizer).
# Output tags are prefixed q_ to avoid clashing with other runs on the shared host.
# Sized small on purpose (shared endpoint busy with other benchmark suite);
# all limits, few-shot counts, seeds and raw JSON are recorded for the baseline.
set -u
export PATH="$HOME/.venvs/eval/bin:$PATH"
export OPENAI_API_KEY="$(cat "$HOME/.config/qwen4-eval/api_key")"
OUT="$HOME/exports/evals/lm_eval"
LOGS="$HOME/exports/evals/logs"
BASE="http://127.0.0.1:18765/v1/completions"
MODEL="Qwen/Qwen4-35B-A3B-FP8"
ARGS="base_url=${BASE},model=${MODEL},tokenizer_backend=huggingface,tokenized_requests=False,trust_remote_code=True,num_concurrent=3,timeout=600,max_retries=3,max_length=8192"

run() {
  local tag=$1 limit=$2 fewshot=$3; shift 3
  echo "[$(date -Is)] starting $tag (limit=$limit, fewshot=$fewshot, tasks=$*)"
  lm_eval run \
    --model local-completions \
    --model_args "$ARGS" \
    --tasks "$@" \
    --limit "$limit" \
    --num_fewshot "$fewshot" \
    --seed 0 \
    --log_samples \
    --output_path "$OUT/$tag" > "$LOGS/q_lm_eval_$tag.log" 2>&1
  echo "[$(date -Is)] finished $tag rc=$?"
}

# Multiple-choice tasks (loglikelihood over /v1/completions)
run q_run1_mc 20 5 mmlu_abstract_algebra mmlu_college_computer_science mmlu_high_school_world_history
run q_run1_arc 20 25 arc_challenge
run q_run1_hellaswag 20 10 hellaswag
# Generative tasks (few-shot set in task YAML: gsm8k 5-shot, ifeval 0-shot)
run q_run1_gsm8k 20 5 gsm8k
run q_run1_ifeval 10 0 ifeval
# Determinism re-run subsets
run q_det_mmlu 10 5 mmlu_college_computer_science
run q_det_gsm8k 3 5 gsm8k
echo "[$(date -Is)] all done"
