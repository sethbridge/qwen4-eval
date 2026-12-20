#!/usr/bin/env bash
# GuideLLM speed sweep for Qwen/Qwen4-35B-A3B-FP8 on the DGX Spark (vLLM 0.35.0rc1, :18765).
# Runs two synthetic workloads (chat 512/256, long-prompt 4096/512), each closed-loop
# at concurrency 1, 2, 4, 8 for up to 60 s per strategy. Varying seeds avoid prefix-cache reuse.
set -u
export PATH="$HOME/.venvs/eval/bin:$PATH"
TARGET="http://127.0.0.1:18765"
MODEL="Qwen/Qwen4-35B-A3B-FP8"
KEYFILE="$HOME/.config/qwen4-eval/api_key"
OUT="$HOME/exports/evals/guidellm"
LOGS="$HOME/exports/evals/logs"
BACKEND="kind=openai_http,target=${TARGET},model=${MODEL},api_key_file=${KEYFILE},stream=true"
TOKENIZER="kind=huggingface_auto,model=${MODEL},load_kwargs.trust_remote_code=true"
PROFILE='{"kind":"concurrent","streams":[1,2,4,8]}'

run() {
  local name=$1 prompt=$2 output=$3 seed=$4
  echo "[$(date -Is)] starting $name (prompt=$prompt output=$output seed=$seed)"
  guidellm run \
    --backend "$BACKEND" \
    --tokenizer "$TOKENIZER" \
    --profile "$PROFILE" \
    --data "kind=synthetic_text,prompt_tokens=$prompt,output_tokens=$output" \
    --seed "kind=static,value=$seed" \
    --constraint "kind=max_duration,seconds=60" \
    --disable-progress \
    --label "workload=$name" \
    --output "kind=json,path=$OUT/$name.json" > "$LOGS/$name.log" 2>&1
  echo "[$(date -Is)] finished $name rc=$?"
}

run chat-512-256 512 256 101
run long-4096-512 4096 512 202
echo "[$(date -Is)] all done"
