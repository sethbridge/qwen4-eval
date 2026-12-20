# Spark setup notes (2026-12-19/20)

- Host: `seth@172.16.0.98` (DGX Spark GB10, 121 GB unified, Ubuntu 24.04 aarch64, Python 3.12.3)
- Endpoint: `http://127.0.0.1:18765` (from Spark) / `http://172.16.0.98:18765` (LAN)
  - model `Qwen/Qwen4-35B-A3B-FP8`, vLLM `0.35.0rc1.dev807+gb94097132`, Rust frontend
  - container `nvsync-80d2f711-f8b5-482a-921a-efa941c6c544-rank-0`
  - flags (`head-qwen4.sh`): `--max-model-len 1048576 --max-num-seqs 4 --max-num-batched-tokens 16384
    --async-scheduling --kv-cache-dtype nvfp4 --enable-prefix-caching --reasoning-parser qwen4
    --disable-flashinfer-autotune --gpu-memory-utilization 0.75`, no spec decode
- Eval venv: `~/.venvs/eval` (Python 3.12)
  - `pip install guidellm lm-eval sentencepiece tiktoken xgrammar`
  - versions: guidellm 0.9.0, lm_eval 0.4.13, transformers 5.27.1, tokenizers 0.23.3
- API key: `~/.config/qwen4-eval/api_key` (chmod 600), extracted from container `/proc/1/environ`
  (`VLLM_API_KEY`). Note: `docker exec … printenv VLLM_API_KEY` returns empty because the key is in
  the serve process env, not the container config env.
- GuideLLM auth: use `api_key_file=/home/seth/.config/qwen4-eval/api_key` in `--backend`
  (inline `api_key=` was silently dropped by the CLI parser → 401).
- Qwen4 tokenizer is custom code (`Qwen4Tokenizer`, `auto_map` → needs `trust_remote_code=True`
  and `xgrammar` installed). GuideLLM: `--tokenizer kind=huggingface_auto,model=…,load_kwargs.trust_remote_code=true`.
- GuideLLM CLI arg-string caveats:
  - lists must be JSON: `--profile '{"kind":"concurrent","streams":[1,2,4,8]}'`
  - nested dicts use dot notation: `load_kwargs.trust_remote_code=true`
- `/v1/completions` `logprobs` must be an **integer** (`1`, `5`, …); the Rust frontend rejects `true` (HTTP 400).
- `/v1/tokenize` is 404 on the Rust frontend → both tools tokenize client-side.
- Chat responses with reasoning put thinking in a separate field; short `max_tokens` can yield
  `content: null`. Speed runs still count output tokens from `usage`; quality runs use `/v1/completions`.
- Outputs on Spark: `~/exports/evals/{guidellm,lm_eval,logs,scripts}`
