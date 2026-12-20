# Plan: Qwen4-35B-A3B-FP8 on DGX Spark (GB10) — speed + quality test

Target: `Qwen/Qwen4-35B-A3B-FP8` served by vLLM `0.35.0rc1.dev807` (Rust frontend,
`127.0.0.1:18765`, container `nvsync-80d2f711-…-rank-0`, DGX Spark GB10, 121 GB unified).

## Phase 0 — Repo + setup
- [x] Create private repo `sethbridge/qwen4-eval`
- [x] Repo layout: `docs/`, `spark/`, `results/{guidellm,lm_eval,inspect}`
- [x] Spark venv `~/.venvs/eval`: `guidellm 0.9.0`, `lm-eval 0.4.13`,
      plus `sentencepiece`, `tiktoken`, `xgrammar` (needed by Qwen4 custom tokenizer)
- [x] API key file on Spark: `~/.config/qwen4-eval/api_key` (mode 600, from container PID 1 env)
- [x] Confirm `/v1/completions` with integer `logprobs`, chat + tool calls OK, `/v1/tokenize` 404
      (Rust frontend) → tokenize client-side.

## Phase 1 — Speed: GuideLLM (`spark/run_guidellm.sh`)
- Backend: `openai_http`, `stream=true`, `request_format=/v1/chat/completions` (default),
  `api_key_file=…`; tokenizer `huggingface_auto` with `load_kwargs.trust_remote_code=true`.
- Workloads (`synthetic_text`), closed-loop concurrency sweep `[1, 2, 4, 8]`,
  `max_duration=60` s per strategy, seed varied per workload:
  1. `chat-512-256` — prompt 512 tok, output 256 tok, seed 101
  2. `long-4096-512` — prompt 4096 tok, output 512 tok, seed 202
- Raw output: `results/guidellm/{chat-512-256,long-4096-512}.json`; logs `…/logs/`.
- **Pass criteria** (vs AGENTS.md baseline: 35.9 tok/s single stream, ~21.5 tok/s/stream at 4 concurrent):
  - single stream ≥ 30 output tok/s
  - 4-stream aggregate ≥ 70 output tok/s
  - p99 TTFT ≤ 2 s (512-token prompt)
  - p99 TPOT ≤ 60 ms up to 4 concurrent
  - zero errors/timeouts; endpoint healthy afterwards
  - within ±15 % of documented numbers ⇒ matches baseline

## Phase 2 — Quality: lm-evaluation-harness (`spark/run_lm_eval.sh`)
- Backend: `--model local-completions`, `base_url=http://127.0.0.1:18765/v1/completions`,
  `model=Qwen/Qwen4-35B-A3B-FP8`, `tokenizer_backend=huggingface`, `tokenized_requests=False`,
  `trust_remote_code=True`, `num_concurrent=2`, `timeout=600`, `max_retries=3`;
  auth via `OPENAI_API_KEY` env var.
- All tasks via completions (avoids reasoning-content/empty-content split in chat responses).
- Suite (logs samples):
  - `mmlu_abstract_algebra`, `mmlu_college_computer_science`, `mmlu_high_school_world_history` (limit 100 each)
  - `arc_challenge` (limit 100), `hellaswag` (limit 100) — logprob MC
  - `gsm8k` (limit 50), `ifeval` (limit 30) — generative
- Determinism: re-run a small subset twice (e.g. `mmlu_college_computer_science` limit 20 + `gsm8k` limit 5)
  and compare.
- **Pass criteria**: no API errors; results deterministic at temperature 0 (±2 pts on repeat);
  MC scores well above chance; record lm-eval version, few-shot counts, limits, raw JSON
  as regression baseline.

## Phase 3 — Optional Inspect AI tool-use eval
- Only if time permits; tool-call smoke test already passed manually.

## Out of scope
- No container restart or server flag changes; concurrency ≤ 4 for productive runs
  (8 included once to observe queueing); endpoint shared with Open WebUI.
