# qwen4-eval

Speed and quality evaluation of **Qwen/Qwen4-35B-A3B-FP8** on the DGX Spark (GB10,
121 GB unified memory), served by vLLM `0.35.0rc1.dev807` (Rust frontend) on `:18765`.

| Phase | Tool | Output |
|---|---|---|
| Speed | GuideLLM 0.9.0 | `results/guidellm/*.json`, summary in `results/guidellm/SUMMARY.md` |
| Quality | lm-evaluation-harness 0.4.13 | `results/lm_eval/` JSON + samples, summary in `results/lm_eval/SUMMARY.md` |
| Plan | — | `docs/PLAN.md` |
| Scripts | — | `spark/` |

See `results/SUMMARY.md` for the final pass/fail table.

## Reproduce
Scripts in `spark/` assume the Spark host `seth@172.16.0.98`, venv `~/.venvs/eval`
(`pip install guidellm lm-eval sentencepiece tiktoken xgrammar`), API key in
`~/.config/qwen4-eval/api_key`, outputs in `~/exports/evals/`.
