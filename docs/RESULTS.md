# Results — DGX Spark + Qwen4-35B-A3B-FP8

Updated: 2026-12-20 (plan committed; runs in progress).
Raw summaries: `results/guidellm/`, `results/lm_eval/`, `results/inspect/`.
Environment: lm_eval 0.4.13, guidellm 0.9.0, Python 3.12.3 venv
`~/.venvs/eval` on the Spark; endpoint `127.0.0.1:18765` from the Spark.

## Serving performance (GuideLLM)

| Workload | Concurrency | Output tok/s | TTFT | Errors | Source |
|---|---|---|---|---|---|
| chat 512/256 | 1, 2, 4, 8 | running | — | — | `results/guidellm/chat-512-256.json` |
| long 4096/512 | 1, 2, 4, 8 | queued | — | — | `results/guidellm/long-4096-512.json` |

Smoke test (2 requests, concurrent@1): TTFT median 439 ms, TPOT median
44.6 ms/token (~22 tok/s on that tiny synthetic sample), 0 errors.

## Tier A benchmarks

| Benchmark | n | Spark score | Published ref | Δ | 95% CI | tok/s | Truncated | State |
|---|---|---|---|---|---|---|---|---|
| MMLU-Pro | 1000 (subset) | — | ~84% | — | — | — | — | queued |
| GPQA Diamond | 198 | — | 86.9% | — | — | — | — | queued |
| AIME 2025 | 30 | — | ~94.7% (FP8-reported) | — | — | — | — | queued |
| AIME 2026 | 30 | — | ~94.0% (FP8-reported) | — | — | — | — | queued if task available |
| IFEval | 541 | — | — | — | — | — | — | queued |
| HumanEval | 164 | — | saturated | — | — | — | — | queued |
| GSM8K | subset | — | saturated | — | — | — | — | queued (sanity) |
| MATH (leaderboard_math) | subset/full | — | — | — | — | — | — | queued |
| BBH | subset | — | — | — | — | — | — | queued (sanity) |
| Long-context RULER-style | 32k/128k/512k/1M | — | — | — | — | — | — | queued |
| BFCL V4 | subset | — | ~75% (earlier BFCL) | — | — | — | — | queued |
| LiveCodeBench | latest window | — | model card | — | — | — | — | queued |
| HLE (text-only) | subset | — | ~11% | — | — | — | — | queued, access permitting |
| LiveBench | latest | — | ~57% (2.0) | — | — | — | — | queued, access permitting |
| MMMU-Pro | subset | — | 76.3% (AA) | — | — | — | — | queued if vision in scope |

## Tier B agent pilots (subsets only, not official scores)

| Benchmark | Pilot size | Spark score | State |
|---|---|---|---|
| SWE-bench Verified | 10–50 issues | — | queued |
| Aider Polyglot | Python subset | — | queued |
| Terminal-Bench | small subset | — | queued |
| τ²-bench | few tasks | — | queued |
| OSWorld / Cybench | — | — | blocked unless sandbox available |
| ARC-AGI-2 / FrontierMath | — | published only | recorded |

## Tier C published references

| Benchmark | Qwen4-35B-A3B published | Source |
|---|---|---|
| LMArena | not recorded at plan time | LMArena |
| AA Intelligence Index | ~24–25 | Artificial Analysis |
| FrontierMath v2 Tier 4 | 14.6% | Epoch AI |
| ARC-AGI-2 | not recorded at plan time | ARC Prize / Epoch AI |
| DeepSWE (≠ SWE-bench) | 61.8% | Alibaba model card |

## Anomalies / notes

- 2026-12-20 00:13 kernel: `NVRM: Out of memory` (pre-test; recheck after load).
- Serving config discrepancy: notes mention `--max-num-batched-tokens 16384`,
  live `head-qwen4.sh` does not set it (see PLAN.md §0).
