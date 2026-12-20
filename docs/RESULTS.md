# Results — DGX Spark + Qwen4-35B-A3B-FP8

Updated: 2026-12-20 (plan committed; runs in progress).
Raw summaries: `results/guidellm/`, `results/lm_eval/`, `results/inspect/`.
Environment: lm_eval 0.4.13, guidellm 0.9.0, Python 3.12.3 venv
`~/.venvs/eval` on the Spark; endpoint `127.0.0.1:18765` from the Spark.

## Serving performance (GuideLLM) — complete, 2026-12-20 02:01–02:10 UTC

60 s closed-loop per strategy; chat = 512-in/256-out, long = 4096-in/512-out;
0 errored requests anywhere. Full table: `results/guidellm/summary.txt`;
raw JSON: `results/guidellm/*.json`.

| Workload | Streams | Aggregate out tok/s | Per-stream tok/s (med) | TTFT p50 (ms) | TPOT p50 (ms) | E2E p50 (s) |
|---|---|---|---|---|---|---|
| chat 512/256 | 1 | 25.6 | 31.8 | 1292 | 36.2 | 9.26 |
| chat 512/256 | 2 | 34.1 | 52.0 | 2394 | 47.1 | 12.05 |
| chat 512/256 | 4 | 51.2 | 77.8 | 7862 | 81.6 | 20.88 |
| chat 512/256 | 8 | 51.2 | 39.9 | 24516 | 145.7 | 37.29 |
| long 4096/512 | 1 | 17.1 | 31.4 | 11759 | 54.3 | 27.79 |
| long 4096/512 | 2 | 17.1 | — | 20449 | 78.6 | 40.25 |
| long 4096/512 | 4, 8 | 0 (no completions) | — | — | — | — |

Findings:
- Aggregate throughput saturates at ~51 tok/s from 4 streams up — the
  `max-num-seqs 4` cap; 8 streams just queue (TTFT → 24.5 s), no errors.
- Single-stream per-stream rate (~32 tok/s chat) is below the documented
  ~35.9 tok/s baseline; long prompts cut aggregate throughput (prefill-bound,
  prompt ~137 tok/s).
- Long-prompt workload at 4/8 streams completed zero requests in the 60 s
  window: at 4+ concurrent 4k-token prefills + 512-token decodes, no request
  finishes inside the window. Not an error — needs a longer window or a
  sample-size constraint to quantify; flagged for the repeat run.

Smoke test (2 requests, concurrent@1): TTFT median 439 ms, TPOT median
44.6 ms/token, 0 errors.

## Tier A benchmarks — run-1 results, 2026-12-20

| Benchmark | n | Spark score | Published ref | Δ | 95% CI | tok/s | Truncated | State |
|---|---|---|---|---|---|---|---|---|
| MMLU-Pro | 1000 (subset) | — | ~84% | — | — | — | — | queued (not yet run; loader bug fixed in phase2) |
| GPQA Diamond | 198 | 47.5% (94/198, LL protocol, letter-logprob scoring) | 86.9% (generative, with reasoning) | protocol differs, not comparable 1:1 | — | ~1.6 it/s per item | — | complete |
| AIME 2025 | 30 | 18/30 = 60.0% | ~94.7% (FP8-reported) | −34.7 pp | — | — | — | complete |
| AIME 2026 | 30 | — | ~94.0% (FP8-reported) | — | — | — | — | queued if task available |
| IFEval | 541 | — | — | — | — | — | — | queued |
| HumanEval | 164 | — | saturated | — | — | — | — | queued |
| GSM8K | subset | — | saturated | — | — | — | — | queued (sanity) |
| MATH (leaderboard_math) | subset/full | — | — | — | — | — | — | queued |
| BBH | subset | — | — | — | — | — | — | queued (sanity) |
| Long-context RULER-style | 32k | 3/3 passes (all needles found at 32k) | — | — | — | — | — | complete |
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
