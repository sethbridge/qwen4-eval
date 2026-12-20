# Qwen4-35B-A3B DGX Spark: Recipe Comparison

## MichaelS1011's Q8 Recipe (README analysis)

**Stack**: llama.cpp with GGUF weights (UD-Q8_K_XL)
- Quantization: Q8 for main weights, Q2_K for single output.weight tensor of MTP draft head
- Server: llama-server (GGUF format)
- Flags: `--ctx-size 393216 --parallel 3 --kv-unified`, MTP with `n_max 5 / p_min 0.3`
- Reported decode: 97-107 tok/s code, 42-44 tok/s prose (51 with prose profile)
- Prefill: 2,397 tok/s at 8k on idle box
- Key insight: Quantizing only `output.weight` to Q2_K gives free speed (85→97+ tok/s) with byte-identical output

**Hardware**: DGX Spark GB10, 121 GiB LPDDR5X, 273 GB/s, no HBM
**Context**: 393k unified across 3 slots (131k each)
**Power**: 36-65W, 67°C

## sethbridge/qwen4-eval FP8 vLLM Setup (current)

**Stack**: vLLM with FP8 quantization
- Model: Qwen/Qwen4-35B-A3B-FP8 served via OpenAI-compatible endpoint
- Server: vLLM `gpu-memory-utilization 0.75`, NVFP4 KV cache, FP8 indexer
- Flags: `--gpu-memory-utilization 0.75 --max-model-len 1048576 --max-num-seqs 4 --async-scheduling --enable-prefix-caching --reasoning-parser qwen4 --tool-call-parser qwen4 --disable-flashinfer-autotune`
- Reported decode: ~32-33 tok/s single-stream (live logs), ~35.9 documented baseline
- Prefill: Not separately timed in current setup
- Key insight: FP8 quantization + Rust frontend + qwen4 parsers; serving stack measured via GuideLLM and lm_eval

**Hardware**: DGX Spark GB10, 121 GiB unified memory
**Context**: 1M tokens (theoretical), practical concurrency at `max-num-seqs 4`
**Power/Temp**: 43°C idle, 11.7W from nvidia-smi

## Direct Comparisons

| Metric | MichaelS1011 Q8 | sethbridge FP8 vLLM | Notes |
|---|---|---|---|
| **Single-stream decode tok/s** | 97-107 (code), 42-44 (prose) | ~32-35 (documented baseline) | Different quantization (Q8 vs FP8), different server (llama.cpp vs vLLM) |
| **Prefill tok/s** | 2,397 at 8k (idle box) | Not measured in current setup | Different quant/engine |
| **3-stream aggregate** | 150 tok/s | Saturates at 4-seq cap (~51 tok/s/stream) | `max-num-seqs 4` vs 3 slots |
| **Context pool** | 393k across 3 slots (131k each) | 1M theoretical, 4-way concurrency cap | Different serving designs |
| **Key lever** | Q2_K output.weight on draft head | FP8 quantization + vLLM Rust frontend | Different fundamental approaches |
| **Quality** | Q8 (lossless for many tasks) | FP8 (open-weight, different precision) | Not directly comparable |

## Feasibility of Running MichaelS1011's Recipe on This Spark

**Cannot run directly because**:
1. **llama.cpp is not installed** - requires building from source (cmake, nvcc, CUDA 13.0) - needs root/apt-get
2. **GGUF weights not present** - would need to download from Hugging Face (`unsloth/Qwen4-35B-A3B-GGUF`)
3. **Different server stack** - llama-server (port 8000) vs vLLM (port 18765) already running
4. **No root access** - apt-get install blocked on the Spark

**What would be needed**:
- Build llama.cpp from: `git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 1579b02 && cmake -Bbuild -DGGM_L_CUDA=ON-DCMAKE_CUDA_ARCHITECTURES=121-DCMAKE_BUILD_TYPE=Release && cmake --build build --target llama-server llama-quantize`
- Download GGUF weights: `hf download unsloth/Qwen4-35B-A3B-GGUF ...`
- Quantize draft head: `llama-quantize --allow-requantize --output-tensor-type Q2_K mtp-Q8_0.gguf mtp-Q8-headQ2_K.gguf Q8_0`
- Configure and start llama-server with the exact flags from §4
- This would be a full day's work and produce numbers incomparable to the FP8 vLLM setup (different precision, different server, different acceptance characteristics)

## What's Actually Running on This Spark

The current DGX Spark has Qwen4-35B-A3B-FP8 served via vLLM at `http://172.16.0.98:18765/v1`, with:
- GPU memory utilization: 0.75
- Max model length: 1,048,576 tokens
- Max concurrent sequences: 4 (matching `--parallel 3` + shared pool)
- KV cache: NVFP4 + FP8 indexer
- Rust frontend with `qwen4` reasoning/tool parsers
- GuideLLM sweeps, lm_eval benchmarks, and GPQA/AIME runs in progress

**Ongoing benchmarks on this setup** (as of 2026-12-20):
- GuideLLM: complete (chat 512/256 + long 4096/512)
- GPQA Diamond (LL protocol): 94/198 = 47.5% (3 items retried in phase 2)
- AIME 2025: partial (10/16 correct at 02:30 UTC, running)
- Phase 2 pending: GPQA retry, MMLU-Pro 1,000, clean lm_eval rerun
- Repeat driver: waiting for first suite to finish, then 4h sleep before re-run

**Repository**: sethbridge/qwen4-eval (private) - contains plan, runners, and incremental results
