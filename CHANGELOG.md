# Changelog

Releases are named by date in `DDMM-YY` form and tagged in git under the same name.

## 3011-26-r2 — 2026-11-30

Stage C3 of the GB300 port. R&D release: a first run of the rewritten GB300 support and a quick test of the hardware.

### Kernels (Stage C3)

- **C3.1 single-pass 128-key attention:** the `tcgen05` FP8 prefill attention processes complete distant full-attention tiles (no position mask, no relative bias) in one 128-key pass; masked, biased or partially distant tiles keep the 64-key updates.
- **C3.2 dual-format dense:** with FP8 dense projections, the original BF16 attention projection weights (`wproj`, `wo`) are kept next to the FP8 copies, so the batch and prefill paths read them directly instead of dequantizing FP8 into scratch at every step. On by default on `tcgen05`-capable GPUs (`INGINE_SM103_DUAL_DENSE=auto`; `0` turns it off).
- **C3.3 `tcgen05` NVFP4 target LM head:** the target model's LM head uses the `tcgen05` path for more than 16 rows, like the DFlash2 draft head (`INGINE_SM103_TCGEN05_HEAD=auto|0|1`).
- New and extended GPU tests for all three (20/20 pass on the GB300; SASS audit: 48 of 48 `sm_103a` `tcgen05` kernels, 0 register spills).

### Measurements (GB300 at a 1,300 W power limit)

- Scaling to `C=128` with `--max-batch 128 --max-queue 256`: Knapcio `decode_table` up to 7,926.4 tok/s (structured, 73.2 tok/s per stream), `think_load` 5,883.1 tok/s at C128.
- Cold prefill 35,677 tok/s (4K) to 27,826 tok/s (128K).
- MiaAI-Lab sparkDash and `bench_streams.py` protocols: think-off structured 11,143.5 tok/s at ×32.
- `1M` context with FP8 KV and `--max-batch 32`: starts in 4 s, 67.0 GiB VRAM, correct answer.
- Power telemetry for the whole run: about 657 W at p95, 724 W peak, 57 °C.
- GSM8K-200: 195/200.

Full tables are in the [README](README.md#benchmarks).

## 3011-26 — 2026-11-30

First release of the GB300 fork.

### 1. OpenAI API fixes (landed first, also reported upstream)

- **`enable_thinking: false`:** the template now renders `Thinking effort level: 0` (invalid `reasoning_effort` values are still rejected with 400), and the stream parser ends the turn cleanly when the model opens a stray thinking block or a second answer block after a completed one. This fixes doubled answers such as `"391391"` and leaked `reasoning_content`. Text followed by a tool call is unaffected. Reported as [Frankengine#3](https://github.com/Alexintosh/Frankengine/issues/3).
- **`stream_options.continuous_usage_stats`:** when requested, intermediate SSE chunks carry the running `usage` object instead of `null`. Clients that count chunks under speculative decoding no longer under-report throughput by about 2x. Reported as [Frankengine#4](https://github.com/Alexintosh/Frankengine/issues/4).

### 2. Native NVIDIA GB300 (`sm_103a`) support and `tcgen05` kernels

- `103a` build target, runtime guards and fail-closed checks for kernels without an `sm_103a` path.
- Kernel sizing for 152 SMs and 228 KiB of shared memory per SM.
- Adaptive `tcgen05` NVFP4 / MXFP8 MoE `wgemm`: 2-stage `K=64` and 3-stage `K=96` (Ultra) pipelines, asynchronous `cp.async` scale loads, and a shared-memory coalesced Up-projection epilogue.
- `tcgen05` NVFP4 DFlash2 draft head, with a register-spill fix in its top-k 16 epilogue.
- `tcgen05` FP8 flash attention for prefill. By default (`INGINE_SM103_TCGEN05_ATTN=auto`) it serves long full-attention prefill (`L >= 16384`), while sliding layers keep the existing Tensor Core 64-key path; `=1` forces it for full and sliding layers, `=0` turns it off.
- Opt-in MXFP8 (`VEC32_UE8M0`) cuBLASLt dense projections.
- CUDA Graph `T`-bucketing (step 32) for the batch path.
- `--prefill-chunk` accepts values up to `16384`.
- GB300 default tuning for prefill and batch.
- GPU unit tests for the paths above.

### 3. Verification and measurements (GB300 at a 900 W power limit)

- Cold prefill (live HTTP, 0 cached tokens, `--prefill-chunk 16384`): 35,965 / 35,370 / 31,759 / 28,632 / 24,071 tok/s at 4K / 8K / 32K / 64K / 128K.
- Knapcio `think_load` (effort high): 603.4 / 1,402.9 / 2,749.9 tok/s at C1 / C8 / C24.
- `ingine-batch-bench`, C128 with `--kv-q4`: 7,831.7 tok/s pure decode.

- Unit tests: 19/19 pass on the GB300 (15 GPU tests and 4 API tests).
- SASS audit: 44 of 44 `sm_103a` `tcgen05` kernels with 0 register spills.
- GSM8K-200: 197/200. Benchmarks are in the [README](README.md#benchmarks).
- The GB300 path was developed in stages (first native build, adaptive `K=64`/`K=96` kernels with cuBLASLt and CUDA Graph changes, then `tcgen05` draft head, FP8 attention and MXFP8 dense); this release contains all of them.

### Archive: Stage C1 (first native GB300 build, not released separately)

- Adaptive `K=64` / `K=96` `tcgen05` MoE kernels, the cuBLASLt FP8 fix and larger CUDA graphs.
- Cold prefill: 32,958 / 30,584 / 27,341 / 23,562 / 18,556 tok/s at 4K / 8K / 32K / 64K / 128K.

### 4. Upstream base

- [Alexintosh/Frankengine@e902fef](https://github.com/Alexintosh/Frankengine/commit/e902fef1f31e6e8468375c522c7be6abccbd44e8) (Apache-2.0).
