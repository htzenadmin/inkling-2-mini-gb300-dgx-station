# Changelog

Releases are named by date in `DDMM-YY` form and tagged in git under the same name.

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

### 3. Verification

- Unit tests: 19/19 pass on the GB300 (15 GPU tests and 4 API tests).
- SASS audit: 44 of 44 `sm_103a` `tcgen05` kernels with 0 register spills.
- GSM8K-200: 197/200. Benchmarks are in the [README](README.md#benchmarks).
- The GB300 path was developed in stages (first native build, adaptive `K=64`/`K=96` kernels with cuBLASLt and CUDA Graph changes, then `tcgen05` draft head, FP8 attention and MXFP8 dense); this release contains all of them.

### 4. Upstream base

- [Alexintosh/Frankengine@e902fef](https://github.com/Alexintosh/Frankengine/commit/e902fef1f31e6e8468375c522c7be6abccbd44e8) (Apache-2.0).
