# Inkling-2-Mini — GB300 DGX Station

**by ZenAdmin** · release **`3011-26`** (2026-11-30)

> [!IMPORTANT]
> This is a fork of **[Alexintosh/Frankengine](https://github.com/Alexintosh/Frankengine)** (base commit `e902fef`, Apache-2.0).
>
> **Running Inkling-2-Mini on an RTX 5090 / RTX PRO 6000 (`sm_120a`), DGX Spark / GB10 (`sm_121a`), B200 / GB200 or any other platform? Use the original [Alexintosh/Frankengine](https://github.com/Alexintosh/Frankengine) directly.**
>
> This fork exists only for research, development and optimization of native support for the **NVIDIA DGX Station GB300 (`sm_103a`)**. It also carries our OpenAI API compatibility fixes, which are reported upstream too ([Frankengine#3](https://github.com/Alexintosh/Frankengine/issues/3), [Frankengine#4](https://github.com/Alexintosh/Frankengine/issues/4)).

A C++/CUDA inference engine for **`Inkling-2-Mini`** (`30B-A3.6B` looped MoE) on the NVIDIA DGX Station GB300 (`sm_103a`, 152 SMs, about 250 GiB of HBM3e).

## What this fork adds

- **`sm_103a` build target**, runtime guards and fail-closed checks, sized for 152 SMs and 228 KiB of shared memory per SM.
- **`tcgen05` Tensor Core kernels:** NVFP4 / MXFP8 MoE GEMM (`wgemm`), the NVFP4 DFlash2 draft head, and FP8 flash attention for long full-attention prefill (sliding layers optional).
- **Opt-in MXFP8 (`VEC32_UE8M0`) cuBLASLt dense projections**, CUDA Graph `T`-bucketing for the batch path, and `--prefill-chunk` up to `16384`.
- **GB300 default tuning** and a GPU unit test suite for the paths above.
- **OpenAI API fixes:** `enable_thinking: false` no longer duplicates the answer or leaks reasoning, and `stream_options.continuous_usage_stats` is supported.

Everything else (FP8 and bit-exact lossless modes, `BatchDFlash2` speculation, vision, up to `1M` context, the OpenAI-compatible HTTP/SSE server) comes from Frankengine. See the [upstream README](https://github.com/Alexintosh/Frankengine#readme) for the full feature list and launch options.

## Versioning

Releases are named by date in `DDMM-YY` form: `3011-26` is the release of 2026-11-30. Each release is a git tag of the same name. See [`CHANGELOG.md`](CHANGELOG.md).

## Build (GB300)

Requirements: CUDA 13.2 (the version we test with), CMake 3.28+, a C++20 compiler, Ninja.

```bash
cmake -S engine/native -B build-103a -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=103a
cmake --build build-103a
```

For model download and serving, follow the upstream README and select `103a` wherever it asks for an architecture.

## Benchmarks

### Methodology

1. **Knapcio test suite** ([knapcio/inkling-2-mini-spark-bench](https://github.com/knapcio/inkling-2-mini-spark-bench): `decode_table` and `think_load`), for a like-for-like comparison with the original model recipes and with upstream.
2. **Side by side on our own hardware:** NVIDIA RTX PRO 6000 Blackwell Max-Q (`sm_120a`, 300 W) running upstream Frankengine (`a3dab61`, unmodified) vs NVIDIA DGX Station GB300 (`sm_103a`, 900 W power limit) running this fork (`3011-26`).
3. **Additional measurements:** cold prefill (4K–128K, overhead-corrected TTFT, 0 cached tokens, 3 samples), sustained concurrent decode (`C=1..64`, `ctx=0` and `16K`, `llm-decode-bench v0.6.2` with continuous usage), native batch scaling up to `C=128` (`ingine-batch-bench`), and quality checks (GSM8K-200, `enable_thinking: false`, streamed `tool_calls`).

All runs: Inkling-2-Mini FP8, hybrid draft, `ingine-serve` OpenAI API, 0 failed requests. Cold prefill, `think_load` C8/C24, GSM8K and the unit tests ran on the exact `3011-26` tree. `decode_table`, `think_load` C1, sustained decode and native batch ran on the same code without the final 5-line prefill attention dispatch change, which only affects prefill.

### Knapcio `decode_table` (tok/s; C1 per stream, C4–C32 aggregate)

| Prompt type | GPU | C1 | C4 | C8 | C16 | C32 |
|---|---|---:|---:|---:|---:|---:|
| prose | RTX PRO 6000 Max-Q | 401.1 | 339.3 | 756.7 | 1,253.2 | 1,918.5 |
| prose | **GB300** | **495.4** | **704.0** | **1,432.7** | **2,045.6** | **3,071.8** |
| code | RTX PRO 6000 Max-Q | 451.7 | 469.3 | 813.1 | 1,270.9 | 2,031.3 |
| code | **GB300** | **516.9** | **863.0** | **1,465.2** | **2,263.3** | **3,409.1** |
| structured | RTX PRO 6000 Max-Q | 447.5 | 506.6 | 834.0 | 1,331.9 | 2,134.8 |
| structured | **GB300** | **549.4** | **872.5** | **1,535.2** | **2,327.4** | **3,440.7** |
| json | RTX PRO 6000 Max-Q | 465.8 | 477.4 | 740.9 | 1,313.1 | 2,020.5 |
| json | **GB300** | **612.4** | **871.0** | **1,382.6** | **2,074.8** | **3,413.6** |

### Knapcio `think_load` (effort high, `max_tokens=4096`, aggregate tok/s)

| GPU | C1 | C8 | C24 |
|---|---:|---:|---:|
| RTX PRO 6000 Max-Q | 468.2 | 1,084.0 | 2,183.2 |
| **GB300** | **603.4** | **1,402.9** | **2,749.9** |

### Cold prefill (tok/s)

| GPU | 4K | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 Max-Q | 26,473 | 23,071 | 20,759 | 18,953 | 15,767 |
| **GB300** (`--prefill-chunk 16384`) | **35,965** | **35,370** | **31,759** | **28,632** | **24,071** |

GB300 time to first token: 134.8 ms (4K), 256.9 ms (8K), 1.09 s (32K), 2.40 s (64K), 5.70 s (128K).

### GB300: sustained concurrent decode (aggregate tok/s)

| Context | C1 | C8 | C16 | C32 | C64 |
|---|---:|---:|---:|---:|---:|
| 0 | 457.0 | 981.2 | 1,606.9 | 2,472.2 | 3,724.8 |
| 16K | 393.9 | 853.6 | 1,309.9 | 1,789.8 | 2,341.8 |

### GB300: native batch (`ingine-batch-bench`, pure decode)

| Batch | Pure decode | Aggregate incl. admission | Peak VRAM |
|---|---:|---:|---:|
| `C=64`, 64 tokens each, `tcgen05` draft head on | 5,801.7 tok/s | 2,966.7 tok/s | 30.8 GB |
| `C=128`, 64 tokens each, `--kv-q4` | **7,831.7 tok/s** | 4,634.3 tok/s | 39.4 GB |

### Quality and verification (`3011-26`)

- **GSM8K-200:** 197/200 (98.5%) in 40 s, 0 runaways, 0 errors (effort medium, T=0.3).
- **`enable_thinking: false`:** returns `"391"` for `17*23` with no reasoning and `finish_reason: "stop"`. Streamed `tool_calls` pass.
- **Unit tests:** 19/19 pass on the GB300 (15 GPU tests, including the `sm103` attention, draft head, cuBLASLt FP8 and `wgemm` suites, plus `serve_server`, `serve_openai`, `text_chat` and `text_stream`).
- **SASS audit:** 44 of 44 `sm_103a` `tcgen05` kernels in `ingine-serve` use `tcgen05` instructions with 0 register spills (36 `wgemm`, 6 FP8 attention, 2 draft head).
- **`1M` context** (1,048,576 tokens) was verified on an earlier GB300 build of this port: 92 GiB with FP8 KV, 61 GiB with BF16 KV.

## Attribution & Lineage

This project stands on the work of others. Thank you to:

- **[Alexintosh/Frankengine](https://github.com/Alexintosh/Frankengine)**: the engine this fork is based on (TP=2 and Blackwell tuning, DFlash2 speculation, serving tooling), Apache-2.0.
- **satellitedown's ingine** ([satellitedown/inkling-2-mini-abliterated-ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine)) and its lineage ([fngine](https://github.com/satellitedown/fngine), Cinference, NInfer): the C++/CUDA engine Frankengine extends, Apache-2.0.
- **[incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)**: the DFlash2 block-diffusion drafter weights, Apache-2.0.
- **[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**: the model, Apache-2.0.
- **[knapcio/inkling-2-mini-spark-bench](https://github.com/knapcio/inkling-2-mini-spark-bench)**: the benchmark suite used above.

The full chain of notices, including the vendored third-party libraries and their licenses, is in [`NOTICE`](NOTICE).

## License

Copyright 2026 ZenAdmin and contributors. Apache License 2.0, see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

This is an unofficial community project by ZenAdmin. It is not affiliated with or endorsed by Alexintosh, satellitedown, Thinking Machines or NVIDIA. NVIDIA, DGX, Blackwell and GB300 are trademarks of NVIDIA Corporation.
