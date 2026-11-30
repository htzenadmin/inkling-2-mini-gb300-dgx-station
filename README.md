# Inkling-2-Mini — GB300 DGX Station

**by ZenAdmin** · release **`3011-26-r2`** (2026-11-30) · **R&D experiment, not a production release**

> [!IMPORTANT]
> This is a fork of **[Alexintosh/Frankengine](https://github.com/Alexintosh/Frankengine)** (base commit `e902fef`, Apache-2.0), made only for research and development of native support for the **NVIDIA DGX Station GB300 (`sm_103a`)**.
>
> **Running Inkling-2-Mini on an RTX 5090 / RTX PRO 6000 (`sm_120a`), DGX Spark / GB10 (`sm_121a`) or B200 / GB200? Use the original [Alexintosh/Frankengine](https://github.com/Alexintosh/Frankengine).**

![Inkling-2-Mini GB300 Benchmarks](docs/assets/gb300_benchmarks_3011_26_r2.png)

This is a first run of rewritten GB300 support and a quick test of what the hardware can do. It explores multi-agent scaling (`C=1..128`) of Inkling-2-Mini (`30B-A3.6B` looped MoE) on the GB300 with native `sm_103a` `tcgen05` kernels. Suggestions and ideas for the next steps are very welcome: please open an issue.

## What this fork adds

- **`sm_103a` build target**, runtime guards and fail-closed checks, sized for 152 SMs and 228 KiB of shared memory per SM.
- **`tcgen05` Tensor Core kernels:** NVFP4 / MXFP8 MoE GEMM (`wgemm`), FP8 flash attention for prefill (single-pass 128-key tiles for distant full-attention keys), and NVFP4 LM heads for both the DFlash2 draft and the target model.
- **Dual-format dense projections** (BF16 attention projection weights kept next to the FP8 copies, on by default), opt-in MXFP8 (`VEC32_UE8M0`) cuBLASLt dense, CUDA Graph `T`-bucketing for the batch path, and `--prefill-chunk` up to `16384`.
- **GB300 default tuning** and a GPU unit test suite for the paths above.
- **OpenAI API fixes:** `enable_thinking: false` no longer duplicates the answer or leaks reasoning, and `stream_options.continuous_usage_stats` is supported. Both are reported upstream too ([Frankengine#3](https://github.com/Alexintosh/Frankengine/issues/3), [Frankengine#4](https://github.com/Alexintosh/Frankengine/issues/4)).

Everything else (FP8 and bit-exact lossless modes, `BatchDFlash2` speculation, vision, the OpenAI-compatible HTTP/SSE server) comes from Frankengine. See the [upstream README](https://github.com/Alexintosh/Frankengine#readme) for the full feature list and launch options. Release history: [`CHANGELOG.md`](CHANGELOG.md). Releases are named by date (`DDMM-YY`) and tagged in git.

## Power and memory: a small model leaves most of the GB300 idle

During the full benchmark run the GB300 drew **about 657 W at p95 (peak 724 W at 57 °C)** against a **1,300 W** power limit, and the largest configuration used 121 GiB of the 251 GiB of HBM3e. Inkling-2-Mini has about 3.6B active parameters, so a single stream does not use the card's full potential. The GB300 starts to pay off with **many concurrent agents (`C=48..128`)** or with **much larger models**.

## Quality, context and KV cache

- **No extra quality loss from the `sm_103a` port:** GSM8K-200 **195/200 (97.5%)** in 31 s, 0 errors, 0 runaways (effort medium, T=0.3). `--exact` (pure BF16, lossless) is unchanged; the fast default mode uses the same FP8 KV / NVFP4 head quantization as upstream.
- **Unit tests:** 20/20 pass on the GB300 (16 GPU tests plus `serve_server`, `serve_openai`, `text_chat`, `text_stream`).
- **SASS audit:** all 48 `sm_103a` `tcgen05` kernels in `ingine-serve` use `tcgen05` instructions with 0 register spills.
- **`1M` context** (1,048,576 tokens) with FP8 KV: `--max-ctx 1048576 --kv-fp8 --kv-ring-fp8 --max-batch 32 --batch-ctx 32768` starts in 4 s, uses 67.0 GiB of 250.7 GiB VRAM, and answers `17*23` correctly (`391`).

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

### Hardware

- **NVIDIA GB300** (`sm_103a`, 1,300 W power limit; the second GPU in the station idle): this fork, `3011-26-r2`.
- **NVIDIA RTX PRO 6000 Blackwell Max-Q** (`sm_120a`, 300 W): our local reference running upstream Frankengine (`a3dab61`, unmodified), tested at `C=1..32`.
- **Reference points from other projects, labelled with their source:** `1× RTX PRO 6000 96 GB` from the [Frankengine README](https://github.com/Alexintosh/Frankengine#readme) and one DGX Spark (GB10) from [MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold).

All runs: Inkling-2-Mini FP8, hybrid draft, `ingine-serve` OpenAI API, 0 failed requests. Tools: the Knapcio suite ([knapcio/inkling-2-mini-spark-bench](https://github.com/knapcio/inkling-2-mini-spark-bench): `decode_table`, `think_load`), the [MiaAI-Lab sparkDash](https://github.com/MiaAI-Lab/sparkDash) and `bench_streams.py` protocols (our stdlib client with their prompts), `llm-decode-bench v0.6.2` for sustained decode, and `ingine-batch-bench` for native batch. The previous `3011-26` results (900 W) are in the [CHANGELOG](CHANGELOG.md).

### Cold prefill (live HTTP, 0 cached tokens, overhead-corrected TTFT, `--prefill-chunk 16384`, tok/s)

| GPU | 4K | 8K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|
| RTX PRO 6000 Max-Q 300 W (ours) | 26,473 | 23,071 | 20,759 | 18,953 | 15,767 |
| RTX PRO 6000 96 GB (Frankengine README) | 32,225 | 27,843 | 25,616 | 23,308 | 19,833 |
| **GB300 `3011-26-r2`** | **35,677** | **34,700** | **33,154** | **31,086** | **27,826** |
| GB300 time to first token | 135.7 ms | 261.6 ms | 1.04 s | 2.21 s | 4.94 s |

At 128K the GB300 is 40.3% faster than the Frankengine README reference. `ingine-bench` gives 28,159 tok/s at 128K (28,301 with MXFP8 dense).

### Knapcio `decode_table` (tok/s; C1 per stream, C4 and up aggregate; per stream in brackets at C128)

| Prompt type | GPU | C1 | C4 | C8 | C16 | C32 | C48 | C64 | C96 | C128 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prose | RTX PRO 6000 Max-Q | 401.1 | 339.3 | 756.7 | 1,253.2 | 1,918.5 | | | | |
| prose | **GB300** | **541.4** | **669.4** | **1,348.3** | **2,092.3** | **3,079.9** | **4,117.8** | **5,033.4** | **6,170.5** | **7,029.3** (62.5) |
| code | RTX PRO 6000 Max-Q | 451.7 | 469.3 | 813.1 | 1,270.9 | 2,031.3 | | | | |
| code | **GB300** | **619.7** | **823.1** | **1,487.6** | **2,298.4** | **3,491.5** | **4,658.2** | **5,412.0** | **6,621.4** | **7,680.5** (69.9) |
| structured | RTX PRO 6000 Max-Q | 447.5 | 506.6 | 834.0 | 1,331.9 | 2,134.8 | | | | |
| structured | **GB300** | **631.0** | **913.6** | **1,492.6** | **2,469.9** | **3,489.2** | **4,579.4** | **5,483.8** | **6,988.5** | **7,926.4** (73.2) |
| json | RTX PRO 6000 Max-Q | 465.8 | 477.4 | 740.9 | 1,313.1 | 2,020.5 | | | | |
| json | **GB300** | **656.0** | **881.2** | **1,453.0** | **2,378.5** | **3,447.8** | **4,630.1** | **5,578.5** | **7,008.1** | **7,704.9** (71.3) |

GB300 server for `C>32`: `--max-batch 128 --max-queue 256`.

### Knapcio `think_load` (effort high, `max_tokens=4096`, aggregate tok/s, median per stream in brackets)

| GPU | C1 | C8 | C24 | C48 | C64 | C96 | C128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 Max-Q | 468.2 | 1,084.0 | 2,183.2 | | | | |
| **GB300** | **617.5** | **1,204.1** (202.8) | **2,881.6** (149.2) | **4,096.0** (114.7) | **4,696.3** (98.3) | **5,551.5** (79.1) | **5,883.1** (57.3) |

At C128 the GB300 generated 464K tokens in 78.9 s.

### MiaAI-Lab protocols (aggregate tok/s)

| Test | ×1 | ×4 | ×8 | ×16 | ×32 |
|---|---:|---:|---:|---:|---:|
| Think on, prose (T=0.7, top_k 20, 512 tokens) | 546.9 | 984.0 | 1,720.1 | 2,822.9 | 4,182.6 |
| Think on, code | 712.0 | 1,350.8 | 2,240.4 | 3,753.1 | 5,390.6 |
| Think off, structured (T=0.7, 400 tokens) | 1,307.9 | | 4,988.1 | 7,919.8 | 11,143.5 |
| Think off, code | 989.8 | | 3,377.3 | 5,598.2 | 7,927.5 |
| `bench_streams.py` greedy, prose (T=0, 256 tokens) | 578.5 | 942.1 | 1,741.5 | | |
| `bench_streams.py` greedy, code | 872.9 | 1,326.8 | 2,417.2 | | |

- At ×8 (the highest concurrency in the MiaAI-Lab results for one DGX Spark), the GB300 is 7.5× faster on think-on prose (1,720.1 vs 229.9 tok/s) and 9.4× on think-on code (2,240.4 vs 237.5 tok/s).
- Think-off code at ×32 is 2.46× the 32-stream figure in the Frankengine README (7,927.5 vs 3,227 tok/s).
- ×2 is left out: Frankengine serves two streams on its serial solo path (`INGINE_BATCH_MIN_CONCURRENCY=3`), so concurrent batching starts at ×3.

### GB300: VRAM by `--max-batch` (`--batch-ctx 32768`, 250.7 GiB total)

| Configuration | VRAM |
|---|---:|
| `max_batch=32`, FP8 KV | 55.0 GiB |
| `max_batch=48`, FP8 KV | 65.9 GiB |
| `max_batch=64`, FP8 KV | 76.9 GiB |
| `max_batch=96`, FP8 KV | 98.7 GiB (more than the 96 GB of an RTX PRO 6000) |
| `max_batch=128`, FP8 KV | 120.6 GiB (about 0.7 GiB per 32K slot) |
| `max_batch=128`, Q4 KV | 88.7 GiB |
| `max_ctx=1M`, `max_batch=32`, FP8 KV | 67.0 GiB |

### GB300: sustained decode and native batch

- `llm-decode-bench` (continuous usage, aggregate tok/s): C1 467.5 (`ctx=0`) / 423.8 (`ctx=16K`), C64 3,727.1 / 2,342.0. 128K prefill in the same tool: 28,056 tok/s.
- `ingine-batch-bench`, pure decode, 64 tokens per sequence, `tcgen05` target head on: C64 5,980 tok/s (3,048 with admission) and C128 with `--kv-q4` **8,419 tok/s** (4,831 with admission, 40.1 GB peak), both with `INGINE_BATCH_DFLASH2_SHORTLIST=65536`. With the default shortlist, C128 reaches 7,839 tok/s.

## Credits & Inspiration

- **[Alexintosh/Frankengine](https://github.com/Alexintosh/Frankengine)** (@alexintosh): the engine this fork is based on, Apache-2.0.
- **satellitedown's ingine** ([satellitedown/inkling-2-mini-abliterated-ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine)) and its lineage ([fngine](https://github.com/satellitedown/fngine), Cinference, NInfer): the C++/CUDA engine Frankengine extends, Apache-2.0.
- **[knapcio/inkling-2-mini-spark-bench](https://github.com/knapcio/inkling-2-mini-spark-bench)** (@majewskizby): the Knapcio benchmark suite.
- **[MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold)** and **[MiaAI-Lab/sparkDash](https://github.com/MiaAI-Lab/sparkDash)** (@MiaAI_lab): the DGX Spark reference and the sparkDash protocol.
- **[incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)**: the DFlash2 drafter weights, Apache-2.0.
- **[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**: the model, Apache-2.0.
- Shout-out to @ashxhart and the wider local-LLM engineering community!

The full chain of notices, including the vendored third-party libraries and their licenses, is in [`NOTICE`](NOTICE).

## License

Copyright 2026 ZenAdmin and contributors. Apache License 2.0, see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

This is an unofficial community project by ZenAdmin. It is not affiliated with or endorsed by Alexintosh, satellitedown, Thinking Machines, MiaAI-Lab or NVIDIA. NVIDIA, DGX, Blackwell and GB300 are trademarks of NVIDIA Corporation.
