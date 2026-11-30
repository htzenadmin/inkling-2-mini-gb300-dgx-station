// Included by wgemm.cu inside its anonymous namespace.

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
template <int I>
__device__ __forceinline__ void quantize_up(const GemmArgs& g, const uint16_t* activated, int pb, int rows,
                                            int w0, int tid) {
  constexpr int cols = tcgen05::kWeightRows / 2;
  constexpr int scale_stride = (I / 32 + 3) / 4 * 4;
  const int lane = tid % 32;
  for (int i = tid * 4; i < rows * cols; i += tcgen05::kThreads * 4) {
    const uint2 v = *reinterpret_cast<const uint2*>(activated + i);
    const float a = bf_lo(v.x), b = bf_hi(v.x), c = bf_lo(v.y), d = bf_hi(v.y);
    float amax = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    const unsigned group = 0xffu << (lane & ~7);
#pragma unroll
    for (int delta = 4; delta; delta >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(group, amax, delta, 8));
    const int ex = mx_exp(amax);
    const float inv = mx_inv(ex);
    const int pair = pb + i / cols, col = w0 / 2 + i % cols;
    *reinterpret_cast<uint32_t*>(g.mx_codes + size_t(pair) * I + col) =
        cvt_e4m3x4(a * inv, b * inv, c * inv, d * inv);
    if ((lane & 7) == 0) g.mx_scales[size_t(pair) * scale_stride + col / 32] = uint8_t(ex + 127);
  }
}

template <int FMT, Mode MODE, int K, int I, bool Ultra, int Stages>
__device__ __forceinline__ void run_sm103_moe(const GemmArgs& g, uint8_t* storage, uint32_t& tmem,
                                   uint64_t (&barrier)[Stages]) {
  using S = tcgen05::Stage<FMT == FMT_NVFP4, Ultra, Stages>;
  constexpr int ne = MODE == Mode::Up ? 2 * I : kHidden;
  constexpr int w_tiles = ne / tcgen05::kWeightRows;
  constexpr int weight_scale_stride = S::fp4 ? K / 16 : K / 32;
  static_assert(ne % tcgen05::kWeightRows == 0 && K % S::step_k == 0 && (!Ultra || K % 192 == 0));
  static_assert(S::tmem_cols(128) <= 256 && Stages * S::bytes(128) + 1024 <= 228 * 1024 / 2);

  asm volatile("griddepcontrol.wait;" ::: "memory");
  int tile_id, w_tile;
  if (!gemm_tile<MODE, w_tiles>(g, tile_id, w_tile)) return;
  const int4 tile = g.w.tiles[tile_id];
  const int split = blockIdx.y * 128;
  if (split >= tile.z) return;
  const int pb = tile.y + split, rows = min(tile.z - split, 128);
  const int n = tcgen05::token_tile(rows), tid = threadIdx.x;
  const int w0 = w_tile * tcgen05::kWeightRows;
  const size_t w_row = size_t(tile.x) * ne + w0;
  const auto* w_codes = g.codes + w_row * (S::fp4 ? K / 2 : K);
  const auto* w_scales = g.scales + w_row * weight_scale_stride;
  const int a_id = tid < rows ? (MODE == Mode::Up ? g.w.pair_token[pb + tid] : pb + tid) : -1;
  tcgen05::accumulate<S::fp4, K, Ultra, Stages>(storage, tmem, barrier, n, tcgen05::kWeightRows, a_id,
                                                w_codes, g.w.a_codes, w_scales, g.w.a_scales);
  constexpr int cols = tcgen05::kWeightRows / 2;
  constexpr int up_bytes = 128 * cols * sizeof(uint16_t);
  static_assert(up_bytes + 128 * sizeof(float) <= Stages * S::bytes(16));
  auto* activated = reinterpret_cast<uint16_t*>(storage);
  auto* row_factors = reinterpret_cast<float*>(storage + up_bytes);
  const uint32_t row_address = tmem + (uint32_t(tid / 32) * 32 << 16);
  const int col = w0 + tid;
  float w_factor = 1.f;
  if constexpr (S::fp4) {
    w_factor = __ldg(g.factors + tile.x);
    if constexpr (MODE == Mode::Up) {
      if (a_id >= 0) row_factors[tid] = w_factor * __ldg(g.w.a_factors + a_id);
      __syncthreads();
    }
  }
  for (int r = 0; r < rows; r += 8) {
    __syncwarp();
    uint32_t values[8];
    tcgen05::load_acc(row_address + r, values);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = r + i;
      if (row >= rows) break;
      float x = __uint_as_float(values[i]);
      if constexpr (S::fp4) {
        if constexpr (MODE == Mode::Up) x *= row_factors[row];
        else x *= w_factor * __ldg(g.w.a_factors + pb + row);
      }
      const float y = __shfl_xor_sync(0xffffffffu, x, 1);
      if (tid & 1) continue;
      if constexpr (MODE == Mode::Up) {
        const float gt = round_bf16(x), u = round_bf16(y);
        const float sig = 1.f / (1.f + __expf(-gt));
        const float v = __fmul_rn(__fmul_rn(softcap(gt, 4.f), sig), softcap(u, 25.f));
        activated[row * cols + tid / 2] = f2bf_bits(v);
      } else {
        store_down<MODE>(g, pb + row, col, x, y);
      }
    }
  }

  tcgen05::release(tmem, S::tmem_cols(n));
  if constexpr (MODE == Mode::Up) {
    if (!S::fp4 && g.mx_codes) {
      quantize_up<I>(g, activated, pb, rows, w0, tid);
    } else {
      const bool aligned = (reinterpret_cast<uintptr_t>(g.out) & 15u) == 0;
      for (int i = tid * 8; i < rows * cols; i += tcgen05::kThreads * 8) {
        auto* dst = g.out + size_t(pb + i / cols) * I + w0 / 2 + i % cols;
        if (aligned) {
          *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(activated + i);
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) dst[j] = activated[i + j];
        }
      }
    }
    if constexpr (S::fp4) {
      if (g.nvfp4_tile_done) {
        static_assert(tcgen05::kThreads / 32 * I * sizeof(uint16_t) <= Stages * S::bytes(16));
        __shared__ int is_last_cta;
        __syncthreads();  // Publish the coalesced stores before the tile's CTA election.
        if (tid == 0) {
          unsigned previous;
          // Publish the BF16 rows and acquire the stores of every preceding CTA.
          asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                       : "=r"(previous) : "l"(g.nvfp4_tile_done + tile_id) : "memory");
          const unsigned expected_ctas = w_tiles * ((tile.z + 127) / 128);
          is_last_cta = previous + 1 == expected_ctas;
        }
        __syncthreads();
        if (is_last_cta) quantize_nvfp4_tile<I, tcgen05::kThreads>(g, storage, tile.y, tile.z);
      }
    }
    __syncthreads();
  }
  // Let the consumer start only after TMEM release and the final stores.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

#endif
template <int FMT, Mode MODE, int K, int I, bool Ultra, int Stages>
__global__ void __launch_bounds__(128, 2) wgemm_sm103_kernel(const GemmArgs g) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
#if __CUDA_ARCH__ != 1030
  static_assert(!Ultra);
#endif
  extern __shared__ __align__(1024) uint8_t storage[];
  __shared__ uint32_t tmem;
  __shared__ uint64_t barrier[Stages];
  run_sm103_moe<FMT, MODE, K, I, Ultra, Stages>(g, storage, tmem, barrier);
#endif
}
