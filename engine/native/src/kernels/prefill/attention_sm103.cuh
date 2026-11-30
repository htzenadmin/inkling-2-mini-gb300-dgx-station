// Included inside attention.cu's anonymous namespace for datacenter Blackwell.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
__device__ __forceinline__ int tc05_sw128(int row, int byte_col) {
  return row * 128 + (byte_col ^ ((row & 7) << 4));
}

__device__ __forceinline__ uint64_t tc05_attention_desc(const void* ptr) {
  const uint32_t addr = smem_addr(ptr);
  return uint64_t((addr & 0x3ffffu) >> 4) | (1ULL << 16) | (64ULL << 32) | (1ULL << 46) | (2ULL << 61);
}

template <bool TmemA>
__device__ __forceinline__ void tc05_attention_mma(uint32_t d, uint64_t a, uint64_t b,
                                                  uint32_t idesc, int accumulate) {
  // FP8 SS and TS operand forms verified by the GB300 attention probe.
  constexpr uint32_t mask = 0;
  if constexpr (TmemA) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;"
                 "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, {%5,%5,%5,%5}, p; }"
                 :: "r"(d), "r"(uint32_t(a)), "l"(b), "r"(idesc), "r"(accumulate), "r"(mask) : "memory");
  } else {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;"
                 "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, {%5,%5,%5,%5}, p; }"
                 :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(accumulate), "r"(mask) : "memory");
  }
}

__device__ __forceinline__ void tc05_store8(uint32_t addr, const uint32_t (&v)[8]) {
  __syncwarp();
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :: "r"(addr), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]),
                  "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]) : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tc05_attention_fence() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}
__device__ __forceinline__ void tc05_rescale_output(uint32_t out, float alpha) {
  if (!__any_sync(0xffffffffu, alpha != 1.f)) return;
#pragma unroll 1
  for (int c = 0; c < D; c += 8) {
    __syncwarp();
    uint32_t v[8];
    tcgen05::load_acc(out + c, v);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __float_as_uint(__uint_as_float(v[i]) * alpha);
    tc05_store8(out + c, v);
  }
}

// Each 32-score batch is read before P reuses eight of the retired columns.
// NP=128 uses the first 32 score columns for all packed probabilities.
template <int NP, bool RawScores>
__device__ __forceinline__ void tc05_pack_probabilities(uint32_t dst, uint32_t src, float log2_scale,
                                                         float ref, float (&sum)[4]) {
  constexpr float p_scale = 448.f;
#pragma unroll 1
  for (int c = 0; c < NP; c += 32) {
    uint32_t packed[8];
#pragma unroll
    for (int g8 = 0; g8 < 32; g8 += 8) {
      __syncwarp();
      uint32_t v[8];
      tcgen05::load_acc(src + c + g8, v);
      float pv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float value = __uint_as_float(v[i]);
        const float x = RawScores ? value * log2_scale : value;
        pv[i] = exp2f(x - ref);
        sum[i / 2] += pv[i];
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = j * 4;
        packed[g8 / 4 + j] = cvt_e4m3_x4(pv[i] * p_scale, pv[i + 1] * p_scale,
                                         pv[i + 2] * p_scale, pv[i + 3] * p_scale);
      }
    }
    tc05_store8(dst + c / 4, packed);
  }
}
#endif

template <bool Sliding>
struct alignas(1024) Tc05AttentionSmem {
  static constexpr int Rows = 128, Keys = Sliding ? BK : 128, RelRows = 208;
  alignas(1024) uint8_t q[Rows * D];
  struct alignas(1024) Kv {
    uint8_t k[Keys * D];
    uint8_t v[Keys * D];
  } kv[2];
  alignas(16) uint16_t rel[RelRows][kRel];
  float qscale[Rows];
  uint16_t list[Sliding ? kAttnMaxTiles : 1];
  int nlist;
  uint32_t tmem;
  uint64_t barrier;
};
static_assert(sizeof(Tc05AttentionSmem<false>) + 1024 <= 228 * 1024 / 2);
static_assert(sizeof(Tc05AttentionSmem<true>) + 1024 <= 228 * 1024 / 2);

template <int KvHeads, bool LocalRel, bool Sliding>
__global__ void __launch_bounds__(128, 2) attn_fp8_sm103_kernel(const AttnParams p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
  using S = Tc05AttentionSmem<Sliding>;
  constexpr int Rows = S::Rows, Keys = S::Keys, Heads = KvHeads * GQA;
  constexpr unsigned cols = 256;
  constexpr uint32_t qk_desc = Sliding ? 0x08100010u : 0x08200010u;
  constexpr uint32_t pv_desc = 0x08210010u;
  constexpr float p_unscale = 1.f / 448.f;
  extern __shared__ __align__(1024) unsigned char tc05_attn_smem[];
  auto& s = *reinterpret_cast<S*>(tc05_attn_smem);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = blockIdx.y;
  const int total_rows = GQA * p.T, r0 = (gridDim.x - 1 - blockIdx.x) * Rows;
  const int r = min(r0 + tid, total_rows - 1);
  const int qpos = p.pos0 + r / GQA, h = g * GQA + r % GQA;
  const int qmin = p.pos0 + r0 / GQA;
  const int qmax = p.pos0 + min(r0 + Rows - 1, total_rows - 1) / GQA;

  for (int row = warp; row < Rows; row += 4) {
    const int qr = min(r0 + row, total_rows - 1);
    const std::size_t qrow = (std::size_t(qr / GQA) * Heads + g * GQA + qr % GQA) * D;
    const auto bits = __ldg(reinterpret_cast<const uint2*>(p.q + qrow + lane * 4));
    const float a = bf_lo(bits.x), b = bf_hi(bits.x), c = bf_lo(bits.y), d = bf_hi(bits.y);
    const float amax = warp_max(fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d))));
    const float scale = amax > 0.f ? amax * (1.f / 448.f) : 1.f;
    const float inv = amax > 0.f ? 448.f / amax : 0.f;
    if (lane == 0) s.qscale[row] = scale * kScale;
    *reinterpret_cast<uint32_t*>(s.q + tc05_sw128(row, lane * 4)) =
        cvt_e4m3_x4(a * inv, b * inv, c * inv, d * inv);
  }

  int tiles;
  if constexpr (Sliding) {
    list_sliding_tiles(s, p.bounds, (p.L + Keys - 1) / Keys, qmin, qmax, warp, lane);
  }
  __syncthreads();
  if constexpr (Sliding) tiles = s.nlist;
  else tiles = (min(qmax + 1, p.L) + Keys - 1) / Keys;

  auto key_start = [&](int tile) {
    if constexpr (Sliding) return int(s.list[tile]) * Keys;
    else return tile * Keys;
  };
  auto fill = [&](int tile) {
    auto& kv = s.kv[tile & 1];
    const int k0 = key_start(tile);
    for (int i = tid; i < Keys * D / 16; i += Rows) {
      const int row = i / (D / 16), col = i % (D / 16) * 16;
      const bool valid = k0 + row < p.L;
      const size_t offset = (size_t(valid ? k0 + row : 0) * KvHeads + g) * D + col;
      const int dest = tc05_sw128(row, col);
      cp_async16(kv.k + dest, static_cast<const uint8_t*>(p.k) + offset, valid ? 16 : 0);
      cp_async16(kv.v + dest, static_cast<const uint8_t*>(p.v) + offset, valid ? 16 : 0);
    }
    cp_commit();
  };

  if (tiles) fill(0);
  if (warp == 0) {
    __syncwarp();
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_addr(&s.tmem)), "r"(cols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  const unsigned bar = smem_addr(&s.barrier);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  tc05_attention_fence();
  const uint32_t o = s.tmem, scores = o + D;
  const uint32_t warp_row = uint32_t(warp * 32) << 16;
  const float qscale = s.qscale[tid], qscale_log2 = qscale * kLog2e;
  unsigned phase = 0;
  auto commit = [&] {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(bar) : "memory");
  };
  auto wait = [&] {
    if (tid == 0) tcgen05::wait_mma(bar, phase);
    phase ^= 1;
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  };

  float row_max = -INFINITY, sum[4]{};
  bool have_o = false;
  float rq[kRel];
  bool have_rq = false;
  const size_t q_row = size_t(r / GQA) * Heads + h;
  const auto* rel = reinterpret_cast<const uint16_t*>(p.rel);
  const auto* relw = reinterpret_cast<const uint16_t*>(p.rel_proj);
  for (int tile = 0; tile < tiles; ++tile) {
    const auto& kv = s.kv[tile & 1];
    cp_wait<0>();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (tid == 0) {
#pragma unroll
      for (int k = 0; k < D; k += 32)
        tc05_attention_mma<false>(scores, tc05_attention_desc(s.q + k), tc05_attention_desc(kv.k + k), qk_desc, k != 0);
      commit();
    }
    if (tile + 1 < tiles) fill(tile + 1);
    wait();

    const int k0 = key_start(tile);
    if constexpr (!Sliding) {
      // A complete distant tile has neither position masks nor relative bias.
      if (k0 + Keys <= p.L && qmin - (k0 + Keys - 1) >= kRelExtent) {
        float next_max = row_max;
#pragma unroll 1
        for (int c = 0; c < Keys; c += 8) {
          __syncwarp();
          uint32_t v[8];
          tcgen05::load_acc(scores + warp_row + c, v);
#pragma unroll
          for (int i = 0; i < 8; ++i)
            next_max = fmaxf(next_max, __uint_as_float(v[i]) * qscale_log2);
        }
        const float ref = next_max == -INFINITY ? 0.f : next_max;
        const float alpha = next_max > row_max ? exp2f(row_max - ref) : 1.f;
        row_max = next_max;
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] *= alpha;
        if (have_o) tc05_rescale_output(o + warp_row, alpha);
        tc05_pack_probabilities<Keys, true>(scores + warp_row, scores + warp_row, qscale_log2, ref, sum);
        tc05_attention_fence();
        if (tid == 0) {
#pragma unroll
          for (int k = 0; k < Keys; k += 32)
            tc05_attention_mma<true>(o, scores + k / 4, tc05_attention_desc(kv.v + k * D),
                                      pv_desc, have_o || k != 0);
          commit();
        }
        wait();
        have_o = true;
        continue;
      }
    }

    // A masked, biased or partially distant tile retains the 64-key updates.
    for (int sub = 0; sub < Keys && k0 + sub < p.L && (Sliding || k0 + sub <= qmax); sub += BK) {
      const int begin = k0 + sub;
      int kmin = begin, kmax = min(begin + BK, p.L) - 1;
      bool far = !Sliding && qmin - kmax >= kRelExtent;
      if constexpr (Sliding) {
        const auto bounds = __ldg(p.bounds + s.list[tile]);
        kmin = bounds.x;
        kmax = bounds.y;
      }
      const int rel_lo = max(0, qmin - kmax);
      const int rel_hi = min(kRelExtent - 1, qmax - kmin);
      const bool has_bias = !far && rel_hi >= rel_lo;
      const bool stage_rel = LocalRel && has_bias && rel_hi - rel_lo + 1 <= S::RelRows;
      if (stage_rel) {
        for (int i = tid; i < (rel_hi - rel_lo + 1) * 2; i += Rows) {
          reinterpret_cast<uint4*>(s.rel)[i] = __ldg(reinterpret_cast<const uint4*>(relw + rel_lo * kRel) + i);
        }
      }
      if constexpr (LocalRel) {
        if (has_bias && !have_rq) {
          const auto* query = reinterpret_cast<const uint16_t*>(p.rel_query) + q_row * kRel;
#pragma unroll
          for (int i = 0; i < kRel; ++i) rq[i] = bf2f(__ldg(query + i));
          have_rq = true;
        }
        if (stage_rel) __syncthreads();
      }

      auto score = [&](uint32_t bits, int j) {
        const float value = __uint_as_float(bits);
        if (far) return value * qscale_log2;
        if (begin + j >= p.L) return -INFINITY;
        const int kp = Sliding ? __ldg(p.kpos + begin + j) : begin + j;
        const int d = qpos - kp;
        if (kp < 0 || d < 0 || (Sliding && d >= kRelExtent)) return -INFINITY;
        float scaled = __fmul_rn(value, qscale);
        if (d < kRelExtent) {
          if constexpr (LocalRel) {
            const auto* weights = stage_rel ? s.rel[d - rel_lo] : relw + d * kRel;
            float bias = 0.f;
#pragma unroll
            for (int i = 0; i < kRel; ++i) bias = fmaf(rq[i], bf2f(weights[i]), bias);
            scaled += round_bf16(bias);
          } else {
            scaled += bf2f(__ldg(rel + q_row * kRelExtent + d));
          }
        }
        return scaled * kLog2e;
      };

      float next_max = row_max;
      for (int c = 0; c < BK; c += 8) {
        __syncwarp();
        uint32_t v[8];
        const uint32_t addr = scores + warp_row + sub + c;
        tcgen05::load_acc(addr, v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float x = score(v[j], c + j);
          next_max = fmaxf(next_max, x);
          if (!far) v[j] = __float_as_uint(x);
        }
        if (!far) tc05_store8(addr, v);
      }
      const float ref = next_max == -INFINITY ? 0.f : next_max;
      const float alpha = next_max > row_max ? exp2f(row_max - ref) : 1.f;
      row_max = next_max;
#pragma unroll
      for (int i = 0; i < 4; ++i) sum[i] *= alpha;
      if (have_o) tc05_rescale_output(o + warp_row, alpha);
      if (far)
        tc05_pack_probabilities<BK, true>(scores + warp_row, scores + warp_row + sub, qscale_log2, ref, sum);
      else
        tc05_pack_probabilities<BK, false>(scores + warp_row, scores + warp_row + sub, qscale_log2, ref, sum);
      tc05_attention_fence();
      if (tid == 0) {
#pragma unroll
        for (int k = 0; k < BK; k += 32)
          tc05_attention_mma<true>(o, scores + k / 4,
                                    tc05_attention_desc(kv.v + (sub + k) * D), pv_desc, have_o || k != 0);
        commit();
      }
      wait();
      have_o = true;
    }
  }

  // The K/V stages are dead. Use 32 KiB of the slab for coalesced BF16 stores.
  auto* output = reinterpret_cast<uint16_t*>(s.kv);
  const float denom = (sum[0] + sum[1]) + (sum[2] + sum[3]);
  const auto* proj = reinterpret_cast<const uint16_t*>(p.proj) + size_t(r / GQA) * p.ld;
  const float lse = (row_max + log2f(denom)) * kLn2;
  const float sink = bf2f(proj[Heads * (2 * D + kRel) + h]);
  const float sink_gate = 1.f / (1.f + expf(-(lse - sink)));
  for (int c = 0; c < D; c += 8) {
    uint32_t v[8]{};
    if (have_o) {
      __syncwarp();
      tcgen05::load_acc(o + warp_row + c, v);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float gate = bf2f(proj[Heads * D + h * D + c + j]);
      const float val = denom > 0.f ? round_bf16(__uint_as_float(v[j]) * p_unscale / denom * sink_gate) : 0.f;
      output[tid * D + c + j] = f2bf_bits(val * (1.f / (1.f + expf(-gate))));
    }
  }
  tcgen05::release(o, cols);
  auto* out = reinterpret_cast<uint16_t*>(p.out);
  const bool aligned = (reinterpret_cast<uintptr_t>(out) & 15u) == 0;
  const int valid_rows = min(Rows, total_rows - r0);
  for (int i = tid * 8; i < valid_rows * D; i += Rows * 8) {
    const int row = r0 + i / D;
    const size_t offset = (size_t(row / GQA) * Heads + g * GQA + row % GQA) * D + i % D;
    if (aligned) *reinterpret_cast<uint4*>(out + offset) = *reinterpret_cast<const uint4*>(output + i);
    else {
#pragma unroll
      for (int j = 0; j < 8; ++j) out[offset + j] = output[i + j];
    }
  }
#endif
}

template <int KvHeads, bool LocalRel, bool Sliding>
void launch_tc05_attention(const AttnParams& p, cudaStream_t stream) {
  constexpr int smem = sizeof(Tc05AttentionSmem<Sliding>);
  static thread_local int configured_device = -1;
  int device;
  if (cudaGetDevice(&device) != cudaSuccess) throw std::runtime_error("prefill tcgen05 attention: device query failed");
  if (device != configured_device) {
    if (cudaFuncSetAttribute(attn_fp8_sm103_kernel<KvHeads, LocalRel, Sliding>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)
      throw std::runtime_error("prefill tcgen05 attention: shared memory attribute failed");
    configured_device = device;
  }
  const dim3 grid((GQA * p.T + 127) / 128, KvHeads);
  attn_fp8_sm103_kernel<KvHeads, LocalRel, Sliding><<<grid, 128, smem, stream>>>(p);
}

// 0 = disabled, 1 = force all (full + sliding), 2 = auto (long full attention only).
int tc05_attention_mode() {
  const char* env = std::getenv("INGINE_SM103_TCGEN05_ATTN");
  const std::string_view value = env ? env : "";
  if (value == "0") return 0;
  if (value == "1") return 1;
  if (value.empty() || value == "auto") return 2;
  throw std::invalid_argument("INGINE_SM103_TCGEN05_ATTN must be auto, 0 or 1");
}
