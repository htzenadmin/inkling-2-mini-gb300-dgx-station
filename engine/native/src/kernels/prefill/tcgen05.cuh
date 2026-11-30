#pragma once

#include "kernels/prefill/common.cuh"

namespace ingine::kernels::prefill::tcgen05 {

constexpr int kWeightRows = 128, kThreads = 128;
constexpr int kCodeBytes = 32, kScaleBytes = 512;

__host__ __device__ constexpr int token_tile(int rows) {
  return rows <= 16 ? 16 : rows <= 32 ? 32 : rows <= 64 ? 64 : 128;
}

template <bool FP4, bool Ultra, int Stages>
struct Stage {
  static constexpr bool fp4 = FP4;
  static_assert(!Ultra || fp4);
  static_assert(Stages == 2 || Stages == 3);
  static constexpr int step_k = Ultra ? 96 : fp4 ? 64 : 32;
  static constexpr int steps = fp4 ? 2 : 4;
  static constexpr int atoms = Ultra ? 3 : fp4 ? steps : 1;
  static constexpr int step_bytes = Ultra ? 48 : kCodeBytes;
  static constexpr int operand_stride = Ultra ? 128 : steps * kCodeBytes;
  static constexpr int bank_cols = 2 * atoms * 4;

  __host__ __device__ static constexpr int bytes(int n) {
    return (kWeightRows + n) * operand_stride + 2 * atoms * kScaleBytes;
  }

  __host__ __device__ static constexpr int tmem_cols(int n) {
    int cols = 32;
    while (cols < n + Stages * bank_cols) cols *= 2;
    return cols;
  }

  uint8_t* data;
  int n;

  __device__ uint8_t* weights() const { return data; }
  __device__ uint8_t* activations() const {
    return weights() + kWeightRows * (Ultra ? operand_stride : kCodeBytes);
  }
  __device__ uint8_t* weight_scales(int atom) const {
    return data + (kWeightRows + n) * operand_stride + 2 * atom * kScaleBytes;
  }
  __device__ uint8_t* act_scales(int atom) const { return weight_scales(atom) + kScaleBytes; }
  __device__ uint8_t* operand(uint8_t* base, int step) const {
    if constexpr (Ultra) return base + step * step_bytes;
    else return base + step * (kWeightRows + n) * kCodeBytes;
  }
};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
__device__ __forceinline__ uint64_t smem_descriptor(const void* ptr, unsigned stride) {
  // Unswizzled K-major operands and scale atoms both use a 128-byte leading offset.
  return ((smem_addr(ptr) & 0x3ffffu) >> 4) | (uint64_t(128 / 16) << 16) |
         (uint64_t(stride / 16) << 32) | (1ULL << 46);
}

template <bool Ultra>
__device__ __forceinline__ uint64_t operand_descriptor(const void* ptr) {
  if constexpr (Ultra) {
    // Each stage packs two 48-byte steps at byte 0 and 48 of a 128-byte
    // swizzle row. Both fit in one swizzle atom, so relative LBO suffices.
    return ((smem_addr(ptr) & 0x3ffffu) >> 4) | (1ULL << 16) | (64ULL << 32) | (1ULL << 46) | (2ULL << 61);
  } else {
    return smem_descriptor(ptr, 256);
  }
}

__device__ __forceinline__ void copy_scales(uint32_t dst, const uint8_t* src) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"
               :: "r"(dst), "l"(smem_descriptor(src, 128)) : "memory");
}

template <bool FP4, bool Ultra>
__device__ __forceinline__ void mma(uint32_t dst, const uint8_t* w, const uint8_t* a, int n, unsigned sf_id,
                                   uint32_t sfa, uint32_t sfb, int accumulate) {
  const uint64_t wd = operand_descriptor<Ultra>(w), ad = operand_descriptor<Ultra>(a);
  const uint32_t shape = (1u << 27) | (uint32_t(n / 8) << 17);
  if constexpr (FP4) {
    uint32_t idesc = shape | (1u << 7) | (1u << 10);
#if __CUDA_ARCH__ == 1030
    if constexpr (Ultra) idesc |= (1u << 31) | (sf_id << 29) | (sf_id << 4);
#endif
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0;"
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
                 "[%0], %1, %2, %3, [%4], [%5], p; }"
                 :: "r"(dst), "l"(wd), "l"(ad), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate) : "memory");
  } else {
    const uint32_t idesc = shape | (1u << 23) | (sf_id << 29) | (sf_id << 4);
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %6, 0;"
                 "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
                 "[%0], %1, %2, %3, [%4], [%5], p; }"
                 :: "r"(dst), "l"(wd), "l"(ad), "r"(idesc), "r"(sfa), "r"(sfb), "r"(accumulate) : "memory");
  }
}

__device__ __forceinline__ void wait_mma(unsigned bar, unsigned parity) {
  unsigned ready;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;"
                 "selp.u32 %0, 1, 0, p; }"
                 : "=r"(ready) : "r"(bar), "r"(parity) : "memory");
  } while (!ready);
}

__device__ __forceinline__ void load_acc(uint32_t addr, uint32_t (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
                 "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
               : "r"(addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void cp_scale_word(void* dst, const void* src, int bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :: "r"(smem_addr(dst)), "l"(src), "r"(bytes) : "memory");
}

template <bool FP4, int K, bool Ultra, int Stages, bool MaskWeights>
__device__ __forceinline__ void stage_inputs(Stage<FP4, Ultra, Stages> stage, int first, const uint8_t* w_codes,
                                             const uint8_t* a_codes, const uint8_t* w_scales,
                                             const uint8_t* a_scales, int a_id, int weight_rows, int tid) {
  using S = Stage<FP4, Ultra, Stages>;
  constexpr int code_stride = S::fp4 ? K / 2 : K;
  constexpr int scale_count = S::fp4 ? K / 16 : K / 32;
  // Checkpoint rows are compact. Only quantized MXFP8 activation rows pad to four scales.
  constexpr int act_scale_stride = S::fp4 ? scale_count : (scale_count + 3) / 4 * 4;

  const bool weight_valid = !MaskWeights || tid < weight_rows;
  const int weight_id = weight_valid ? tid : 0;
  const int w_bytes = weight_valid ? 16 : 0;
  // Base layout is two 8x16-byte core matrices per K step. Ultra
  // instead stores a whole 128-byte swizzle row for the two K steps.
#pragma unroll
  for (int j = 0; j < S::steps; ++j) {
    const int k_step = first + j;
    if (k_step >= K / S::step_k) break;
    const auto* w = w_codes + size_t(weight_id) * code_stride + k_step * S::step_bytes;
    const auto* a = a_id >= 0 ? a_codes + size_t(a_id) * code_stride + k_step * S::step_bytes : a_codes;
    const int bytes = a_id >= 0 ? 16 : 0;
#pragma unroll
    for (int chunk = 0; chunk < S::step_bytes / 16; ++chunk) {
      if constexpr (Ultra) {
        const int sector = j * (S::step_bytes / 16) + chunk;
        const int offset = tid * S::operand_stride + (sector ^ (tid & 7)) * 16;
        cp_async16(stage.weights() + offset, w + chunk * 16, w_bytes);
        if (tid < stage.n) cp_async16(stage.activations() + offset, a + chunk * 16, bytes);
      } else {
        const int offset = (tid / 8) * 256 + (tid % 8) * 16 + chunk * 128;
        cp_async16(stage.operand(stage.weights(), j) + offset, w + chunk * 16, w_bytes);
        if (tid < stage.n) cp_async16(stage.operand(stage.activations(), j) + offset, a + chunk * 16, bytes);
      }
    }
  }
  if constexpr (!FP4) cp_commit();

  const int word = (tid % 32) * 4 + tid / 32;
#pragma unroll
  for (int atom = 0; atom < S::atoms; ++atom) {
    const int kb = Ultra ? first * 6 + atom * 4 : S::fp4 ? (first + atom) * 4 : first;
    if (kb >= scale_count) break;
    if constexpr (FP4) {
      const auto* ws = w_scales + size_t(weight_id) * scale_count + kb;
      const auto* as = a_id >= 0 ? a_scales + size_t(a_id) * act_scale_stride + kb : a_scales;
      if (kb + 4 <= scale_count && ((reinterpret_cast<uintptr_t>(ws) | reinterpret_cast<uintptr_t>(as)) & 3u) == 0) {
        cp_scale_word(stage.weight_scales(atom) + 4 * word, ws, weight_valid ? 4 : 0);
        cp_scale_word(stage.act_scales(atom) + 4 * word, as, a_id >= 0 ? 4 : 0);
        continue;
      }
    }
    uint32_t w = 0, a = 0;
#pragma unroll
    for (int byte = 0; byte < 4; ++byte) {
      if (kb + byte >= scale_count) break;
      if (weight_valid) w |= uint32_t(w_scales[size_t(weight_id) * scale_count + kb + byte]) << (8 * byte);
      if (a_id >= 0) a |= uint32_t(a_scales[size_t(a_id) * act_scale_stride + kb + byte]) << (8 * byte);
    }
    reinterpret_cast<uint32_t*>(stage.weight_scales(atom))[word] = w;
    reinterpret_cast<uint32_t*>(stage.act_scales(atom))[word] = a;
  }
  if constexpr (FP4) cp_commit();
}

// Shared datapath for grouped experts and the dense, tail-masked draft head.
template <bool FP4, int K, bool Ultra, int Stages, bool MaskWeights = false>
__device__ __forceinline__ void accumulate(uint8_t* storage, uint32_t& tmem, uint64_t (&barrier)[Stages],
                                          int n, int weight_rows, int a_id, const uint8_t* w_codes,
                                          const uint8_t* a_codes, const uint8_t* w_scales,
                                          const uint8_t* a_scales) {
  using S = Stage<FP4, Ultra, Stages>;
  static_assert(K % S::step_k == 0 && (!Ultra || K % 192 == 0));
  constexpr int steps = K / S::step_k;
  constexpr int groups = (steps + S::steps - 1) / S::steps;
  const int tid = threadIdx.x;
  const unsigned tmem_cols = S::tmem_cols(n);
  auto stage = [&](int slot) { return S{storage + slot * S::bytes(n), n}; };
  auto fill = [&](int group) {
    stage_inputs<FP4, K, Ultra, Stages, MaskWeights>(stage(group % Stages), group * S::steps,
                                w_codes, a_codes, w_scales, a_scales, a_id, weight_rows, tid);
  };
  fill(0);
  if constexpr (Stages == 3 && groups > 1) fill(1);

  if (tid < 32) {
    __syncwarp();
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_addr(&tmem)), "r"(tmem_cols) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }
  if (tid == 0) {
#pragma unroll
    for (int slot = 0; slot < Stages; ++slot)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_addr(barrier + slot)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

  for (int group = 0; group < groups; ++group) {
    const int slot = group % Stages;
    const int first = group * S::steps;
    if (group + 1 < groups) cp_wait<Stages - 2>();
    else cp_wait<0>();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    if (tid == 0) {
      const auto smem = stage(slot);
      const uint32_t d = tmem;
      const uint32_t sfa = d + n + slot * S::bank_cols, sfb = sfa + S::atoms * 4;
#pragma unroll
      for (int atom = 0; atom < S::atoms; ++atom) {
        if (!Ultra && S::fp4 && first + atom >= steps) break;
        copy_scales(sfa + atom * 4, smem.weight_scales(atom));
        copy_scales(sfb + atom * 4, smem.act_scales(atom));
      }
#pragma unroll
      for (int j = 0; j < S::steps; ++j) {
        if (first + j >= steps) break;
        const int atom_offset = S::fp4 ? j * 4 : 0;
        const int sf_id = Ultra ? j * 2 : S::fp4 ? 0 : j;
        mma<FP4, Ultra>(d, smem.operand(smem.weights(), j), smem.operand(smem.activations(), j),
                        n, sf_id, sfa + atom_offset, sfb + atom_offset, first + j);
      }
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                   :: "r"(smem_addr(barrier + slot)) : "memory");
    }
    // Issue the current MMA before waiting for the old consumer of the refill
    // slot. The current slot's commit is observed only upon reuse or at drain.
    const int next = group + Stages - 1;
    if (next < groups) {
      if (next >= Stages) {
        if (tid == 0) wait_mma(smem_addr(barrier + next % Stages), ((next - Stages) / Stages) & 1);
        __syncthreads();
      }
      fill(next);
    }
  }

  constexpr int last = groups - 1;
  if (tid == 0) wait_mma(smem_addr(barrier + last % Stages), (last / Stages) & 1);
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void release(uint32_t tmem, unsigned cols) {
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (threadIdx.x < 32) {
    __syncwarp();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                 :: "r"(tmem), "r"(cols) : "memory");
  }
  __syncthreads();
}
#endif

}  // namespace ingine::kernels::prefill::tcgen05
