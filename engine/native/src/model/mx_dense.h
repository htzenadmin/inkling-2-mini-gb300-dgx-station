#pragma once

#include "core/device.h"
#include "kernels/batch/mx_gemm.h"
#include "model/model_data.h"

namespace ingine::model {

// Each packed range starts at its own aligned scale atom. A short suffix
// keeps its original BF16 weights and uses the standard GEMM.
template <class Bf16Gemm>
void project_mxfp8(const Layer& layer, const __nv_bfloat16* x, bool single, int tokens,
                   __nv_bfloat16* out, int ldc, kernels::bdraft::Mx scratch,
                   __nv_bfloat16* aligned_out, kernels::bdraft::MxGemm& gemm,
                   Bf16Gemm bf16, cudaStream_t stream) {
  int packed_input = -1;
  for (const auto& part : layer.wproj_mx) {
    if (!part.rows) break;
    const int input = single ? 0 : part.input;
    const auto* a = x + std::size_t(input) * tokens * HIDDEN;
    auto* dst = out + part.offset;
    if (part.packed_rows) {
      if (packed_input != input) {
        kernels::bdraft::mx_quantize(a, tokens, HIDDEN, scratch, stream);
        packed_input = input;
      }
      auto* y = aligned_out ? aligned_out : dst;
      const int ld = aligned_out ? part.packed_rows : ldc;
      gemm.run(scratch.q, scratch.sf, part.weights.q, part.weights.sf, y, ld,
                tokens, part.packed_rows, HIDDEN, stream);
      if (aligned_out) {
        const auto bytes = std::size_t(part.packed_rows) * sizeof(*y);
        CUDA_CHECK(cudaMemcpy2DAsync(dst, ldc * sizeof(*dst), y, bytes, bytes, tokens,
                                     cudaMemcpyDeviceToDevice, stream));
      }
    }
    if (part.rows > part.packed_rows)
      bf16(a, part.tail, dst + part.packed_rows, part.rows - part.packed_rows);
  }
}

inline bool project_mxfp8_output(const Layer& layer, const __nv_bfloat16* input, int tokens, int width,
                                  void* output, bool fp32, kernels::bdraft::Mx scratch,
                                  kernels::bdraft::MxGemm& gemm, cudaStream_t stream) {
  if (!layer.wo_mx.q) return false;
  kernels::bdraft::mx_quantize(input, tokens, width, scratch, stream);
  if (fp32)
    return gemm.run_fp32(scratch.q, scratch.sf, layer.wo_mx.q, layer.wo_mx.sf, static_cast<float*>(output),
                         HIDDEN, tokens, HIDDEN, width, stream);
  gemm.run(scratch.q, scratch.sf, layer.wo_mx.q, layer.wo_mx.sf, static_cast<__nv_bfloat16*>(output),
            HIDDEN, tokens, HIDDEN, width, stream);
  return true;
}

}  // namespace ingine::model
