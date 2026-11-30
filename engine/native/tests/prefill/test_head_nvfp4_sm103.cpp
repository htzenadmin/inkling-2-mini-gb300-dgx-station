// Compare the production dispatch with the BF16-input draft head.
#include "common/test_util.h"
#include "kernels/batch/dense.h"
#include "kernels/prefill/prefill.h"

#include <algorithm>

namespace {
using namespace ingine::test;
namespace kb = ingine::kernels::batch;
namespace pf = ingine::kernels::prefill;
using Bf = __nv_bfloat16;
constexpr int K = pf::kHidden, Top = 16, VBegin = 47000;

void check_head(int M, int N, cudaStream_t stream) {
  const int lda = K + (M == 65 ? 8 : 0);
  Rng rng(0x103a + M * 129 + N);
  std::vector<uint8_t> codes(size_t(N) * (K / 2)), scales(size_t(N) * (K / 16));
  for (auto& code : codes) code = uint8_t(rng.next());
  for (int r = 0; r < N; ++r)
    for (int b = 0; b < K / 16; ++b) scales[r * (K / 16) + b] = uint8_t(0x38 - 8 * ((r + b) % 3));

  constexpr float levels[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  std::vector<Bf> input(size_t(M) * lda);
  for (int r = 0; r < M; ++r) {
    for (int k = 0; k < K; ++k) {
      const auto bits = rng.next();
      float value = k % 16 == 0 ? 6.f : levels[(bits >> 4) & 7];
      // The block maxima stay fixed. Small residuals confirm that the new
      // output came from quantized activations instead of a silent fallback.
      if (k % 17 == r % 17 && value < 6.f) value += 0.0625f;
      input[size_t(r) * lda + k] = float_to_bf16(std::ldexp((bits & 1) ? value : -value, -5 - r % 2));
    }
  }
  const DeviceArray<uint8_t> wc(codes), ws(scales);
  const DeviceArray<Bf> a(input);
  const ingine::kernels::head::Nvfp4Matrix w{wc.get(), ws.get(), 0.125f, N, VBegin};
  DeviceArray<uint8_t> scratch(kb::head_topk16_nvfp4_workspace_bytes(M, N));
  DeviceArray<float> old_vals(M * Top), new_vals(M * Top);
  DeviceArray<int32_t> old_ids(M * Top), new_ids(M * Top);
  INGINE_CHECK(setenv("INGINE_SM103_TCGEN05_DRAFT_HEAD", "0", 1) == 0);
  kb::head_topk16_nvfp4(a.get(), lda, w, M, scratch.get(), old_vals.get(), old_ids.get(), stream);
  INGINE_CHECK(setenv("INGINE_SM103_TCGEN05_DRAFT_HEAD", "1", 1) == 0);
  kb::head_topk16_nvfp4(a.get(), lda, w, M, scratch.get(), new_vals.get(), new_ids.get(), stream);
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));

  const auto oi = old_ids.download(), ni = new_ids.download();
  const auto ov = old_vals.download(), nv = new_vals.download();
  int top1 = 0, shared = 0;
  float max_err = 0.f, peak = 0.f;
  for (int r = 0; r < M; ++r) {
    const int base = r * Top;
    top1 += oi[base] == ni[base];
    const auto first = oi.begin() + base, last = first + Top;
    for (int i = base; i < base + Top; ++i) {
      INGINE_CHECK(ni[i] >= VBegin && ni[i] < VBegin + N && std::isfinite(nv[i]));
      INGINE_CHECK(std::find(ni.begin() + base, ni.begin() + i, ni[i]) == ni.begin() + i);
      if (i > base)
        INGINE_CHECK(nv[i - 1] > nv[i] || (nv[i - 1] == nv[i] && ni[i - 1] < ni[i]));
      const auto match = std::find(first, last, ni[i]);
      if (match != last) {
        ++shared;
        const float ref = ov[match - oi.begin()];
        peak = std::max(peak, std::abs(ref));
        max_err = std::max(max_err, std::abs(nv[i] - ref));
      }
    }
  }
  std::printf("draft head M=%d N=%d top1=%d/%d overlap=%d/%d max_diff=%.8g peak=%.8g\n",
              M, N, top1, M, shared, M * Top, max_err, peak);
  INGINE_CHECK(top1 >= 0.95 * M && shared >= 0.98 * M * Top);
  INGINE_CHECK(max_err > 0.f && max_err <= 1e-5f + 0.02f * peak);
}
}  // namespace

int main() {
  if (skip_without_gpu() || !pf::device_supports_tcgen05_wgemm()) return kSkip;
  cudaStream_t stream;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (int M : {32, 64, 128, 384})
    for (int N : {256, 4096}) check_head(M, N, stream);
  check_head(65, 257, stream);
  INGINE_TEST_CUDA(cudaStreamDestroy(stream));
}
