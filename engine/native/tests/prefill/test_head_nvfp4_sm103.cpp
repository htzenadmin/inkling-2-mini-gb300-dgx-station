// Compare the production draft and target dispatch with their BF16-input heads.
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
void check_target_head(int M, int N, cudaStream_t stream) {
  constexpr int support = kb::RejectSpec::kSupport;
  constexpr float activation_scale = 448.f / 16384.f;
  const int lda = K + 8, ldc = (N + 7) / 8 * 8;
  Rng rng(0x5300 + M * 127 + N);
  std::vector<uint8_t> codes(size_t(N) * (K / 2)), scales(size_t(N) * (K / 16));
  for (auto& c : codes) c = uint8_t(rng.next());
  for (int r = 0; r < N; ++r)
    for (int b = 0; b < K / 16; ++b)
      scales[r * (K / 16) + b] = uint8_t(0x38 - 8 * ((r + b) % 3));
  constexpr float levels[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  std::vector<Bf> input(size_t(M) * lda);
  for (int r = 0; r < M; ++r) {
    for (int k = 0; k < K; ++k) {
      const auto bits = rng.next();
      const float v = (k % 16 == 0 ? 6.f : levels[(bits >> 4) & 7]) * activation_scale;
      input[size_t(r) * lda + k] = float_to_bf16(bits & 1 ? v : -v);
    }
  }
  const DeviceArray<uint8_t> wc(codes), ws(scales);
  const DeviceArray<Bf> a(input);
  const ingine::kernels::head::Nvfp4Matrix w{wc.get(), ws.get(), 0.125f, N, 0};
  const size_t bytes = kb::head_sample_nvfp4_workspace_bytes(M, N);
  const size_t parts = kb::head_partials_nvfp4(M, N);
  const auto align = [](size_t v) { return (v + 255) & ~size_t(255); };
  const size_t factor_offset = align(parts * sizeof(int2)) + align(size_t(M) * (K / 2)) +
                               align(size_t(M) * (K / 16));
  DeviceArray<int2> scratch((bytes + sizeof(int2) - 1) / sizeof(int2));
  DeviceArray<float> raw(size_t(M) * ldc), temps(M), scores(M * support), lse(parts * 2);
  DeviceArray<int32_t> ids(M), picked(std::vector<int32_t>(M, 0));
  DeviceArray<uint8_t> active(std::vector<uint8_t>(M, 1));
  std::vector<int32_t> host_support(M * support);
  for (int r = 0; r < M; ++r)
    for (int j = 0; j < support; ++j) host_support[r * support + j] = (r * 7 + j) % N;
  const DeviceArray<int32_t> support_ids(host_support);
  const DeviceArray<float> probs(std::vector<float>(M * support, 1.f / support));
  const kb::RejectSpec reject{active.get(), support_ids.get(), probs.get(), picked.get(),
                              scores.get(), lse.get()};
  struct Result {
    std::vector<int32_t> tokens;
    std::vector<float> logits, draft_scores;
  };
  auto run = [&](bool enabled, float temperature, bool rejection) {
    INGINE_CHECK(setenv("INGINE_SM103_TCGEN05_HEAD", enabled ? "1" : "0", 1) == 0);
    temps.upload(std::vector<float>(M, temperature));
    INGINE_TEST_CUDA(cudaMemsetAsync(scratch.get(), 0xff, bytes, stream));
    kb::head_sample_nvfp4(a.get(), lda, w, M, temps.get(), 442123, raw.get(), ldc,
                         scratch.get(), ids.get(), stream, nullptr, nullptr,
                         rejection ? &reject : nullptr, nullptr, nullptr, 0, bytes);
    INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
    if (enabled) {
      float factor;
      const auto* ptr = reinterpret_cast<const uint8_t*>(scratch.get()) + factor_offset;
      INGINE_TEST_CUDA(cudaMemcpy(&factor, ptr, sizeof(factor), cudaMemcpyDeviceToHost));
      INGINE_CHECK(std::abs(factor - 1.f / 16384.f) <= 1e-10f);
    }
    return Result{ids.download(), raw.download(), rejection ? scores.download() : std::vector<float>{}};
  };
  for (int mode = 0; mode < 3; ++mode) {
    const float temperature = mode == 0 ? 0.f : 0.8f;
    const bool rejection = mode == 2;
    const auto ref = run(false, temperature, rejection), got = run(true, temperature, rejection);
    float peak = 0.f, max_err = 0.f;
    for (int r = 0; r < M; ++r) {
      for (int c = 0; c < N; ++c) {
        const auto index = size_t(r) * ldc + c;
        INGINE_CHECK(std::isfinite(got.logits[index]));
        max_err = std::max(max_err, std::abs(got.logits[index] - ref.logits[index]));
        peak = std::max(peak, std::abs(ref.logits[index]));
      }
    }
    std::printf("target head M=%d N=%d T=%.1f reject=%d max_diff=%.8g\n",
                M, N, temperature, int(rejection), max_err);
    INGINE_CHECK(ref.tokens == got.tokens);
    INGINE_CHECK(max_err <= 2e-5f + 1e-4f * peak);
    for (size_t i = 0; i < ref.draft_scores.size(); ++i) {
      INGINE_CHECK(std::isfinite(got.draft_scores[i]));
      INGINE_CHECK(std::abs(ref.draft_scores[i] - got.draft_scores[i]) <= 1e-4f);
    }
  }
}
}  // namespace

int main() {
  if (skip_without_gpu() || !pf::device_supports_tcgen05_wgemm()) return kSkip;
  cudaStream_t stream;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (int M : {32, 64, 128, 384})
    for (int N : {256, 4096}) check_head(M, N, stream);
  check_head(65, 257, stream);
  for (int M : {17, 64, 128, 300}) check_target_head(M, 257, stream);
  INGINE_TEST_CUDA(cudaStreamDestroy(stream));
}
