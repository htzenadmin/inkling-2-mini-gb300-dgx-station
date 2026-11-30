// Check OUTER_VEC_32F fallback and cuBLASLt VEC32_UE8M0 against numerical references.
#include "common/test_util.h"
#include "kernels/batch/draft.h"
#include "kernels/batch/mx_gemm.h"
#include "kernels/common/device_info.h"
#include "kernels/prefill/prefill.h"

#include <algorithm>
#include <type_traits>

namespace {
using namespace ingine::test;
namespace pf = ingine::kernels::prefill;
namespace kd = ingine::kernels::bdraft;
using Bf = __nv_bfloat16;

struct Rows {
  std::vector<uint8_t> codes;
  std::vector<float> scales;
  std::vector<Bf> bf16;

  Rows(int rows, int width, int stride, uint64_t seed)
      : codes(size_t(rows) * stride), scales(rows), bf16(size_t(rows) * stride) {
    Rng rng(seed);
    for (int row = 0; row < rows; ++row) {
      scales[row] = std::ldexp(1.f, -3 - int((row + seed) % 5));
      for (int k = 0; k < width; ++k) {
        const auto bits = rng.next();
        const uint8_t code = (bits & 0x80) | (0x28 + (bits >> 8) % 24);
        const size_t offset = size_t(row) * stride + k;
        codes[offset] = code;
        bf16[offset] = float_to_bf16(e4m3_to_float(code) * scales[row]);
      }
    }
  }
};

template <class Out>
void check_shape(pf::Fp8LtGemm& lt, pf::Gemm& bf16, int N, cudaStream_t stream) {
  constexpr int M = 32, K = 2304, lda = K + 16, ldb = K + 32;
  constexpr bool fp32 = std::is_same_v<Out, float>;
  const int ldc = (N + 15) / 16 * 16;
  const Rows a(M, K, lda, 718), w(N, K, ldb, 2941);
  const DeviceArray<uint8_t> aq(a.codes), wq(w.codes);
  const DeviceArray<float> a_scale(a.scales), w_scale(w.scales);
  const DeviceArray<Bf> ab(a.bf16), wb(w.bf16);
  DeviceArray<Out> out(size_t(M) * ldc), ref(out.count);
  pf::fp8_dense_gemm(aq.get(), a_scale.get(), lda, wq.get(), w_scale.get(), ldb,
                     out.get(), ldc, fp32, M, N, K, stream, ingine::kernels::device_sm_count(), &lt);
  bf16.run(ab.get(), lda, wb.get(), ldb, ref.get(), ldc, fp32, M, N, K, stream);
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));

  const auto actual = out.download(), expected = ref.download();
  auto as_float = [](Out v) -> float {
    if constexpr (fp32) return v;
    else return bf16_to_float(v);
  };
  double dot = 0., aa = 0., bb = 0.;
  float max_err = 0.f, peak = 0.f;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      const float x = as_float(actual[size_t(m) * ldc + n]), y = as_float(expected[size_t(m) * ldc + n]);
      INGINE_CHECK(std::isfinite(x) && std::isfinite(y));
      dot += double(x) * y;
      aa += double(x) * x;
      bb += double(y) * y;
      max_err = std::max(max_err, std::abs(x - y));
      peak = std::max(peak, std::abs(y));
    }
  }
  const double cos = dot / std::sqrt(aa * bb);
  std::printf("OUTER_VEC_32F dispatch N=%d %s cos=%.8f max_abs_err=%.7g\n", N, fp32 ? "fp32" : "bf16",
              cos, max_err);
  INGINE_CHECK(cos > 0.999 && max_err <= 1e-6f + 0.016f * peak);
}

void check_mxfp8(cudaStream_t stream) {
  constexpr int M = 32, N = 256, K = 256;
  Rng rng(0x32e8);
  auto make_matrix = [&](int rows, std::vector<uint8_t>& q, std::vector<uint8_t>& sf) {
    q.resize(size_t(rows) * K);
    sf.resize(kd::mx_sf_bytes(rows, K), 127);
    for (auto& code : q) {
      const auto bits = rng.next();
      code = uint8_t((bits & 0x80) | (0x28 + (bits >> 8) % 24));
    }
    for (int r = 0; r < rows; ++r)
      for (int k = 0; k < K / 32; ++k) sf[kd::mx_sf_index(r, k, K)] = uint8_t(123 + (r + 3 * k) % 5);
  };
  std::vector<uint8_t> a, w, as, ws;
  make_matrix(M, a, as);
  make_matrix(N, w, ws);
  const DeviceArray<uint8_t> aq(a), wq(w), a_sf(as), w_sf(ws);
  DeviceArray<Bf> out(M * N);
  DeviceArray<float> out_fp32(M * N);
  kd::MxGemm gemm;
  gemm.run(aq.get(), a_sf.get(), wq.get(), w_sf.get(), out.get(), N, M, N, K, stream);
  const bool has_fp32 = gemm.run_fp32(aq.get(), a_sf.get(), wq.get(), w_sf.get(), out_fp32.get(), N, M, N, K, stream);
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
  const auto got = out.download();
  const auto got_fp32 = has_fp32 ? out_fp32.download() : std::vector<float>{};
  double rr = 0., gg = 0., dot = 0.;
  float peak = 0.f, err = 0.f, fp32_err = 0.f;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float expected = 0.f;
      for (int k = 0; k < K; ++k) {
        const float av = std::ldexp(e4m3_to_float(a[m * K + k]), int(as[kd::mx_sf_index(m, k / 32, K)]) - 127);
        const float wv = std::ldexp(e4m3_to_float(w[n * K + k]), int(ws[kd::mx_sf_index(n, k / 32, K)]) - 127);
        expected += av * wv;
      }
      const float v = bf16_to_float(got[m * N + n]);
      INGINE_CHECK(std::isfinite(v));
      rr += double(expected) * expected;
      gg += double(v) * v;
      dot += double(expected) * v;
      peak = std::max(peak, std::abs(expected));
      err = std::max(err, std::abs(v - expected));
      if (has_fp32) {
        INGINE_CHECK(std::isfinite(got_fp32[m * N + n]));
        fp32_err = std::max(fp32_err, std::abs(got_fp32[m * N + n] - expected));
      }
    }
  }
  const double cos = dot / std::sqrt(rr * gg);
  std::printf("VEC32_UE8M0 cuBLASLt cos=%.8f max_abs_err=%.7g\n", cos, err);
  INGINE_CHECK(cos > 0.999 && err <= 1e-6f + 0.01f * peak);
  if (has_fp32) INGINE_CHECK(fp32_err <= 1e-6f + 1e-4f * peak);
}
}  // namespace

int main() {
  if (skip_without_gpu() || !pf::device_supports_tcgen05_wgemm()) return kSkip;
  INGINE_CHECK(setenv("INGINE_SM103_CUBLASLT_FP8", "1", 1) == 0);
  cudaStream_t stream;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  {
    const auto lt = pf::Fp8LtGemm::create(stream);
    INGINE_CHECK(lt);
    pf::Gemm bf16;
    for (int n : {2304, 1024, 512, 8600, 6552}) {
      check_shape<Bf>(*lt, bf16, n, stream);
      check_shape<float>(*lt, bf16, n, stream);
    }
    check_mxfp8(stream);
  }
  INGINE_TEST_CUDA(cudaStreamDestroy(stream));
}
