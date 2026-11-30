// A/B against the existing 64-key FP8 path, including packed bias and wrapped rings.
#include "common/test_util.h"
#include "kernels/prefill/prefill.h"

#include <algorithm>

namespace {
using namespace ingine::test;
namespace pf = ingine::kernels::prefill;
using Bf = __nv_bfloat16;

void check_case(bool sliding, bool packed_bias, int T, int pos0, int hkv, cudaStream_t stream) {
  constexpr int D = pf::kHeadDim, W = pf::kRelExtent, R = pf::kRel;
  const int heads = hkv * 3, L = (sliding ? W : pos0) + T;
  const int ld = heads * (2 * D + R + 1);
  const auto qwidth = std::size_t(T) * heads;
  Rng rng(0x103a + T + pos0 + hkv);
  std::vector<Bf> q(qwidth * D), proj(std::size_t(T) * ld), rel(qwidth * R);
  std::vector<float> rel_proj(R * W);
  for (auto& x : q) x = float_to_bf16(float(rng.uniform(-0.5, 0.5)));
  for (auto& x : proj) x = float_to_bf16(float(rng.uniform(-1.0, 1.0)));
  for (auto& x : rel) x = float_to_bf16(float(rng.uniform(-0.125, 0.125)));
  for (auto& x : rel_proj) x = float(rng.uniform(-0.125, 0.125));
  std::vector<uint8_t> k(std::size_t(L) * hkv * D), v(k.size());
  auto make_code = [&] {
    const auto bits = rng.next();
    return uint8_t((bits & 0x80u) | (0x20 + (bits >> 8) % 24));
  };
  for (auto& x : k) x = make_code();
  for (auto& x : v) x = make_code();
  std::vector<int> positions(sliding ? L : 0, -1);
  if (sliding) {
    for (int i = std::max(0, pos0 - W); i < pos0; ++i) positions[i % W] = i;
    for (int i = 0; i < T; ++i) positions[W + i] = pos0 + i;
  }
  const DeviceArray<uint8_t> dk(k), dv(v);
  const DeviceArray<Bf> dq(q), dr(rel), proj_dev(proj);
  const DeviceArray<float> relw(rel_proj);
  const DeviceArray<int> kpos(positions);
  DeviceArray<int4> bounds((L + 63) / 64);
  DeviceArray<Bf> weights(R * W), logits(packed_bias ? 1 : qwidth * W);
  DeviceArray<Bf> ref(q.size()), native(q.size());
  pf::AttnParams p{};
  p.k = dk.get(), p.v = dv.get(), p.kv_fp8 = true;
  p.q = dq.get(), p.proj = proj_dev.get(), p.ld = ld;
  p.T = T, p.pos0 = pos0, p.hkv = hkv, p.L = L;
  if (packed_bias) {
    pf::pack_rel_proj(relw.get(), weights.get(), stream);
    p.rel_query = dr.get(), p.rel_proj = weights.get();
  } else {
    pf::rel_logits(dr.get(), relw.get(), T, logits.get(), stream, heads);
    p.rel = logits.get();
  }
  if (sliding) {
    pf::key_tile_bounds(kpos.get(), L, bounds.get(), stream);
    p.kpos = kpos.get(), p.bounds = bounds.get(), p.window = W;
  }
  INGINE_CHECK(setenv("INGINE_SM103_TCGEN05_ATTN", "0", 1) == 0);
  p.out = ref.get();
  pf::attention(p, stream);
  INGINE_CHECK(setenv("INGINE_SM103_TCGEN05_ATTN", "1", 1) == 0);
  p.out = native.get();
  pf::attention(p, stream);
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
  const auto expected = ref.download(), actual = native.download();
  double dot = 0., aa = 0., bb = 0.;
  float peak = 0.f, error = 0.f;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const float a = bf16_to_float(actual[i]), b = bf16_to_float(expected[i]);
    INGINE_CHECK(std::isfinite(a) && std::isfinite(b));
    dot += double(a) * b;
    aa += double(a) * a;
    bb += double(b) * b;
    error = std::max(error, std::abs(a - b));
    peak = std::max(peak, std::abs(b));
  }
  const double cosine = dot / std::sqrt(aa * bb);
  std::printf("tcgen05 attention %s T=%d pos0=%d hkv=%d packed=%d cos=%.9f max_err=%.7g peak=%.7g\n",
              sliding ? "sliding" : "full", T, pos0, hkv, int(packed_bias), cosine, error, peak);
  INGINE_CHECK(cosine > 0.9999 && error <= 2e-3f + 0.02f * peak);
}
}  // namespace

int main() {
  if (skip_without_gpu() || !pf::device_supports_tcgen05_wgemm()) return kSkip;
  INGINE_CHECK(setenv("INGINE_PREFILL_FP8_ATTN", "2", 1) == 0);
  cudaStream_t stream;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (int hkv : {8, 4}) {
    check_case(false, false, 128, 0, hkv, stream);
    // Even the earliest query can use complete distant 128-key tiles.
    check_case(false, false, 128, 2048, hkv, stream);
    check_case(false, true, 512, 2048, hkv, stream);
    check_case(false, true, 4096, 16384, hkv, stream);
    check_case(true, true, 128, 0, hkv, stream);
    check_case(true, true, 1024, 512, hkv, stream);
    check_case(true, true, 4096, 2048 + 37, hkv, stream);
  }
  INGINE_TEST_CUDA(cudaStreamDestroy(stream));
}
