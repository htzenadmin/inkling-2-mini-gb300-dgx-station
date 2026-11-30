// Synthetic packed checkpoints and sparse FP32 oracles for the tcgen05 MoE entry points.
#include "common/test_util.h"
#include "kernels/common/device_info.h"
#include "kernels/prefill/prefill.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <span>
#include <type_traits>

namespace {
using namespace ingine::test;
namespace pf = ingine::kernels::prefill;
using Bf = __nv_bfloat16;
constexpr int H = pf::kHidden, R = pf::kTopK, E = 2, Terms = 12;

struct Projection {
  struct Term {
    int k;
    float w;
  };

  int rows;
  std::vector<uint8_t> codes, scales;
  std::vector<float> factors;
  std::vector<std::array<Term, Terms>> terms;

  Projection(bool mx, int n, int k)
      : rows(n), codes(size_t(E) * n * k / (mx ? 1 : 2)),
        scales(size_t(E) * n * k / (mx ? 32 : 16)), factors{0.125f, 0.25f}, terms(size_t(E) * n) {
    const int block = mx ? 32 : 16, blocks = k / block;
    for (int e = 0; e < E; ++e) {
      for (int r = 0; r < n; ++r) {
        const size_t row = size_t(e) * n + r;
        auto shift = [=](int kb) { return (kb + 3 * r + e) % 4 + (mx ? 2 : 0); };
        for (int kb = 0; kb < blocks; ++kb) {
          const int ex = shift(kb);
          scales[row * blocks + kb] = uint8_t(mx ? 127 - ex : 0x38 - 8 * ex);
        }
        for (int i = 0; i < Terms; ++i) {
          const int col = i * (k / Terms) + (11 * r + 5 * i + 7 * e) % (k / Terms);
          const bool neg = ((i + r / 3 + e) % 3) == 0;
          const bool large = ((i + r + e) & 1) != 0;
          const int code = mx ? ((large ? 0x40 : 0x38) | (neg ? 0x80 : 0)) :
                                ((large ? 4 : 2) | (neg ? 8 : 0));
          const size_t offset = row * k + col;
          if (mx) codes[offset] = uint8_t(code);
          else codes[offset / 2] |= uint8_t(code << (4 * (offset % 2)));
          const float magnitude = std::ldexp(large ? 2.f : 1.f, -shift(col / block));
          terms[row][i] = {col, (neg ? -magnitude : magnitude) * (mx ? 1.f : factors[e])};
        }
      }
    }
  }

  float dot(int expert, int row, const Bf* x) const {
    float sum = 0.f;
    for (const auto& term : terms[expert * rows + row]) sum += term.w * bf16_to_float(x[term.k]);
    return sum;
  }
};

std::vector<Bf> inputs(int rows, int k) {
  constexpr float values[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  std::vector<Bf> x(size_t(rows) * k);
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < k; ++col) {
      const int block = col / 16;
      const float mag = values[(col + 3 * row + block) % 8];
      const float signed_value = ((5 * col + row + block) % 7 < 3) ? -mag : mag;
      x[size_t(row) * k + col] = float_to_bf16(std::ldexp(signed_value, row % 3 - 5 - (block + row) % 3));
    }
  }
  return x;
}

float swiglu(float gate, float up) {
  gate = round_bf16(gate);
  up = round_bf16(up);
  const float sig = 1.f / (1.f + std::exp(-gate));
  return round_bf16((std::tanh(gate * 0.25f) * 4.f * sig) * (std::tanh(up * 0.04f) * 25.f));
}

template <class T>
float as_float(T x) {
  if constexpr (std::is_same_v<T, Bf>) return bf16_to_float(x);
  else return x;
}

template <class T>
void check(const char* name, const std::vector<T>& got, std::span<const float> ref, float tolerance = 0.016f) {
  INGINE_CHECK(got.size() >= ref.size());
  double dot = 0., rr = 0., gg = 0.;
  float max_err = 0.f, peak = 0.f;
  for (size_t i = 0; i < ref.size(); ++i) {
    const float v = as_float(got[i]), r = ref[i];
    INGINE_CHECK(std::isfinite(v));
    dot += double(v) * r;
    rr += double(r) * r;
    gg += double(v) * v;
    max_err = std::max(max_err, std::abs(v - r));
    peak = std::max(peak, std::abs(r));
  }
  const double cos = dot / std::sqrt(rr * gg);
  std::printf("  %s cos=%.8f max_abs_err=%.7g peak=%.7g\n", name, cos, max_err, peak);
  INGINE_CHECK(cos > 0.999 && max_err <= 2e-6f + tolerance * peak);
}

std::vector<Bf> mx_round(const std::vector<Bf>& input, int k) {
  auto out = input;
  for (size_t i = 0; i < input.size(); i += k) {
    for (int j = 0; j < k; j += 32) {
      float amax = 0.f;
      for (int c = 0; c < 32; ++c) amax = std::max(amax, std::abs(bf16_to_float(input[i + j + c])));
      if (amax == 0.f) continue;
      int ex;
      const float m = std::frexp(amax / 448.f, &ex);
      if (m == 0.5f) --ex;
      for (int c = 0; c < 32; ++c) {
        const float x = bf16_to_float(input[i + j + c]);
        const auto q = __nv_fp8_e4m3(std::ldexp(x, -ex));
        out[i + j + c] = float_to_bf16(std::ldexp(float(q), ex));
      }
    }
  }
  return out;
}

void run(bool mx, int I, cudaStream_t stream) {
  const Projection up(mx, 2 * I, H), down(mx, H, I);
  const DeviceArray<uint8_t> gu(up.codes), dn(down.codes), gs(up.scales), ds(down.scales);
  const DeviceArray<float> gf(up.factors), df(down.factors);
  const pf::MoeExperts experts{mx ? 1 : 0, gu.get(), gs.get(), gf.get(), dn.get(), ds.get(), df.get(), I};

  for (int T : {1, 7, 16, 31, 32, 64, 128, 129, 256}) {
    std::printf("fmt=%s T=%d K_up=%d K_down=%d\n", mx ? "MXFP8" : "NVFP4", T, H, I);
    // These route widths exercise both default stage counts.
    const int pairs = T * R, tr = T <= 16 ? 16 : T <= 32 ? 32 : T <= 64 ? 64 : 128;
    std::vector<int4> tiles;
    std::vector<int> token(E * T), dst(E * T);
    std::vector<float> weights(pairs);
    for (int e = 0; e < E; ++e) {
      for (int b = 0; b < T; b += tr) tiles.push_back(make_int4(e, e * T + b, std::min(tr, T - b), 0));
      for (int j = 0; j < T; ++j) {
        const int t = e ? T - j - 1 : j, pair = e * T + j;
        token[pair] = t;
        dst[pair] = t * R + e + 2;
        weights[dst[pair]] = std::ldexp(float(1 + (t + e) % 5), -3);
      }
    }
    DeviceArray<int4> tile_dev(tiles);
    DeviceArray<int> ntiles(std::vector<int>{int(tiles.size())});
    const DeviceArray<int> tokens(token), destinations(dst);
    const DeviceArray<float> route_weights(weights);
    DeviceArray<uint8_t> codes(std::max(size_t(T) * H, size_t(pairs) * I));
    DeviceArray<uint8_t> scales(std::max(size_t(T) * H / 16, size_t(pairs) * I / 16));
    DeviceArray<float> factors(pairs), combined(size_t(T) * H);
    pf::MoeWork work;
    work.tiles_n = ntiles.get();
    work.tiles = tile_dev.get();
    work.pair_token = tokens.get();
    work.pair_dst = destinations.get();
    work.a_codes = codes.get();
    work.a_scales = scales.get();
    work.a_factors = factors.get();
    work.tile_rows = tr;

    const auto xh = inputs(T, H), ah = inputs(pairs, I);
    const DeviceArray<Bf> x(xh), a(ah);
    DeviceArray<Bf> act(size_t(pairs) * I), out(size_t(T) * H);
    DeviceArray<Bf> products(I == pf::kInter ? size_t(pairs) * H : 1);
    DeviceArray<float> partial(I == pf::kInter ? 1 : size_t(pairs) * H);
    const auto sync = [&] { INGINE_TEST_CUDA(cudaStreamSynchronize(stream)); };

    std::vector<float> up_ref(size_t(E) * T * I), down_ref(size_t(pairs) * H), sum_ref(size_t(T) * H);
    for (int p = 0; p < E * T; ++p) {
      const int e = p / T;
      const auto* src = xh.data() + size_t(token[p]) * H;
      for (int j = 0; j < I; ++j) {
        up_ref[size_t(p) * I + j] = swiglu(up.dot(e, 2 * j, src), up.dot(e, 2 * j + 1, src));
      }
      for (int j = 0; j < H; ++j) {
        const float v = down.dot(e, j, ah.data() + size_t(p) * I);
        const float out_value = I == pf::kInter ? round_bf16(v) : v;
        down_ref[size_t(dst[p]) * H + j] = out_value;
        sum_ref[size_t(dst[p] / R) * H + j] += out_value * weights[dst[p]];
      }
    }
    if (I == pf::kInter)
      for (auto& v : sum_ref) v = round_bf16(v);

    std::vector<float> bf16_up, bf16_down, bf16_sum;
    for (bool native : {false, true}) {
      work.force_native = native;
      const char* backend = native ? "tcgen05" : "bf16";
      std::printf("  %s versus FP32 oracle\n", backend);
      auto verify = [&](const char* name, const auto& got, const auto& ref, std::vector<float>& bf16) {
        check(name, got, ref);
        if (native) {
          check("  versus BF16 path", got, bf16);
        } else {
          bf16.resize(ref.size());
          std::transform(got.begin(), got.begin() + ref.size(), bf16.begin(), [](auto v) { return as_float(v); });
        }
      };
      pf::moe_gate_up(experts, x.get(), T, work, act.get(), stream);
      sync();
      verify("up", act.download(), up_ref, bf16_up);
      if (I == pf::kInter) {
        pf::moe_down(experts, a.get(), T, work, products.get(), stream);
        pf::moe_down_combine(experts, a.get(), T, work, route_weights.get(), combined.get(), out.get(), stream);
        sync();
        verify("down", products.download(), down_ref, bf16_down);
        verify("down-combine", out.download(), sum_ref, bf16_sum);
      } else {
        pf::moe_down_partial(experts, a.get(), T, work, partial.get(), stream);
        pf::moe_down_partial_combine(experts, a.get(), T, work, route_weights.get(), combined.get(), nullptr, stream);
        sync();
        verify("down-partial", partial.download(), down_ref, bf16_down);
        verify("down-partial-combine", combined.download(), sum_ref, bf16_sum);
      }
    }

    auto native_down = [&](const Bf* input) {
      if (I == pf::kInter) {
        pf::moe_down(experts, input, T, work, products.get(), stream);
        sync();
        const auto values = products.download();
        std::vector<float> result(values.size());
        std::transform(values.begin(), values.end(), result.begin(), bf16_to_float);
        return result;
      }
      pf::moe_down_partial(experts, input, T, work, partial.get(), stream);
      sync();
      return partial.download();
    };
    const auto up_rows = act.download();  // materialized native SwiGLU
    const auto separate = native_down(act.get());
    const Bf* input = pf::moe_gate_up_for_down(experts, x.get(), T, work, act.get(), stream);
    INGINE_CHECK(input == nullptr);
    const auto fused = native_down(input);
    INGINE_CHECK(fused == separate);
    if (mx) {
      const auto quantized = mx_round(up_rows, I);
      std::vector<float> fused_ref(size_t(pairs) * H);
      for (int p = 0; p < E * T; ++p) {
        for (int j = 0; j < H; ++j) {
          const float v = down.dot(p / T, j, quantized.data() + size_t(p) * I);
          fused_ref[size_t(dst[p]) * H + j] = I == pf::kInter ? round_bf16(v) : v;
        }
      }
      check("tcgen05 fused MXFP8 up/down", fused, fused_ref);
    } else if (T > 128) {
      // Both full and partial grid.y halves must contribute before the
      // whole route tile is quantized.
      tile_dev.upload({make_int4(0, 0, T, 0), make_int4(1, T, T, 0)});
      ntiles.upload({2});
      work.tile_rows = 256;
      const auto* packed = pf::moe_gate_up_for_down(experts, x.get(), T, work, act.get(), stream);
      INGINE_CHECK(packed == nullptr);
      INGINE_CHECK(native_down(packed) == separate);
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (skip_without_gpu() || !pf::device_supports_tcgen05_wgemm()) return kSkip;
  const char* k96 = argc == 2 ? argv[1] : "auto";
  INGINE_CHECK(argc <= 2 && (std::strcmp(k96, "auto") == 0 || std::strcmp(k96, "0") == 0 || std::strcmp(k96, "1") == 0));
  if (std::strcmp(k96, "1") == 0 && ingine::kernels::current_device_info().cc != 103) return kSkip;
  INGINE_CHECK(setenv("INGINE_SM103_K96", k96, 1) == 0);
  INGINE_CHECK(setenv("INGINE_PREFILL_MMA", "bf16", 1) == 0);
  INGINE_CHECK(setenv("INGINE_PREFILL_FUSED_ACT_QUANT", "1", 1) == 0);
  INGINE_CHECK(setenv("INGINE_PREFILL_FUSED_NVFP4_QUANT", "1", 1) == 0);
  cudaStream_t stream;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (bool mx : {false, true})
    for (int inter : {pf::kInter, pf::kInter / 2}) run(mx, inter, stream);
  INGINE_TEST_CUDA(cudaStreamDestroy(stream));
}
