#include "common/test_util.h"
#include "kernels/common/device_info.h"
#include "kernels/prefill/prefill.h"
#include "model/batch.h"

#include <stdexcept>

namespace pf = ingine::kernels::prefill;

template <typename F>
void expect_native_error(const char* name, F call) {
  try {
    call();
  } catch (const std::runtime_error& err) {
    if (std::strstr(err.what(), "native wgemm")) return;
    std::fprintf(stderr, "%s: unexpected diagnostic: %s\n", name, err.what());
    std::exit(1);
  }
  std::fprintf(stderr, "%s: expected a runtime_error before kernel launch\n", name);
  std::exit(1);
}

// Exercise both formats through the real dispatchers. Capture prevents a broken
// guard from executing a kernel on the deliberately unused model buffers.
void check_blocked_launches() {
  cudaStream_t stream;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  ingine::test::DeviceArray<uint8_t> codes(1), scales(1);
  ingine::test::DeviceArray<float> factors(1);
  ingine::test::DeviceArray<__nv_bfloat16> activation(1);
  pf::MoeWork work{};
  work.force_native = true;
  work.a_codes = codes.get();
  work.a_scales = scales.get();
  work.a_factors = factors.get();

  INGINE_TEST_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int format : {0, 1}) {
    pf::MoeExperts experts{};
    experts.fmt = format;
    expect_native_error(format ? "MXFP8 gate/up" : "NVFP4 gate/up", [&] {
      pf::moe_gate_up(experts, activation.get(), 1, work, activation.get(), stream);
    });
    expect_native_error(format ? "MXFP8 down" : "NVFP4 down", [&] {
      pf::moe_down(experts, activation.get(), 1, work, activation.get(), stream);
    });
  }
  cudaGraph_t graph;
  INGINE_TEST_CUDA(cudaStreamEndCapture(stream, &graph));
  size_t nodes = 0;
  INGINE_TEST_CUDA(cudaGraphGetNodes(graph, nullptr, &nodes));
  INGINE_CHECK(nodes == 0);
  INGINE_TEST_CUDA(cudaGraphDestroy(graph));
  INGINE_TEST_CUDA(cudaStreamDestroy(stream));
}

// Capture one gate/up call without executing it. Native captures the quantizer and
// the GEMM. The BF16 fallback captures only the dequant-on-the-fly GEMM.
void check_dispatch(cudaStream_t stream, bool native) {
  ingine::test::DeviceArray<uint8_t> codes(pf::kHidden), scales(pf::kHidden / 16);
  ingine::test::DeviceArray<float> factors(1);
  ingine::test::DeviceArray<__nv_bfloat16> activation(pf::kHidden), output(pf::kInter);
  ingine::test::DeviceArray<int> tiles_n(1);  // no routed pairs, so only the quantizer touches data
  pf::MoeWork work{};
  work.tiles_n = tiles_n.get();
  work.a_codes = codes.get();
  work.a_scales = scales.get();
  work.a_factors = factors.get();
  work.tile_rows = 16;
  for (int fmt : {0, 1}) {
    pf::MoeExperts experts{};
    experts.fmt = fmt;
    pf::moe_gate_up(experts, activation.get(), 1, work, output.get(), stream);
    INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
    INGINE_TEST_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    pf::moe_gate_up(experts, activation.get(), 1, work, output.get(), stream);
    cudaGraph_t graph;
    INGINE_TEST_CUDA(cudaStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    INGINE_TEST_CUDA(cudaGraphGetNodes(graph, nullptr, &nodes));
    INGINE_CHECK(nodes == (native ? 2 : 1));
    INGINE_TEST_CUDA(cudaGraphDestroy(graph));
  }
}

void check_batch_opt_in(cudaStream_t stream) {
  using namespace ingine::model;
  INGINE_CHECK(setenv("INGINE_BATCH_TC_MOE", "1", 1) == 0);
  INGINE_CHECK(setenv("INGINE_BATCH_MOE_NATIVE", "0", 1) == 0);
  INGINE_CHECK(setenv("INGINE_BATCH_TC_MOE_TILE", "64", 1) == 0);
  INGINE_CHECK(setenv("INGINE_BATCH_TC_MOE_MIN_T", "1", 1) == 0);
  INGINE_CHECK(setenv("INGINE_BATCH_FUSED_COMBINE", "0", 1) == 0);
  INGINE_CHECK(setenv("INGINE_BATCH_GATE_FUSE", "1", 1) == 0);
  // Construction exercises the architecture guard and workspace allocation. A
  // fused gate configuration avoids staging real weights in this fixture.
  Weights weights{};
  weights.dense_fp8 = true;
  Ablation abl{};
  INGINE_CHECK(unsetenv("INGINE_BATCH_GRAPH_MAX_SEQS") == 0);
  constexpr int slots = 64;
  auto state = make_batch_state(slots, 2, true);
  {
    BatchDecoder decoder(weights, abl, state, slots, stream);
  }
  INGINE_CHECK(setenv("INGINE_BATCH_MOE_NATIVE", "1", 1) == 0);
  bool rejected = false;
  try {
    BatchDecoder decoder(weights, abl, state, 1, stream);
  } catch (const std::runtime_error& error) {
    rejected = std::strstr(error.what(), "INGINE_BATCH_MOE_NATIVE=1") != nullptr;
  }
  INGINE_CHECK(rejected);
  INGINE_CHECK(setenv("INGINE_BATCH_MOE_NATIVE", "0", 1) == 0);
  INGINE_CHECK(pf::resolve_prefill_mma(true) == pf::PrefillMmaMode::Native);
  INGINE_CHECK(pf::moe_batch_tc_tile_rows(16, 0) == 16);
  INGINE_CHECK(pf::moe_batch_tc_tile_rows(128, 0) == 32);
  INGINE_CHECK(pf::moe_batch_tc_tile_rows(512, 0) == 64);
  INGINE_CHECK(pf::moe_batch_tc_tile_rows(513, 0) == 128);
}

int main(int argc, char** argv) {
  const bool native = argc == 2 && std::strcmp(argv[1], "native") == 0;
  const bool bf16 = argc == 2 && std::strcmp(argv[1], "bf16") == 0;
  INGINE_CHECK(argc == 1 || native || bf16);
  const char* mode = argc == 2 ? argv[1] : "auto";
  INGINE_CHECK(setenv("INGINE_PREFILL_MMA", mode, 1) == 0);

  int count = 0;
  const auto status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) return ingine::test::kSkip;
  INGINE_TEST_CUDA(status);
  int device = 0, sms = 0;
  cudaDeviceProp prop{};
  INGINE_TEST_CUDA(cudaGetDevice(&device));
  INGINE_TEST_CUDA(cudaGetDeviceProperties(&prop, device));
  INGINE_TEST_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  const int cc = prop.major * 10 + prop.minor;
  std::printf("sm_%d, %d SMs, %s, prefill %s\n", cc, sms, prop.name, mode);
  INGINE_CHECK(ingine::kernels::device_sm_count() == sms);
  if (std::strstr(prop.name, "GB300") && !std::strstr(prop.name, "MIG")) {
    INGINE_CHECK(cc == 103 && sms == 152);
  }
  INGINE_CHECK(pf::device_supports_sm120_wgemm() == (cc >= 120));
  const bool tcgen05 = cc == 100 || cc == 103;
  const bool supported = cc >= 120 || tcgen05;
  INGINE_CHECK(pf::device_supports_tcgen05_wgemm() == tcgen05);
  INGINE_CHECK(pf::device_supports_native_wgemm() == supported);
  if (supported) {
    INGINE_CHECK(pf::resolve_prefill_mma() == (bf16 ? pf::PrefillMmaMode::Bf16 : pf::PrefillMmaMode::Native));
    if (tcgen05) {
      cudaStream_t stream;
      INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      check_dispatch(stream, !bf16);
      check_batch_opt_in(stream);
      INGINE_TEST_CUDA(cudaStreamDestroy(stream));
    }
  } else if (native) {
    expect_native_error("INGINE_PREFILL_MMA=native", [] { pf::resolve_prefill_mma(); });
  } else {
    INGINE_CHECK(pf::resolve_prefill_mma() == pf::PrefillMmaMode::Bf16);
    check_blocked_launches();
  }
  return 0;
}
