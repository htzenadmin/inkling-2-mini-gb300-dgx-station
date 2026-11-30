ingine_add_test(NAME prefill_batch_moe SOURCES test_batch_moe.cpp LIBS ingine_kernels_batch ingine_kernels_prefill
                GPU ORACLE TIMEOUT 600)

foreach(name attention moe rows)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/test_${name}.cpp)
    ingine_add_test(NAME prefill_${name} SOURCES test_${name}.cpp LIBS ingine_kernels_prefill GPU ORACLE TIMEOUT 600)
  endif()
endforeach()

ingine_add_test(NAME prefill_mix_conv SOURCES test_mix_conv.cpp LIBS ingine_kernels_dense ingine_kernels_prefill
                GPU ORACLE TIMEOUT 600)

# Kernel timings at production sizes with real layer weights; exits 77 (skip) unless INGINE_BENCH=1.
if(TARGET ingine_model AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench_prefill.cu)
  ingine_add_test(NAME prefill_bench SOURCES bench_prefill.cu LIBS ingine_model GPU MODEL LABELS bench
                  TIMEOUT 900)
endif()

# Model-level (whole model on the GPU): Prefiller consistency vs. chunking and vs. the decode step, and throughput.
if(TARGET ingine_model)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/test_prefill_model.cpp)
    foreach(kv bf16 fp8)
      ingine_add_test(NAME prefill_model_kv${kv} SOURCES test_prefill_model.cpp LIBS ingine_model nlohmann_json::nlohmann_json
                      ARGS ${kv} GPU MODEL TIMEOUT 1800)
    endforeach()
  endif()
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench_prefill_model.cpp)
    ingine_add_test(NAME prefill_model_bench SOURCES bench_prefill_model.cpp LIBS ingine_model GPU MODEL
                    LABELS bench TIMEOUT 3600)
  endif()
endif()

# Whole-Prefiller timing on synthetic weights (< 2 GB, no checkpoint); exits 77 unless INGINE_BENCH=1.
if(TARGET ingine_model AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench_prefill_synth.cu)
  ingine_add_test(NAME prefill_synth_bench SOURCES bench_prefill_synth.cu LIBS ingine_model GPU LABELS bench
                  TIMEOUT 900)
endif()

# Real-model timing at (chunk, context) points for nsys kernel breakdowns; exits 77 unless INGINE_BENCH=1.
if(TARGET ingine_model AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/profile_prefill_model.cpp)
  ingine_add_test(NAME prefill_profile SOURCES profile_prefill_model.cpp LIBS ingine_model nlohmann_json::nlohmann_json
                  GPU MODEL LABELS bench TIMEOUT 900)
endif()

ingine_add_test(NAME test_wgemm_sm103 SOURCES test_wgemm_sm103.cu LIBS ingine_kernels_prefill GPU TIMEOUT 180)
add_test(NAME test_wgemm_sm103_k64 COMMAND test_wgemm_sm103 0)
add_test(NAME test_wgemm_sm103_k96 COMMAND test_wgemm_sm103 1)
set_tests_properties(test_wgemm_sm103_k64 test_wgemm_sm103_k96
  PROPERTIES LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 180)

ingine_add_test(NAME test_gb300_guards SOURCES test_gb300_guards.cu LIBS ingine_model ingine_kernels_prefill GPU)
add_test(NAME test_gb300_guards_native COMMAND test_gb300_guards native)
add_test(NAME test_gb300_guards_bf16 COMMAND test_gb300_guards bf16)
set_tests_properties(test_gb300_guards_native test_gb300_guards_bf16
  PROPERTIES LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77)

ingine_add_test(NAME test_fp8_lt_sm103 SOURCES test_fp8_lt_sm103.cu
                LIBS ingine_kernels_prefill ingine_kernels_batch GPU TIMEOUT 180)
ingine_add_test(NAME test_head_nvfp4_sm103 SOURCES test_head_nvfp4_sm103.cpp
                LIBS ingine_kernels_prefill ingine_kernels_batch GPU TIMEOUT 180)

ingine_add_test(NAME test_prefill_attn_sm103 SOURCES test_prefill_attn_sm103.cpp
                LIBS ingine_kernels_prefill GPU TIMEOUT 600)
