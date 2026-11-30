add_library(ingine_kernels_prefill STATIC
  attention.cu
  moe.cu
  wgemm.cu
  rows.cu
  gemm.cpp
  fp8_gemm.cu
)
ingine_cuda_target(ingine_kernels_prefill)
if(INGINE_CUDA_ARCH MATCHES "^(100a|103a)$")
  target_compile_definitions(ingine_kernels_prefill PUBLIC INGINE_WGEMM_SM10X=1)
endif()
if(INGINE_CUDA_ARCH STREQUAL "103a")
  target_compile_definitions(ingine_kernels_prefill PUBLIC INGINE_WGEMM_SM103=1)
endif()
ingine_internal_includes(ingine_kernels_prefill)
target_include_directories(ingine_kernels_prefill PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(ingine_kernels_prefill PUBLIC ingine_core CUDA::cudart CUDA::cublasLt)
