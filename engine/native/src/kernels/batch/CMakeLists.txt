add_library(ingine_kernels_batch STATIC
  batch.cu
  dense.cpp
  dense.cu
  draft_attention.cu
  draft_markov.cu
  draft_rows.cu
  moe.cu
  mx_gemm.cpp
)
ingine_cuda_target(ingine_kernels_batch)
if(INGINE_CUDA_ARCH MATCHES "^(100a|103a)$")
  target_compile_definitions(ingine_kernels_batch PRIVATE INGINE_BATCH_SM10X=1)
  target_link_libraries(ingine_kernels_batch PUBLIC ingine_kernels_prefill)
endif()
ingine_internal_includes(ingine_kernels_batch)
target_include_directories(ingine_kernels_batch PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(ingine_kernels_batch PUBLIC ingine_core CUDA::cudart CUDA::cublasLt)
