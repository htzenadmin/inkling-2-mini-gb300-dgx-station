add_library(ingine_kernels_attn STATIC
  attn.cu
  attn_batch.cu
)
ingine_cuda_target(ingine_kernels_attn)
if(INGINE_CUDA_ARCH MATCHES "^(100a|103a)$")
  target_compile_definitions(ingine_kernels_attn PRIVATE INGINE_ATTN_228K=1)
endif()
ingine_internal_includes(ingine_kernels_attn)
target_include_directories(ingine_kernels_attn PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(ingine_kernels_attn PUBLIC ingine_core ingine_kernels_common CUDA::cudart)
