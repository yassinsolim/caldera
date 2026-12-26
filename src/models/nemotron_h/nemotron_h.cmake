# src/models/nemotron_h/nemotron_h.cmake - Nemotron-H / Nemotron-3 kernels, model library, and parity test.
set(_nemotron_h_kernel_cu_srcs src/models/nemotron_h/kernels/mamba2.cu)
basalt_mark_hip_sources(${_nemotron_h_kernel_cu_srcs})
add_library(nemotron_h_kernels STATIC ${_nemotron_h_kernel_cu_srcs})
target_include_directories(nemotron_h_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
target_link_libraries(nemotron_h_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_nemotron_h STATIC src/models/nemotron_h/pack.cpp src/models/nemotron_h/model.cpp)
target_include_directories(model_nemotron_h PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories})
target_link_libraries(model_nemotron_h PUBLIC model core nemotron_h_kernels ${_gpu_runtime_target})

if(BUILD_TESTING)
  basalt_mark_hip_sources(tests/models/nemotron_h/mamba2_parity_test.cu)
  add_executable(nemotron_h_mamba2_parity tests/models/nemotron_h/mamba2_parity_test.cu)
  target_include_directories(nemotron_h_mamba2_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(nemotron_h_mamba2_parity PRIVATE nemotron_h_kernels model_nemotron_h ${_gpu_runtime_target})
  basalt_gpu_test(NAME nemotron_h_mamba2_parity COMMAND nemotron_h_mamba2_parity)
endif()
