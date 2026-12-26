# src/models/qwen3_moe/qwen3_moe.cmake - generic sparse MoE transformer adapter and config test.
add_library(model_qwen3_moe STATIC src/models/qwen3_moe/adapter.cpp)
target_include_directories(model_qwen3_moe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_qwen3_moe PUBLIC model tokenizer dense core ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(qwen3_moe_config_test tests/models/qwen3_moe/config_test.cpp)
  target_include_directories(qwen3_moe_config_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(qwen3_moe_config_test PRIVATE dense core warnings)
  basalt_cpu_test(NAME qwen3_moe_config_test COMMAND qwen3_moe_config_test)
endif()
