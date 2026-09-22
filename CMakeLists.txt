cmake_minimum_required(VERSION 3.24)  # 3.24 for CMAKE_CUDA_ARCHITECTURES=native
project(CuTensorCompiler VERSION 0.1.0
        DESCRIPTION "Lightweight graph compiler and CUDA runtime for deep learning inference"
        LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CUTC_ENABLE_CUDA        "Build the CUDA runtime and kernels if a CUDA toolkit is found" ON)
option(CUTC_BUILD_TESTS        "Build the test suite" ON)
option(CUTC_CUDA_SHIM          "Build the CUDA backend against the bundled CPU emulation in shim/ (no GPU needed)" OFF)
option(CUTC_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------------
# CUDA (optional). The IR, frontend, passes and planner are plain C++20 and build
# everywhere; only the runtime/kernels need a CUDA 12+ toolkit.
#   -DCMAKE_CUDA_ARCHITECTURES=80        Ampere      -DCMAKE_CUDA_ARCHITECTURES="80;90"
#   (default: native = the GPU(s) in this machine)
# ---------------------------------------------------------------------------------
set(CUTC_HAS_CUDA OFF)
if(CUTC_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)  # must be set before enable_language(CUDA)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit 12.0 REQUIRED)  # CUDA::cudart, CUDA::nvrtc, CUDA::cuda_driver
    set(CUTC_HAS_CUDA ON)
    message(STATUS "CUDA ${CUDAToolkit_VERSION} found; architectures: ${CMAKE_CUDA_ARCHITECTURES}")
  else()
    message(STATUS "No CUDA compiler found: building the CPU-side compiler only")
  endif()
endif()

# ---------------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------------
add_library(cutc_warnings INTERFACE)
if(MSVC)
  target_compile_options(cutc_warnings INTERFACE /W4 $<$<BOOL:${CUTC_WARNINGS_AS_ERRORS}>:/WX>)
else()
  target_compile_options(cutc_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${CUTC_WARNINGS_AS_ERRORS}>>:-Werror>)
endif()

# ---------------------------------------------------------------------------------
# cutc::core - graph IR, shape inference, frontend (no CUDA dependency)
# Later phases add: passes/ (Phase 2), planner (Phase 3), codegen/ kernels (Phase 4),
# and the runtime executor (Phase 5).
# ---------------------------------------------------------------------------------
add_library(cutc_core STATIC
  src/ir/layout.cpp
  src/ir/shape.cpp
  src/ir/tensor_desc.cpp
  src/ir/node.cpp
  src/ir/shape_inference.cpp
  src/ir/graph.cpp
  src/ir/specialize.cpp
  src/runtime/memory_planner.cpp
  src/kernels/descriptors.cpp
  src/frontend/graph_builder.cpp
  src/reference/cpu_ops.cpp
  src/passes/pass_manager.cpp
  src/passes/dead_code_elimination.cpp
  src/passes/constant_folding.cpp
  src/passes/operator_fusion.cpp
  src/passes/layout_optimization.cpp
  src/passes/pipeline.cpp)
add_library(cutc::core ALIAS cutc_core)
target_include_directories(cutc_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(cutc_core PUBLIC cxx_std_20)
target_link_libraries(cutc_core PRIVATE cutc_warnings)

# ---------------------------------------------------------------------------------
# cutc::cuda - CUDA kernels + CUDA runtime layer.
#   real CUDA : .cu files compiled by nvcc, linked with cudart (and nvrtc/driver for JIT)
#   CUTC_CUDA_SHIM=ON : the *same* sources compiled as C++ against shim/ (CPU emulation)
# ---------------------------------------------------------------------------------
set(CUTC_KERNEL_SOURCES
  src/kernels/elementwise.cu
  src/kernels/gemm.cu
  src/kernels/softmax.cu
  src/kernels/conv_norm.cu
  src/kernels/data_movement.cu)
set(CUTC_RUNTIME_SOURCES
  src/runtime/stream.cpp
  src/runtime/static_kernels.cpp
  src/runtime/engine.cpp
  src/runtime/benchmark.cpp)
set(CUTC_HAS_CUDA_BACKEND OFF)
if(CUTC_HAS_CUDA)
  set(CUTC_HAS_CUDA_BACKEND ON)
  add_library(cutc_cuda STATIC ${CUTC_KERNEL_SOURCES} ${CUTC_RUNTIME_SOURCES})
  target_link_libraries(cutc_cuda PUBLIC cutc::core CUDA::cudart)
  set_target_properties(cutc_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_STANDARD 20)
elseif(CUTC_CUDA_SHIM)
  set(CUTC_HAS_CUDA_BACKEND ON)
  message(STATUS "Building the CUDA backend against the CPU shim (shim/): kernels run on the host")
  set_source_files_properties(${CUTC_KERNEL_SOURCES} PROPERTIES LANGUAGE CXX)
  add_library(cutc_cuda STATIC ${CUTC_KERNEL_SOURCES} ${CUTC_RUNTIME_SOURCES})
  target_include_directories(cutc_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/shim)
  target_compile_definitions(cutc_cuda PUBLIC CUTC_CUDA_SHIM=1)
  if(NOT MSVC)
    target_compile_options(cutc_cuda PRIVATE -Wno-unknown-pragmas)
  endif()
  find_package(Threads REQUIRED)
  target_link_libraries(cutc_cuda PUBLIC cutc::core Threads::Threads)
endif()
if(CUTC_HAS_CUDA_BACKEND)
  add_library(cutc::cuda ALIAS cutc_cuda)
  target_include_directories(cutc_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels)
endif()

# ---------------------------------------------------------------------------------
# Phase 6 demo
# ---------------------------------------------------------------------------------
if(CUTC_HAS_CUDA_BACKEND)
  add_executable(cutc_demo examples/main.cpp)
  target_link_libraries(cutc_demo PRIVATE cutc::cuda cutc_warnings)
endif()

# ---------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------
if(CUTC_BUILD_TESTS)
  enable_testing()

  add_executable(cutc_ir_tests tests/ir_tests.cpp)
  target_link_libraries(cutc_ir_tests PRIVATE cutc::core cutc_warnings)
  add_test(NAME ir_tests COMMAND cutc_ir_tests)

  add_executable(cutc_pass_tests tests/pass_tests.cpp)
  target_link_libraries(cutc_pass_tests PRIVATE cutc::core cutc_warnings)
  add_test(NAME pass_tests COMMAND cutc_pass_tests)

  add_executable(cutc_memory_tests tests/memory_tests.cpp)
  target_link_libraries(cutc_memory_tests PRIVATE cutc::core cutc_warnings)
  add_test(NAME memory_tests COMMAND cutc_memory_tests)

  # Compile-time check of the public API contract (nothing is linked or run).
  add_executable(cutc_api_contract tests/api_contract.cpp)
  target_link_libraries(cutc_api_contract PRIVATE cutc::core cutc_warnings)
  add_test(NAME api_contract COMMAND cutc_api_contract)

  if(CUTC_HAS_CUDA_BACKEND)
    add_executable(cutc_kernel_tests tests/kernel_tests.cpp)
    target_link_libraries(cutc_kernel_tests PRIVATE cutc::cuda cutc_warnings)
    add_test(NAME kernel_tests COMMAND cutc_kernel_tests)

    add_executable(cutc_engine_tests tests/engine_tests.cpp)
    target_link_libraries(cutc_engine_tests PRIVATE cutc::cuda cutc_warnings)
    add_test(NAME engine_tests COMMAND cutc_engine_tests)
  endif()

  if(CUTC_HAS_CUDA)
    add_executable(cutc_cuda_check_smoke tests/cuda_check_smoke.cu)
    target_link_libraries(cutc_cuda_check_smoke PRIVATE cutc::cuda)
    add_test(NAME cuda_check_smoke COMMAND cutc_cuda_check_smoke)
  endif()
endif()
