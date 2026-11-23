cmake_minimum_required(VERSION 3.24)
project(gatzk_supplementary_quantization LANGUAGES CXX)

if(NOT DEFINED PROJECT_SOURCE_ROOT OR PROJECT_SOURCE_ROOT STREQUAL "")
    message(FATAL_ERROR "Set -DPROJECT_SOURCE_ROOT=/home/pzh/project")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(GATZK_ENABLE_CUDA_BACKEND OFF CACHE BOOL "Build the canonical CPU algebra backend" FORCE)
set(GATZK_ENABLE_NATIVE_ARCH ON CACHE BOOL "Use the local native CPU target" FORCE)
set(GATZK_ENABLE_FAST_MSM_DEFAULT ON CACHE BOOL "Use the project default MSM route" FORCE)
set(GATZK_ENABLE_PARALLEL_FFT_DEFAULT ON CACHE BOOL "Use the project default FFT route" FORCE)
set(GATZK_ENABLE_PACKED_FFT_DEFAULT ON CACHE BOOL "Use the project default packed FFT route" FORCE)
set(GATZK_ENABLE_ROTATED_FFT_KERNEL_DEFAULT ON CACHE BOOL "Use the project default rotated FFT route" FORCE)
set(GATZK_ENABLE_COMPACT_TRACE_LAYOUT_DEFAULT ON CACHE BOOL "Use the project default trace layout" FORCE)
set(GATZK_ENABLE_FAST_VERIFY_PAIRING_DEFAULT ON CACHE BOOL "Use the project default verifier route" FORCE)
set(GATZK_CRYPTO_BACKEND mcl CACHE STRING "Use the project's pinned mcl backend" FORCE)

add_subdirectory("${PROJECT_SOURCE_ROOT}" "${CMAKE_BINARY_DIR}/project")

add_executable(gatzk_quantization quantization_main.cpp quantization.cpp)
target_link_libraries(gatzk_quantization PRIVATE gatzkml)

