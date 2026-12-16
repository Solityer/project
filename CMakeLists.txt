cmake_minimum_required(VERSION 3.16)

project(gatzkml LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(GATZK_ENABLE_FAST_MSM_DEFAULT "Enable fast MSM / fixed-base batch route by default" ON)
option(GATZK_ENABLE_PARALLEL_FFT_DEFAULT "Enable parallel domain/FFT route by default" ON)
option(GATZK_ENABLE_PACKED_FFT_DEFAULT "Enable packed domain evaluation backend by default" ON)
option(GATZK_ENABLE_ROTATED_FFT_KERNEL_DEFAULT "Enable fused rotated-point FFT/NTT kernel backend by default" ON)
option(GATZK_ENABLE_COMPACT_TRACE_LAYOUT_DEFAULT "Enable compact trace/materialization layout by default" ON)
option(GATZK_ENABLE_FAST_VERIFY_PAIRING_DEFAULT "Enable fast verifier pairing route by default" ON)
option(GATZK_ENABLE_NATIVE_ARCH "Enable -march=native for local performance runs; keep OFF for reproducible portable builds" ON)
set(GATZK_CRYPTO_BACKEND "mcl" CACHE STRING "Crypto backend preference; only mcl is supported")
set_property(CACHE GATZK_CRYPTO_BACKEND PROPERTY STRINGS mcl)

find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)

set(GATZK_GENERATED_INCLUDE_DIR "${CMAKE_BINARY_DIR}/generated")
if(GATZK_ENABLE_NATIVE_ARCH)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=native" GATZK_CXX_SUPPORTS_MARCH_NATIVE)
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" GATZK_BUILD_TYPE_UPPER)
set(GATZK_BUILD_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${GATZK_BUILD_TYPE_UPPER}}")
if(GATZK_ENABLE_NATIVE_ARCH AND GATZK_CXX_SUPPORTS_MARCH_NATIVE AND CMAKE_BUILD_TYPE STREQUAL "Release")
    string(APPEND GATZK_BUILD_FLAGS " -march=native")
endif()
configure_file(cmake/BuildConfiguration.hpp.in "${GATZK_GENERATED_INCLUDE_DIR}/build_configuration.hpp" @ONLY)

include(cmake/ConfigureMCL.cmake)

set(GATZK_SOURCES
    src/algebra/eval_backend.cpp src/algebra/field_io.cpp src/util/effective_memory.cpp src/util/spill_arena_accounting.cpp src/util/storage_reservation.cpp
    src/util/trace_spill.cpp src/algebra/polynomial.cpp src/algebra/vector_ops.cpp src/crypto/curve.cpp src/crypto/cuda_msm_stub.cpp src/crypto/kzg.cpp
    src/crypto/transcript.cpp src/data/loader.cpp src/model/gat.cpp src/protocol/lookup.cpp src/protocol/challenges.cpp src/protocol/opening_registry.cpp
    src/protocol/artifact_export.cpp src/protocol/internal/t_edge_descriptor.cpp src/protocol/prover.cpp src/protocol/proof_codec.cpp src/protocol/psq.cpp
    src/protocol/quotients.cpp src/protocol/schema.cpp src/protocol/schema_labels.cpp src/protocol/trace.cpp src/protocol/verifier.cpp
    src/protocol/verifier_context.cpp src/protocol/verifier_registration_artifact.cpp src/protocol/weighted_sum.cpp src/protocol/crpc.cpp src/protocol/zkmap.cpp src/util/config.cpp src/util/logging.cpp
    src/util/route2.cpp src/protocol/cuda_t_edge_stub.cpp src/protocol/cuda_t_fh_stub.cpp src/mechanism/runtime.cpp src/mechanism/route.cpp src/mechanism/codec.cpp
    src/mechanism/feature_folding.cpp src/mechanism/shared_neighborhood.cpp src/mechanism/real_input.cpp)

add_library(gatzkml STATIC ${GATZK_SOURCES})
target_include_directories(gatzkml PUBLIC "${GATZK_GENERATED_INCLUDE_DIR}" ${PROJECT_SOURCE_DIR}/include)
target_include_directories(gatzkml PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_include_directories(gatzkml SYSTEM PRIVATE "${gatzk_mcl_source_SOURCE_DIR}/src")
target_compile_options(gatzkml PRIVATE -Wall -Wextra -Wpedantic)
if(GATZK_ENABLE_NATIVE_ARCH AND GATZK_CXX_SUPPORTS_MARCH_NATIVE)
    target_compile_options(gatzkml PRIVATE $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-march=native>)
endif()
target_compile_definitions(gatzkml
                           PUBLIC GATZK_CRYPTO_BACKEND_NAME="mcl"
                                  GATZK_USE_MCL=1
                                  GATZK_ENABLE_FAST_MSM_DEFAULT=$<IF:$<BOOL:${GATZK_ENABLE_FAST_MSM_DEFAULT}>,1,0>
                                  GATZK_ENABLE_PARALLEL_FFT_DEFAULT=$<IF:$<BOOL:${GATZK_ENABLE_PARALLEL_FFT_DEFAULT}>,1,0>
                                  GATZK_ENABLE_PACKED_FFT_DEFAULT=$<IF:$<BOOL:${GATZK_ENABLE_PACKED_FFT_DEFAULT}>,1,0>
                                  GATZK_ENABLE_ROTATED_FFT_KERNEL_DEFAULT=$<IF:$<BOOL:${GATZK_ENABLE_ROTATED_FFT_KERNEL_DEFAULT}>,1,0>
                                  GATZK_ENABLE_COMPACT_TRACE_LAYOUT_DEFAULT=$<IF:$<BOOL:${GATZK_ENABLE_COMPACT_TRACE_LAYOUT_DEFAULT}>,1,0>
                                  GATZK_ENABLE_FAST_VERIFY_PAIRING_DEFAULT=$<IF:$<BOOL:${GATZK_ENABLE_FAST_VERIFY_PAIRING_DEFAULT}>,1,0>
                                  GATZK_ENABLE_CUDA_BACKEND=0
                                  GATZK_CANONICAL_SCALE_CHAIN_PATH="${PROJECT_SOURCE_DIR}/configs/quantization_scale_chain.cfg")

target_link_libraries(gatzkml PUBLIC gatzk_mcl Threads::Threads OpenSSL::Crypto)

add_executable(gatzk_run src/main.cpp)
target_link_libraries(gatzk_run PRIVATE gatzkml)

add_executable(gatzk_mechanism src/mechanism/main.cpp)
target_link_libraries(gatzk_mechanism PRIVATE gatzkml)

add_executable(gatzk_registry_register tools/register_verifier_registry.cpp)
target_link_libraries(gatzk_registry_register PRIVATE gatzkml)

add_executable(gatzk_registry_inspect tools/inspect_verifier_registry.cpp)
target_link_libraries(gatzk_registry_inspect PRIVATE gatzkml)

add_executable(gatzk_srs_setup tools/srs/generate_srs.cpp)
target_include_directories(gatzk_srs_setup PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(gatzk_srs_setup PRIVATE gatzkml)

add_subdirectory(tests EXCLUDE_FROM_ALL)
