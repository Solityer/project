cmake_minimum_required(VERSION 3.21)
project(gatzk_supplementary_experiments LANGUAGES CXX)

# The parent project enables CUDA in its own directory scope. Enable it here as
# well so final supplementary executables receive CMake's required device-link
# step when they consume the separable CUDA objects from gatzkml.
if(GATZK_ENABLE_CUDA_BACKEND)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

# Keep all core and experiment build products in this out-of-tree build directory.
get_filename_component(GATZK_PROJECT_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")
add_subdirectory("${GATZK_PROJECT_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/gatzk-core")

set(SUPPLEMENTARY_INCLUDE_DIRS
    "${GATZK_PROJECT_ROOT}/include"
    "${GATZK_PROJECT_ROOT}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/quantization")

add_executable(gatzk_supplementary_quantization
    quantization/quantization_main.cpp
    quantization/quantization.cpp)
target_compile_features(gatzk_supplementary_quantization PRIVATE cxx_std_20)
target_link_libraries(gatzk_supplementary_quantization PRIVATE gatzkml)
target_include_directories(gatzk_supplementary_quantization PRIVATE ${SUPPLEMENTARY_INCLUDE_DIRS})
target_compile_options(gatzk_supplementary_quantization PRIVATE -Wall -Wextra -Wpedantic)
if(GATZK_ENABLE_CUDA_BACKEND)
    set_target_properties(gatzk_supplementary_quantization PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cli/main.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/protocol/runner.cpp" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/protocol/exp2.cpp")
    set(SUPPLEMENTARY_SOURCES
        cli/main.cpp
        protocol/runner.cpp
        protocol/exp2.cpp
        quantization/quantization.cpp)
    foreach(optional_source
            protocol/exp3.cpp
            protocol/exp3_inventory.cpp)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${optional_source}")
            list(APPEND SUPPLEMENTARY_SOURCES "${optional_source}")
        endif()
    endforeach()
    add_executable(gatzk_supplementary ${SUPPLEMENTARY_SOURCES})
    target_compile_features(gatzk_supplementary PRIVATE cxx_std_20)
    target_link_libraries(gatzk_supplementary PRIVATE gatzkml)
    if(GATZK_ENABLE_CUDA_BACKEND)
        set_target_properties(gatzk_supplementary PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()
    target_include_directories(gatzk_supplementary PRIVATE ${SUPPLEMENTARY_INCLUDE_DIRS})
    target_compile_options(gatzk_supplementary PRIVATE -Wall -Wextra -Wpedantic)
endif()
