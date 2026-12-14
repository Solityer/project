if(NOT GATZK_CRYPTO_BACKEND STREQUAL "mcl")
    message(FATAL_ERROR "GAT-ZKML: only -DGATZK_CRYPTO_BACKEND=mcl is supported")
endif()

include(FetchContent)
find_package(Git REQUIRED)
find_program(GATZK_HOST_MAKE NAMES gmake make REQUIRED)
find_program(GATZK_MCL_CLANG NAMES clang++-18 clang++ REQUIRED)

set(GATZK_MCL_REVISION d1a53d4e1b4ef184c48adb3194db037695f97ad8)
set(GATZK_MCL_REPOSITORY https://github.com/herumi/mcl.git)
set(GATZK_LOCAL_MCL "${PROJECT_SOURCE_DIR}/third_party/mcl")
if(EXISTS "${GATZK_LOCAL_MCL}/.git")
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${GATZK_LOCAL_MCL}" cat-file -e "${GATZK_MCL_REVISION}^{commit}"
                    RESULT_VARIABLE GATZK_LOCAL_MCL_HAS_PIN ERROR_QUIET)
    if(GATZK_LOCAL_MCL_HAS_PIN EQUAL 0)
        set(GATZK_MCL_REPOSITORY "${GATZK_LOCAL_MCL}")
    endif()
endif()

FetchContent_Declare(gatzk_mcl_source GIT_REPOSITORY "${GATZK_MCL_REPOSITORY}" GIT_TAG "${GATZK_MCL_REVISION}"
                     GIT_SUBMODULES "" UPDATE_DISCONNECTED TRUE)
FetchContent_GetProperties(gatzk_mcl_source)
if(NOT gatzk_mcl_source_POPULATED)
    FetchContent_Populate(gatzk_mcl_source)
endif()

set(GATZK_MCL_LIBRARY "${gatzk_mcl_source_BINARY_DIR}/lib/libmcl.a")
add_custom_command(OUTPUT "${GATZK_MCL_LIBRARY}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${gatzk_mcl_source_BINARY_DIR}/lib" "${gatzk_mcl_source_BINARY_DIR}/obj"
    COMMAND "${GATZK_HOST_MAKE}" -C "${gatzk_mcl_source_SOURCE_DIR}" "${GATZK_MCL_LIBRARY}"
            "CXX=${CMAKE_CXX_COMPILER}" "CLANG=${GATZK_MCL_CLANG}"
            "OBJ_DIR=${gatzk_mcl_source_BINARY_DIR}/obj" "LIB_DIR=${gatzk_mcl_source_BINARY_DIR}/lib"
            MCL_USE_LLVM=1 MCL_BINT_ASM=1 MCL_MSM=0 "CFLAGS_USER=-O3 -DNDEBUG" -j4
    COMMENT "Building BLS12-381 MCL ${GATZK_MCL_REVISION}"
    VERBATIM)
add_custom_target(gatzk_mcl_build DEPENDS "${GATZK_MCL_LIBRARY}")
add_library(gatzk_mcl STATIC IMPORTED GLOBAL)
set_target_properties(gatzk_mcl PROPERTIES IMPORTED_LOCATION "${GATZK_MCL_LIBRARY}"
                      INTERFACE_INCLUDE_DIRECTORIES "${gatzk_mcl_source_SOURCE_DIR}/include")
add_dependencies(gatzk_mcl gatzk_mcl_build)
