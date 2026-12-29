message(STATUS "Using PZCL backend (PEZY-SC3s)")

set(PZSDK ${GGML_PZCL_SDK_PATH})

find_path  (PZCL_INCLUDE_DIR NAMES pzcl/pzcl.h PATHS ${PZSDK}/inc NO_DEFAULT_PATH)
find_library(PZCL_LIBRARY NAMES pzcl            PATHS ${PZSDK}/lib NO_DEFAULT_PATH)
find_program(PZCL_MAKE_EXECUTABLE NAMES gmake make)

if (NOT PZCL_INCLUDE_DIR OR NOT PZCL_LIBRARY OR NOT PZCL_MAKE_EXECUTABLE OR
    NOT EXISTS ${PZSDK}/bin/clang OR NOT EXISTS ${PZSDK}/bin/pzlink)
    message(FATAL_ERROR
        "GGML_PZCL is enabled but the PEZY PZSDK was not found at '${PZSDK}'. "
        "Set -DGGML_PZCL_SDK_PATH=<path> or disable GGML_PZCL.")
endif()

set(PZCL_PZC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/pzc)

# kernels use C++17; never use -ffast-math (wrong results on SC3)
set(PZCL_CLANG_OPT "-O3 -std=c++17 -Wall -fno-signed-zeros")
set(PZCL_LLC_OPT   "-O3")

set(PZCL_KERNEL_FILES
    pzc_mul_mat.pzc
    pzc_dup.pzc
    pzc_binary.pzc
    pzc_norm.pzc
    pzc_rope.pzc
    pzc_glu.pzc
    pzc_softmax.pzc
    pzc_rows.pzc)

set(PZCL_KERNEL_SRC "")
foreach(kernel ${PZCL_KERNEL_FILES})
    list(APPEND PZCL_KERNEL_SRC ${PZCL_PZC_DIR}/${kernel})
endforeach()

# the SDK makefile expects PZCSRC as one space separated list
string(JOIN " " PZCL_KERNEL_NAMES_ARG ${PZCL_KERNEL_FILES})

set(PZCL_KERNEL_PZ  ${CMAKE_CURRENT_BINARY_DIR}/ggml-pzcl-kernel.pz)
set(PZCL_RUNTIME_PZ ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/ggml-pzcl-kernel.pz)
set(PZCL_OBJ_DIR    ${CMAKE_CURRENT_BINARY_DIR}/pzobj)

# flash attention: 1 KB thread stack, 16 KB local memory must stay free; callee-saved must be off
set(PZCL_FA_KERNEL_FILES pzc_flash_attn.pzc pzc_flash_decode.pzc)
set(PZCL_FA_KERNEL_SRC   ${PZCL_PZC_DIR}/pzc_flash_attn.pzc ${PZCL_PZC_DIR}/pzc_flash_decode.pzc)
string(JOIN " " PZCL_FA_KERNEL_NAMES_ARG ${PZCL_FA_KERNEL_FILES})

set(PZCL_FA_KERNEL_PZ  ${CMAKE_CURRENT_BINARY_DIR}/ggml-pzcl-fa-kernel.pz)
set(PZCL_FA_RUNTIME_PZ ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/ggml-pzcl-fa-kernel.pz)
set(PZCL_FA_OBJ_DIR    ${CMAKE_CURRENT_BINARY_DIR}/pzobj-fa)
set(PZCL_FA_LLC_OPT "-O3 -pz-no-callee-saved")
# A/B experiments: -DPZCL_FA_DEFS="-DFA_NO_MMA_ASM" uses the C MMA path,
#                  -DPZCL_FA_DEFS="-DFA_NO_PRETRANSPOSE" skips the global K transpose
set(PZCL_FA_DEFS "" CACHE STRING "extra compile defines for the FA kernel")
set(PZCL_FA_CLANG_OPT "${PZCL_CLANG_OPT} ${PZCL_FA_DEFS}")

# f32 GEMM: inline-asm 2x16 micro kernel with hard-coded registers, 1 KB stack (16 KB LM); callee-saved must be off
set(PZCL_F32_KERNEL_FILES pzc_mul_mat_f32.pzc)
set(PZCL_F32_KERNEL_SRC   ${PZCL_PZC_DIR}/pzc_mul_mat_f32.pzc)
string(JOIN " " PZCL_F32_KERNEL_NAMES_ARG ${PZCL_F32_KERNEL_FILES})

set(PZCL_F32_KERNEL_PZ  ${CMAKE_CURRENT_BINARY_DIR}/ggml-pzcl-f32-kernel.pz)
set(PZCL_F32_RUNTIME_PZ ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/ggml-pzcl-f32-kernel.pz)
set(PZCL_F32_OBJ_DIR    ${CMAKE_CURRENT_BINARY_DIR}/pzobj-f32)
set(PZCL_F32_LLC_OPT "-O3 -pz-no-callee-saved")

message(STATUS "PZCL kernel intermediates are kept in ${PZCL_OBJ_DIR}")

add_custom_command(
    OUTPUT ${PZCL_KERNEL_PZ}
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${PZCL_OBJ_DIR}
    COMMAND ${CMAKE_COMMAND} -E remove -f ${PZCL_KERNEL_PZ}
    COMMAND ${CMAKE_COMMAND} -E env MAKEFLAGS= ${PZCL_MAKE_EXECUTABLE} -f ${PZSDK}/make/default_pzcl_kernel.mk all
            PZSDK_PATH=${PZSDK}
            LLVM_PATH=${PZSDK}
            PZC_TARGET_ARCH=${GGML_PZCL_ARCH}
            TARGET=ggml-pzcl-kernel.pz
            "PZCSRC=${PZCL_KERNEL_NAMES_ARG}"
            OBJ_DIR=${PZCL_OBJ_DIR}
            VPATH=${PZCL_PZC_DIR}
            PZC_INC_DIR=-I${PZCL_PZC_DIR}
            "CLANG_OPT=${PZCL_CLANG_OPT}"
            "LLC_OPT=${PZCL_LLC_OPT}"
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${PZCL_KERNEL_SRC} ${PZCL_PZC_DIR}/pzc_common.h ${PZSDK}/make/default_pzcl_kernel.mk
    COMMENT "Compiling PZCL kernel for ${GGML_PZCL_ARCH}"
    VERBATIM)

add_custom_command(
    OUTPUT ${PZCL_RUNTIME_PZ}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${PZCL_KERNEL_PZ} ${PZCL_RUNTIME_PZ}
    DEPENDS ${PZCL_KERNEL_PZ}
    COMMENT "Copying PZCL kernel to ${PZCL_RUNTIME_PZ}"
    VERBATIM)

add_custom_command(
    OUTPUT ${PZCL_FA_KERNEL_PZ}
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${PZCL_FA_OBJ_DIR}
    COMMAND ${CMAKE_COMMAND} -E remove -f ${PZCL_FA_KERNEL_PZ}
    COMMAND ${CMAKE_COMMAND} -E env MAKEFLAGS= ${PZCL_MAKE_EXECUTABLE} -f ${PZSDK}/make/default_pzcl_kernel.mk all
            PZSDK_PATH=${PZSDK}
            LLVM_PATH=${PZSDK}
            PZC_TARGET_ARCH=${GGML_PZCL_ARCH}
            TARGET=ggml-pzcl-fa-kernel.pz
            "PZCSRC=${PZCL_FA_KERNEL_NAMES_ARG}"
            OBJ_DIR=${PZCL_FA_OBJ_DIR}
            VPATH=${PZCL_PZC_DIR}
            PZC_INC_DIR=-I${PZCL_PZC_DIR}
            "CLANG_OPT=${PZCL_FA_CLANG_OPT}"
            "LLC_OPT=${PZCL_FA_LLC_OPT}"
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${PZCL_FA_KERNEL_SRC} ${PZCL_PZC_DIR}/pzc_common.h ${PZSDK}/make/default_pzcl_kernel.mk
    COMMENT "Compiling PZCL FA kernel for ${GGML_PZCL_ARCH}"
    VERBATIM)

add_custom_command(
    OUTPUT ${PZCL_FA_RUNTIME_PZ}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${PZCL_FA_KERNEL_PZ} ${PZCL_FA_RUNTIME_PZ}
    DEPENDS ${PZCL_FA_KERNEL_PZ}
    COMMENT "Copying PZCL FA kernel to ${PZCL_FA_RUNTIME_PZ}"
    VERBATIM)

add_custom_command(
    OUTPUT ${PZCL_F32_KERNEL_PZ}
    COMMAND ${CMAKE_COMMAND} -E remove_directory ${PZCL_F32_OBJ_DIR}
    COMMAND ${CMAKE_COMMAND} -E remove -f ${PZCL_F32_KERNEL_PZ}
    COMMAND ${CMAKE_COMMAND} -E env MAKEFLAGS= ${PZCL_MAKE_EXECUTABLE} -f ${PZSDK}/make/default_pzcl_kernel.mk all
            PZSDK_PATH=${PZSDK}
            LLVM_PATH=${PZSDK}
            PZC_TARGET_ARCH=${GGML_PZCL_ARCH}
            TARGET=ggml-pzcl-f32-kernel.pz
            "PZCSRC=${PZCL_F32_KERNEL_NAMES_ARG}"
            OBJ_DIR=${PZCL_F32_OBJ_DIR}
            VPATH=${PZCL_PZC_DIR}
            PZC_INC_DIR=-I${PZCL_PZC_DIR}
            "CLANG_OPT=${PZCL_CLANG_OPT}"
            "LLC_OPT=${PZCL_F32_LLC_OPT}"
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${PZCL_F32_KERNEL_SRC} ${PZCL_PZC_DIR}/pzc_common.h ${PZCL_PZC_DIR}/pzc_mul_mat_f32.h ${PZCL_PZC_DIR}/pzc_mul_mat_mv_f32.h ${PZSDK}/make/default_pzcl_kernel.mk
    COMMENT "Compiling PZCL f32 kernel for ${GGML_PZCL_ARCH}"
    VERBATIM)

add_custom_command(
    OUTPUT ${PZCL_F32_RUNTIME_PZ}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${PZCL_F32_KERNEL_PZ} ${PZCL_F32_RUNTIME_PZ}
    DEPENDS ${PZCL_F32_KERNEL_PZ}
    COMMENT "Copying PZCL f32 kernel to ${PZCL_F32_RUNTIME_PZ}"
    VERBATIM)

add_custom_target(ggml-pzcl-kernel ALL DEPENDS ${PZCL_RUNTIME_PZ} ${PZCL_FA_RUNTIME_PZ} ${PZCL_F32_RUNTIME_PZ})

ggml_add_backend_library(ggml-pzcl
    ggml-pzcl.cpp)

add_dependencies(ggml-pzcl ggml-pzcl-kernel)

# PZCL kernel profiling: enables the runtime profile mode (pezy_set_profile)
# so every kernel launched by the backend is sampled. Defaults to ON for
# Debug builds; override at configure time with -DGGML_PZCL_PROFILE=ON/OFF.
if (NOT DEFINED GGML_PZCL_PROFILE)
    if (CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(GGML_PZCL_PROFILE_DEFAULT ON)
    else()
        set(GGML_PZCL_PROFILE_DEFAULT OFF)
    endif()
    set(GGML_PZCL_PROFILE ${GGML_PZCL_PROFILE_DEFAULT} CACHE BOOL
        "ggml: enable PZCL kernel profiling (pezy_set_profile)")
endif()

target_include_directories(ggml-pzcl SYSTEM PRIVATE ${PZCL_INCLUDE_DIR})
target_include_directories(ggml-pzcl PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(ggml-pzcl PRIVATE ${PZCL_LIBRARY} pthread ${CMAKE_DL_LIBS} rt)
if (GGML_PZCL_PROFILE)
    target_compile_definitions(ggml-pzcl PRIVATE GGML_PZCL_PROFILE)
endif()

set_target_properties(ggml-pzcl PROPERTIES
    BUILD_RPATH   "${PZSDK}/lib"
    INSTALL_RPATH "${PZSDK}/lib")

if (GGML_BACKEND_DIR)
    install(FILES ${PZCL_RUNTIME_PZ} ${PZCL_FA_RUNTIME_PZ} ${PZCL_F32_RUNTIME_PZ} DESTINATION ${GGML_BACKEND_DIR})
else()
    install(FILES ${PZCL_RUNTIME_PZ} ${PZCL_FA_RUNTIME_PZ} ${PZCL_F32_RUNTIME_PZ} DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
