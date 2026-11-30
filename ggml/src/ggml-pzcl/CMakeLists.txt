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

message(STATUS "PZCL kernel intermediates are kept in ${PZCL_OBJ_DIR}")

add_custom_command(
    OUTPUT ${PZCL_KERNEL_PZ}
    COMMAND ${CMAKE_COMMAND} -E env MAKEFLAGS= ${PZCL_MAKE_EXECUTABLE} -f ${PZSDK}/make/default_pzcl_kernel.mk all
            PZSDK_PATH=${PZSDK}
            LLVM_PATH=${PZSDK}
            PZC_TARGET_ARCH=${GGML_PZCL_ARCH}
            TARGET=ggml-pzcl-kernel.pz
            "PZCSRC=${PZCL_KERNEL_NAMES_ARG}"
            OBJ_DIR=${PZCL_OBJ_DIR}
            VPATH=${PZCL_PZC_DIR}
            PZC_INC_DIR=-I${PZCL_PZC_DIR}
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

add_custom_target(ggml-pzcl-kernel ALL DEPENDS ${PZCL_RUNTIME_PZ})

ggml_add_backend_library(ggml-pzcl
    ggml-pzcl.cpp)

add_dependencies(ggml-pzcl ggml-pzcl-kernel)

target_include_directories(ggml-pzcl SYSTEM PRIVATE ${PZCL_INCLUDE_DIR})
target_include_directories(ggml-pzcl PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(ggml-pzcl PRIVATE ${PZCL_LIBRARY} pthread ${CMAKE_DL_LIBS} rt)

set_target_properties(ggml-pzcl PROPERTIES
    BUILD_RPATH   "${PZSDK}/lib"
    INSTALL_RPATH "${PZSDK}/lib")

if (GGML_BACKEND_DIR)
    install(FILES ${PZCL_RUNTIME_PZ} DESTINATION ${GGML_BACKEND_DIR})
else()
    install(FILES ${PZCL_RUNTIME_PZ} DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
