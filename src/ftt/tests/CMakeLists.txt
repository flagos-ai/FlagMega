cmake_minimum_required(VERSION 3.16)
project(ftt_freestanding_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20 CACHE STRING "C++ standard for the standalone FTT tests")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(FTT_SANITIZE "Enable address and undefined behavior sanitizers" OFF)

set(FTT_INCLUDE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../include")
set(FLAGMEGA_ABI_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../flagmega/abi/native/include")
file(GLOB OP_CPP_INCLUDE_DIRS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../../flagmega/compiler/ops/*/codegen/cpp/include")

enable_testing()
foreach(test tensor_shape quant_codecs kernels_pipeline distributed_memory vendor_policies ops_header_templates vector_ops)
    add_executable(test_${test} test_${test}.cpp)
    target_include_directories(test_${test} PRIVATE
        "${FTT_INCLUDE_ROOT}"
        "${FLAGMEGA_ABI_INCLUDE_DIR}"
        ${OP_CPP_INCLUDE_DIRS}
    )
    target_compile_options(test_${test} PRIVATE -ffreestanding -fno-exceptions -fno-rtti -Wall -Wextra -Werror -UNDEBUG)
    if(FTT_SANITIZE)
        target_compile_options(test_${test} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
        target_link_options(test_${test} PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=all)
    endif()
    add_test(NAME ${test} COMMAND test_${test})
endforeach()

# Hosted FTT row-operation tests (require <cmath> and exception handling).
add_executable(test_quant_row_ops test_quant_row_ops.cpp)
target_include_directories(test_quant_row_ops PRIVATE
    "${FTT_INCLUDE_ROOT}"
    "${FLAGMEGA_ABI_INCLUDE_DIR}"
    ${OP_CPP_INCLUDE_DIRS}
)
target_compile_options(test_quant_row_ops PRIVATE -Wall -Wextra -Werror -UNDEBUG)
if(FTT_SANITIZE)
    target_compile_options(test_quant_row_ops PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    target_link_options(test_quant_row_ops PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=all)
endif()
add_test(NAME quant_row_ops COMMAND test_quant_row_ops)
