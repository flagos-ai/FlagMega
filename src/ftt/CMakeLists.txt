cmake_minimum_required(VERSION 3.16)
project(ftt LANGUAGES CXX)

add_library(ftt INTERFACE)
add_library(ftt::ftt ALIAS ftt)
target_include_directories(ftt INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(ftt INTERFACE cxx_std_20)

option(FTT_BUILD_TESTS "Build the standalone FTT freestanding C++ tests" ON)
if(FTT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
