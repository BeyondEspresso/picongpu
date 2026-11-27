# Copyright 2026 PIConGPU contributors
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.28)
project(RestartPrecision LANGUAGES CXX)

enable_testing()
add_executable(restartPrecision validation.cpp)
target_compile_features(restartPrecision PRIVATE cxx_std_20)
target_include_directories(restartPrecision PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../include")
add_test(NAME restartPrecision COMMAND restartPrecision)

option(RESTART_PRECISION_WITH_OPENPMD "Also test a real openPMD file round trip" OFF)
if(RESTART_PRECISION_WITH_OPENPMD)
    find_package(openPMD 0.17 REQUIRED CONFIG)
    add_executable(restartPrecisionOpenPMD openPMDRoundTrip.cpp)
    target_compile_features(restartPrecisionOpenPMD PRIVATE cxx_std_20)
    target_include_directories(restartPrecisionOpenPMD PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../include")
    target_link_libraries(restartPrecisionOpenPMD PRIVATE openPMD::openPMD)
    set(RESTART_PRECISION_EXTENSION "json" CACHE STRING "Backend extension for the openPMD round-trip test")
    add_test(
        NAME restartPrecisionOpenPMD
        COMMAND restartPrecisionOpenPMD "${CMAKE_CURRENT_BINARY_DIR}/restart-precision.${RESTART_PRECISION_EXTENSION}"
    )
endif()
