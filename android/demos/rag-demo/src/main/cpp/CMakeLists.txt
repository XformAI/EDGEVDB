cmake_minimum_required(VERSION 3.22)
project(edgevdb_bench LANGUAGES C CXX)

# Benchmark-only native library for the demo app. It compiles the HNSW index
# straight from core/ together with the portable benchmark core
# (tests/benchmarks/device_bench.hpp), so the phone runs exactly the code the
# desktop CLI runs. It is deliberately separate from the SDK's
# libedgevdb_jni.so, which stays free of benchmark code.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(REPO_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../..)
set(EDGEVDB_CORE_DIR ${REPO_ROOT}/core)

add_library(edgevdb_bench SHARED
    bench_jni.cpp
    ${EDGEVDB_CORE_DIR}/src/hnsw_index.cpp
    ${EDGEVDB_CORE_DIR}/src/chunk_store.cpp
)

target_include_directories(edgevdb_bench PRIVATE
    ${EDGEVDB_CORE_DIR}/include
    ${EDGEVDB_CORE_DIR}/src
    ${EDGEVDB_CORE_DIR}/vendor
    ${REPO_ROOT}/tests/benchmarks
)

target_compile_options(edgevdb_bench PRIVATE -O3 -DNDEBUG -fvisibility=hidden)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(edgevdb_bench PRIVATE -march=armv8-a+simd)
endif()

# Optional third-party engines (hnswlib, sqlite-vec, zvec, ...). Each is
# compiled in only when its EVDB_BENCH_*_DIR variable points at a local copy;
# Gradle sets these from -Pedgevdb.bench.enginesDir. Nothing is downloaded.
# hnswlib and sqlite-vec need exceptions/RTTI and C respectively.
target_compile_options(edgevdb_bench PRIVATE -fexceptions -frtti)
include(${REPO_ROOT}/tests/benchmarks/device_bench_engines.cmake)
evdb_bench_add_engines(edgevdb_bench)

target_link_libraries(edgevdb_bench PRIVATE android log)
