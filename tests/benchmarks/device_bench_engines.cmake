# Optional third-party engines for the portable benchmark (device_bench.hpp).
#
#   include(device_bench_engines.cmake)
#   evdb_bench_add_engines(<target>)
#
# Each engine is compiled in only when its directory variable points at a
# local copy; nothing is downloaded at configure or build time.
#
#   EVDB_BENCH_HNSWLIB_DIR     hnswlib checkout (contains hnswlib/hnswlib.h)
#   EVDB_BENCH_USEARCH_DIR     USearch checkout with the numkong submodule
#   EVDB_BENCH_SQLITE_DIR      SQLite amalgamation (sqlite3.c, sqlite3.h)
#   EVDB_BENCH_SQLITEVEC_DIR   sqlite-vec amalgamation (sqlite-vec.c)
#   EVDB_BENCH_ZVEC_DIR        zvec SDK for the target platform (include/, lib/)

function(evdb_bench_add_engines target)
    if(EVDB_BENCH_HNSWLIB_DIR AND EXISTS "${EVDB_BENCH_HNSWLIB_DIR}/hnswlib/hnswlib.h")
        message(STATUS "device_bench: hnswlib enabled")
        target_include_directories(${target} PRIVATE ${EVDB_BENCH_HNSWLIB_DIR})
        target_compile_definitions(${target} PRIVATE EVDB_BENCH_HNSWLIB=1)
    endif()

    if(EVDB_BENCH_USEARCH_DIR AND EXISTS "${EVDB_BENCH_USEARCH_DIR}/numkong/CMakeLists.txt")
        message(STATUS "device_bench: usearch enabled")
        # Use USearch's own build so its SIMD library (NumKong) is compiled
        # with the flags and dispatch its maintainers intend.
        set(USEARCH_USE_NUMKONG ON CACHE BOOL "" FORCE)
        set(USEARCH_BUILD_TEST_CPP OFF CACHE BOOL "" FORCE)
        set(USEARCH_BUILD_BENCH_CPP OFF CACHE BOOL "" FORCE)
        add_subdirectory(${EVDB_BENCH_USEARCH_DIR} ${CMAKE_BINARY_DIR}/evdb_bench_usearch EXCLUDE_FROM_ALL)
        target_link_libraries(${target} PRIVATE usearch nk_shared)
        target_compile_definitions(${target} PRIVATE EVDB_BENCH_USEARCH=1 NK_DYNAMIC_DISPATCH=1)
    endif()

    if(EVDB_BENCH_SQLITE_DIR AND EVDB_BENCH_SQLITEVEC_DIR
       AND EXISTS "${EVDB_BENCH_SQLITE_DIR}/sqlite3.c" AND EXISTS "${EVDB_BENCH_SQLITEVEC_DIR}/sqlite-vec.c")
        message(STATUS "device_bench: sqlite-vec enabled")
        enable_language(C)
        add_library(evdb_bench_sqlitevec STATIC
            ${EVDB_BENCH_SQLITE_DIR}/sqlite3.c
            ${EVDB_BENCH_SQLITEVEC_DIR}/sqlite-vec.c)
        target_include_directories(evdb_bench_sqlitevec PUBLIC ${EVDB_BENCH_SQLITE_DIR} ${EVDB_BENCH_SQLITEVEC_DIR})
        target_compile_definitions(evdb_bench_sqlitevec PRIVATE
            SQLITE_CORE SQLITE_THREADSAFE=0 SQLITE_OMIT_LOAD_EXTENSION NDEBUG)
        target_compile_options(evdb_bench_sqlitevec PRIVATE -O3 -w)
        set_target_properties(evdb_bench_sqlitevec PROPERTIES POSITION_INDEPENDENT_CODE ON)
        target_link_libraries(${target} PRIVATE evdb_bench_sqlitevec)
        target_compile_definitions(${target} PRIVATE EVDB_BENCH_SQLITEVEC=1)
    endif()

    if(EVDB_BENCH_ZVEC_DIR AND EXISTS "${EVDB_BENCH_ZVEC_DIR}/lib/libzvec_c_api.so")
        message(STATUS "device_bench: zvec enabled")
        add_library(evdb_bench_zvec SHARED IMPORTED)
        set_target_properties(evdb_bench_zvec PROPERTIES
            IMPORTED_LOCATION ${EVDB_BENCH_ZVEC_DIR}/lib/libzvec_c_api.so
            IMPORTED_NO_SONAME ON)
        target_include_directories(${target} PRIVATE ${EVDB_BENCH_ZVEC_DIR}/include)
        target_link_libraries(${target} PRIVATE evdb_bench_zvec)
        target_compile_definitions(${target} PRIVATE EVDB_BENCH_ZVEC=1)
    endif()
endfunction()
