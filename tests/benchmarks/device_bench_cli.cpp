/**
 * @file device_bench_cli.cpp
 * @brief Command-line front end for the portable ANN benchmark (device_bench.hpp).
 *
 * Runs the same code the Android demo app runs, so results from a laptop or
 * a Raspberry Pi are directly comparable with results from a phone.
 *
 *   device_bench <corpus.f32> <queries.f32> [max_n] [max_q] [repeats]
 *   device_bench --synthetic <n> [queries] [repeats]
 *
 * Input files are raw float32, row-major, 384 values per row, L2-normalised.
 * Output is one JSON object per line on stdout.
 */

#include "device_bench.hpp"

#include <cstdlib>
#include <iostream>

using namespace edgevdb::devbench;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: device_bench <corpus.f32> <queries.f32> [max_n] [max_q] [repeats]\n"
                     "       device_bench --synthetic <n> [queries] [repeats]\n";
        return 2;
    }

    Session session;
    // Scratch directory for on-disk engines; override with EVDB_BENCH_WORK_DIR.
    if (const char* dir = std::getenv("EVDB_BENCH_WORK_DIR")) session.work_dir = dir;
    int repeats = 3;
    std::string loaded;
    if (std::string(argv[1]) == "--synthetic") {
        const size_t n = static_cast<size_t>(std::atol(argv[2]));
        const size_t nq = argc > 3 ? static_cast<size_t>(std::atol(argv[3])) : 200;
        if (argc > 4) repeats = std::atoi(argv[4]);
        loaded = makeSynthetic(session, n, nq);
    } else {
        const size_t max_n = argc > 3 ? static_cast<size_t>(std::atol(argv[3])) : 0;
        const size_t max_q = argc > 4 ? static_cast<size_t>(std::atol(argv[4])) : 500;
        if (argc > 5) repeats = std::atoi(argv[5]);
        loaded = loadFiles(session, argv[1], argv[1], argv[2], max_n, max_q);
    }
    std::cout << loaded << std::endl;
    if (loaded.find("\"ok\":true") == std::string::npos) return 1;

    std::cout << runExact(session) << std::endl;

    std::string engines = engineList();
    size_t start = 0;
    while (start <= engines.size()) {
        size_t comma = engines.find(',', start);
        if (comma == std::string::npos) comma = engines.size();
        const std::string engine = engines.substr(start, comma - start);
        start = comma + 1;
        if (engine.empty()) continue;

        std::cout << build(session, engine) << std::endl;
        if (isScanEngine(engine)) {
            std::cout << search(session, engine, 0, repeats, false) << std::endl;
            session.dropIndexes();
            continue;
        }
        for (int ef : {16, 32, 64, 128, 256}) {
            std::cout << search(session, engine, ef, repeats, false) << std::endl;
        }
        if (engine == "edgevdb-heur") {
            for (int ef : {16, 32, 64, 128, 256}) {
                std::cout << search(session, engine, ef, repeats, true) << std::endl;
            }
        }
        session.dropIndexes();
    }
    return 0;
}
