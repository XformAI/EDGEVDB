#pragma once

// Portable ANN benchmark core, shared by the desktop CLI
// (device_bench_cli.cpp) and the Android demo app (bench_jni.cpp) so numbers
// from a laptop, a phone and a Raspberry Pi come from identical code.
//
// A Session holds one dataset (N x 384 float32, L2-normalised) and a query
// set. Ground truth is the exact top-K by inner product, computed on the
// device; that scan is also reported as the "exact" engine.
//
// Engines:
//   exact            exhaustive float32 scan (no index)
//   edgevdb-heur     EdgeVDB HNSW, diversity neighbour selection (default)
//   edgevdb-simple   EdgeVDB HNSW, closest-M neighbour selection
//
// Optional third-party engines, each compiled in only when its macro is
// defined (see device_bench_engines.cmake). All graph indexes use M=16,
// ef_construction=200 and inner product on normalised vectors:
//   hnswlib          EVDB_BENCH_HNSWLIB    reference HNSW
//   usearch          EVDB_BENCH_USEARCH    USearch, float32
//   usearch-i8       EVDB_BENCH_USEARCH    USearch, int8 (no re-rank)
//   zvec             EVDB_BENCH_ZVEC       zvec HNSW via its C API
//   sqlite-vec       EVDB_BENCH_SQLITEVEC  exact scan through SQLite (no ef)
//
// Every function returns a small JSON object as a string. Queries run on the
// calling thread, one at a time.

#include "hnsw_index.hpp"

#ifdef EVDB_BENCH_HNSWLIB
#include "hnswlib/hnswlib.h"
#endif
#ifdef EVDB_BENCH_USEARCH
#include <usearch/index_dense.hpp>
#endif
#ifdef EVDB_BENCH_SQLITEVEC
extern "C" {
#include "sqlite3.h"
int sqlite3_vec_init(sqlite3*, char**, const sqlite3_api_routines*);
}
#endif
#ifdef EVDB_BENCH_ZVEC
#include "zvec/c_api.h"
#include <filesystem>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace edgevdb {
namespace devbench {

constexpr size_t DIM = EMBEDDING_DIM;
constexpr int TOP_K = 10;

using Clock = std::chrono::steady_clock;

inline double elapsedMs(Clock::time_point since) {
    return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}

// Resident and peak-resident memory of this process in MB (Linux/Android);
// zeros elsewhere.
struct MemInfo {
    double rss_mb = 0.0;
    double peak_mb = 0.0;
};

inline MemInfo readMemory() {
    MemInfo m;
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) m.rss_mb = std::atof(line.c_str() + 6) / 1024.0;
        if (line.rfind("VmHWM:", 0) == 0) m.peak_mb = std::atof(line.c_str() + 6) / 1024.0;
    }
    return m;
}

struct Session {
    std::string dataset;
    std::vector<float> corpus;
    std::vector<float> queries;
    size_t n = 0;
    size_t nq = 0;
    std::vector<uint32_t> truth; // nq * TOP_K, filled by runExact()

    std::unique_ptr<HNSWIndex> edgevdb;
    std::string edgevdb_engine; // which policy the current index was built with

    // Writable scratch directory for engines that store data on disk (zvec).
    std::string work_dir = ".";

#ifdef EVDB_BENCH_HNSWLIB
    std::unique_ptr<hnswlib::InnerProductSpace> hl_space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> hl_index;
#endif
#ifdef EVDB_BENCH_USEARCH
    std::unique_ptr<unum::usearch::index_dense_t> us_index;
    std::string us_engine;
#endif
#ifdef EVDB_BENCH_SQLITEVEC
    sqlite3* sq_db = nullptr;
    sqlite3_stmt* sq_select = nullptr;
#endif
#ifdef EVDB_BENCH_ZVEC
    zvec_collection_t* zv_collection = nullptr;
#endif

    void dropIndexes() {
        edgevdb.reset();
        edgevdb_engine.clear();
#ifdef EVDB_BENCH_HNSWLIB
        hl_index.reset();
        hl_space.reset();
#endif
#ifdef EVDB_BENCH_USEARCH
        us_index.reset();
        us_engine.clear();
#endif
#ifdef EVDB_BENCH_SQLITEVEC
        if (sq_select) { sqlite3_finalize(sq_select); sq_select = nullptr; }
        if (sq_db) { sqlite3_close(sq_db); sq_db = nullptr; }
#endif
#ifdef EVDB_BENCH_ZVEC
        if (zv_collection) {
            zvec_collection_close(zv_collection);
            zv_collection = nullptr;
            std::error_code ec;
            std::filesystem::remove_all(work_dir + "/zvec_bench", ec);
        }
#endif
    }

    ~Session() { dropIndexes(); }
    Session() = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
};

inline std::string jsonEscape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

inline std::string errorJson(const std::string& message) {
    return "{\"ok\":false,\"error\":\"" + jsonEscape(message) + "\"}";
}

inline std::string engineList() {
    std::string list = "edgevdb-heur,edgevdb-simple";
#ifdef EVDB_BENCH_HNSWLIB
    list += ",hnswlib";
#endif
#ifdef EVDB_BENCH_USEARCH
    list += ",usearch,usearch-i8";
#endif
#ifdef EVDB_BENCH_ZVEC
    list += ",zvec";
#endif
#ifdef EVDB_BENCH_SQLITEVEC
    list += ",sqlite-vec";
#endif
    return list;
}

// Engines with no beam width: they are searched once, not once per ef.
inline bool isScanEngine(const std::string& engine) {
    return engine == "sqlite-vec";
}

#ifdef EVDB_BENCH_ZVEC
inline std::string zvecError(const std::string& where) {
    char* msg = nullptr;
    zvec_get_last_error(&msg);
    std::string out = "zvec " + where + ": " + (msg ? msg : "unknown error");
    if (msg) zvec_free(msg);
    return out;
}
#endif

// ── Datasets ──────────────────────────────────────────────

inline bool readF32(const std::string& path, size_t max_rows, std::vector<float>& out,
                    size_t& rows) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    const std::streamoff bytes = f.tellg();
    rows = static_cast<size_t>(bytes) / (sizeof(float) * DIM);
    if (rows == 0) return false;
    if (max_rows > 0 && rows > max_rows) rows = max_rows;
    out.resize(rows * DIM);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()),
           static_cast<std::streamsize>(out.size() * sizeof(float)));
    return f.good();
}

// Loads raw float32 files (row-major, 384 values per row, L2-normalised).
inline std::string loadFiles(Session& s, const std::string& name, const std::string& corpus_path,
                             const std::string& queries_path, size_t max_n, size_t max_q) {
    s.dropIndexes();
    s.truth.clear();
    if (!readF32(corpus_path, max_n, s.corpus, s.n)) return errorJson("cannot read " + corpus_path);
    if (!readF32(queries_path, max_q, s.queries, s.nq)) return errorJson("cannot read " + queries_path);
    s.dataset = name;
    std::ostringstream o;
    o << "{\"ok\":true,\"dataset\":\"" << jsonEscape(name) << "\",\"n\":" << s.n
      << ",\"queries\":" << s.nq << ",\"dim\":" << DIM << "}";
    return o.str();
}

// Synthetic clustered vectors, for a smoke test when no dataset files are on
// the device. Not representative of real text embeddings: use it to check
// the app works and to compare devices, not to quote recall.
inline std::string makeSynthetic(Session& s, size_t n, size_t nq, unsigned seed = 42) {
    s.dropIndexes();
    s.truth.clear();
    const size_t clusters = std::max<size_t>(8, n / 200);
    const float spread = 0.08f;
    std::mt19937 rng(seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    auto normalize = [](float* v) {
        float norm = 0.0f;
        for (size_t d = 0; d < DIM; d++) norm += v[d] * v[d];
        norm = std::sqrt(norm);
        if (norm > 1e-8f) for (size_t d = 0; d < DIM; d++) v[d] /= norm;
    };
    std::vector<float> centers(clusters * DIM);
    for (size_t c = 0; c < clusters; c++) {
        for (size_t d = 0; d < DIM; d++) centers[c * DIM + d] = gauss(rng);
        normalize(&centers[c * DIM]);
    }
    auto fill = [&](std::vector<float>& out, size_t rows) {
        out.resize(rows * DIM);
        for (size_t i = 0; i < rows; i++) {
            const float* c = &centers[(i % clusters) * DIM];
            for (size_t d = 0; d < DIM; d++) out[i * DIM + d] = c[d] + spread * gauss(rng);
            normalize(&out[i * DIM]);
        }
    };
    fill(s.corpus, n);
    fill(s.queries, nq);
    s.n = n;
    s.nq = nq;
    s.dataset = "synthetic-" + std::to_string(n);
    std::ostringstream o;
    o << "{\"ok\":true,\"dataset\":\"" << s.dataset << "\",\"n\":" << s.n << ",\"queries\":"
      << s.nq << ",\"dim\":" << DIM << ",\"synthetic\":true}";
    return o.str();
}

// ── Latency statistics ────────────────────────────────────

struct LatencyStats {
    double mean = 0, p50 = 0, p95 = 0, p99 = 0, min = 0, max = 0;
};

inline LatencyStats summarize(std::vector<double>& samples_ms) {
    LatencyStats st;
    if (samples_ms.empty()) return st;
    std::sort(samples_ms.begin(), samples_ms.end());
    double sum = 0;
    for (double v : samples_ms) sum += v;
    auto pct = [&](double p) {
        size_t i = static_cast<size_t>(p * static_cast<double>(samples_ms.size() - 1) + 0.5);
        return samples_ms[std::min(i, samples_ms.size() - 1)];
    };
    st.mean = sum / static_cast<double>(samples_ms.size());
    st.p50 = pct(0.50);
    st.p95 = pct(0.95);
    st.p99 = pct(0.99);
    st.min = samples_ms.front();
    st.max = samples_ms.back();
    return st;
}

inline void appendLatency(std::ostringstream& o, const LatencyStats& st) {
    o << "\"ms_mean\":" << st.mean << ",\"ms_p50\":" << st.p50 << ",\"ms_p95\":" << st.p95
      << ",\"ms_p99\":" << st.p99 << ",\"ms_min\":" << st.min << ",\"ms_max\":" << st.max;
}

// ── Exact scan / ground truth ─────────────────────────────

inline std::string runExact(Session& s) {
    if (s.n == 0 || s.nq == 0) return errorJson("no dataset loaded");
    s.truth.assign(s.nq * TOP_K, UINT32_MAX);
    std::vector<double> samples;
    samples.reserve(s.nq);
    std::vector<std::pair<float, uint32_t>> scored(s.n);
    const size_t k = std::min<size_t>(TOP_K, s.n);
    for (size_t q = 0; q < s.nq; q++) {
        const float* qv = &s.queries[q * DIM];
        auto t0 = Clock::now();
        for (size_t i = 0; i < s.n; i++) {
            scored[i] = {-dotProduct(qv, &s.corpus[i * DIM], DIM), static_cast<uint32_t>(i)};
        }
        std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(k),
                          scored.end());
        samples.push_back(elapsedMs(t0));
        for (size_t j = 0; j < k; j++) s.truth[q * TOP_K + j] = scored[j].second;
    }
    LatencyStats st = summarize(samples);
    std::ostringstream o;
    o << "{\"ok\":true,\"engine\":\"exact\",\"param\":\"scan\",\"recall\":1.0,";
    appendLatency(o, st);
    o << ",\"samples\":" << samples.size() << "}";
    return o.str();
}

// ── Build ─────────────────────────────────────────────────

inline std::string build(Session& s, const std::string& engine) {
    if (s.n == 0) return errorJson("no dataset loaded");
    const MemInfo before = readMemory();
    auto t0 = Clock::now();

    if (engine == "edgevdb-heur" || engine == "edgevdb-simple") {
        s.edgevdb.reset();
        s.edgevdb = std::make_unique<HNSWIndex>(16, 200, 64);
        s.edgevdb->seedLevelRng(1);
        s.edgevdb->setHeuristicSelection(engine == "edgevdb-heur");
        for (size_t i = 0; i < s.n; i++) s.edgevdb->insert(i, &s.corpus[i * DIM]);
        s.edgevdb_engine = engine;
    }
#ifdef EVDB_BENCH_HNSWLIB
    else if (engine == "hnswlib") {
        s.hl_index.reset();
        s.hl_space = std::make_unique<hnswlib::InnerProductSpace>(DIM);
        s.hl_index = std::make_unique<hnswlib::HierarchicalNSW<float>>(s.hl_space.get(), s.n,
                                                                         16, 200, 1);
        for (size_t i = 0; i < s.n; i++) s.hl_index->addPoint(&s.corpus[i * DIM], i);
    }
#endif
#ifdef EVDB_BENCH_USEARCH
    else if (engine == "usearch" || engine == "usearch-i8") {
        using namespace unum::usearch;
        s.us_index.reset();
        metric_punned_t metric(DIM, metric_kind_t::ip_k,
                               engine == "usearch" ? scalar_kind_t::f32_k : scalar_kind_t::i8_k);
        index_dense_config_t config(16, 200, 64);
        config.connectivity_base = 32;
        auto made = index_dense_t::make(metric, config);
        if (!made) return errorJson("usearch: cannot create index");
        s.us_index = std::make_unique<index_dense_t>(std::move(made.index));
        if (!s.us_index->try_reserve(s.n)) return errorJson("usearch: cannot reserve");
        for (size_t i = 0; i < s.n; i++) {
            if (!s.us_index->add(static_cast<index_dense_t::vector_key_t>(i), &s.corpus[i * DIM]))
                return errorJson("usearch: add failed");
        }
        s.us_engine = engine;
    }
#endif
#ifdef EVDB_BENCH_SQLITEVEC
    else if (engine == "sqlite-vec") {
        if (s.sq_select) { sqlite3_finalize(s.sq_select); s.sq_select = nullptr; }
        if (s.sq_db) { sqlite3_close(s.sq_db); s.sq_db = nullptr; }
        static bool registered = false;
        if (!registered) {
            sqlite3_auto_extension(reinterpret_cast<void (*)(void)>(sqlite3_vec_init));
            registered = true;
        }
        if (sqlite3_open(":memory:", &s.sq_db) != SQLITE_OK) return errorJson("sqlite: open failed");
        char* err = nullptr;
        if (sqlite3_exec(s.sq_db,
                         "create virtual table v using vec0(emb float[384] distance_metric=cosine)",
                         nullptr, nullptr, &err) != SQLITE_OK) {
            std::string msg = err ? err : "create failed";
            sqlite3_free(err);
            return errorJson("sqlite-vec: " + msg);
        }
        sqlite3_stmt* ins = nullptr;
        sqlite3_prepare_v2(s.sq_db, "insert into v(rowid, emb) values(?, ?)", -1, &ins, nullptr);
        sqlite3_exec(s.sq_db, "begin", nullptr, nullptr, nullptr);
        for (size_t i = 0; i < s.n; i++) {
            sqlite3_bind_int64(ins, 1, static_cast<sqlite3_int64>(i + 1));
            sqlite3_bind_blob(ins, 2, &s.corpus[i * DIM], static_cast<int>(DIM * sizeof(float)),
                              SQLITE_STATIC);
            sqlite3_step(ins);
            sqlite3_reset(ins);
        }
        sqlite3_exec(s.sq_db, "commit", nullptr, nullptr, nullptr);
        sqlite3_finalize(ins);
        if (sqlite3_prepare_v2(s.sq_db,
                               "select rowid from v where emb match ? and k = 10 order by distance",
                               -1, &s.sq_select, nullptr) != SQLITE_OK) {
            return errorJson(std::string("sqlite-vec: ") + sqlite3_errmsg(s.sq_db));
        }
    }
#endif
#ifdef EVDB_BENCH_ZVEC
    else if (engine == "zvec") {
        if (s.zv_collection) { zvec_collection_close(s.zv_collection); s.zv_collection = nullptr; }
        const std::string path = s.work_dir + "/zvec_bench";
        std::error_code ec;
        std::filesystem::remove_all(path, ec);

        if (!zvec_is_initialized()) {
            // One query thread and one optimize thread, to match the other
            // engines, which all run single-threaded here.
            zvec_config_data_t* cfg = zvec_config_data_create();
            zvec_config_data_set_query_thread_count(cfg, 1);
            zvec_config_data_set_optimize_thread_count(cfg, 1);
            zvec_error_code_t rc = zvec_initialize(cfg);
            zvec_config_data_destroy(cfg);
            if (rc != ZVEC_OK) return errorJson(zvecError("initialize"));
        }

        zvec_collection_schema_t* schema = zvec_collection_schema_create("bench");
        zvec_index_params_t* hnsw = zvec_index_params_create(ZVEC_INDEX_TYPE_HNSW);
        zvec_index_params_set_metric_type(hnsw, ZVEC_METRIC_TYPE_IP);
        zvec_index_params_set_hnsw_params(hnsw, 16, 200);
        zvec_field_schema_t* field = zvec_field_schema_create(
            "embedding", ZVEC_DATA_TYPE_VECTOR_FP32, false, static_cast<uint32_t>(DIM));
        zvec_field_schema_set_index_params(field, hnsw);
        zvec_error_code_t rc = zvec_collection_schema_add_field(schema, field);
        zvec_index_params_destroy(hnsw);
        if (rc != ZVEC_OK) {
            zvec_collection_schema_destroy(schema);
            return errorJson(zvecError("schema"));
        }
        zvec_collection_options_t* options = zvec_collection_options_create();
        rc = zvec_collection_create_and_open(path.c_str(), schema, options, &s.zv_collection);
        zvec_collection_options_destroy(options);
        zvec_collection_schema_destroy(schema);
        if (rc != ZVEC_OK) return errorJson(zvecError("create collection"));

        const size_t batch = 1000;
        std::vector<zvec_doc_t*> docs;
        for (size_t start = 0; start < s.n; start += batch) {
            const size_t end = std::min(s.n, start + batch);
            docs.clear();
            for (size_t i = start; i < end; i++) {
                zvec_doc_t* doc = zvec_doc_create();
                const std::string pk = std::to_string(i);
                zvec_doc_set_pk(doc, pk.c_str());
                zvec_doc_add_field_by_value(doc, "embedding", ZVEC_DATA_TYPE_VECTOR_FP32,
                                            &s.corpus[i * DIM], DIM * sizeof(float));
                docs.push_back(doc);
            }
            size_t ok = 0, failed = 0;
            rc = zvec_collection_insert(s.zv_collection,
                                        const_cast<const zvec_doc_t**>(docs.data()), docs.size(),
                                        &ok, &failed);
            for (zvec_doc_t* doc : docs) zvec_doc_destroy(doc);
            if (rc != ZVEC_OK || failed > 0) return errorJson(zvecError("insert"));
        }
        // The graph index is built when buffered rows are flushed and the
        // collection is optimized, so both count as build time.
        if (zvec_collection_flush(s.zv_collection) != ZVEC_OK) return errorJson(zvecError("flush"));
        if (zvec_collection_optimize(s.zv_collection) != ZVEC_OK) return errorJson(zvecError("optimize"));
    }
#endif
    else {
        return errorJson("unknown engine " + engine);
    }

    const double seconds = elapsedMs(t0) / 1000.0;
    const MemInfo after = readMemory();
    std::ostringstream o;
    o << "{\"ok\":true,\"engine\":\"" << engine << "\",\"build_s\":" << seconds
      << ",\"vectors_per_s\":" << (seconds > 0 ? static_cast<double>(s.n) / seconds : 0.0)
      << ",\"index_rss_mb\":" << (after.rss_mb - before.rss_mb)
      << ",\"process_rss_mb\":" << after.rss_mb << ",\"process_peak_mb\":" << after.peak_mb << "}";
    return o.str();
}

// ── Search ────────────────────────────────────────────────

// Runs every query `repeats` times at beam width `ef` and reports recall@10
// against the exact scan plus per-query latency. `int8` uses EdgeVDB's
// quantized traversal with exact re-rank (EdgeVDB engines only).
inline std::string search(Session& s, const std::string& engine, int ef, int repeats, bool int8) {
    if (s.truth.size() != s.nq * TOP_K) return errorJson("run the exact scan first");
    if (repeats < 1) repeats = 1;

    std::vector<uint64_t> found(s.nq * TOP_K, UINT64_MAX);
    std::vector<double> samples;
    samples.reserve(s.nq * static_cast<size_t>(repeats));

    // One query: writes up to TOP_K result ids into `out`.
    std::function<void(const float*, uint64_t*)> query;
    std::function<void()> cleanup;
    std::string param = "ef=" + std::to_string(ef);

    const bool is_edgevdb = (engine == "edgevdb-heur" || engine == "edgevdb-simple");
    if (int8 && !is_edgevdb) return errorJson("int8 traversal is an EdgeVDB mode");

    if (is_edgevdb) {
        if (!s.edgevdb || s.edgevdb_engine != engine) return errorJson(engine + " is not built");
        s.edgevdb->setQuantizedSearch(int8);
        query = [&s, ef](const float* q, uint64_t* out) {
            size_t j = 0;
            for (const auto& pr : s.edgevdb->knnSearch(q, TOP_K, ef)) {
                if (j < static_cast<size_t>(TOP_K)) out[j++] = pr.first;
            }
        };
        if (int8) cleanup = [&s] { s.edgevdb->setQuantizedSearch(false); };
    }
#ifdef EVDB_BENCH_HNSWLIB
    else if (engine == "hnswlib") {
        if (!s.hl_index) return errorJson("hnswlib is not built");
        s.hl_index->setEf(static_cast<size_t>(ef));
        query = [&s](const float* q, uint64_t* out) {
            auto pq = s.hl_index->searchKnn(q, TOP_K);
            size_t j = 0;
            while (!pq.empty()) {
                if (j < static_cast<size_t>(TOP_K)) out[j++] = pq.top().second;
                pq.pop();
            }
        };
    }
#endif
#ifdef EVDB_BENCH_USEARCH
    else if (engine == "usearch" || engine == "usearch-i8") {
        if (!s.us_index || s.us_engine != engine) return errorJson(engine + " is not built");
        s.us_index->change_expansion_search(static_cast<size_t>(ef));
        query = [&s](const float* q, uint64_t* out) {
            unum::usearch::index_dense_t::vector_key_t keys[TOP_K];
            auto res = s.us_index->search(q, TOP_K);
            const size_t n = res.dump_to(keys);
            for (size_t j = 0; j < n && j < static_cast<size_t>(TOP_K); j++) out[j] = keys[j];
        };
    }
#endif
#ifdef EVDB_BENCH_SQLITEVEC
    else if (engine == "sqlite-vec") {
        if (!s.sq_select) return errorJson("sqlite-vec is not built");
        param = "scan";
        query = [&s](const float* q, uint64_t* out) {
            sqlite3_bind_blob(s.sq_select, 1, q, static_cast<int>(DIM * sizeof(float)), SQLITE_STATIC);
            size_t j = 0;
            while (sqlite3_step(s.sq_select) == SQLITE_ROW) {
                if (j < static_cast<size_t>(TOP_K))
                    out[j++] = static_cast<uint64_t>(sqlite3_column_int64(s.sq_select, 0) - 1);
            }
            sqlite3_reset(s.sq_select);
        };
    }
#endif
#ifdef EVDB_BENCH_ZVEC
    else if (engine == "zvec") {
        if (!s.zv_collection) return errorJson("zvec is not built");
        zvec_vector_query_t* vq = zvec_vector_query_create();
        zvec_vector_query_set_field_name(vq, "embedding");
        zvec_vector_query_set_topk(vq, TOP_K);
        zvec_vector_query_set_filter(vq, "");
        zvec_vector_query_set_include_vector(vq, false);
        zvec_vector_query_set_hnsw_params(vq, zvec_query_params_hnsw_create(ef, 0.0f, false, false));
        query = [&s, vq](const float* q, uint64_t* out) {
            zvec_vector_query_set_query_vector(vq, q, DIM * sizeof(float));
            zvec_doc_t** results = nullptr;
            size_t count = 0;
            if (zvec_collection_query(s.zv_collection, vq, &results, &count) != ZVEC_OK) return;
            for (size_t j = 0; j < count && j < static_cast<size_t>(TOP_K); j++) {
                const char* pk = zvec_doc_get_pk_pointer(results[j]);
                if (pk) out[j] = std::strtoull(pk, nullptr, 10);
            }
            if (results) zvec_docs_free(results, count);
        };
        cleanup = [vq] { zvec_vector_query_destroy(vq); };
    }
#endif
    else {
        return errorJson("unknown engine " + engine);
    }

    {
        uint64_t scratch[TOP_K];
        const size_t warm = std::min<size_t>(s.nq, 20);
        for (size_t q = 0; q < warm; q++) query(&s.queries[q * DIM], scratch);
        for (int r = 0; r < repeats; r++) {
            for (size_t q = 0; q < s.nq; q++) {
                uint64_t* out = (r == 0) ? &found[q * TOP_K] : scratch;
                auto t0 = Clock::now();
                query(&s.queries[q * DIM], out);
                samples.push_back(elapsedMs(t0));
            }
        }
        if (cleanup) cleanup();
    }

    size_t hits = 0, possible = 0;
    for (size_t q = 0; q < s.nq; q++) {
        for (int j = 0; j < TOP_K; j++) {
            const uint32_t want = s.truth[q * TOP_K + j];
            if (want == UINT32_MAX) continue;
            possible++;
            for (int i = 0; i < TOP_K; i++) {
                if (found[q * TOP_K + i] == want) { hits++; break; }
            }
        }
    }

    LatencyStats st = summarize(samples);
    std::ostringstream o;
    o << "{\"ok\":true,\"engine\":\"" << engine << (int8 ? "-int8" : "") << "\",\"param\":\""
      << param << "\",\"ef\":" << ef << ",\"recall\":"
      << (possible ? static_cast<double>(hits) / static_cast<double>(possible) : 0.0) << ",";
    appendLatency(o, st);
    o << ",\"samples\":" << samples.size() << "}";
    return o.str();
}

} // namespace devbench
} // namespace edgevdb
