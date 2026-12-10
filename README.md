<div align="center">

# ⬡ EdgeVDB SDK

### On-Device Vector Database for the Edge

**Built by [XformAI](https://www.xformai.in/) — Transforming AI for the Real World**

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.3.0-green.svg)]()
[![PyPI](https://img.shields.io/pypi/v/edgevdb.svg)](https://pypi.org/project/edgevdb/)
[![Android](https://img.shields.io/badge/android-GitHub%20Packages-brightgreen.svg)](https://github.com/XformAI/EDGEVDB/packages)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-orange.svg)]()
[![Platforms](https://img.shields.io/badge/platforms-Android%20%7C%20iOS%20%7C%20Desktop-lightgrey.svg)]()
[![Docs](https://img.shields.io/badge/docs-edgevdb.xformai.in-6366f1.svg)](https://xformai.github.io/EDGEVDB/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.07423-b31b1b.svg)](https://arxiv.org/abs/2612.07423)

[📖 Documentation](https://xformai.github.io/EDGEVDB/) · [📄 Paper](https://arxiv.org/abs/2612.07423) · [🌐 XformAI Website](https://www.xformai.in/) · [🐛 Report Bug](https://github.com/XformAI/EDGEVDB/issues) · [💡 Request Feature](https://github.com/XformAI/EDGEVDB/issues)

</div>

---

> **Embeddable cross-platform vector database with HNSW ANN, hybrid retrieval, knowledge graph, relational object store, and LWW logical-clock sync — all in a single zero-dependency C++ library.**

📄 **Paper:** [EdgeVDB: A 324 KB Vector Database for Sub-Millisecond On-Device RAG](https://arxiv.org/abs/2612.07423) (arXiv:2612.07423). It describes the index, the benchmark method and the results on four Android devices; see [Citation](#citation) to cite it.

### What's new in 0.3.0

- **Fastest on-device search we measured**: on four Android devices EdgeVDB reaches 0.994 recall@10 over 57,638 real embeddings in 0.48–0.72 ms, 1.7–2.3× faster than hnswlib and zvec at the same recall. See [BENCHMARKS.md](BENCHMARKS.md).
- **A better graph by default**: diversity neighbour selection (HNSW Alg. 4) is now the default and is also applied when a neighbour list is trimmed, which keeps long-range links and raises recall at a given beam width (0.940 vs 0.889 recall@10 at `ef=16`). Lists are maintained incrementally at one byte per node, so builds stay fast. Existing index files load unchanged. Set `hnsw_use_heuristic_selection=0` for the previous closest-M behaviour.
- **Benchmark on your own device**: the Android demo app has a Benchmark screen, and the same benchmark runs on desktop (`device_bench`). It can compare against hnswlib, USearch, sqlite-vec and zvec.
- **Demo app starts without the embedding model** bundled.

### What's new in 0.2.0

- **Integrity & durability**: real (enforced) CRC-32 on every store, crash-safe atomic saves (temp file + rename), bounds-validated loaders, automatic HNSW rebuild from the chunk store on index corruption.
- **Concurrency**: per-query visited-list pool — concurrent `query_vector` calls are now genuinely race-free.
- **Correct sync**: logical clocks (not wall time), device-partitioned chunk IDs that survive replication, delete tombstones, idempotent delta application; replicas provably converge (see `tests/test_sync_convergence.cpp`).
- **Ranking options**: `ranker_mode=1/2` (RRF / knowledge-graph-boosted RRF fusion).
- **Experimental search modes** (off by default): `hnsw_adaptive_ef` (re-search with a wider beam on ambiguous queries) and `hnsw_quantized_search` (int8 traversal + exact re-rank). On current builds plain float32 search at a suitable `hnsw_ef_search` is faster than either; see [BENCHMARKS.md](BENCHMARKS.md).
- **Honesty**: the built-in embedder without ONNX Runtime is a deterministic **hash fallback for testing only** — it is not semantic. Check `evdb_embedder_is_semantic()` / `Embedder.is_semantic`; use pre-computed embeddings (`insert_chunk`/`query_vector`) for production search.

## Why EdgeVDB?

- **Fastest on-device search we measured** — 0.994 recall@10 over 57,638 real embeddings in 0.48–0.72 ms on four Android phones and tablets, 1.7–2.3× faster than hnswlib and zvec at the same recall ([benchmarks](BENCHMARKS.md))
- **Tiny footprint** — a 324 KB native library on Android arm64. No bloat.
- **Zero dependencies** — Pure C++17. ONNX Runtime is optional.
- **Truly cross-platform** — One codebase for Android, iOS, Python, Desktop, and IoT
- **Privacy-first** — All data stays on-device. No cloud, no telemetry, no API keys.
- **Built-in RAG stack** — HNSW + hybrid ranking + knowledge graph + token budgeting

## Features

| Feature | Description |
|---|---|
| **HNSW ANN Index** | 384-dim float32 vectors, M=16, ef=200/64, diversity neighbour selection, NEON/SSE2 kernels |
| **Hybrid Retrieval** | Vector ∪ BM25 candidate union → α·cosine + β·page_proximity + γ·keyword (or RRF fusion) |
| **Retrieval Modes** | `hybrid` (default) / `vector`-only / `bm25`-only — BM25 needs no embedding model |
| **BM25 Lexical Index** | In-memory inverted index; 50k chunks build in 0.7 s, query in 0.09 ms |
| **Knowledge Graph** | On-device NER → entity graph → multi-hop expansion |
| **Embedding Pipeline** | Optional — bring your own embeddings or use built-in |
| **Object Store** | Schema-less NoSQL with typed property indexing |
| **Relation Index** | Foreign key edges between objects |
| **Sync** | Convergent LWW replication — logical clocks, tombstones, device-partitioned IDs |
| **Stable C API** | `vectordb.h` — single header, ABI-stable |
| **Platform SDKs** | Android (JNI/Kotlin), iOS (Swift), Python (ctypes) |
| **Zero Dependencies** | ONNX Runtime is optional — core works everywhere |

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                       EdgeVDB SDK                        │
├──────────────┬──────────────┬──────────────┬─────────────┤
│  Python SDK  │  Android SDK │   C API      │  iOS SDK    │
│  (ctypes)    │  (JNI/Kotlin)│  (vectordb.h)│  (Swift)    │
├──────────────┴──────────────┴──────────────┴─────────────┤
│                   C++ Core Library                        │
├──────┬──────┬──────┬──────┬──────┬──────┬──────┬─────────┤
│ HNSW │Chunk │Object│ KG   │Hybrid│ Sync │Token │Embedder │
│Index │Store │Store │Engine│Ranker│Engine│Budget│(opt.)   │
└──────┴──────┴──────┴──────┴──────┴──────┴──────┴─────────┘
```

## Quick Start

### Without ONNX — Pre-computed Embeddings (Recommended)

Use embeddings from **any provider** (OpenAI, Cohere, sentence-transformers, etc.):

#### Python
```python
from edgevdb import EdgeVDB

with EdgeVDB("./data") as db:
    embedding = your_provider.embed("Neural networks classify images")
    chunk_id = db.insert_chunk("Neural networks classify images", embedding,
                               doc_id=1, page_number=0)

    query_emb = your_provider.embed("image classification")
    results = db.query_vector(query_emb, query_text="image classification", top_k=5)
    for r in results:
        print(f"  [{r.score:.3f}] {r.text}")
    results.free()  # Always free native query handle
```

#### Android (Kotlin)
```kotlin
val db = EdgeVDB.open(context, dbPath = context.filesDir.resolve("edgevdb").path)
val embedding: FloatArray = yourProvider.embed("Neural networks classify images")
val chunk = DocumentChunk(text = "Neural networks classify images", docId = "doc-1", page = 0)
val chunkId = db.insertChunk(chunk, embedding)

val results = db.queryVector(embedding, topK = 5, queryText = "image classification")
results.forEach { println("${it.score}: ${it.text}") }
db.close()
```

#### iOS (Swift)
```swift
let docsDir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first!
let storageDir = docsDir.appendingPathComponent("edgevdb").path

let db = try EdgeVDB(storageDir: storageDir)
let embedding: [Float] = yourProvider.embed("Neural networks classify images")
let chunkId = try db.insertChunk(text: "Neural networks classify images",
                                 embedding: embedding, docId: 1, page: 0)

let results = try db.queryVector(embedding: embedding, queryText: "image classification", topK: 5)
defer { results.close() }
for r in results.toArray() {
    print("\(r.score): \(r.text)")
}

try? db.save()
db.close()
```

#### C API
```c
EvdbConfig config;
evdb_default_config(&config);
config.storage_dir = "./data";

EvdbHandle* db = evdb_open(&config);

float embedding[384] = { /* from your provider */ };
uint64_t chunk_id;
evdb_insert_chunk(db, "Hello world", embedding, 1, 0, &chunk_id);

EvdbQueryHandle* q = evdb_query_vector(db, embedding, "hello", 5);
printf("Top: %s (%.3f)\n", evdb_result_text(q, 0), evdb_result_score(q, 0));
evdb_query_free(q);

evdb_close(db);
```

### With Built-in Embedder (real ONNX inference)

The core loads **ONNX Runtime dynamically at startup** — no link-time
dependency, so the zero-dependency guarantee stands. If the ORT shared
library is found (default library search path, or pointed to via the
`EDGEVDB_ORT_LIBRARY` environment variable) and the model loads, `Embedder`
runs real MiniLM inference: WordPiece tokenization → transformer forward
pass → attention-masked mean pooling → L2 normalization. Verified by
`tests/test_onnx_semantic.cpp` (paraphrases beat lexical-overlap distractors,
0.61 vs 0.13 cosine).

> ⚠️ If ONNX Runtime is **not** available, the embedder falls back to a
> deterministic hash embedding — stable, but **not semantic** — and logs a
> loud warning. Check `Embedder.is_semantic` / `evdb_embedder_is_semantic()`.
> Production search without ORT should use pre-computed embeddings via
> `insert_chunk`/`query_vector` (above).

Get the model: fetch `sentence-transformers/all-MiniLM-L6-v2`
(`onnx/model.onnx`) from Hugging Face into `models/` — see
`tools/download_model.py`.

```python
from edgevdb import EdgeVDB, Embedder

with EdgeVDB("./data") as db:
    embedder = Embedder("model.onnx", "vocab.txt")
    db.insert_text(embedder, "Hello world", doc_id=1, page_number=0)
    results = db.query_text(embedder, "hello", top_k=5)
    print(results.context_string)
```

## Installation

### Python (PyPI)

```bash
pip install edgevdb
```

```python
from edgevdb import EdgeVDB
with EdgeVDB("./data") as db:
    print("EdgeVDB ready!")
```

### Android (GitHub Packages)

```kotlin
// settings.gradle.kts — add the repository
repositories {
    maven {
        url = uri("https://maven.pkg.github.com/XformAI/EDGEVDB")
        credentials {
            username = project.findProperty("gpr.user") as String?
            password = project.findProperty("gpr.token") as String?
        }
    }
}

// build.gradle.kts
dependencies {
    implementation("in.xformai:edgevdb-android:0.2.0")
}
```

> Requires a GitHub personal access token with `read:packages` scope. Add `gpr.user` and `gpr.token` to your `~/.gradle/gradle.properties`.

## Developer Quick Start

All commands from the repo root. Windows: use an MSYS2/MinGW or WSL shell.

```bash
# Build + run every test (14 suites)
cmake --preset desktop-debug && cmake --build build/desktop-debug -j
ctest --test-dir build/desktop-debug --output-on-failure

# Release build + benchmarks
cmake --preset desktop-release && cmake --build build/desktop-release -j
./build/desktop-release/tests/bench_query          # latency @10k
./build/desktop-release/tests/bench_scale 50000    # latency/recall/memory up to 50k
./build/desktop-release/tests/bench_scale 50000 ha 256  # with heuristic+adaptive modes, ef=256
./build/desktop-release/tests/device_bench --synthetic 20000   # the benchmark the Android app runs
```

### Pick a retrieval mode (Python)

```python
from edgevdb import EdgeVDB

# BM25 only — zero-model lexical search, works out of the box
with EdgeVDB("./data", retrieval_mode=2) as db:
    db.insert_chunk("the zephyrium alloy datasheet", [0.0]*384, doc_id=1)
    results = db.query_bm25("zephyrium datasheet", top_k=5)   # no embedder needed
    print(results[0].text)

# Semantic only (bring embeddings, or use the ONNX Embedder)
db = EdgeVDB("./data", retrieval_mode=1)

# Hybrid (default): vector ∪ BM25 union, best quality
db = EdgeVDB("./data")  # retrieval_mode=0
```

### Turn features on/off

```python
EdgeVDB("./data",
    retrieval_mode=0,               # 0 hybrid | 1 vector | 2 bm25
    enable_page_index=0,            # skip page-proximity indexing entirely
    enable_knowledge_graph=0,       # skip NER/graph
    ranker_mode=2, rrf_k=60.0,      # 0 linear | 1 RRF | 2 graph-boosted RRF
    hnsw_use_heuristic_selection=1, # diversity neighbour selection (default)
    hnsw_ef_search=64,              # the quality/latency dial: wider = higher recall
    hnsw_adaptive_ef=0,             # experimental: re-search wider on ambiguous queries
    hnsw_quantized_search=0,        # experimental: int8 traversal + exact re-rank
)   # experimental modes are checked at open and switched off if they lose recall
```

### Real ONNX embeddings (C API identical via `EvdbConfig`)

```bash
pip install onnxruntime           # or any ORT distribution
# fetch sentence-transformers/all-MiniLM-L6-v2 onnx/model.onnx into models/
export EDGEVDB_ORT_LIBRARY=/path/to/onnxruntime.{dll,so,dylib}  # if not on default path
```

```python
from edgevdb import EdgeVDB, Embedder
with EdgeVDB("./data") as db:
    e = Embedder("models/model.onnx", "models/vocab.txt")
    assert e.is_semantic          # False = hash fallback (test-only!)
    db.insert_text(e, "Photosynthesis converts sunlight into glucose.", doc_id=1)
    print(db.query_text(e, "how do plants make food", top_k=3)[0].text)
```

### Building from Source

```bash
# Desktop (Linux/macOS/WSL)
cmake --preset desktop-debug
cmake --build build/desktop-debug

# Desktop Release + Benchmarks
cmake --preset desktop-release
cmake --build build/desktop-release

# Android ARM64
export ANDROID_NDK="/path/to/ndk"
cmake --preset android-arm64
cmake --build build/android-arm64

# Run tests
./build/desktop-debug/tests/test_hnsw
./build/desktop-debug/tests/test_e2e_rag
```

See [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md) for full build instructions, integration guides, and publishing workflows.

## Benchmarks

EdgeVDB is measured where it runs: on phones. Searching 57,638 real sentence
embeddings at 0.994 recall@10, median time per query on one thread:

| Device | EdgeVDB | hnswlib | zvec | Exact scan | sqlite-vec |
|---|---:|---:|---:|---:|---:|
| Snapdragon 8 Gen 3 | **0.48 ms** | 1.13 ms | 1.01 ms | 2.78 ms | 42.6 ms |
| Snapdragon 695 | **0.61 ms** | 1.15 ms | 1.04 ms | 7.50 ms | 59.5 ms |
| Dimensity 900 | **0.61 ms** | 1.05 ms | 1.06 ms | 7.22 ms | 65.1 ms |
| Dimensity 7020 | **0.72 ms** | 1.35 ms | 1.47 ms | 8.32 ms | 66.2 ms |

hnswlib and zvec are shown at the same recall as EdgeVDB; exact scan and
sqlite-vec search exhaustively. See [BENCHMARKS.md](BENCHMARKS.md) for the
full results, the method, what is not yet measured, and how to run the same
benchmark on your own device from the demo app.

## Documentation

> **📖 Full interactive documentation: [xformai.github.io/EDGEVDB](https://xformai.github.io/EDGEVDB/)**

- [**Developer Guide**](DEVELOPER_GUIDE.md) — Building, integration, publishing
- [Architecture](docs/architecture.md) — System design and data flow
- [API Reference](docs/api_reference.md) — Complete C API documentation
- [Android Integration](docs/android_integration.md)
- [iOS Integration](docs/ios_integration.md)
- [Python Integration](docs/python_integration.md)

## Paper

**EdgeVDB: A 324 KB Vector Database for Sub-Millisecond On-Device RAG**
Jigyansha Jeevan Rout and Amlan Anurag (XformAI). arXiv:2612.07423, December 2026.

- Abstract: https://arxiv.org/abs/2612.07423
- PDF: https://arxiv.org/pdf/2612.07423
- HTML: https://arxiv.org/html/2612.07423v1

The paper describes version 0.3.0 of this repository (tag [`v0.3.0`](https://github.com/XformAI/EDGEVDB/releases/tag/v0.3.0)). The benchmark it reports is in [`tests/benchmarks/device_bench.hpp`](tests/benchmarks/device_bench.hpp) and the Android demo app, and [BENCHMARKS.md](BENCHMARKS.md) has the same results with steps to reproduce them.

## Citation

If you use EdgeVDB in your research, please cite the paper:

```bibtex
@misc{rout2026edgevdb,
  title         = {{EdgeVDB}: A 324 {KB} Vector Database for Sub-Millisecond On-Device {RAG}},
  author        = {Rout, Jigyansha Jeevan and Anurag, Amlan},
  year          = {2026},
  eprint        = {2612.07423},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DB},
  doi           = {10.48550/arXiv.2612.07423},
  url           = {https://arxiv.org/abs/2612.07423}
}
```

Plain text:

> Jigyansha Jeevan Rout and Amlan Anurag. EdgeVDB: A 324 KB Vector Database for Sub-Millisecond On-Device RAG. arXiv:2612.07423, 2026.

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## Contributing

We welcome contributions! Here's how to get started:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

Please read the [Developer Guide](DEVELOPER_GUIDE.md) for coding conventions and build setup.

## License

Apache License 2.0 — see [LICENSE](LICENSE).

---

<div align="center">

**[XformAI](https://www.xformai.in/)** · Made with ❤️ for edge AI developers

[Website](https://www.xformai.in/) · [Documentation](https://xformai.github.io/EDGEVDB/) · [GitHub](https://github.com/XformAI/EDGEVDB)
