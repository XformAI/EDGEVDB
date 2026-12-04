# EdgeVDB Benchmarks

EdgeVDB is built for phones, so that is where we measure it. On four Android
devices, a flagship and three mid-range chips from two vendors, EdgeVDB is the
fastest engine we tested at high recall.

**Searching 57,638 real sentence embeddings at 0.994 recall@10** (median time
per query, one thread):

| Device | EdgeVDB | hnswlib | zvec | Exact scan | sqlite-vec |
|---|---:|---:|---:|---:|---:|
| Snapdragon 8 Gen 3 | **0.48 ms** | 1.13 ms (2.3x) | 1.01 ms (2.1x) | 2.78 ms | 42.6 ms |
| Snapdragon 695 | **0.61 ms** | 1.15 ms (1.9x) | 1.04 ms (1.7x) | 7.50 ms | 59.5 ms |
| Dimensity 900 | **0.61 ms** | 1.05 ms (1.7x) | 1.06 ms (1.8x) | 7.22 ms | 65.1 ms |
| Dimensity 7020 | **0.72 ms** | 1.35 ms (1.9x) | 1.47 ms (2.0x) | 8.32 ms | 66.2 ms |

hnswlib and zvec are shown at the same recall as EdgeVDB, interpolated between
their two nearest settings; the multiplier is how much longer they take.
Exact scan and sqlite-vec search exhaustively, at recall 1.0.

The rest of this page gives the full numbers, how they were measured, and how
to reproduce them on your own device.

## How we measure

| | |
|---|---|
| **Data** | BEIR FiQA-2018 (57,638 documents) and SciFact (5,183 documents), embedded with all-MiniLM-L6-v2: 384 dimensions, L2-normalised |
| **Queries** | The first 500 queries of each dataset. Queries are never in the index |
| **Ground truth** | Exact top 10 by inner product, computed on the device under test |
| **Metrics** | Recall@10 against the ground truth, and median latency per query |
| **Timing** | Each query timed individually on one thread, after 20 warm-up queries; each query set run three times |
| **Index settings** | All graph indexes: M = 16, ef_construction = 200, inner product, search beam (`ef`) from 16 to 256 |
| **Build** | One benchmark library per device, NDK 25 (Clang 14), `-O3`, arm64 |

Engines compared on the devices:

- **EdgeVDB**, default configuration.
- **hnswlib**, compiled from source with the same compiler and flags.
- **zvec** 0.8.1, from its official Android package, with one query thread and
  one optimise thread to match the other single-threaded engines.
- **sqlite-vec** 0.1.9 on SQLite 3.50.4, an exhaustive scan.
- **Exact scan**, a plain loop over every vector using EdgeVDB's distance
  kernel: the "no index" baseline.

Devices:

| Device | Processor | Cores (max GHz) | RAM | Android |
|---|---|---|---|---|
| OnePlus CPH2691 | Qualcomm SM8650 (Snapdragon 8 Gen 3) | 1×3.3, 5×3.0–3.1, 2×2.3 | 11 GB | 17 |
| Samsung SM-X210 | Qualcomm SM6375 (Snapdragon 695) | 2×2.2, 6×1.8 | 7.4 GB | 16 |
| OnePlus IV2201 | MediaTek MT6877 (Dimensity 900) | 2×2.4, 6×2.0 | 7.5 GB | 13 |
| Motorola moto g54 5G | MediaTek MT6855 (Dimensity 7020) | 2×2.2, 6×2.0 | 11.6 GB | 15 |

## Full results: 57,638 vectors (FiQA)

Each cell is **recall@10 / median milliseconds per query**. Build is the time
to index all 57,638 vectors, from a single run.

### Snapdragon 8 Gen 3

| Engine | ef=16 | ef=32 | ef=64 | ef=128 | ef=256 | Build |
|---|---|---|---|---|---|---:|
| **EdgeVDB** | 0.940 / 0.17 | 0.976 / 0.28 | 0.994 / 0.48 | 0.998 / 0.66 | 0.999 / 1.52 | 70 s |
| hnswlib | 0.899 / 0.26 | 0.958 / 0.43 | 0.989 / 0.72 | 0.996 / 1.27 | 1.000 / 2.23 | 153 s |
| zvec | 0.903 / 0.35 | 0.965 / 0.65 | 0.990 / 0.96 | 0.998 / 1.05 | 1.000 / 1.15 | 52 s |

### Snapdragon 695

| Engine | ef=16 | ef=32 | ef=64 | ef=128 | ef=256 | Build |
|---|---|---|---|---|---|---:|
| **EdgeVDB** | 0.940 / 0.22 | 0.976 / 0.35 | 0.994 / 0.61 | 0.998 / 1.06 | 0.999 / 1.94 | 104 s |
| hnswlib | 0.899 / 0.27 | 0.958 / 0.44 | 0.989 / 0.73 | 0.996 / 1.28 | 1.000 / 2.20 | 110 s |
| zvec | 0.906 / 0.53 | 0.963 / 0.60 | 0.989 / 0.81 | 0.997 / 1.18 | 0.999 / 1.84 | 81 s |

### Dimensity 900

| Engine | ef=16 | ef=32 | ef=64 | ef=128 | ef=256 | Build |
|---|---|---|---|---|---|---:|
| **EdgeVDB** | 0.940 / 0.22 | 0.976 / 0.34 | 0.994 / 0.61 | 0.998 / 1.05 | 0.999 / 2.19 | 105 s |
| hnswlib | 0.899 / 0.26 | 0.958 / 0.40 | 0.989 / 0.67 | 0.996 / 1.17 | 1.000 / 2.01 | 108 s |
| zvec | 0.905 / 0.49 | 0.964 / 0.63 | 0.990 / 0.87 | 0.998 / 1.21 | 0.999 / 1.87 | 77 s |

### Dimensity 7020

| Engine | ef=16 | ef=32 | ef=64 | ef=128 | ef=256 | Build |
|---|---|---|---|---|---|---:|
| **EdgeVDB** | 0.940 / 0.24 | 0.976 / 0.41 | 0.994 / 0.72 | 0.998 / 1.17 | 0.999 / 2.24 | 117 s |
| hnswlib | 0.899 / 0.31 | 0.958 / 0.50 | 0.989 / 0.84 | 0.996 / 1.52 | 1.000 / 2.53 | 119 s |
| zvec | 0.907 / 0.96 | 0.965 / 1.04 | 0.989 / 1.30 | 0.998 / 1.58 | 0.999 / 2.26 | 86 s |

What the tables show:

- **EdgeVDB reaches a given recall with a narrower beam.** At `ef=16` it is
  already at 0.940, where the others are near 0.90. That is what makes it
  faster at equal recall.
- **The result is the same on all four devices**, and EdgeVDB's recall is
  identical on each to four decimal places: the index it builds does not
  depend on the platform.
- **EdgeVDB's lead holds up to about 0.998 recall.** At the widest beam
  (`ef=256`, recall above 0.999) zvec is level with EdgeVDB on the Dimensity
  7020 and slightly faster on the other three devices, and zvec builds its
  index somewhat faster.
- **Build time varies between runs on a phone** (EdgeVDB took 96 s and 70 s in
  two runs on the Snapdragon 8 Gen 3). Query latency and recall were stable.

Part of EdgeVDB's margin over hnswlib on these devices comes from its
hand-written NEON distance kernel; hnswlib's hand-written kernels are x86-only.
The laptop comparison below, where both are tuned, shows the two level.

## Small collections: 5,183 vectors (SciFact)

Each cell is **recall@10 / median milliseconds per query**.

| Engine | Snapdragon 8 Gen 3 | Snapdragon 695 | Dimensity 900 | Dimensity 7020 |
|---|---|---|---|---|
| Exact scan | 1.000 / 0.16 | 1.000 / 0.63 | 1.000 / 0.69 | 1.000 / 0.81 |
| **EdgeVDB**, ef=64 | 0.996 / 0.08 | 0.996 / 0.39 | 0.996 / 0.37 | 0.996 / 0.48 |
| hnswlib, ef=64 | 0.995 / 0.38 | 0.995 / 0.47 | 0.995 / 0.46 | 0.995 / 0.55 |
| zvec, ef=64 | 0.994 / 0.99 | 0.994 / 0.61 | 0.994 / 1.65 | 0.995 / 1.07 |
| sqlite-vec | 1.000 / 3.93 | 1.000 / 5.78 | 1.000 / 6.30 | 1.000 / 6.10 |

At a few thousand vectors an exhaustive scan is a real alternative to an
index. EdgeVDB is the only engine here that beats the scan on every device.
Its advantage over a scan grows with collection size: about 2 times at 5,183
vectors, and 6 to 12 times at 57,638.

## Laptop cross-check

A laptop is not EdgeVDB's target, but it lets us include two engines we did
not run on the devices. Intel Core i5-8265U, GCC 15.2, `-O3`, one thread,
FiQA (57,638 vectors). Each cell is **recall@10 / mean milliseconds per
query**.

| Engine | ef=16 | ef=64 | ef=256 | Build |
|---|---|---|---|---:|
| **EdgeVDB** | 0.940 / 0.12 | 0.994 / 0.35 | 0.999 / 1.11 | 55 s |
| hnswlib | 0.899 / 0.09 | 0.988 / 0.25 | 0.999 / 0.78 | 38 s |
| USearch, float32 | 0.899 / 0.13 | 0.988 / 0.35 | 0.999 / 1.12 | 47 s |
| USearch, int8 | 0.872 / 0.06 | 0.945 / 0.18 | 0.950 / 0.63 | 23 s |
| ObjectBox (Python binding) | 0.900 / 0.15 | 0.989 / 0.39 | 0.999 / 1.43 | 59 s |

Exact scan: 6.83 ms. sqlite-vec: 34.3 ms.

On x86, at equal recall EdgeVDB is level with hnswlib and ahead of USearch
(float32) and ObjectBox at high recall. USearch with int8 storage is the
fastest at every beam width, but without re-ranking its recall stops near
0.95.

Notes on this table: the EdgeVDB row and the other rows come from separate
runs on the same machine; USearch was measured through its official package
in one batched call; ObjectBox was measured through its Python binding, which
adds one call per query. Treat it as a qualitative comparison.

## Library size

As packaged for Android arm64 in the benchmark app (NDK 25):

| Library | Size |
|---|---:|
| EdgeVDB (`libedgevdb_jni.so`) | 324 KB |
| zvec (`libzvec_c_api.so`) | 32.9 MB |

## Experimental: int8 traversal

EdgeVDB has an experimental mode (`hnsw_quantized_search`) that searches the
graph on int8-quantised vectors and re-ranks with float32. On current builds
**float32 search, the default, is faster**: for the same recall the int8 mode
takes 7% to 32% longer on the four devices above. Its int8 distance
kernel is not yet vectorised, and it keeps the float32 vectors for
re-ranking, so it does not save memory either. Use the default until a NEON
int8 kernel and quantised-only storage land.

| FiQA, recall@10 / median ms | float32, ef=32 | int8, ef=16 |
|---|---|---|
| Snapdragon 8 Gen 3 | 0.976 / 0.28 | 0.976 / 0.37 |
| Snapdragon 695 | 0.976 / 0.35 | 0.976 / 0.40 |
| Dimensity 900 | 0.976 / 0.34 | 0.976 / 0.41 |
| Dimensity 7020 | 0.976 / 0.41 | 0.976 / 0.44 |

## What these benchmarks do not cover

- **Energy.** The devices were charging during the runs.
- **Memory on the device.** Measuring each engine fairly needs a separate
  process per engine. On the laptop, EdgeVDB's index for FiQA added about
  103 MB, of which the raw vectors are 88.5 MB.
- **Repeated runs.** Each device was measured once; there are no confidence
  intervals yet.
- **Larger collections.** Nothing above 57,638 vectors has been tested.
- **Retrieval quality of the hybrid ranker, knowledge graph and sync.** These
  results are for the vector index only.
- **USearch and ObjectBox on a phone**, and zvec with its default thread
  settings.

## Reproduce it

### 1. Make the embedding files

```bash
pip install numpy onnxruntime tokenizers huggingface_hub pyarrow
python tools/device_bench/embed_beir.py scifact fiqa      # writes ./bench-data/*.f32
```

### 2. On an Android device

Build the demo app and install it. To include the third-party engines, put
local copies in one folder and point the build at it (nothing is downloaded
at build time):

```
engines/
  hnswlib/        hnswlib checkout
  sqlite/         sqlite3.c, sqlite3.h, sqlite-vec.c, sqlite-vec.h
  zvec-android/   zvec Android SDK (include/, lib/libzvec_c_api.so)
```

```bash
cd android
./gradlew :demos:rag-demo:assembleDebug -Pedgevdb.bench.enginesDir=/path/to/engines
adb install -r demos/rag-demo/build/outputs/apk/debug/rag-demo-debug.apk
adb shell am start -n ai.edgevdb.demo/.MainActivity           # open once

cd ..
tools/device_bench/push_dataset.sh bench-data fiqa
adb shell am start -n ai.edgevdb.demo/.MainActivity --es autobench fiqa
tools/device_bench/pull_results.sh                             # JSON into ./device-results
```

You can also run it by hand from the app's **Benchmark** screen. Each run
writes one JSON file with every measurement plus the device model, core
frequencies, battery temperature and thermal status. The app also has a
built-in synthetic dataset for a quick check that everything works; do not
quote recall from it.

### 3. On desktop or a Raspberry Pi

The same benchmark code runs from the command line:

```bash
cmake --preset desktop-release && cmake --build build/desktop-release --target device_bench
./build/desktop-release/tests/device_bench bench-data/fiqa.corpus.f32 bench-data/fiqa.queries.f32
```

Add `-DEVDB_BENCH_HNSWLIB_DIR=...`, `-DEVDB_BENCH_USEARCH_DIR=...`,
`-DEVDB_BENCH_SQLITE_DIR=...`, `-DEVDB_BENCH_SQLITEVEC_DIR=...` or
`-DEVDB_BENCH_ZVEC_DIR=...` at configure time to include the other engines.

The benchmark core is [`tests/benchmarks/device_bench.hpp`](tests/benchmarks/device_bench.hpp).
