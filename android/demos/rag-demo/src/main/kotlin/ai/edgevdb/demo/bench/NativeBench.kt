package ai.edgevdb.demo.bench

/**
 * JNI entry points for the in-app benchmark (libedgevdb_bench.so).
 *
 * Every call returns one JSON object as a string; failures come back as
 * `{"ok":false,"error":"..."}`. The native side holds a single session, so
 * calls must not overlap: [BenchmarkRunner] runs them one after another.
 */
object NativeBench {
    init {
        System.loadLibrary("edgevdb_bench")
    }

    /** Comma-separated engines compiled into this build. */
    external fun nativeEngines(): String

    /** Loads raw float32 files (384 values per row). A max of 0 means all rows. */
    external fun nativeLoadFiles(name: String, corpusPath: String, queriesPath: String,
                                 maxN: Int, maxQ: Int): String

    /** Generates clustered synthetic vectors: a smoke test, not a recall benchmark. */
    external fun nativeMakeSynthetic(n: Int, queries: Int): String

    /** Exact scan: produces the ground truth and the no-index baseline timing. */
    external fun nativeExact(): String

    external fun nativeBuild(engine: String): String

    external fun nativeSearch(engine: String, ef: Int, repeats: Int, int8: Boolean): String

    /** True for engines with no beam width (searched once, not per ef). */
    external fun nativeIsScanEngine(engine: String): Boolean

    /** Writable scratch directory for engines that keep data on disk. */
    external fun nativeSetWorkDir(dir: String)

    external fun nativeDropIndexes()

    external fun nativeRelease()
}
