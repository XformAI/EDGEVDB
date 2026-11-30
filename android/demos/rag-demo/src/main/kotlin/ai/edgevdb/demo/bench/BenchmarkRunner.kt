package ai.edgevdb.demo.bench

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonObjectBuilder
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.double
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.coroutines.coroutineContext

/** A dataset the benchmark can run on. */
sealed class BenchDataset {
    abstract val label: String

    /** Clustered synthetic vectors generated on the device (smoke test only). */
    data class Synthetic(val n: Int) : BenchDataset() {
        override val label = "Synthetic, $n vectors (smoke test)"
    }

    /** `<name>.corpus.f32` + `<name>.queries.f32` found in the bench folder. */
    data class Files(val name: String, val corpus: File, val queries: File) : BenchDataset() {
        val rows: Long get() = corpus.length() / (4L * 384L)
        override val label get() = "$name, $rows vectors"
    }
}

data class BenchConfig(
    val dataset: BenchDataset,
    /** Cap on corpus rows for file datasets; 0 = all. */
    val maxN: Int = 0,
    val maxQueries: Int = 500,
    val repeats: Int = 3,
    val efValues: List<Int> = listOf(16, 32, 64, 128, 256)
)

/** One line of the results table. */
data class BenchRow(
    val engine: String,
    val param: String,
    val recall: Double?,
    val msP50: Double?,
    val msP95: Double?,
    val msMean: Double?,
    val buildSeconds: Double? = null,
    val indexMb: Double? = null
)

/**
 * Runs the native benchmark stage by stage and writes one JSON result file
 * per run, with device, battery and thermal readings alongside the numbers.
 *
 * Datasets are read from `<external files>/bench/` and results are written
 * to `<external files>/bench/results/`; both are reachable with adb.
 */
class BenchmarkRunner(private val context: Context) {

    val benchDir: File
        get() = File(context.getExternalFilesDir(null) ?: context.filesDir, "bench").apply { mkdirs() }

    val resultsDir: File
        get() = File(benchDir, "results").apply { mkdirs() }

    fun availableDatasets(): List<BenchDataset> {
        val files = benchDir.listFiles().orEmpty()
            .filter { it.name.endsWith(".corpus.f32") }
            .mapNotNull { corpus ->
                val name = corpus.name.removeSuffix(".corpus.f32")
                val queries = File(benchDir, "$name.queries.f32")
                if (queries.exists()) BenchDataset.Files(name, corpus, queries) else null
            }
            .sortedBy { it.name }
        return files + listOf(BenchDataset.Synthetic(5_000), BenchDataset.Synthetic(20_000))
    }

    /** Resolves `name`, `name:maxN` or `synthetic:n` (used by the adb auto-run extra). */
    fun parseSpec(spec: String): BenchConfig? {
        val parts = spec.split(":")
        val size = parts.getOrNull(1)?.toIntOrNull() ?: 0
        if (parts[0] == "synthetic") {
            return BenchConfig(BenchDataset.Synthetic(if (size > 0) size else 5_000))
        }
        val dataset = availableDatasets().filterIsInstance<BenchDataset.Files>()
            .firstOrNull { it.name == parts[0] } ?: return null
        return BenchConfig(dataset, maxN = size)
    }

    suspend fun run(
        config: BenchConfig,
        onProgress: (String) -> Unit,
        onRow: (BenchRow) -> Unit
    ): File = withContext(Dispatchers.Default) {
        val json = Json { prettyPrint = true }
        val stages = mutableListOf<JsonElement>()
        val snapshots = mutableListOf<JsonElement>()
        val startedAt = System.currentTimeMillis()

        fun call(label: String, block: () -> String): JsonObject {
            onProgress(label)
            val obj = Json.parseToJsonElement(block()).jsonObject
            if (obj["ok"]?.jsonPrimitive?.boolean != true) {
                error(obj["error"]?.jsonPrimitive?.content ?: "$label failed")
            }
            stages += obj
            return obj
        }

        fun snapshot(label: String) {
            snapshots += buildJsonObject {
                put("at", label)
                put("elapsed_s", (System.currentTimeMillis() - startedAt) / 1000.0)
                putPowerState()
            }
        }

        try {
            NativeBench.nativeSetWorkDir(File(context.cacheDir, "bench-work").apply { mkdirs() }.absolutePath)
            snapshot("start")
            val loaded = when (val d = config.dataset) {
                is BenchDataset.Synthetic -> call("Generating ${d.n} synthetic vectors") {
                    NativeBench.nativeMakeSynthetic(d.n, minOf(config.maxQueries, 200))
                }
                is BenchDataset.Files -> call("Loading ${d.name}") {
                    NativeBench.nativeLoadFiles(d.name, d.corpus.absolutePath, d.queries.absolutePath,
                        config.maxN, config.maxQueries)
                }
            }
            val n = loaded["n"]?.jsonPrimitive?.content ?: "?"

            coroutineContext.ensureActive()
            val exact = call("Exact scan over $n vectors (ground truth)") { NativeBench.nativeExact() }
            onRow(exact.toRow())
            snapshot("after exact")

            for (engine in NativeBench.nativeEngines().split(",").filter { it.isNotBlank() }) {
                coroutineContext.ensureActive()
                val built = call("Building $engine index over $n vectors") { NativeBench.nativeBuild(engine) }
                val buildS = built["build_s"]?.jsonPrimitive?.double
                val indexMb = built["index_rss_mb"]?.jsonPrimitive?.double
                snapshot("after build $engine")

                if (NativeBench.nativeIsScanEngine(engine)) {
                    coroutineContext.ensureActive()
                    val res = call("Searching $engine (exact scan)") {
                        NativeBench.nativeSearch(engine, 0, config.repeats, false)
                    }
                    onRow(res.toRow(buildS, indexMb))
                    NativeBench.nativeDropIndexes()
                    snapshot("after search $engine")
                    continue
                }

                val modes = if (engine == "edgevdb-heur") listOf(false, true) else listOf(false)
                for (int8 in modes) {
                    for (ef in config.efValues) {
                        coroutineContext.ensureActive()
                        val name = if (int8) "$engine-int8" else engine
                        val res = call("Searching $name, ef=$ef") {
                            NativeBench.nativeSearch(engine, ef, config.repeats, int8)
                        }
                        onRow(res.toRow(buildS, indexMb))
                    }
                }
                NativeBench.nativeDropIndexes()
                snapshot("after search $engine")
            }
            snapshot("end")
        } finally {
            NativeBench.nativeRelease()
        }

        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date(startedAt))
        val datasetName = when (val d = config.dataset) {
            is BenchDataset.Synthetic -> "synthetic-${d.n}"
            is BenchDataset.Files -> if (config.maxN > 0) "${d.name}-${config.maxN}" else d.name
        }
        val device = "${Build.MANUFACTURER}-${Build.MODEL}".replace(Regex("[^A-Za-z0-9._-]"), "_")
        val out = File(resultsDir, "${datasetName}_${device}_$stamp.json")
        val document = buildJsonObject {
            put("schema", "edgevdb-device-bench/1")
            put("started_at", SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssZ", Locale.US).format(Date(startedAt)))
            put("duration_s", (System.currentTimeMillis() - startedAt) / 1000.0)
            put("dataset", datasetName)
            put("repeats", config.repeats)
            put("engines_built_in", NativeBench.nativeEngines())
            put("device", deviceInfo())
            put("power_snapshots", JsonArray(snapshots))
            put("stages", JsonArray(stages))
        }
        out.writeText(json.encodeToString(JsonObject.serializer(), document))
        onProgress("Done. Saved ${out.name}")
        out
    }

    private fun JsonObject.toRow(buildS: Double? = null, indexMb: Double? = null) = BenchRow(
        engine = this["engine"]?.jsonPrimitive?.content ?: "?",
        param = this["param"]?.jsonPrimitive?.content ?: "",
        recall = this["recall"]?.jsonPrimitive?.double,
        msP50 = this["ms_p50"]?.jsonPrimitive?.double,
        msP95 = this["ms_p95"]?.jsonPrimitive?.double,
        msMean = this["ms_mean"]?.jsonPrimitive?.double,
        buildSeconds = buildS,
        indexMb = indexMb
    )

    private fun deviceInfo(): JsonObject = buildJsonObject {
        put("manufacturer", Build.MANUFACTURER)
        put("model", Build.MODEL)
        put("device", Build.DEVICE)
        put("hardware", Build.HARDWARE)
        if (Build.VERSION.SDK_INT >= 31) {
            put("soc_manufacturer", Build.SOC_MANUFACTURER)
            put("soc_model", Build.SOC_MODEL)
        }
        put("android_release", Build.VERSION.RELEASE)
        put("sdk_int", Build.VERSION.SDK_INT)
        put("abis", Build.SUPPORTED_ABIS.joinToString(","))
        put("cores", Runtime.getRuntime().availableProcessors())
        put("cpu_max_khz", buildJsonArray {
            for (cpu in 0 until Runtime.getRuntime().availableProcessors()) {
                val khz = runCatching {
                    File("/sys/devices/system/cpu/cpu$cpu/cpufreq/cpuinfo_max_freq").readText().trim().toLong()
                }.getOrNull()
                add(kotlinx.serialization.json.JsonPrimitive(khz))
            }
        })
        val mem = ActivityManager.MemoryInfo()
        (context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(mem)
        put("ram_total_mb", mem.totalMem / (1024 * 1024))
        put("ram_available_mb", mem.availMem / (1024 * 1024))
    }

    /**
     * Battery and thermal readings. These are coarse, device-level values:
     * they show whether a run was throttled or on charge, and give a rough
     * energy figure, but they are not a per-process power measurement.
     */
    private fun JsonObjectBuilder.putPowerState() {
        val battery = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        if (battery != null) {
            val level = battery.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
            val scale = battery.getIntExtra(BatteryManager.EXTRA_SCALE, 100)
            put("battery_pct", if (level >= 0 && scale > 0) level * 100.0 / scale else -1.0)
            put("battery_temp_c", battery.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) / 10.0)
            put("battery_mv", battery.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0))
            put("plugged", battery.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0)
        }
        val bm = context.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
        put("charge_counter_uah", bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER))
        put("current_now_ua", bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW))
        if (Build.VERSION.SDK_INT >= 29) {
            val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
            put("thermal_status", pm.currentThermalStatus)
        }
    }
}
