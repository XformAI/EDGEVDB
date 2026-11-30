package ai.edgevdb.demo.ui.screen

import ai.edgevdb.demo.bench.BenchDataset
import ai.edgevdb.demo.bench.BenchRow
import ai.edgevdb.demo.viewmodel.BenchmarkViewModel
import android.content.Intent
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.selectable
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.hilt.navigation.compose.hiltViewModel
import java.util.Locale

/**
 * Runs the index benchmark on this device and shows recall and latency per
 * engine. [autoStart] (from the `autobench` intent extra) starts a run
 * immediately, so a run can be launched over adb without touching the phone.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun BenchmarkScreen(
    onBack: () -> Unit,
    autoStart: String? = null,
    vm: BenchmarkViewModel = hiltViewModel()
) {
    val state by vm.uiState.collectAsState()
    val context = LocalContext.current
    val view = LocalView.current

    // Keep the screen on while measuring: a sleeping device throttles the CPU.
    DisposableEffect(state.isRunning) {
        view.keepScreenOn = state.isRunning
        onDispose { view.keepScreenOn = false }
    }

    LaunchedEffect(autoStart) {
        if (!autoStart.isNullOrBlank()) vm.startFromSpec(autoStart)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Benchmark") },
                navigationIcon = {
                    IconButton(onClick = onBack) { Icon(Icons.Default.ArrowBack, "Back") }
                }
            )
        }
    ) { padding ->
        LazyColumn(
            modifier = Modifier.fillMaxSize().padding(padding).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            item {
                Text("Dataset", fontWeight = FontWeight.SemiBold)
            }
            items(state.datasets) { dataset ->
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .selectable(
                            selected = dataset == state.selected,
                            enabled = !state.isRunning,
                            onClick = { vm.select(dataset) }
                        ),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    RadioButton(
                        selected = dataset == state.selected,
                        enabled = !state.isRunning,
                        onClick = { vm.select(dataset) }
                    )
                    Text(dataset.label, fontSize = 14.sp)
                }
            }
            item {
                Text(
                    "Real datasets: copy <name>.corpus.f32 and <name>.queries.f32 into\n${state.benchDir}",
                    fontSize = 11.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            if (state.selected is BenchDataset.Files) {
                item {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        for ((label, cap) in listOf("5k" to 5_000, "20k" to 20_000, "All" to 0)) {
                            FilterChip(
                                selected = state.maxN == cap,
                                enabled = !state.isRunning,
                                onClick = { vm.setMaxN(cap) },
                                label = { Text(label) }
                            )
                        }
                    }
                }
            }

            item {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Button(onClick = { vm.start() }, enabled = !state.isRunning && state.selected != null) {
                        Text("Run benchmark")
                    }
                    if (state.isRunning) {
                        OutlinedButton(onClick = { vm.cancel() }) { Text("Cancel") }
                        CircularProgressIndicator(modifier = Modifier.size(24.dp))
                    } else {
                        TextButton(onClick = { vm.refreshDatasets() }) { Text("Rescan") }
                    }
                }
            }

            if (state.progress.isNotBlank()) {
                item { Text(state.progress, fontSize = 13.sp) }
            }
            state.error?.let { message ->
                item { Text(message, color = MaterialTheme.colorScheme.error, fontSize = 13.sp) }
            }

            state.resultFile?.let { file ->
                item {
                    Column {
                        Text("Saved to ${file.absolutePath}", fontSize = 11.sp)
                        TextButton(onClick = {
                            val send = Intent(Intent.ACTION_SEND).apply {
                                type = "text/plain"
                                putExtra(Intent.EXTRA_SUBJECT, file.name)
                                putExtra(Intent.EXTRA_TEXT, file.readText())
                            }
                            context.startActivity(Intent.createChooser(send, "Share results"))
                        }) { Text("Share results (JSON)") }
                    }
                }
            }

            if (state.rows.isNotEmpty()) {
                item { ResultHeader() }
                items(state.rows) { row -> ResultLine(row) }
            }
            item { Spacer(Modifier.height(24.dp)) }
        }
    }
}

@Composable
private fun ResultHeader() {
    Row(modifier = Modifier.fillMaxWidth()) {
        Cell("engine", 0.36f, bold = true)
        Cell("param", 0.16f, bold = true)
        Cell("recall", 0.16f, bold = true)
        Cell("p50 ms", 0.16f, bold = true)
        Cell("p95 ms", 0.16f, bold = true)
    }
}

@Composable
private fun ResultLine(row: BenchRow) {
    Column {
        if (row.buildSeconds != null && (row.param == "ef=16" || row.param == "scan") &&
            !row.engine.endsWith("-int8")) {
            Text(
                "build ${fmt(row.buildSeconds, 1)} s" +
                    (row.indexMb?.let { ", index ${fmt(it, 1)} MB" } ?: ""),
                fontSize = 11.sp,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
        }
        Row(modifier = Modifier.fillMaxWidth()) {
            Cell(row.engine, 0.36f)
            Cell(row.param, 0.16f)
            Cell(row.recall?.let { fmt(it, 3) } ?: "", 0.16f)
            Cell(row.msP50?.let { fmt(it, 3) } ?: "", 0.16f)
            Cell(row.msP95?.let { fmt(it, 3) } ?: "", 0.16f)
        }
    }
}

@Composable
private fun RowScope.Cell(text: String, weight: Float, bold: Boolean = false) {
    Text(
        text = text,
        modifier = Modifier.weight(weight),
        fontSize = 12.sp,
        fontFamily = FontFamily.Monospace,
        fontWeight = if (bold) FontWeight.Bold else FontWeight.Normal,
        maxLines = 1
    )
}

private fun fmt(value: Double, decimals: Int): String =
    String.format(Locale.US, "%.${decimals}f", value)
