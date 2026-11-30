package ai.edgevdb.demo.viewmodel

import ai.edgevdb.demo.bench.BenchConfig
import ai.edgevdb.demo.bench.BenchDataset
import ai.edgevdb.demo.bench.BenchRow
import ai.edgevdb.demo.bench.BenchmarkRunner
import android.content.Context
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import dagger.hilt.android.lifecycle.HiltViewModel
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File
import javax.inject.Inject

data class BenchmarkUiState(
    val datasets: List<BenchDataset> = emptyList(),
    val selected: BenchDataset? = null,
    /** Row cap for file datasets; 0 = all rows. */
    val maxN: Int = 0,
    val benchDir: String = "",
    val isRunning: Boolean = false,
    val progress: String = "",
    val rows: List<BenchRow> = emptyList(),
    val resultFile: File? = null,
    val error: String? = null
)

@HiltViewModel
class BenchmarkViewModel @Inject constructor(
    @ApplicationContext context: Context
) : ViewModel() {

    private val runner = BenchmarkRunner(context)
    private val _uiState = MutableStateFlow(BenchmarkUiState())
    val uiState: StateFlow<BenchmarkUiState> = _uiState.asStateFlow()
    private var job: Job? = null

    init {
        refreshDatasets()
    }

    fun refreshDatasets() {
        val datasets = runner.availableDatasets()
        _uiState.update {
            it.copy(
                datasets = datasets,
                selected = it.selected?.takeIf { s -> s in datasets } ?: datasets.firstOrNull(),
                benchDir = runner.benchDir.absolutePath
            )
        }
    }

    fun select(dataset: BenchDataset) = _uiState.update { it.copy(selected = dataset) }

    fun setMaxN(maxN: Int) = _uiState.update { it.copy(maxN = maxN) }

    fun start() {
        val state = _uiState.value
        val dataset = state.selected ?: return
        start(BenchConfig(dataset, maxN = state.maxN))
    }

    /** Starts a run described by `name`, `name:maxN` or `synthetic:n`. */
    fun startFromSpec(spec: String) {
        val config = runner.parseSpec(spec)
        if (config == null) {
            _uiState.update { it.copy(error = "No dataset named '$spec' in ${runner.benchDir}") }
            return
        }
        _uiState.update { it.copy(selected = config.dataset, maxN = config.maxN) }
        start(config)
    }

    private fun start(config: BenchConfig) {
        if (_uiState.value.isRunning) return
        _uiState.update {
            it.copy(isRunning = true, rows = emptyList(), resultFile = null, error = null, progress = "Starting")
        }
        job = viewModelScope.launch {
            try {
                val file = runner.run(
                    config,
                    onProgress = { msg -> _uiState.update { it.copy(progress = msg) } },
                    onRow = { row -> _uiState.update { it.copy(rows = it.rows + row) } }
                )
                _uiState.update { it.copy(isRunning = false, resultFile = file) }
            } catch (e: CancellationException) {
                _uiState.update { it.copy(isRunning = false, progress = "Cancelled") }
                throw e
            } catch (e: Throwable) {
                _uiState.update { it.copy(isRunning = false, error = e.message ?: e.toString()) }
            }
        }
    }

    /** Stops after the stage currently running in native code finishes. */
    fun cancel() {
        job?.cancel()
    }
}
