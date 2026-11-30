package ai.edgevdb.demo

import android.app.Application
import android.util.Log
import dagger.hilt.android.HiltAndroidApp
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import javax.inject.Inject

@HiltAndroidApp
class DemoApplication : Application() {

    // Lazy: building the repository loads the ONNX embedding model from
    // assets. Resolving it eagerly here crashed the whole app at launch when
    // model.onnx is not bundled, which also blocked screens that do not need
    // the model (the benchmark).
    @Inject
    lateinit var repository: dagger.Lazy<ai.edgevdb.demo.data.RagRepository>

    private val applicationScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    override fun onCreate() {
        super.onCreate()
        // Check database stats on startup
        applicationScope.launch {
            try {
                repository.get().initialize()
            } catch (e: Exception) {
                Log.w("DemoApplication", "RAG pipeline unavailable (is model.onnx in assets?)", e)
            }
        }
    }
}
