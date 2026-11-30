package ai.edgevdb.demo

import ai.edgevdb.demo.ui.screen.BenchmarkScreen
import ai.edgevdb.demo.ui.screen.HomeScreen
import ai.edgevdb.demo.ui.screen.IngestScreen
import ai.edgevdb.demo.ui.screen.SearchScreen
import ai.edgevdb.demo.ui.theme.EdgeVDBTheme
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.runtime.Composable
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import dagger.hilt.android.AndroidEntryPoint

@AndroidEntryPoint
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // `adb shell am start -n ai.edgevdb.demo/.MainActivity --es autobench <spec>`
        // opens the benchmark screen and starts a run (spec: a dataset name,
        // `name:maxN`, or `synthetic:n`).
        val autoBench = intent?.getStringExtra("autobench")
        setContent {
            EdgeVDBTheme {
                EdgeVDBNavGraph(autoBench)
            }
        }
    }
}

@Composable
private fun EdgeVDBNavGraph(autoBench: String? = null) {
    val navController = rememberNavController()
    val start = if (autoBench.isNullOrBlank()) "home" else "benchmark"

    NavHost(navController = navController, startDestination = start) {
        composable("home") {
            HomeScreen(
                onNavigateToIngest = { navController.navigate("ingest") },
                onNavigateToSearch = { navController.navigate("search") },
                onNavigateToBenchmark = { navController.navigate("benchmark") }
            )
        }
        composable("benchmark") {
            BenchmarkScreen(
                onBack = { if (!navController.popBackStack()) navController.navigate("home") },
                autoStart = autoBench
            )
        }
        composable("ingest") {
            IngestScreen(onBack = { navController.popBackStack() })
        }
        composable("search") {
            SearchScreen(onBack = { navController.popBackStack() })
        }
    }
}
