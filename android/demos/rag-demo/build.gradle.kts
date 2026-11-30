plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.hilt.android)
    alias(libs.plugins.ksp)
    id("org.jetbrains.kotlin.plugin.serialization") version libs.versions.kotlin.get()
}

val benchEnginesDir: File? =
    (findProperty("edgevdb.bench.enginesDir") as String?)?.let { file(it) }?.takeIf { it.isDirectory }

android {
    namespace  = "ai.edgevdb.demo"
    compileSdk = 35

    defaultConfig {
        applicationId = "ai.edgevdb.demo"
        minSdk        = 26
        targetSdk     = 35
        versionCode   = 1
        versionName   = "1.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        // Benchmark-only native library (libedgevdb_bench.so). Third-party
        // engines are optional: -Pedgevdb.bench.enginesDir=<dir> enables
        // whichever of these sub-folders exist in <dir>:
        //   hnswlib/        hnswlib checkout
        //   sqlite/         sqlite3.c, sqlite3.h, sqlite-vec.c, sqlite-vec.h
        //   usearch/        USearch checkout with its numkong submodule
        //   zvec-android/   zvec Android SDK (include/, lib/libzvec_c_api.so)
        externalNativeBuild {
            cmake {
                cppFlags("-std=c++17")
                arguments("-DANDROID_STL=c++_shared", "-DCMAKE_BUILD_TYPE=Release")
                benchEnginesDir?.let { dir ->
                    fun arg(name: String, sub: String) {
                        val f = File(dir, sub)
                        if (f.exists()) arguments("-D$name=${f.canonicalPath}")
                    }
                    arg("EVDB_BENCH_HNSWLIB_DIR", "hnswlib")
                    arg("EVDB_BENCH_USEARCH_DIR", "usearch")
                    arg("EVDB_BENCH_SQLITE_DIR", "sqlite")
                    arg("EVDB_BENCH_SQLITEVEC_DIR", "sqlite")
                    arg("EVDB_BENCH_ZVEC_DIR", "zvec-android")
                }
            }
        }
    }

    // zvec ships as a prebuilt shared library, which has to be packaged
    // into the APK next to the benchmark library that links it.
    benchEnginesDir?.let { dir ->
        val zvecLib = File(dir, "zvec-android/lib/libzvec_c_api.so")
        if (zvecLib.exists()) {
            val staged = layout.buildDirectory.dir("benchJniLibs").get().asFile
            val abiDir = File(staged, "arm64-v8a").apply { mkdirs() }
            zvecLib.canonicalFile.copyTo(File(abiDir, zvecLib.name), overwrite = true)
            sourceSets["main"].jniLibs.srcDir(staged)
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildFeatures {
        compose = true
    }

    composeOptions {
        kotlinCompilerExtensionVersion = "1.5.12"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation(project(":sdk"))

    // Compose
    val composeBom = platform(libs.compose.bom)
    implementation(composeBom)
    implementation(libs.compose.ui)
    implementation(libs.compose.material3)
    debugImplementation(libs.compose.ui.tooling)

    // Navigation
    implementation(libs.navigation.compose)
    implementation(libs.activity.compose)

    // Lifecycle / ViewModel
    implementation(libs.lifecycle.viewmodel.compose)

    // Hilt
    implementation(libs.hilt.android)
    ksp(libs.hilt.compiler)

    // Hilt + Navigation Compose
    implementation("androidx.hilt:hilt-navigation-compose:1.2.0")

    // Coroutines
    implementation(libs.kotlinx.coroutines.android)

    // ONNX Runtime (required by SDK)
    implementation(libs.onnxruntime.android)

    // Kotlinx Serialization (required by SDK)
    implementation(libs.kotlinx.serialization.json)

    // Testing
    testImplementation(libs.junit)
    testImplementation(libs.coroutines.test)
    testImplementation(libs.mockk)
}
