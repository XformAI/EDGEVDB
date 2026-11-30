// JNI bridge for the in-app benchmark (ai.edgevdb.demo.bench.NativeBench).
// All logic lives in tests/benchmarks/device_bench.hpp; this file only
// converts arguments and guards the single benchmark session.

#include <jni.h>

#include <mutex>
#include <string>

#include "device_bench.hpp"

namespace {

std::mutex g_mutex;
edgevdb::devbench::Session g_session;
std::string g_work_dir = ".";

std::string toString(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* chars = env->GetStringUTFChars(s, nullptr);
    std::string out(chars ? chars : "");
    if (chars) env->ReleaseStringUTFChars(s, chars);
    return out;
}

template <typename Fn>
jstring guarded(JNIEnv* env, Fn&& fn) {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::string json;
    try {
        json = fn();
    } catch (const std::exception& e) {
        json = edgevdb::devbench::errorJson(e.what());
    } catch (...) {
        json = edgevdb::devbench::errorJson("native exception");
    }
    return env->NewStringUTF(json.c_str());
}

} // namespace

extern "C" {

#define BENCH_FN(name) \
    JNIEXPORT JNICALL Java_ai_edgevdb_demo_bench_NativeBench_##name

jstring BENCH_FN(nativeEngines)(JNIEnv* env, jobject) {
    return env->NewStringUTF(edgevdb::devbench::engineList().c_str());
}

jstring BENCH_FN(nativeLoadFiles)(JNIEnv* env, jobject, jstring name, jstring corpus,
                                  jstring queries, jint max_n, jint max_q) {
    const std::string n = toString(env, name), c = toString(env, corpus), q = toString(env, queries);
    return guarded(env, [&] {
        return edgevdb::devbench::loadFiles(g_session, n, c, q, static_cast<size_t>(max_n),
                                            static_cast<size_t>(max_q));
    });
}

jstring BENCH_FN(nativeMakeSynthetic)(JNIEnv* env, jobject, jint n, jint queries) {
    return guarded(env, [&] {
        return edgevdb::devbench::makeSynthetic(g_session, static_cast<size_t>(n),
                                                static_cast<size_t>(queries));
    });
}

jstring BENCH_FN(nativeExact)(JNIEnv* env, jobject) {
    return guarded(env, [&] { return edgevdb::devbench::runExact(g_session); });
}

jstring BENCH_FN(nativeBuild)(JNIEnv* env, jobject, jstring engine) {
    const std::string e = toString(env, engine);
    return guarded(env, [&] { return edgevdb::devbench::build(g_session, e); });
}

jstring BENCH_FN(nativeSearch)(JNIEnv* env, jobject, jstring engine, jint ef, jint repeats,
                               jboolean int8) {
    const std::string e = toString(env, engine);
    return guarded(env, [&] {
        return edgevdb::devbench::search(g_session, e, ef, repeats, int8 == JNI_TRUE);
    });
}

jboolean BENCH_FN(nativeIsScanEngine)(JNIEnv* env, jobject, jstring engine) {
    return edgevdb::devbench::isScanEngine(toString(env, engine)) ? JNI_TRUE : JNI_FALSE;
}

void BENCH_FN(nativeSetWorkDir)(JNIEnv* env, jobject, jstring dir) {
    const std::string d = toString(env, dir);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_work_dir = d;
    g_session.work_dir = d;
}

void BENCH_FN(nativeDropIndexes)(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_session.dropIndexes();
}

void BENCH_FN(nativeRelease)(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_session.dropIndexes();
    g_session.corpus = {};
    g_session.queries = {};
    g_session.truth = {};
    g_session.n = g_session.nq = 0;
}

} // extern "C"
