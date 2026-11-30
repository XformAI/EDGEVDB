#!/bin/bash
# Fetch benchmark result files written by the demo app.
#
#   tools/device_bench/pull_results.sh [output-dir]     (default: ./device-results)
set -euo pipefail
out=${1:-device-results}
pkg=ai.edgevdb.demo
src=/sdcard/Android/data/$pkg/files/bench/results

mkdir -p "$out"
if ! adb pull "$src/." "$out/"; then
    # Fallback for devices that block adb from reading another app's folder.
    for f in $(adb shell "run-as $pkg ls $src" | tr -d '\r'); do
        adb shell "run-as $pkg cat $src/$f" > "$out/$f"
    done
fi
ls -l "$out"
