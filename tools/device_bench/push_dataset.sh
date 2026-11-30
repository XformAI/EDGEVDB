#!/bin/bash
# Copy a benchmark dataset to a connected Android device for the demo app.
#
#   tools/device_bench/push_dataset.sh <dir> <name>
#
# Expects <dir>/<name>.corpus.f32 and <dir>/<name>.queries.f32: raw float32,
# 384 values per row, L2-normalised. The app must have been opened once so
# its files folder exists.
set -euo pipefail
dir=${1:?usage: push_dataset.sh <dir> <name>}
name=${2:?usage: push_dataset.sh <dir> <name>}
pkg=ai.edgevdb.demo
dest=/sdcard/Android/data/$pkg/files/bench

for part in corpus queries; do
    file="$dir/$name.$part.f32"
    [ -f "$file" ] || { echo "missing $file" >&2; exit 1; }
done

adb shell "mkdir -p $dest" 2>/dev/null || true
for part in corpus queries; do
    file="$name.$part.f32"
    if ! adb push "$dir/$file" "$dest/$file"; then
        # Newer Android versions block adb from writing into another app's
        # folder; go through a staging copy and the app's own identity
        # (works for debug builds).
        adb push "$dir/$file" "/data/local/tmp/$file"
        adb shell "run-as $pkg sh -c 'mkdir -p $dest && cp /data/local/tmp/$file $dest/$file'"
        adb shell "rm /data/local/tmp/$file"
    fi
done
echo "Pushed $name to $dest. Tap Rescan on the Benchmark screen, or run:"
echo "  adb shell am start -n $pkg/.MainActivity --es autobench $name"
