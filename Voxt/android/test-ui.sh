#!/bin/sh
set -eu

cd "$(dirname "$0")"
if [ "$#" -gt 1 ]; then
    echo 'Usage: ./test-ui.sh [device-serial]' >&2
    exit 2
elif [ "$#" -eq 1 ]; then
    serial=$1
else
    serial=$(adb -e get-serialno)
fi

run_on_device() {
    adb -s "$serial" "$@"
}

printf 'Testing Voxt on %s\n' "$serial"
./gradlew :app:assembleDebug :app:assembleDebugAndroidTest
run_on_device install -r app/build/outputs/apk/debug/app-debug.apk
run_on_device install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
result=$(run_on_device shell am instrument -w org.sglang.voxt.compact.test/androidx.test.runner.AndroidJUnitRunner)
printf '%s\n' "$result"
# The instrumentation process can exit successfully even when a JUnit assertion fails.
printf '%s\n' "$result" | grep -Eq '^OK \([1-9][0-9]* tests?\)'
