#!/bin/bash
set -euo pipefail

if (( $# > 1 )); then
    echo 'Usage: ./test-apksim.sh [voxt.apk]' >&2
    exit 2
fi
for tool in android jq; do
    if ! command -v "$tool" >/dev/null; then
        echo "Install $tool and make it available on PATH." >&2
        exit 2
    fi
done

project=$(cd "$(dirname "$0")" && pwd)
if (( $# == 0 )); then
    (cd "$project" && ./gradlew :app:assembleDebug)
    apk="$project/app/build/outputs/apk/debug/app-debug.apk"
elif [[ $1 == /* ]]; then
    apk=$1
else
    apk="$PWD/$1"
fi
if [[ ! -f $apk ]]; then
    echo "APK not found at $apk" >&2
    exit 2
fi

export ANDROID_CLI_APKSIM=1
apksim() {
    android --no-metrics apksim -- "$@"
}

apksim version
mkdir -p "$project/build/reports"
report=$(mktemp -d "$project/build/reports/voxt-apksim-XXXXXXXX")
instance=${report##*/}
instance_path=$(apksim path "$instance")
if [[ -e $instance_path ]]; then
    echo "Refusing to reuse ApkSim instance $instance" >&2
    exit 1
fi
echo "ApkSim report in $report"

finish_test() {
    local result=$?
    trap - EXIT INT TERM
    set +e
    if (( result != 0 )); then
        if [[ -S $instance_path/control.sock ]]; then
            apksim screenshot "$instance" "$report/failure.png" 2>>"$report/control.log"
        fi
        tail -n 12 "$report/runtime.log" >&2
    fi
    if kill -0 "$launcher" 2>/dev/null; then
        apksim ctl "$instance" quit >>"$report/control.log" 2>&1 || result=1
    fi
    wait "$launcher" || result=1
    if [[ -d $instance_path ]]; then
        apksim reset "$instance" || result=1
    fi
    if (( result == 0 )); then
        echo 'Voxt ApkSim tests passed.'
    else
        echo "Voxt ApkSim tests failed. See $report" >&2
    fi
    exit "$result"
}

android --no-metrics apksim -- "$apk" --instance "$instance" --profile phone --headless \
    --audio null --deny-permissions=android.permission.RECORD_AUDIO --timeout 300 >"$report/runtime.log" 2>&1 &
launcher=$!
trap finish_test EXIT
trap 'exit 130' INT TERM

ui_timeout_seconds=12
wait_for_control() {
    local tag=$1 condition=${2:-.enabled} deadline=$((SECONDS + ${3:-ui_timeout_seconds}))
    while kill -0 "$launcher" 2>/dev/null && (( SECONDS < deadline )); do
        # The control socket opens before installation and the main looper finish starting.
        if ! grep -q '^DROIDSIM-RUN resumed ' "$report/runtime.log"; then
            sleep 0.2
            continue
        fi
        if ! apksim ctl "$instance" dump-views >"$report/views.json" 2>>"$report/control.log"; then
            return 1
        fi
        if jq -ec --arg tag "$tag" --arg expected "${4:-}" "
            def matches_text: .text == \$expected;
            .windows[] | select(.focused and .drawsFinished > 0) | .root | recurse(.children[]?)
            | select(.shown and .id == \$tag) | select($condition)
        " "$report/views.json" >"$report/control.json"; then
            return
        fi
    done
    echo "Missing control or unexpected state for $tag ($condition)" >&2
    if [[ -s $report/views.json ]]; then
        jq -r --arg tag "$tag" '.. | objects | select(.id == $tag or .id == "voice.notice") | [.id,.text,.enabled] | @tsv' "$report/views.json" >&2
    fi
    return 1
}

tap() {
    wait_for_control "$1" '.enabled and .clickable'
    local x y
    read -r x y < <(jq -r '.bounds | [(.[0]+.[2])/2, (.[1]+.[3])/2] | map(floor) | @tsv' "$report/control.json")
    apksim input "$instance" tap "$x" "$y" >>"$report/control.log"
}

enter_text() {
    tap "$1"
    apksim input "$instance" key CTRL+A >>"$report/control.log"
    apksim input "$instance" text "$2" >>"$report/control.log"
    wait_for_control "$1" matches_text "$ui_timeout_seconds" "$2"
}

wait_for_control voice.google '.enabled' 90
apksim screenshot "$instance" "$report/voice.png"
tap voice.google
wait_for_control provider.apiKey
tap provider.save
wait_for_control provider.status
tap dialog.cancel
tap voice.custom
wait_for_control provider.endpoint
tap dialog.cancel
echo 'Both API setup paths opened. Saving Gemini without a key was blocked.'

tap voice.feature.translate
enter_text voice.source 'Meet at the library tomorrow.'
wait_for_control voice.translate '.enabled == false'
apksim screenshot "$instance" "$report/translation.png"
tap voice.feature.rewrite
enter_text voice.source 'Please send the agenda.'
enter_text voice.instruction 'Make it shorter'
wait_for_control voice.rewrite '.enabled == false'
apksim screenshot "$instance" "$report/rewrite.png"
tap voice.feature.translate
wait_for_control voice.source matches_text "$ui_timeout_seconds" 'Meet at the library tomorrow.'
tap voice.clear
tap voice.undo
wait_for_control voice.source matches_text "$ui_timeout_seconds" 'Meet at the library tomorrow.'
tap voice.feature.rewrite
wait_for_control voice.source matches_text "$ui_timeout_seconds" 'Please send the agenda.'
wait_for_control voice.instruction matches_text "$ui_timeout_seconds" 'Make it shorter'
tap voice.feature.transcribe
tap tab.history
wait_for_control history.search
jq -e 'all(.. | objects; ((.id // "") | startswith("history.row.")) | not)' "$report/views.json" >/dev/null
echo 'Drafts survived mode switches and undo. No service was used or history created.'

tap tab.settings
wait_for_control settings.languages
apksim screenshot "$instance" "$report/settings.png"
tap settings.languages
tap language.app.zh-Hans
wait_for_control tab.voice 'any(.children[]; .text == "语音")'
tap navigation.back
tap settings.writingStyle
tap writing.translate
tap writing.translate.cleanup
tap navigation.back
tap writing.rewrite
wait_for_control writing.rewrite.prompt
tap navigation.back
tap writing.translate
tap writing.translate.cleanup
tap navigation.back
tap navigation.back
tap settings.dictionary
tap settings.snippets
wait_for_control dictionary.addSnippet
tap navigation.back
tap settings.dictionary
tap dictionary.addTerm
wait_for_control dictionary.sheet.save '.enabled == false'
tap dialog.cancel
tap tab.voice
for model in speech language; do
    tap "voice.pipeline.$model"
    wait_for_control "picker.$model.configure" '.clickable and .enabled'
    tap picker.done
done
echo 'Language switch, settings and both model pickers passed.'
