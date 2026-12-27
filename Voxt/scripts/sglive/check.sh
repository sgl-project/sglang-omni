#!/usr/bin/env bash
# Checks that an SGLive runtime works where it is: everything that --desktop
# needs loads, the gateway starts, says so, and ends with its input, without
# and with its own bar, and its microphone program is signed for recording.
# It reads no screen, opens no window and no microphone, and asks for no
# permission: programs in place of the bar and the screen stand in
# (check_bar.py), and the microphone program does not run.
#
#   scripts/sglive/check.sh DIR   # DIR/bin/python3.12
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
python="${1:?the directory of the runtime}/bin/python3.12"
# Only these variables: the release build has secrets in others.
run() { env -i HOME="$HOME" TMPDIR="${TMPDIR:-/tmp}" PATH=/usr/bin:/bin "$python" -I -B "$@"; }

run -c '
from gateway import config
config.settings = config.from_command_line(["--desktop", "--no-status-bar"])
import gateway.desktop.permissions, gateway.server
'
microphone="$1/lib/python3.12/site-packages/gateway/sglive-native-mic"
[[ "$(lipo -archs "$microphone")" == arm64 ]] || { echo "$microphone is not arm64" >&2; exit 1; }
codesign --verify --strict "$microphone"
entitlements="$(codesign -d --entitlements - --xml "$microphone" 2>/dev/null)"
[[ "$entitlements" == *"<key>com.apple.security.device.audio-input</key><true/>"* ]] ||
  { echo "the microphone program has no audio-input entitlement" >&2; exit 1; }
grep -aq "<key>NSMicrophoneUsageDescription</key>" "$microphone" ||
  { echo "the microphone program has no usage description" >&2; exit 1; }

# Voxt/NOTICE says where the licences are. PyObjC's is only in some of its packages.
for package in "$1"/lib/python3.12/site-packages/*.dist-info "$1"/lib/python3.12/site-packages/pyobjc_framework_cocoa-*.dist-info; do
  [[ "$package" == */pyobjc_* && "$package" != */pyobjc_framework_cocoa-* ]] && continue
  [[ -n "$(find "$package" -type f \( -iname '*licen[cs]e*' -o -iname 'copying*' \))" ]] ||
    { echo "$package has no licence" >&2; exit 1; }
done

pipes="$(mktemp -d)"
trap 'rm -rf "$pipes"' EXIT
start_and_end() { # start_and_end PYTHON ARGUMENTS…: with --supervised, a port without a model server, and a token
  local gateway ready status=0 tenths unused=http://127.0.0.1:9/v1
  rm -f "$pipes/input"
  mkfifo "$pipes/input"
  run "$@" --supervised --executor-base-url "$unused" --asr-base-url "$unused" \
    <"$pipes/input" >"$pipes/output" 2>"$pipes/errors" &
  gateway=$!
  exec 3>"$pipes/input"
  printf '{"token": "%s"}\n' "$(openssl rand -hex 16)" >&3
  for ((tenths = 0; tenths < 600; tenths++)); do
    [[ -s "$pipes/output" ]] && break
    kill -0 "$gateway" 2>/dev/null || break
    sleep 0.1
  done
  exec 3>&-
  wait "$gateway" || status=$?
  ready="$(cat "$pipes/output")"
  if ((status)) || [[ ! "$ready" =~ ^\{\"event\":\ \"ready\",\ \"port\":\ [1-9][0-9]*\}$ ]]; then
    cat "$pipes/errors" >&2
    echo "the gateway ($*) did not start and end as it should: exit $status, output: $ready" >&2
    exit 1
  fi
}
start_and_end -m gateway --client-screen
start_and_end "$here/check_bar.py" --desktop --native-client
