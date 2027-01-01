#!/usr/bin/env bash
# Checks a build of VoxtNew (docs/release.md): its signatures, the
# entitlements of the app and of the helper, the model runtimes inside
# (every Mach-O file and framework signed, the Omni server and the SGLive
# gateway starting from the bundle, no voxtnew-llm left) and, for a signed build, the hardened runtime
# and the timestamps of all its code; for a notarized Developer ID build
# also Gatekeeper's verdict, the stapled tickets and the update files.
# scripts/release.sh runs it after `go tool mygo build`.
#
#   scripts/release-verify.sh build/darwin-arm64 developer-id  # signed, notarized
#   scripts/release-verify.sh build/darwin-arm64 signed        # signed, not notarized yet
#   scripts/release-verify.sh build/darwin-arm64 ad-hoc
#   scripts/release-verify.sh DIR ad-hoc --no-dmg   # a build with -skip-dmg
#   scripts/release-verify.sh DIR ad-hoc --no-runtimes   # the update tests' builds
#
# EXPECT_TEAM, when set, is the Team ID a signed build must be signed by.
set -euo pipefail

dir="${1:?the build directory, e.g. build/darwin-arm64}"
mode="${2:?developer-id or ad-hoc}"
want_dmg=1 want_runtimes=1
for a in "${@:3}"; do
  case "$a" in
    --no-dmg) want_dmg=0 ;;
    --no-runtimes) want_runtimes=0 ;;
    *) echo "release-verify.sh: unknown argument $a" >&2; exit 2 ;;
  esac
done
case "$mode" in
  developer-id | signed | ad-hoc) ;;
  *) echo "release-verify.sh: the mode is developer-id, signed or ad-hoc, not $mode" >&2; exit 2 ;;
esac
app="$dir/Voxt.app"
res="$app/Contents/Resources"
helper="$app/Contents/Resources/helper/voxtnew-helper"
fails=0

check() { # check "what" command...
  local what="$1"
  shift
  if "$@" >/dev/null 2>&1; then
    echo "ok   $what"
  else
    echo "FAIL $what"
    "$@" 2>&1 | sed 's/^/     /' | tail -20 || true
    fails=$((fails + 1))
  fi
}
# details CODE: what codesign says about CODE's signature.
details() { codesign -dv --verbose=4 "$1" 2>&1; }
# (Read whole before grep -q, which would cut codesign off: pipefail.)
has() { # has CODE PATTERN: codesign's details of CODE match PATTERN
  local d
  d="$(details "$1")"
  grep -qE "$2" <<<"$d"
}
entitled() { # entitled CODE KEY: CODE is signed with the entitlement KEY
  local e
  e="$(codesign -d --entitlements - --xml "$1" 2>/dev/null)"
  grep -q "<key>$2</key><true/>" <<<"$e"
}

[[ -d "$app" ]] || { echo "no $app" >&2; exit 1; }
[[ -f "$helper" ]] || { echo "no $helper" >&2; exit 1; }
version="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$app/Contents/Info.plist")"
echo "VoxtNew $version ($mode) in $dir"

check "the app's signature (deep, strict)" codesign --verify --deep --strict --verbose=2 "$app"
check "the helper's signature (strict)" codesign --verify --strict --verbose=2 "$helper"
check "the helper is dev.hehehai.voxtnew.helper" has "$helper" '^Identifier=dev\.hehehai\.voxtnew\.helper$'
check "the app may use the microphone (audio-input)" entitled "$app" com.apple.security.device.audio-input
check "the helper may use the microphone (audio-input)" entitled "$helper" com.apple.security.device.audio-input
check "the helper is arm64" test "$(lipo -archs "$helper")" = arm64
check "Voice Search is executable" test -x "$res/helper/voxt-search"
check "Voice Search is arm64" test "$(lipo -archs "$res/helper/voxt-search")" = arm64
check "Voice Search signature" codesign --verify --strict "$res/helper/voxt-search"
check "voxtnew-ane is inside, arm64" test "$(lipo -archs "$res/helper/voxtnew-ane")" = arm64
check "voxtnew-ane is dev.hehehai.voxtnew.ane" has "$res/helper/voxtnew-ane" '^Identifier=dev\.hehehai\.voxtnew\.ane$'
dmg="$(compgen -G "$dir/*.dmg" | head -1 || true)"
((want_dmg)) && check "a disk image" test -n "$dmg"

# The code among the resources: the helper, the Omni server, MLX's
# libraries, and the SGLive gateway's Python with its modules (*.so, often
# without the executable bit). mygo signs them one by one
# (codesign --deep does not reach Resources), the frameworks after their
# contents.
code=("$app")
while IFS= read -r -d '' f; do
  if [[ "$(head -c 4 "$f" | xxd -p)" =~ ^(cffaedfe|cafebabe|feedfacf)$ ]]; then
    code+=("$f")
  fi
done < <(find "$res" -type f \( -perm -u+x -o -name '*.dylib' -o -name '*.so' \) -not -path '*.framework/*' -print0)
while IFS= read -r -d '' f; do code+=("$f"); done < <(find "$res" -type d -name '*.framework' -print0)
echo "code inside: ${#code[@]} (app, executables, libraries, frameworks)"
if ((want_runtimes)); then
  server="$res/omni/bin/qwen3_asr_server"
  check "the Omni runtime is inside" test -x "$server" -a -x "$res/omni/bin/silero_vad_server" -a -f "$res/omni/bin/mlx.metallib"
  check "the live speaker runtime is inside" test -x "$res/speaker/voxtnew-speaker"
  check "the meeting voice encoder is inside" test -x "$res/omni/bin/meeting_voice_encoder"
  # Voxt 1.x's other speech models' servers (internal/omni Spec.Binary).
  for s in whisper_server parakeet_server sensevoice_server cohere_transcribe_server nemotron_asr_server moss_transcribe_diarize_server; do
    check "the Omni runtime has $s" test -x "$res/omni/bin/$s"
  done
  check "the Omni server starts from the app (its libraries load)" bash -c "'$server' --model-kind none 2>&1 | grep -q -- '--model-kind must be'"
  check "the pure-CPU runtime is inside" test -x "$res/omni/bin/cpu_asr_server" -a -f "$res/omni/bin/silero_vad_v5.onnx"
  check "the pure-CPU server starts from the app (its libraries load)" bash -c "'$res/omni/bin/cpu_asr_server' --model-kind qwen3_asr --model-directory /dev/null --cache-limit-mb -2 2>&1 | grep -q -- '--cache-limit-mb must'"
  check "the SGLive gateway starts from the app and ends with its input" "$(dirname "$0")/sglive/check.sh" "$res/sglive"
  # Voxt runs no language model of its own any more: a voxtnew-llm left
  # staged by an older checkout (resources/darwin-arm64/llm) must not ship.
  check "no voxtnew-llm inside" test ! -e "$res/llm"
fi
for c in "${code[@]:1}"; do
  check "${c#"$res"/}: signed (strict)" codesign --verify --strict "$c"
done

if [[ "$mode" != ad-hoc ]]; then
  team_app="$(details "$app" | sed -n 's/^TeamIdentifier=//p')"
  for c in "${code[@]}"; do
    name="${c#"$res"/}"
    name="${name##*/Voxt.app}"
    name="${name:-Voxt.app}"
    [[ "$mode" == developer-id ]] && check "$name: Developer ID Application" has "$c" '^Authority=Developer ID Application: '
    check "$name: hardened runtime" has "$c" '^CodeDirectory .*flags=0x[0-9a-f]*\(.*runtime.*\)'
    check "$name: secure timestamp" has "$c" '^Timestamp='
    check "$name: the app's team (${team_app:-none})" test "$(details "$c" | sed -n 's/^TeamIdentifier=//p')" = "$team_app"
  done
  [[ -n "${EXPECT_TEAM:-}" ]] && check "the team is $EXPECT_TEAM" test "$team_app" = "$EXPECT_TEAM"
  # Before notarization Gatekeeper rejects the app ("Unnotarized Developer
  # ID"); this says what it thinks.
  echo "Gatekeeper: $(spctl -a -vv -t exec "$app" 2>&1 | tr '\n' ' ')"
fi
if [[ "$mode" == developer-id ]]; then
  verdict="$(spctl -a -vv -t exec "$app" 2>&1 || true)"
  check "Gatekeeper accepts the app (notarized)" grep -q 'source=Notarized Developer ID' <<<"$verdict"
  check "the app's ticket is stapled" xcrun stapler validate "$app"
  [[ -n "$dmg" ]] && check "the disk image's ticket is stapled" xcrun stapler validate "$dmg"
  [[ -n "$dmg" ]] && check "Gatekeeper accepts the disk image" spctl -a -vv -t open --context context:primary-signature "$dmg"
  # The update files, when the release has a feed (2.0.0 has none).
  if jq -e .updates "$(dirname "$0")/../release/mygo.release.json" >/dev/null; then
    manifest="$dir/update-darwin-arm64.json"
    check "the update archive" bash -c "compgen -G '$dir/*-$version-darwin-arm64.tar.gz'"
    check "the update manifest says $version" bash -c "jq -e --arg v '$version' '.version == \$v and (.signature | length > 0)' '$manifest'"
    # What the app itself will ask for once it is installed (MyGo links
    # both feeds and the key in): a build with another feed or key cannot
    # be given an update later.
    release="$(dirname "$0")/../release/mygo.release.json"
    feed="$(jq -r .updates.url "$release")"
    check "the app reads its updates from $feed" grep -aqF "$feed/update-darwin-arm64.json" "$app/Contents/MacOS/Voxt"
    check "the app has the beta feed" grep -aqF "$feed/beta/update-darwin-arm64.json" "$app/Contents/MacOS/Voxt"
    check "the app checks updates against the release's public key" grep -aqF "$(jq -r .updates.publicKey "$release")" "$app/Contents/MacOS/Voxt"
  else
    check "no update files (the release has no feed)" bash -c "! compgen -G '$dir/update-*.json'"
  fi
elif [[ "$mode" == ad-hoc ]]; then
  check "signed ad hoc" has "$app" '^Signature=adhoc$'
fi
# CFBundleVersion is the version's numbers (MyGo patch 0007), as Apple wants.
build_version="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$app/Contents/Info.plist")"
numbers() { [[ "$1" =~ ^[0-9]+(\.[0-9]+){0,2}$ ]]; }
check "CFBundleVersion $build_version is numbers" numbers "$build_version"

if ((fails > 0)); then
  echo "$fails checks failed" >&2
  exit 1
fi
echo "all checks passed"
