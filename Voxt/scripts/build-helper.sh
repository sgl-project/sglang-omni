#!/usr/bin/env bash
# Builds three binaries from helper and search-panel/ (Swift, release, arm64) on a Mac:
#   voxtnew-helper  capture, hotkeys, text in and out
#   voxtnew-ane     meeting speech on the Neural Engine
#   voxt-search     voice search companion window
# Stages them where mygo ships them: resources/darwin-arm64/helper/ becomes
# Voxt.app/Contents/Resources/helper/ (go tool mygo build, mygo dev).
#
#   scripts/build-helper.sh              # stage all three for the app
#   scripts/build-helper.sh --out DIR    # build into DIR instead: a helper
#                                        # outside the app, for VOXTNEW_HELPER
#   scripts/mac.sh 'scripts/build-helper.sh && go tool mygo build'
#
# SWIFT_BUILD_JOBS limits swift build's jobs (scripts/mac-e2e.sh: 2).
# VOXTNEW_SWIFT_DISABLE_SANDBOX=1 opts into SwiftPM's --disable-sandbox
# when the calling agent already isolates the build.
#
# All three are signed with the hardened runtime, ad hoc unless VOXTNEW_SIGN_IDENTITY
# names an identity (see "Signing during development" in docs/development.md:
# an ad hoc rebuild of the app makes macOS forget its permissions). Only
# voxtnew-helper gets helper/Support/helper.entitlements. mygo build keeps a
# valid signature.
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "voxtnew-helper builds on macOS: scripts/mac.sh scripts/build-helper.sh" >&2
  exit 1
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/resources/darwin-arm64/helper"
if [[ "${1:-}" == "--out" ]]; then
  [[ -n "${2:-}" ]] || { echo "--out needs a directory" >&2; exit 1; }
  OUT="$(mkdir -p "$2" && cd "$2" && pwd)"
fi
IDENTITY="${VOXTNEW_SIGN_IDENTITY:--}"
swift_sandbox_flag="$("$ROOT/scripts/swift-sandbox-flag.sh")"

# The helper reports the app's version (helper.hello): keep them in step.
# Read the plist with grep/sed, not PlistBuddy: the tests run on Linux too.
app_version="$(sed -n 's/^  "version": *"\([^"]*\)".*/\1/p' "$ROOT/mygo.json")"
helper_version="$(grep -a -A1 '<key>CFBundleShortVersionString</key>' "$ROOT/helper/Support/Info.plist" | sed -n 's/.*<string>\(.*\)<\/string>.*/\1/p' | head -1)"
if [[ "$app_version" != "$helper_version" ]]; then
  echo "helper/Support/Info.plist says $helper_version, mygo.json $app_version: make them agree" >&2
  exit 1
fi

cd "$ROOT/helper"
log="$(mktemp)"
trap 'rm -f "$log"' EXIT
# Where the product goes depends on SwiftPM's build system: ask it.
binary="$(swift build -c release --arch arm64 ${swift_sandbox_flag} --show-bin-path)/voxtnew-helper"
ane="$(dirname "$binary")/voxtnew-ane"
# Linked again each time: Support/Info.plist and ane-Info.plist go in at
# link time (Package.swift), and swift build does not see them change.
rm -f "$binary" "$ane"
if ! swift build -c release --arch arm64 ${swift_sandbox_flag} ${SWIFT_BUILD_JOBS:+-j "$SWIFT_BUILD_JOBS"} >"$log" 2>&1; then
  grep -E "error:" "$log" | sort -u | head -40 >&2 || cat "$log" >&2
  echo "swift build failed" >&2
  exit 1
fi
grep -E "warning:" "$log" | sort -u || true
embedded="$(grep -a -A1 '<key>CFBundleShortVersionString</key>' "$binary" | sed -n 's/.*<string>\(.*\)<\/string>.*/\1/p' | head -1)"
if [[ "$embedded" != "$helper_version" ]]; then
  echo "the helper was linked with version ${embedded:-none}, not $helper_version" >&2
  exit 1
fi
mkdir -p "$OUT"
cp -f "$binary" "$OUT/voxtnew-helper"
codesign --force --sign "$IDENTITY" --entitlements Support/helper.entitlements --options runtime "$OUT/voxtnew-helper"
echo "built $OUT/voxtnew-helper ($helper_version, signed ${IDENTITY/#-/ad hoc})"
# voxtnew-ane needs no entitlement. macOS keeps its Neural Engine compilations
# per signed binary: a new build compiles the models again on first use.
cp -f "$ane" "$OUT/voxtnew-ane"
codesign --force --sign "$IDENTITY" --options runtime "$OUT/voxtnew-ane"
echo "built $OUT/voxtnew-ane (signed ${IDENTITY/#-/ad hoc})"
"$ROOT/scripts/build-search.sh" "$OUT"
