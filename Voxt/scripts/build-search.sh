#!/usr/bin/env bash
# Build the AppKit companion next to the speech helper.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$ROOT/resources/darwin-arm64/helper}"
mkdir -p "$out"
xcrun swiftc -swift-version 5 -parse-as-library -O -target arm64-apple-macos15 \
  "$ROOT"/search-panel/*.swift -o "$out/voxt-search"
codesign --force --sign "${VOXTNEW_SIGN_IDENTITY:--}" --options runtime "$out/voxt-search"
