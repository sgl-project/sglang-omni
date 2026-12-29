#!/bin/bash
set -euo pipefail
source_dir="$1"
program="$2"
minimum="$3"
swiftc -O -target "arm64-apple-macosx$minimum" "$source_dir"/*.swift -o "$program" \
  -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$source_dir/Info.plist"
codesign --force --sign - --entitlements "$(dirname "$0")/camera.entitlements" "$program"
codesign --verify --strict "$program"
