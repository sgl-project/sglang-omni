#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [[ "$(go env GOOS)" != "windows" ]]; then
  echo "The Windows NSIS installer must be built on Windows." >&2
  exit 1
fi

mkdir -p resources/windows-amd64
if [[ ! -f resources/windows-amd64/sglive/python.exe && "${VOXT_SKIP_SGLIVE:-0}" != 1 ]]; then
  bash scripts/build-sglive-windows.sh
fi
# The helper reports the app's version (helper.hello), as the Mac helper's
# Info.plist does: stamp it from mygo.json, which the release workflow sets.
app_version="$(sed -n 's/^ *"version": *"\([^"]*\)".*/\1/p' mygo.json | head -1)"
if [[ -z "$app_version" ]]; then
  echo "mygo.json has no version" >&2
  exit 1
fi
CGO_ENABLED=0 go build -trimpath -ldflags="-s -w -H=windowsgui -X main.stampedVersion=$app_version" -o resources/windows-amd64/voxtnew-helper.exe ./helper-windows
CGO_ENABLED=0 go tool mygo build -platform windows/amd64 "$@"
