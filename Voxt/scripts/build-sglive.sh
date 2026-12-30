#!/usr/bin/env bash
# Builds the SGLive gateway (examples/sglive/gateway) with a Python of its own
# on a Mac and stages it where mygo ships it: resources/darwin-arm64/sglive/
# becomes Voxt.app/Contents/Resources/sglive/. Voxt runs
# sglive/bin/python3.12 -I -B -m gateway --supervised … (docs/sglive.md).
#
#   scripts/build-sglive.sh             # build and stage it for the app
#   scripts/build-sglive.sh --out DIR   # stage it in DIR instead
#
# Python is a pinned python-build-standalone, the packages are the wheels of
# scripts/sglive/requirements.txt; both are checked against their SHA-256,
# and no package is built or runs code while it is installed. The microphone
# program of --native-client is compiled here with swiftc. The gateway is
# the repository's, or the copy that scripts/mac.sh syncs beside the project
# (.sglive-gateway). mygo build signs the code with the app.
set -euo pipefail

PYTHON_RELEASE=20261215
PYTHON_FILE="cpython-3.12.16+$PYTHON_RELEASE-aarch64-apple-darwin-install_only_stripped.tar.gz"
PYTHON_SHA256=608715a9847420a9928bdf8d2fb8138b85fdd688880a5f957c25513160597255

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != arm64 ]]; then
  echo "the SGLive runtime builds on an Apple silicon Mac: scripts/mac.sh scripts/build-sglive.sh" >&2
  exit 1
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/resources/darwin-arm64/sglive"
while (($#)); do
  case "$1" in
    --out) OUT="${2:?--out needs a directory}"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 1 ;;
  esac
done
GATEWAY="$ROOT/../examples/sglive/gateway"
[[ -d "$GATEWAY" ]] || GATEWAY="$ROOT/.sglive-gateway"
[[ -f "$GATEWAY/supervised.py" ]] || { echo "no examples/sglive/gateway sources" >&2; exit 1; }

mkdir -p "$ROOT/build"
WORK="$(mktemp -d "$ROOT/build/sglive.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
curl -fsSL --retry 3 -o "$WORK/python.tar.gz" \
  "https://github.com/astral-sh/python-build-standalone/releases/download/$PYTHON_RELEASE/${PYTHON_FILE/+/%2B}"
echo "$PYTHON_SHA256  $WORK/python.tar.gz" | shasum -a 256 -c - >/dev/null
tar -xzf "$WORK/python.tar.gz" -C "$WORK"
stage="$WORK/python"
library="$stage/lib/python3.12"
packages="$library/site-packages"
PIP_CONFIG_FILE=/dev/null "$stage/bin/python3.12" -I -m pip install --isolated --quiet --disable-pip-version-check \
  --no-cache-dir --no-compile --no-deps --require-hashes --only-binary :all: \
  --index-url https://pypi.org/simple -r "$ROOT/scripts/sglive/requirements.txt"

# What the gateway never loads with --desktop or --client-screen; scripts/sglive/check.sh shows that it starts without.
# playwright/driver is a Node.js of 150 MB that starts a browser: the gateway needs only the package's error classes.
mv "$stage/bin/python3.12" "$WORK/python3.12"
rm -rf "$stage/bin" "$stage/include" "$stage/share" "$packages/playwright/driver" "$packages"/pip "$packages"/pip-*
find "$stage/lib" -mindepth 1 -maxdepth 1 ! -name python3.12 -exec rm -rf {} +
(cd "$library" && rm -rf config-3.12-darwin ensurepip idlelib lib2to3 pydoc_data sqlite3 curses tkinter turtledemo turtle.py venv)
for module in _curses _curses_panel _sqlite3 _tkinter _xxtestfuzz readline; do
  rm "$library/lib-dynload/$module.cpython-312-darwin.so"
done
mkdir "$stage/bin"
mv "$WORK/python3.12" "$stage/bin/"

# mygo leaves out names that begin with a dot, and Pillow keeps its libraries in one.
mv "$packages/PIL/.dylibs" "$packages/PIL/dylibs"
for module in "$packages"/PIL/*.so; do
  changes=()
  while read -r name; do
    changes+=(-change "$name" "${name/.dylibs/dylibs}")
  done < <(otool -L "$module" | sed -n 's|^[[:space:]]*\(@loader_path/\.dylibs/[^ ]*\) .*|\1|p')
  if ((${#changes[@]})); then
    install_name_tool "${changes[@]}" "$module" 2>/dev/null
    codesign --force --sign - "$module" 2>/dev/null
  fi
done

# PyObjC's and Playwright's modules also have an Intel half, which is not signed.
while IFS= read -r -d '' module; do
  if [[ "$(lipo -archs "$module")" != arm64 ]]; then
    lipo "$module" -thin arm64 -output "$WORK/arm64"
    cat "$WORK/arm64" >"$module"
    codesign --verify "$module" 2>/dev/null || codesign --force --sign - "$module" 2>/dev/null
  fi
done < <(find "$stage" -type f \( -name '*.so' -o -name '*.dylib' \) -print0)

# Tests and model conversion, which SGLive does not use. They have hidden files and names too long for an installer.
find "$packages/numpy" -type d -name tests -prune -exec rm -rf {} +
rm -rf "$packages"/onnxruntime/{tools,transformers,quantization}
# Its licence is not where the check looks for one.
cp "$packages/onnxruntime/LICENSE" "$packages"/onnxruntime-*.dist-info/

cp -R "$GATEWAY" "$packages/gateway"
rm -f "$packages"/gateway/native_mic.*
# On the user's Mac there is no Swift compiler, and this copy is signed with the app (scripts/sglive/microphone.entitlements).
microphone="$packages/gateway/sglive-native-mic"
minimum="$(sed -n 's/^ *"minimumSystemVersion": *"\([^"]*\)".*/\1/p' "$ROOT/mygo.json")"
swiftc -O "$GATEWAY/native_mic.swift" -target "arm64-apple-macosx${minimum:?}" -module-cache-path "$WORK/modules" \
  -framework AVFoundation -o "$microphone" \
  -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$GATEWAY/native_mic.plist"
strip -x "$microphone" 2>/dev/null
codesign --force --sign - --entitlements "$ROOT/scripts/sglive/microphone.entitlements" "$microphone" 2>/dev/null
gaze="$ROOT/../examples/sglive/gaze"
[[ -d "$gaze" ]] || gaze="$ROOT/.sglive-gaze"
"$ROOT/scripts/sglive/build-gaze.sh" "$gaze" "$stage/bin/sglive-gaze" "$minimum"
cp -R "$ROOT/LICENSES/sglive" "$stage/licenses"
find "$stage" \( -name __pycache__ -o -name .empty -o -name .keep -o -name .agents \) -prune -exec rm -rf {} +
# Compiled now, because a file written later would break the app's signature; by hash, because a copy has another time.
"$stage/bin/python3.12" -I -B -m compileall -q -j 0 --invalidation-mode unchecked-hash -s "$stage" "$library"

hidden="$(find "$stage" -mindepth 1 -name '.*')"
[[ -z "$hidden" ]] || { echo "mygo would leave out: $hidden" >&2; exit 1; }
"$ROOT/scripts/sglive/check.sh" "$stage"
rm -rf "$OUT"
mkdir -p "$(dirname "$OUT")"
mv "$stage" "$OUT"
du -sh "$OUT" | sed "s|^|staged |"
