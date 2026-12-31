#!/usr/bin/env bash
# Builds the SGLive gateway (examples/sglive/gateway) with a Python of its own
# on Windows x64 and stages it where mygo ships it:
# resources/windows-amd64/sglive/ becomes <install dir>/sglive/, and
# sglive/python.exe -I -B -m gateway --supervised … runs it (docs/sglive.md).
# scripts/build-sglive.sh is the one for the Mac.
#
#   scripts/build-sglive-windows.sh             # build and stage it for the installer
#   scripts/build-sglive-windows.sh --out DIR   # stage it in DIR instead
#
# Python is a pinned python-build-standalone, the packages are the wheels of
# scripts/sglive/requirements-windows.txt; both are checked against their
# SHA-256, and no package is built or runs code while it is installed.
set -euo pipefail

PYTHON_RELEASE=20261215
PYTHON_FILE="cpython-3.12.16+$PYTHON_RELEASE-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
PYTHON_SHA256=51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da

if [[ "$(uname -s)" != MINGW* && "$(uname -s)" != MSYS* ]]; then
  echo "the SGLive runtime for Windows builds on Windows, in Git Bash" >&2
  exit 1
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/resources/windows-amd64/sglive"
while (($#)); do
  case "$1" in
    --out) OUT="${2:?--out needs a directory}"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 1 ;;
  esac
done
GATEWAY="$ROOT/../examples/sglive/gateway"
[[ -f "$GATEWAY/supervised.py" ]] || { echo "no examples/sglive/gateway sources" >&2; exit 1; }

mkdir -p "$ROOT/build"
WORK="$(mktemp -d "$ROOT/build/sglive.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
curl -fsSL --retry 3 -o "$WORK/python.tar.gz" \
  "https://github.com/astral-sh/python-build-standalone/releases/download/$PYTHON_RELEASE/${PYTHON_FILE/+/%2B}"
echo "$PYTHON_SHA256 *$WORK/python.tar.gz" | sha256sum -c - >/dev/null
tar -xzf "$WORK/python.tar.gz" -C "$WORK"
rm "$WORK/python.tar.gz"
stage="$WORK/python"
library="$stage/Lib"
packages="$library/site-packages"
PIP_CONFIG_FILE=NUL "$stage/python.exe" -I -m pip install --isolated --quiet --disable-pip-version-check \
  --no-warn-script-location --no-cache-dir --no-compile --no-deps --require-hashes --only-binary :all: \
  --index-url https://pypi.org/simple -r "$(cygpath -m "$ROOT/scripts/sglive/requirements-windows.txt")"

# What the gateway never loads with --desktop or --client-screen; scripts/sglive/check_windows.py shows that it starts
# without. Tcl and Tk stay, because the bar draws with them. playwright/driver is a Node.js that starts a browser.
rm -rf "$stage"/{include,libs,Scripts,pythonw.exe} "$packages/playwright/driver" "$packages"/pip "$packages"/pip-*
rm -rf "$stage"/tcl/tk8.6/demos "$stage"/tcl/*.lib
(cd "$library" && rm -rf curses ensurepip idlelib lib2to3 msilib pydoc_data sqlite3 turtledemo turtle.py venv)
rm -f "$stage"/DLLs/{_msi.pyd,_sqlite3.pyd,sqlite3.dll,_ctypes_test.pyd} "$stage"/DLLs/_test*.pyd

rm -rf "$packages/comtypes/test"

# Tests and model conversion, which SGLive does not use. They have hidden files and names too long for an installer.
find "$packages/numpy" -type d -name tests -prune -exec rm -rf {} +
rm -rf "$packages"/onnxruntime/{tools,transformers,quantization}
# Its licence is not where the check looks for one.
cp "$packages/onnxruntime/LICENSE" "$packages"/onnxruntime-*.dist-info/

cp -R "$GATEWAY" "$packages/gateway"
rm -f "$packages"/gateway/native_mic.*
cp -R "$ROOT/LICENSES/sglive" "$stage/licenses"
cp "$ROOT/LICENSES/sglive-windows/gpl-3.0.txt" "$stage/licenses/"
find "$stage" \( -name __pycache__ -o -name .empty -o -name .keep -o -name .agents \) -prune -exec rm -rf {} +
# By hash, because the installed copy of a source file can have another time.
compile() {
  "$stage/python.exe" -I -B -m compileall -q -j 0 --invalidation-mode unchecked-hash -s "$(cygpath -w "$stage")" "$@"
}
# makensis and Windows take no path of 260 characters, and anthropic has names that come near it. Python looks for
# modules in python312.zip by itself, and there it reads the bytecode only from beside the source.
compile -b "$(cygpath -w "$packages/anthropic")"
(cd "$packages" && "$stage/python.exe" -I -B -m zipfile -c "$(cygpath -w "$stage/python312.zip")" anthropic)
rm -rf "$packages/anthropic"
compile "$(cygpath -w "$library")"
# Its licence lets the user replace the source files, so Python has to notice a changed one.
compile -f --invalidation-mode checked-hash "$(cygpath -w "$packages/pynput")"

hidden="$(find "$stage" -mindepth 1 -name '.*')"
[[ -z "$hidden" ]] || { echo "mygo would leave out: $hidden" >&2; exit 1; }
long="$(cd "$stage" && find . -type f | grep -E '.{130}' || true)"
[[ -z "$long" ]] || { echo "too long for an installation directory of 120 characters: $long" >&2; exit 1; }
# Importing comtypes.client creates this package before the gateway can
# select in-memory interface generation. Include the empty marker up front.
mkdir -p "$packages/comtypes/gen"
: > "$packages/comtypes/gen/__init__.py"
"$stage/python.exe" -I -B "$(cygpath -m "$ROOT/scripts/sglive/check_windows.py")"
rm -rf "$OUT"
mkdir -p "$(dirname "$OUT")"
mv "$stage" "$OUT"
du -sh "$OUT" | sed "s|^|staged |"
