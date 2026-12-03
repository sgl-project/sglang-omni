#!/usr/bin/env bash
# Builds helper/Vendor/lib/libvoxtaec.a, which the Swift helper links for
# echo cancellation (Package.swift, CWebRTCAEC): WebRTC's audio processing
# module as freedesktop releases it on its own (webrtc-audio-processing,
# BSD-3-Clause, with Abseil, Apache-2.0: NOTICE), and our C wrapper for it
# (helper/WebRTC/voxt_aec.cpp). Static, arm64, macOS 15, release.
#
#   scripts/build-webrtc-apm.sh          # once; again only when the inputs change
#
# The source is pinned by version and sha256, Abseil by the release's wrap
# file. Meson and ninja come from PyPI through uv, pinned. The library is
# not in git: build-helper.sh and CI run this first, and it does nothing
# when helper/Vendor/stamp matches this script and the C wrapper.
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "the helper's echo canceller builds on a Mac with Apple silicon (arm64), as the helper" >&2
  exit 1
fi
VERSION=2.1
SHA256=ae9302824b2038d394f10213cab05312c564a038434269f11dbf68f511f9f9fe
URL="https://freedesktop.org/software/pulseaudio/webrtc-audio-processing/webrtc-audio-processing-$VERSION.tar.xz"
MESON=1.12.1
NINJA=1.13.0

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR="$ROOT/helper/Vendor"
SHIM="$ROOT/helper/WebRTC/voxt_aec.cpp"
HEADER_DIR="$ROOT/helper/Sources/CWebRTCAEC"
stamp="$(cat "$0" "$SHIM" "$HEADER_DIR/voxt_aec.h" | shasum -a 256 | cut -d' ' -f1)"
if [[ -f "$VENDOR/lib/libvoxtaec.a" && "$(cat "$VENDOR/stamp" 2>/dev/null)" == "$stamp" ]]; then
  exit 0
fi
command -v uv >/dev/null || { echo "build-webrtc-apm.sh needs uv (https://docs.astral.sh/uv/)" >&2; exit 1; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
echo "webrtc-audio-processing $VERSION: fetching" >&2
curl -fsSL --retry 3 -o "$work/src.tar.xz" "$URL"
echo "$SHA256  $work/src.tar.xz" | shasum -a 256 -c - >/dev/null
tar -xf "$work/src.tar.xz" -C "$work"
src="$work/webrtc-audio-processing-$VERSION"

export MACOSX_DEPLOYMENT_TARGET=15.0
meson() { uv run -q --no-project --with "meson==$MESON" --with "ninja==$NINJA" -- meson "$@"; }
# forcefallback: Abseil from the release's wrap, never one installed on this Mac.
echo "webrtc-audio-processing $VERSION: building" >&2
PKG_CONFIG_LIBDIR=/nonexistent meson setup "$work/build" "$src" --buildtype=release --default-library=static \
  -Db_ndebug=true --wrap-mode=forcefallback >"$work/setup.log" 2>&1 || { cat "$work/setup.log" >&2; exit 1; }
meson compile -C "$work/build" webrtc-audio-processing-2 >"$work/compile.log" 2>&1 || { tail -40 "$work/compile.log" >&2; exit 1; }

absl=("$src"/subprojects/abseil-cpp-*/)
c++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -DNDEBUG -DWEBRTC_POSIX -DWEBRTC_MAC \
  -I"$HEADER_DIR" -I"$src" -I"$src/webrtc" -I"${absl[0]}" \
  -c "$SHIM" -o "$work/voxt_aec.o"
# One archive: our C wrapper, the module and the parts of Abseil it uses;
# the old one is replaced only once the new one is complete.
mkdir -p "$work/vendor/lib"
find "$work/build" -name '*.a' -print0 | xargs -0 libtool -static -no_warning_for_no_symbols -o "$work/vendor/lib/libvoxtaec.a" "$work/voxt_aec.o"
echo "$stamp" >"$work/vendor/stamp"
rm -rf "$VENDOR"
mv "$work/vendor" "$VENDOR"
echo "built $VENDOR/lib/libvoxtaec.a ($(du -h "$VENDOR/lib/libvoxtaec.a" | cut -f1))" >&2
