#!/usr/bin/env bash
# Shared Xcode compilation cache (CAS), prefix mapping, and worktree-local
# DerivedData helper for Voxt iOS scripts.
#
# Invariants:
#   - DerivedData always defaults to <worktree>/Voxt/ios/build/<name>-dd
#     (gitignored via Voxt/ios/.gitignore /build/), so removing a worktree
#     automatically reclaims its DerivedData.
#   - Shared CAS cache defaults to <volume-mount>/.xcode-cas/CompilationCache.noindex
#     when the worktree resides on a non-root volume (keeping multi-GB caches
#     off the boot disk), or falls back to <worktree>/Voxt/ios/build/cas on "/".
#   - Set VOXT_REQUIRE_EXTERNAL_SSD=1 to fail fast if the worktree is on "/".
#   - Xcode 26+ enables CAS and disables index store for headless builds.
#   - Xcode 27+ enables Swift/Clang prefix mapping so sibling worktrees share
#     the same cache keys.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "Source this script instead of executing it directly." >&2
  exit 2
fi

_VOXT_SELF="${BASH_SOURCE[0]:-${(%):-%x}}"
_VOXT_CACHE_SCRIPT_DIR="$(cd "$(dirname "$_VOXT_SELF")" && pwd)"
_VOXT_RESOLVED_IOS_DIR="${VOXT_IOS_DIR:-$(cd "$_VOXT_CACHE_SCRIPT_DIR/.." && pwd)}"
VOXT_IOS_DIR="$_VOXT_RESOLVED_IOS_DIR"
export VOXT_IOS_DIR
if VOXT_WORKTREE_ROOT="$(git -C "$_VOXT_RESOLVED_IOS_DIR" rev-parse --show-toplevel 2>/dev/null)"; then
  :
else
  VOXT_WORKTREE_ROOT="$(cd "$_VOXT_RESOLVED_IOS_DIR/../.." && pwd)"
fi
export VOXT_WORKTREE_ROOT

VOXT_VOLUME_MOUNT="$(python3 - "$VOXT_WORKTREE_ROOT" <<'PY'
import os, sys
p = os.path.realpath(sys.argv[1])
while not os.path.ismount(p):
    parent = os.path.dirname(p)
    if parent == p:
        break
    p = parent
print(p)
PY
)"
export VOXT_VOLUME_MOUNT

if [[ "${VOXT_REQUIRE_EXTERNAL_SSD:-0}" -eq 1 && "$VOXT_VOLUME_MOUNT" == "/" ]]; then
  echo "FAIL: VOXT_REQUIRE_EXTERNAL_SSD=1 but worktree is on the boot volume: $VOXT_WORKTREE_ROOT" >&2
  return 1 2>/dev/null || exit 1
fi

if [[ -z "${VOXT_CAS_PATH:-}" ]]; then
  if [[ "$VOXT_VOLUME_MOUNT" != "/" ]]; then
    VOXT_CAS_PATH="$VOXT_VOLUME_MOUNT/.xcode-cas/CompilationCache.noindex"
  else
    VOXT_CAS_PATH="$_VOXT_RESOLVED_IOS_DIR/build/cas/CompilationCache.noindex"
  fi
fi
export VOXT_CAS_PATH

voxt_default_derived_data() {
  local name="${1:-xcode}"
  echo "$_VOXT_RESOLVED_IOS_DIR/build/${name}-dd"
}

VOXT_XCODE_MAJOR=""
if command -v xcodebuild >/dev/null 2>&1; then
  VOXT_XCODE_MAJOR="$(xcodebuild -version 2>/dev/null | awk '/^Xcode /{if (!done) {split($2, a, "."); print a[1]; done=1}}')"
fi
export VOXT_XCODE_MAJOR

VOXT_XCODE_CACHE_FLAGS=()
if [[ -n "$VOXT_XCODE_MAJOR" && "$VOXT_XCODE_MAJOR" -ge 26 ]]; then
  mkdir -p "$VOXT_CAS_PATH"
  VOXT_XCODE_CACHE_FLAGS+=(
    "COMPILATION_CACHE_ENABLE_CACHING=YES"
    "COMPILATION_CACHE_CAS_PATH=$VOXT_CAS_PATH"
    "COMPILER_INDEX_STORE_ENABLE=NO"
    "INDEX_ENABLE_DATA_STORE=NO"
  )
fi
if [[ -n "$VOXT_XCODE_MAJOR" && "$VOXT_XCODE_MAJOR" -ge 27 ]]; then
  _VOXT_ESCAPED_WT="${VOXT_WORKTREE_ROOT// /\\ }"
  VOXT_XCODE_CACHE_FLAGS+=(
    "SWIFT_ENABLE_PREFIX_MAPPING=YES"
    "SWIFT_ENABLE_PROJECT_PREFIX_MAPPING=YES"
    "CLANG_ENABLE_PREFIX_MAPPING=YES"
    "CLANG_ENABLE_PROJECT_PREFIX_MAPPING=YES"
    "SWIFT_OTHER_PREFIX_MAPPINGS=${_VOXT_ESCAPED_WT}=/^wt"
    "CLANG_OTHER_PREFIX_MAPPINGS=${_VOXT_ESCAPED_WT}=/^wt"
  )
fi

voxt_print_xcode_cache_summary() {
  local dd="${1:-}"
  echo "[xcode-cache] xcode=${VOXT_XCODE_MAJOR:-none} vol=$VOXT_VOLUME_MOUNT dd=${dd:-unset} cas=$VOXT_CAS_PATH"
}
