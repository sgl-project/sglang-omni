#!/usr/bin/env bash
# Mandatory 2-tier verification & evaluation gate for Voxt iOS.
#
# Runs EVERY unit, regression, Python harness test, Apple Speech DSP E2E,
# live remote ASR eval, Swift VoxtKit (--no-parallel), headless iOS Simulator
# build + compiled bundle audit, and optional Release iphoneos compile before
# any TestFlight build, push, or "done" report.
# Writes a rich stamp into $(git rev-parse --git-dir)/voxt-ios-gate.stamp
# so Voxt/ios/scripts/githooks/pre-push and release scripts mechanically refuse unverified trees.
#
# Usage:
#   ./Voxt/ios/scripts/ios-gate.sh                       # Tier 1: unit + DSP + quick remote ASR + Swift (--no-parallel) + Sim build & bundle audit
#   ./Voxt/ios/scripts/ios-gate.sh --full                # also runs full 29-clip remote ASR eval (instead of 6-clip quick)
#   ./Voxt/ios/scripts/ios-gate.sh --release             # Tier 2: requires --full remote, --strict private corpus, Sim + Release iphoneos build & audit
#   ./Voxt/ios/scripts/ios-gate.sh --sim                 # require booted iOS Simulator E2E (verify-sim-dictation.sh)
#   ./Voxt/ios/scripts/ios-gate.sh --ui                  # require booted iOS Simulator core UI behavioral tests
#   ./Voxt/ios/scripts/ios-gate.sh --full-ui             # require booted iOS Simulator full VoxtUITests suite
#   ./Voxt/ios/scripts/ios-gate.sh --allow-no-remote     # allow skipping remote ASR eval when no key is available (offline CI only; disallowed with --release)
#   ./Voxt/ios/scripts/ios-gate.sh --allow-missing-corpus # allow missing local private corpus (CI only; disallowed with --release)
set -euo pipefail

FULL_REMOTE=0
RELEASE_MODE=0
REQUIRE_SIM=0
REQUIRE_UI=0
FULL_UI=0
ALLOW_NO_REMOTE=0
ALLOW_MISSING_CORPUS=0
for arg in "$@"; do
  case "$arg" in
    --full) FULL_REMOTE=1 ;;
    --release) RELEASE_MODE=1; FULL_REMOTE=1 ;;
    --sim) REQUIRE_SIM=1 ;;
    --ui) REQUIRE_UI=1 ;;
    --full-ui) FULL_UI=1; REQUIRE_UI=1 ;;
    --allow-no-remote) ALLOW_NO_REMOTE=1 ;;
    --allow-missing-corpus) ALLOW_MISSING_CORPUS=1 ;;
    -h|--help)
      sed -n '2,18p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

if [[ "$RELEASE_MODE" -eq 1 && "$ALLOW_NO_REMOTE" -eq 1 ]]; then
  echo "FAIL: --release cannot be combined with --allow-no-remote" >&2
  exit 2
fi
if [[ "$RELEASE_MODE" -eq 1 && "$ALLOW_MISSING_CORPUS" -eq 1 ]]; then
  echo "FAIL: --release cannot be combined with --allow-missing-corpus" >&2
  exit 2
fi

IOS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
"$IOS_DIR/scripts/install-hooks.sh" --quiet || true
# shellcheck source=xcode-cache-flags.sh
source "$IOS_DIR/scripts/xcode-cache-flags.sh"
VOXT_DIR="$(cd "$IOS_DIR/.." && pwd)"
REPO_DIR="$(cd "$VOXT_DIR/.." && pwd)"
GIT_DIR="$(git -C "$REPO_DIR" rev-parse --git-dir)"
[[ "$GIT_DIR" = /* ]] || GIT_DIR="$REPO_DIR/$GIT_DIR"

# Automatically force full real iOS Simulator UI verification whenever ANY UI/UX file changed.
UI_PATHS=(
  "Voxt/ios/VoxtKit/Sources/VoxtUI"
  "Voxt/ios/VoxtKit/Sources/VoxtKeyboard"
  "Voxt/ios/VoxtKit/Sources/VoxtDesign"
  "Voxt/ios/App/Sources"
  "Voxt/ios/App/Keyboard"
  "Voxt/ios/App/LiveActivity"
)
TOUCHED_UI="$(git -C "$REPO_DIR" diff --name-only HEAD -- "${UI_PATHS[@]}" 2>/dev/null || true)"
UNTRACKED_UI="$(git -C "$REPO_DIR" ls-files --others --exclude-standard -- "${UI_PATHS[@]}" 2>/dev/null || true)"
if [[ -n "$TOUCHED_UI" || -n "$UNTRACKED_UI" ]]; then
  REQUIRE_UI=1
  echo "UI/UX changes detected — automatically enforcing real iOS Simulator XCUITest core suite (9 tests incl. 11-pass interactive keyboard + pixel seam audit)."
fi
STAMP_FILE="$GIT_DIR/voxt-ios-gate.stamp"

IOS_BUILT=0
SIM_VERIFIED=0
UI_VERIFIED=0
REMOTE_MODE="skipped"
PRIVATE_CORPUS="skipped"

echo "=== [1/9] Privacy audit (git diff HEAD + untracked files) ==="
PRIVACY_RE='sk-[a-z0-9]{10,}|/Users/|/Volumes/|AuthKey_|BEGIN PRIVATE[ ]KEY'
if git -C "$REPO_DIR" diff HEAD -- . ':(exclude)Voxt/ios/scripts/ios-gate.sh' | grep -E '^\+[^+]' | grep -E -i "$PRIVACY_RE" >/dev/null 2>&1; then
  echo "FAIL: privacy pattern detected in working diff (git diff HEAD)" >&2
  exit 1
fi
python3 - "$REPO_DIR" "$PRIVACY_RE" <<'PY'
import re, subprocess, sys
from pathlib import Path

repo = Path(sys.argv[1])
pattern = re.compile(sys.argv[2], re.IGNORECASE)
BINARY_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".icns", ".pdf",
    ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".aiff", ".caf",
    ".zip", ".gz", ".tgz", ".tar", ".bz2", ".xz", ".7z",
    ".a", ".o", ".dylib", ".so", ".car", ".shortcut", ".onnx", ".bin",
    ".safetensors", ".mlmodelc", ".ttf", ".otf", ".woff", ".woff2",
    ".xcuserstate", ".xcresult",
}
SKIP_PATHS = {"Voxt/ios/scripts/ios-gate.sh"}

raw = subprocess.check_output(
    ["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard", "-z"]
)
offenders: list[str] = []
for entry in raw.split(b"\0"):
    if not entry:
        continue
    rel = entry.decode("utf-8", errors="surrogateescape")
    if rel in SKIP_PATHS:
        continue
    p = repo / rel
    if not p.is_file() or p.suffix.lower() in BINARY_EXTS:
        continue
    try:
        data = p.read_bytes()
    except OSError:
        continue
    if b"\0" in data[:8192]:
        continue
    text = data.decode("utf-8", errors="ignore")
    if pattern.search(text):
        offenders.append(rel)

if offenders:
    print("FAIL: privacy pattern detected in untracked file(s):", file=sys.stderr)
    for rel in offenders:
        print(f"  - {rel}", file=sys.stderr)
    sys.exit(1)
PY
echo "PASS: privacy audit clean (tracked diff + untracked files)"

echo "=== [1b/9] Gate integrity meta-eval ==="
python3 "$IOS_DIR/scripts/audit-gate-integrity.py"

echo "=== [2/9] Go unit & regression tests (all iOS-linked Go packages) ==="
(cd "$VOXT_DIR" && go test -count=1 ./internal/asr/... ./internal/providers/... ./internal/llm/... ./internal/codexauth/... ./internal/meeting/... ./internal/compose/... ./internal/dsp/... ./internal/textfmt/... ./ios/voxtcore/...)

echo "=== [3/9] Python diagnostics & harness unit tests ==="
(cd "$REPO_DIR" && python3 -m unittest Voxt/ios/scripts/test_compare_diag_zips.py Voxt/ios/scripts/test_webkit_audio_capture_js.py)

echo "=== [4/9] DSP Apple Speech E2E eval gate (FP=0/22, code-switch 9/9, 5-min endurance) ==="
if [[ "$(uname -s)" == "Darwin" ]]; then
  (cd "$VOXT_DIR" && VOXT_EVAL_SPEECH=1 go test -count=1 -timeout 5m -run "TestEval" ./internal/dsp)
else
  echo "SKIP: Apple Speech E2E requires macOS"
fi

echo "=== [5/9] Live Remote ASR eval (Soniox) ==="
SONIOX_KEY="${SONIOX_API_KEY:-}"
SECRETS_FILE="${VOXT_EVAL_SECRETS_FILE:-$HOME/.config/voxt-eval-secrets.env}"
if [[ -z "$SONIOX_KEY" && -f "$SECRETS_FILE" ]]; then
  SONIOX_KEY="$(python3 - "$SECRETS_FILE" <<'PY'
import sys
with open(sys.argv[1]) as f:
    for line in f:
        s = line.strip().lstrip("#").strip()
        if s.startswith("SONIOX_API_KEY="):
            v = s.split("=", 1)[1].strip().strip('"').strip("'")
            if " #" in v:
                v = v.split(" #", 1)[0].strip()
            if len(v) > 20 and "your" not in v.lower():
                print(v)
                break
PY
)"
fi

if [[ -n "$SONIOX_KEY" ]]; then
  QUICK_FLAG="1"
  REMOTE_MODE="quick"
  if [[ "$FULL_REMOTE" -eq 1 ]]; then
    QUICK_FLAG=""
    REMOTE_MODE="full"
  fi
  (
    cd "$VOXT_DIR"
    VOXT_EVAL_ASR=1 \
    VOXT_EVAL_ASR_PROVIDER=soniox \
    VOXT_EVAL_ASR_MODEL=stt-rt-v6 \
    VOXT_EVAL_QUICK="$QUICK_FLAG" \
    SONIOX_API_KEY="$SONIOX_KEY" \
    go test -count=1 -timeout 10m -run "TestEvalRemoteASR" ./app
  )
elif [[ "$ALLOW_NO_REMOTE" -eq 1 ]]; then
  REMOTE_MODE="skipped"
  echo "SKIP: no SONIOX_API_KEY configured (--allow-no-remote)"
else
  echo "FAIL: SONIOX_API_KEY not found in env or $SECRETS_FILE (pass --allow-no-remote only in offline CI)" >&2
  exit 1
fi

echo "=== [6/9] Swift VoxtKit full test suite (VOXT_LOCAL=1 AND VOXT_LOCAL=0, --no-parallel) ==="
UI_AUDIT_ENV=""
if [[ -z "${VOXT_RENDER_UI_AUDIT_DIR:-}" ]] && git -C "$REPO_DIR" diff --name-only HEAD 2>/dev/null | grep -E "Sources/(VoxtUI|VoxtDesign)/" >/dev/null 2>&1; then
  UI_AUDIT_ENV="${TMPDIR:-/tmp}/voxt-ui-audit"
  mkdir -p "$UI_AUDIT_ENV"
fi
(cd "$IOS_DIR" && VOXT_LOCAL=1 VOXT_RENDER_UI_AUDIT_DIR="${VOXT_RENDER_UI_AUDIT_DIR:-$UI_AUDIT_ENV}" ./scripts/test-kit.sh --no-parallel)
LOCAL0_SCRATCH="$IOS_DIR/build/swift-local0"
rm -rf "$LOCAL0_SCRATCH"
(cd "$IOS_DIR/VoxtKit" && VOXT_LOCAL=0 swift test --no-parallel --build-system native --scratch-path "$LOCAL0_SCRATCH")
rm -rf "$LOCAL0_SCRATCH"

echo "=== [7/9] Private real-device audio-health & Go DSP regression eval ==="
CORPUS_DIR="${VOXT_PRIVATE_EVAL_DIR:-$HOME/.local/share/voxt-private-eval}"
CORPUS_MANIFEST="$CORPUS_DIR/capture_health_manifest.json"
if [[ "$RELEASE_MODE" -eq 1 ]]; then
  python3 "$IOS_DIR/scripts/eval-private-corpus.py" --dsp --strict
  PRIVATE_CORPUS="strict-pass"
elif [[ -f "$CORPUS_MANIFEST" ]]; then
  python3 "$IOS_DIR/scripts/eval-private-corpus.py" --dsp
  PRIVATE_CORPUS="pass"
elif [[ "$ALLOW_MISSING_CORPUS" -eq 1 ]]; then
  python3 "$IOS_DIR/scripts/eval-private-corpus.py" --dsp
  PRIVATE_CORPUS="skipped"
else
  python3 "$IOS_DIR/scripts/eval-private-corpus.py" --dsp
  PRIVATE_CORPUS="skipped"
fi

echo "=== [8/9] Headless iOS Simulator build + compiled bundle audit ==="
if command -v xcodegen >/dev/null 2>&1 && command -v xcodebuild >/dev/null 2>&1; then
  DD="${VOXT_GATE_DD:-$(voxt_default_derived_data ios-gate)}"
  voxt_print_xcode_cache_summary "$DD"
  SIM_LOG="${TMPDIR:-/tmp}/voxt-ios-gate-sim-build.log"
  mkdir -p "$DD"
  if ! (
    cd "$IOS_DIR/App" && xcodegen generate >"$SIM_LOG" 2>&1 && \
    xcodebuild \
      -project "$IOS_DIR/App/Voxt.xcodeproj" \
      -scheme Voxt \
      -sdk iphonesimulator \
      -destination 'generic/platform=iOS Simulator' \
      CODE_SIGNING_ALLOWED=NO \
      -derivedDataPath "$DD" \
      "${VOXT_XCODE_CACHE_FLAGS[@]}" \
      build >>"$SIM_LOG" 2>&1
  ); then
    echo "FAIL: headless iOS Simulator build failed (tail of $SIM_LOG):" >&2
    tail -n 60 "$SIM_LOG" >&2 || true
    exit 1
  fi
  python3 "$IOS_DIR/scripts/audit-ios-bundle.py" "$DD/Build/Products/Debug-iphonesimulator/Voxt.app"
  IOS_BUILT=1

  echo "=== [8a/9] Headless iOS Simulator build (VOXT_LOCAL=1 / project.local.yml) + bundle audit ==="
  LOCAL_DD="$DD/local"
  LOCAL_SIM_LOG="${TMPDIR:-/tmp}/voxt-ios-gate-local-sim-build.log"
  mkdir -p "$LOCAL_DD"
  if ! (
    cd "$IOS_DIR/App" && VOXT_LOCAL=1 xcodegen generate --spec project.local.yml >"$LOCAL_SIM_LOG" 2>&1 && \
    VOXT_LOCAL=1 xcodebuild \
      -project "$IOS_DIR/App/Voxt.xcodeproj" \
      -scheme Voxt \
      -sdk iphonesimulator \
      -destination 'generic/platform=iOS Simulator' \
      CODE_SIGNING_ALLOWED=NO \
      -derivedDataPath "$LOCAL_DD" \
      "${VOXT_XCODE_CACHE_FLAGS[@]}" \
      build >>"$LOCAL_SIM_LOG" 2>&1
  ); then
    echo "FAIL: headless VOXT_LOCAL=1 iOS Simulator build failed (tail of $LOCAL_SIM_LOG):" >&2
    tail -n 60 "$LOCAL_SIM_LOG" >&2 || true
    exit 1
  fi
  python3 "$IOS_DIR/scripts/audit-ios-bundle.py" "$LOCAL_DD/Build/Products/Debug-iphonesimulator/Voxt.app"
  # Restore default project.yml spec so standard builds stay clean.
  (cd "$IOS_DIR/App" && xcodegen generate >>"$LOCAL_SIM_LOG" 2>&1)

  if [[ "$RELEASE_MODE" -eq 1 ]]; then
    echo "=== [8b/9] Release iphoneos compile + Release bundle audit ==="
    REL_LOG="${TMPDIR:-/tmp}/voxt-ios-gate-release-build.log"
    if ! xcodebuild \
      -project "$IOS_DIR/App/Voxt.xcodeproj" \
      -scheme Voxt \
      -sdk iphoneos \
      -configuration Release \
      CODE_SIGNING_ALLOWED=NO \
      -derivedDataPath "$DD" \
      "${VOXT_XCODE_CACHE_FLAGS[@]}" \
      build >"$REL_LOG" 2>&1; then
      echo "FAIL: iphoneos Release build failed (tail of $REL_LOG):" >&2
      tail -n 60 "$REL_LOG" >&2 || true
      exit 1
    fi
    python3 "$IOS_DIR/scripts/audit-ios-bundle.py" --release "$DD/Build/Products/Release-iphoneos/Voxt.app"
  fi
elif [[ "$RELEASE_MODE" -eq 1 ]]; then
  echo "FAIL: --release requires both xcodegen and xcodebuild" >&2
  exit 1
else
  echo "SKIP: xcodegen or xcodebuild not available for headless iOS build"
fi

echo "=== [9/9] iOS Simulator E2E dictation & interactive UI behavioral gate ==="
KB_INTERACTIVE=0
KB_SEAM_AUDIT=0
UI_SHOTS_COUNT=0
SHOTS_DIR="$IOS_DIR/build/last-ui-audit-shots"
BOOTED_SIM="$(xcrun simctl list devices booted 2>/dev/null | awk -F '[()]' '/Booted/{print $2; exit}' || true)"
if [[ -z "$BOOTED_SIM" && ( "$REQUIRE_SIM" -eq 1 || "$REQUIRE_UI" -eq 1 || "$RELEASE_MODE" -eq 1 ) ]]; then
  AUTO_SIM="$(xcrun simctl list devices available 2>/dev/null | awk -F '[()]' '/iPhone|pool-ios/{print $2; exit}' || true)"
  if [[ -n "$AUTO_SIM" ]]; then
    echo "Auto-booting iOS Simulator $AUTO_SIM for mandatory UI verification..."
    xcrun simctl boot "$AUTO_SIM" || true
    xcrun simctl bootstatus "$AUTO_SIM" -b
    BOOTED_SIM="$AUTO_SIM"
  fi
fi
if [[ -n "$BOOTED_SIM" ]]; then
  SIM_UDID="$BOOTED_SIM" "$IOS_DIR/scripts/verify-sim-dictation.sh"
  SIM_VERIFIED=1
  rm -rf "$SHOTS_DIR" && mkdir -p "$SHOTS_DIR"
  if [[ "$FULL_UI" -eq 1 ]]; then
    VOXT_EXPORT_UI_SHOTS_DIR="$SHOTS_DIR" SIM_UDID="$BOOTED_SIM" "$IOS_DIR/scripts/run-ui-tests.sh" --lang zh-Hans
  else
    VOXT_EXPORT_UI_SHOTS_DIR="$SHOTS_DIR" SIM_UDID="$BOOTED_SIM" "$IOS_DIR/scripts/run-ui-tests.sh" --lang zh-Hans --core
  fi
  UI_VERIFIED=1
  KB_INTERACTIVE=1
  KB_SEAM_AUDIT=1
  UI_SHOTS_COUNT="$(find "$SHOTS_DIR" -maxdepth 1 -name '*.png' | wc -l | tr -d ' ')"
elif [[ "$REQUIRE_SIM" -eq 1 || "$REQUIRE_UI" -eq 1 || "$RELEASE_MODE" -eq 1 ]]; then
  echo "FAIL: booted iOS Simulator required for E2E dictation and interactive UI behavioral tests" >&2
  exit 1
else
  echo "SKIP: no booted iOS Simulator (pass --sim / --ui with a booted simulator to require E2E)"
fi

TREE_HASH="$(git -C "$REPO_DIR" write-tree)"
CONTENT_TREE="$(python3 - "$REPO_DIR" <<'PY'
import os, subprocess, sys, tempfile
from pathlib import Path

repo = Path(sys.argv[1])
paths = ["Voxt/ios", "Voxt/internal", "Voxt/cmd", "Voxt/scripts", "Voxt/go.mod", "Voxt/go.sum"]
with tempfile.NamedTemporaryFile(delete=False) as tf:
    idx_path = tf.name
try:
    env = os.environ.copy()
    env["GIT_INDEX_FILE"] = idx_path
    subprocess.check_call(["git", "-C", str(repo), "read-tree", "HEAD"], env=env)
    subprocess.check_call(["git", "-C", str(repo), "add", "-A", "--"] + paths, env=env)
    print(subprocess.check_output(["git", "-C", str(repo), "write-tree"], env=env, text=True).strip())
finally:
    try:
        os.unlink(idx_path)
    except OSError:
        pass
PY
)"
HEAD_SHA="$(git -C "$REPO_DIR" rev-parse --short HEAD)"
WORKTREE_FP="$(python3 - "$REPO_DIR" <<'PY'
import hashlib, subprocess, sys
from pathlib import Path

repo = Path(sys.argv[1])
h = hashlib.sha256()
head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
h.update(f"HEAD:{head}\n".encode())
status = subprocess.check_output(
    [
        "git", "-C", str(repo), "status", "--porcelain=v1", "-uall", "--",
        "Voxt/ios", "Voxt/internal", "Voxt/cmd", "Voxt/scripts", "Voxt/go.mod", "Voxt/go.sum",
    ],
    text=True,
)
for line in sorted(status.splitlines()):
    if not line:
        continue
    h.update((line + "\n").encode())
    rel = line[3:].split(" -> ")[-1].strip().strip('"')
    p = repo / rel
    if p.is_file():
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
        h.update(b"\n")
print(h.hexdigest())
PY
)"
cat > "$STAMP_FILE" <<STAMP
tree=${TREE_HASH}
content_tree=${CONTENT_TREE}
worktree_fp=${WORKTREE_FP}
head=${HEAD_SHA}
ios_built=${IOS_BUILT}
release=${RELEASE_MODE}
sim_verified=${SIM_VERIFIED}
ui_verified=${UI_VERIFIED}
ui_full=${FULL_UI}
kb_interactive=${KB_INTERACTIVE}
kb_seam_audit=${KB_SEAM_AUDIT}
ui_shots_count=${UI_SHOTS_COUNT}
remote_mode=${REMOTE_MODE}
private_corpus=${PRIVATE_CORPUS}
full_remote=${FULL_REMOTE}
time=$(date -u +%Y-%m-%dT%H:%M:%SZ)
STAMP

echo "=== IOS GATE PASS (tree=$TREE_HASH content=${CONTENT_TREE:0:12} fp=${WORKTREE_FP:0:12} head=$HEAD_SHA ios_built=$IOS_BUILT release=$RELEASE_MODE sim=$SIM_VERIFIED ui=$UI_VERIFIED ui_full=$FULL_UI kb_i=$KB_INTERACTIVE kb_seam=$KB_SEAM_AUDIT shots=$UI_SHOTS_COUNT remote=$REMOTE_MODE corpus=$PRIVATE_CORPUS) ==="
