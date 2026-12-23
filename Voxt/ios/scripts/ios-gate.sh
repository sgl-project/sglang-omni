#!/usr/bin/env bash
# Mandatory pre-release verification & evaluation gate for Voxt iOS.
#
# Runs EVERY unit, regression, Apple Speech DSP E2E, and live remote ASR eval
# in deterministic order before any TestFlight build, push, or "done" report.
# Writes a tree-hash stamp into $(git rev-parse --git-dir)/voxt-ios-gate.stamp
# so release/push scripts can mechanically refuse unverified trees.
#
# Usage:
#   ./Voxt/ios/scripts/ios-gate.sh              # default: full unit + DSP Apple Speech E2E + quick remote ASR eval + Swift (--no-parallel)
#   ./Voxt/ios/scripts/ios-gate.sh --full       # also runs full 29-clip remote ASR eval (instead of 6-clip quick)
#   ./Voxt/ios/scripts/ios-gate.sh --sim        # require booted iOS Simulator E2E (verify-sim-dictation.sh)
#   ./Voxt/ios/scripts/ios-gate.sh --allow-no-remote  # allow running when no remote ASR API key is available
set -euo pipefail

FULL_REMOTE=0
REQUIRE_SIM=0
ALLOW_NO_REMOTE=0
for arg in "$@"; do
  case "$arg" in
    --full) FULL_REMOTE=1 ;;
    --sim) REQUIRE_SIM=1 ;;
    --allow-no-remote) ALLOW_NO_REMOTE=1 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

IOS_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VOXT_DIR="$(cd "$IOS_DIR/.." && pwd)"
REPO_DIR="$(cd "$VOXT_DIR/.." && pwd)"
GIT_DIR="$(git -C "$REPO_DIR" rev-parse --git-dir)"
[[ "$GIT_DIR" = /* ]] || GIT_DIR="$REPO_DIR/$GIT_DIR"
STAMP_FILE="$GIT_DIR/voxt-ios-gate.stamp"

echo "=== [1/6] Privacy audit ==="
if git -C "$REPO_DIR" diff HEAD -- . ':(exclude)Voxt/ios/scripts/ios-gate.sh' | grep -E -i "sk-[a-z0-9]{10,}|/Users/|/Volumes/|AuthKey_|BEGIN PRIVATE KEY" >/dev/null 2>&1; then
  echo "FAIL: privacy pattern detected in working diff" >&2
  exit 1
fi
echo "PASS: privacy audit clean"

echo "=== [2/6] Go unit & regression tests (all iOS-linked Go packages) ==="
(cd "$VOXT_DIR" && go test -count=1 ./internal/asr/... ./internal/providers/... ./internal/llm/... ./internal/codexauth/... ./internal/meeting/... ./internal/compose/... ./internal/dsp/... ./internal/textfmt/... ./ios/voxtcore/...)

echo "=== [3/6] DSP Apple Speech E2E eval gate (FP=0/22, code-switch 9/9, 5-min endurance) ==="
if [[ "$(uname -s)" == "Darwin" ]]; then
  (cd "$VOXT_DIR" && VOXT_EVAL_SPEECH=1 go test -count=1 -timeout 5m -run "TestEval" ./internal/dsp)
else
  echo "SKIP: Apple Speech E2E requires macOS"
fi

echo "=== [4/6] Live Remote ASR eval (Soniox) ==="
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
  [[ "$FULL_REMOTE" -eq 1 ]] && QUICK_FLAG=""
  (
    cd "$VOXT_DIR"
    VOXT_EVAL_ASR=1 \
    VOXT_EVAL_ASR_PROVIDER=soniox \
    VOXT_EVAL_ASR_MODEL=stt-rt-v6 \
    VOXT_EVAL_QUICK="$QUICK_FLAG" \
    SONIOX_API_KEY="$SONIOX_KEY" \
    go test -count=1 -timeout 10m -run "TestEvalRemoteASR" .
  )
elif [[ "$ALLOW_NO_REMOTE" -eq 1 ]]; then
  echo "SKIP: no SONIOX_API_KEY configured (--allow-no-remote)"
else
  echo "FAIL: SONIOX_API_KEY not found in env or $SECRETS_FILE (pass --allow-no-remote only in offline CI)" >&2
  exit 1
fi

echo "=== [5/6] Swift VoxtKit full test suite (--no-parallel) ==="
(cd "$IOS_DIR" && ./scripts/test-kit.sh --no-parallel)

echo "=== [5b/6] Private real-device audio-health & Go DSP regression eval (local only) ==="
python3 "$IOS_DIR/scripts/eval-private-corpus.py" --dsp

echo "=== [6/6] iOS Simulator E2E dictation gate ==="
BOOTED_SIM="$(xcrun simctl list devices booted 2>/dev/null | awk -F '[()]' '/Booted/{print $2; exit}' || true)"
if [[ -n "$BOOTED_SIM" ]]; then
  SIM_UDID="$BOOTED_SIM" "$IOS_DIR/scripts/verify-sim-dictation.sh"
elif [[ "$REQUIRE_SIM" -eq 1 ]]; then
  echo "FAIL: --sim requested but no booted iOS Simulator found" >&2
  exit 1
else
  echo "SKIP: no booted iOS Simulator (pass --sim with a booted simulator to require E2E)"
fi

TREE_HASH="$(git -C "$REPO_DIR" write-tree)"
HEAD_SHA="$(git -C "$REPO_DIR" rev-parse --short HEAD)"
WORKTREE_FP="$(python3 - "$REPO_DIR" <<'PY'
import hashlib, subprocess, sys
from pathlib import Path

repo = Path(sys.argv[1])
h = hashlib.sha256()
head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
h.update(f"HEAD:{head}\n".encode())
status = subprocess.check_output(
    ["git", "-C", str(repo), "status", "--porcelain=v1", "-uall", "--", "Voxt/ios", "Voxt/internal"],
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
printf "tree=%s\nworktree_fp=%s\nhead=%s\nfull_remote=%d\ntime=%s\n" \
  "$TREE_HASH" "$WORKTREE_FP" "$HEAD_SHA" "$FULL_REMOTE" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$STAMP_FILE"

echo "=== IOS GATE PASS (tree=$TREE_HASH fp=${WORKTREE_FP:0:12} head=$HEAD_SHA) ==="
