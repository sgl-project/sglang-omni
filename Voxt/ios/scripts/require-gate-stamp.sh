#!/usr/bin/env bash
# Shared mechanical validator for voxt-ios-gate.stamp.
# Enforces that ANY UI/UX change has passed the FULL real iOS Simulator XCUITest suite
# (interactive touch tests + bottom-seam pixel audit + exported screenshots) on the exact
# tree or content_tree being committed, pushed, or archived.
set -euo pipefail

MODE="pre-push"
FORCE_REQUIRE_UI=0
COMMIT_RANGE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --require-ui)
      FORCE_REQUIRE_UI=1
      shift
      ;;
    --range)
      COMMIT_RANGE="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--mode pre-commit|pre-push|release] [--require-ui] [--range A..B]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

REPO_DIR="$(git rev-parse --show-toplevel)"
GIT_DIR="$(git -C "$REPO_DIR" rev-parse --git-dir)"
[[ "$GIT_DIR" = /* ]] || GIT_DIR="$REPO_DIR/$GIT_DIR"
STAMP="$GIT_DIR/voxt-ios-gate.stamp"

UI_PATHS=(
  "Voxt/ios/VoxtKit/Sources/VoxtUI"
  "Voxt/ios/VoxtKit/Sources/VoxtKeyboard"
  "Voxt/ios/VoxtKit/Sources/VoxtDesign"
  "Voxt/ios/App/Sources"
  "Voxt/ios/App/Keyboard"
  "Voxt/ios/App/LiveActivity"
)
WATCH_PATHS=("Voxt/ios" "Voxt/internal" "Voxt/cmd" "Voxt/scripts" "Voxt/go.mod" "Voxt/go.sum")

touches_ui="$FORCE_REQUIRE_UI"
if [[ "$touches_ui" -eq 0 ]]; then
  if [[ "$MODE" == "pre-commit" ]]; then
    CHANGED_UI="$(git -C "$REPO_DIR" diff --cached --name-only -- "${UI_PATHS[@]}" 2>/dev/null || true)"
  elif [[ -n "$COMMIT_RANGE" ]]; then
    CHANGED_UI="$(git -C "$REPO_DIR" diff --name-only "$COMMIT_RANGE" -- "${UI_PATHS[@]}" 2>/dev/null || true)"
  else
    CHANGED_UI="$(git -C "$REPO_DIR" diff --name-only HEAD -- "${UI_PATHS[@]}" 2>/dev/null || true)"
  fi
  [[ -n "$CHANGED_UI" ]] && touches_ui=1
fi

if [[ ! -f "$STAMP" ]]; then
  echo "BLOCKED ($MODE): missing $STAMP — ./Voxt/ios/scripts/ios-gate.sh has not passed." >&2
  if [[ "$touches_ui" -eq 1 ]]; then
    echo "UI/UX changes require full real iOS Simulator XCUITest verification." >&2
  fi
  echo "Run: ./Voxt/ios/scripts/ios-gate.sh --ui" >&2
  exit 1
fi

EXPECTED_TREE="$(git -C "$REPO_DIR" rev-parse HEAD^{tree})"
if [[ "$MODE" == "pre-commit" ]]; then
  STAGED_TREE="$(git -C "$REPO_DIR" write-tree)"
  EXPECTED_TREE="$STAGED_TREE"
fi

CONTENT_TREE="$(python3 - "$REPO_DIR" "${WATCH_PATHS[@]}" <<'PY'
import os, subprocess, sys, tempfile
from pathlib import Path

repo = Path(sys.argv[1])
paths = sys.argv[2:]
with tempfile.NamedTemporaryFile(delete=False) as tf:
    idx_path = tf.name
try:
    env = os.environ.copy()
    env["GIT_INDEX_FILE"] = idx_path
    subprocess.check_call(["git", "-C", str(repo), "read-tree", "HEAD"], env=env)
    subprocess.check_call(["git", "-C", str(repo), "add", "-A", "--"] + paths, env=env)
    tree = subprocess.check_output(["git", "-C", str(repo), "write-tree"], env=env, text=True).strip()
    print(tree)
finally:
    try:
        os.unlink(idx_path)
    except OSError:
        pass
PY
)"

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

STAMP_TREE="$(grep '^tree=' "$STAMP" | head -n 1 | cut -d= -f2- || true)"
STAMP_CONTENT_TREE="$(grep '^content_tree=' "$STAMP" | head -n 1 | cut -d= -f2- || true)"
STAMP_FP="$(grep '^worktree_fp=' "$STAMP" | head -n 1 | cut -d= -f2- || true)"

tree_match=0
if [[ "$MODE" == "pre-commit" ]]; then
  if [[ "$STAMP_CONTENT_TREE" == "$EXPECTED_TREE" || "$STAMP_TREE" == "$EXPECTED_TREE" ]]; then
    tree_match=1
  fi
elif [[ "$MODE" == "pre-push" || "$MODE" == "release" ]]; then
  if [[ "$STAMP_TREE" == "$EXPECTED_TREE" && "$STAMP_FP" == "$WORKTREE_FP" ]]; then
    tree_match=1
  elif [[ -n "$STAMP_CONTENT_TREE" && "$STAMP_CONTENT_TREE" == "$CONTENT_TREE" ]]; then
    tree_match=1
  fi
fi

if [[ "$tree_match" -ne 1 ]]; then
  echo "BLOCKED ($MODE): voxt-ios-gate.stamp does not match current tree/content_tree." >&2
  echo "  expected tree:         $EXPECTED_TREE" >&2
  echo "  expected content_tree: $CONTENT_TREE" >&2
  echo "  stamped tree:          ${STAMP_TREE:-<missing>}" >&2
  echo "  stamped content_tree:  ${STAMP_CONTENT_TREE:-<missing>}" >&2
  echo "Run: ./Voxt/ios/scripts/ios-gate.sh $( [[ "$touches_ui" -eq 1 ]] && echo '--ui' || echo '' )" >&2
  exit 1
fi

if [[ "$touches_ui" -eq 1 ]]; then
  for req_key in ui_verified kb_interactive kb_seam_audit; do
    val="$(grep "^${req_key}=" "$STAMP" | head -n 1 | cut -d= -f2- || true)"
    if [[ "$val" != "1" ]]; then
      echo "BLOCKED ($MODE): UI/UX change requires ${req_key}=1 in $STAMP (got '${val:-<missing>}')." >&2
      echo "Run: ./Voxt/ios/scripts/ios-gate.sh --ui" >&2
      exit 1
    fi
  done
  shots="$(grep '^ui_shots_count=' "$STAMP" | head -n 1 | cut -d= -f2- || echo "0")"
  if [[ "${shots:-0}" -lt 1 ]]; then
    echo "BLOCKED ($MODE): UI/UX change requires exported Simulator screenshots (ui_shots_count>=1, got '${shots:-0}')." >&2
    exit 1
  fi
fi

exit 0
