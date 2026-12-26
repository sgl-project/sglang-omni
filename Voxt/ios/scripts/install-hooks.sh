#!/usr/bin/env bash
# Configures this clone/worktree to use Voxt's committed git hooks directory.
set -euo pipefail

REPO_DIR="$(git rev-parse --show-toplevel)"
HOOKS_DIR="Voxt/ios/scripts/githooks"
if [[ ! -f "$REPO_DIR/$HOOKS_DIR/pre-push" ]]; then
  echo "FAIL: missing $REPO_DIR/$HOOKS_DIR/pre-push" >&2
  exit 1
fi

chmod +x "$REPO_DIR/$HOOKS_DIR/pre-push"
git -C "$REPO_DIR" config core.hooksPath "$HOOKS_DIR"
echo "Installed git hooks path: $HOOKS_DIR (pre-push gate active)"
