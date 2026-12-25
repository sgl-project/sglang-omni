#!/usr/bin/env bash
# Configures this clone/worktree to use Voxt's committed git hooks directory.
# Usage: ./Voxt/ios/scripts/install-hooks.sh [--quiet]
set -euo pipefail

QUIET=0
if [[ "${1:-}" == "--quiet" ]]; then
  QUIET=1
fi

REPO_DIR="$(git rev-parse --show-toplevel 2>/dev/null || true)"
if [[ -z "$REPO_DIR" ]]; then
  [[ "$QUIET" -eq 1 ]] && exit 0
  echo "FAIL: not inside a git repository" >&2
  exit 1
fi

HOOKS_DIR="Voxt/ios/scripts/githooks"
for hook in pre-commit pre-push post-merge; do
  if [[ ! -f "$REPO_DIR/$HOOKS_DIR/$hook" ]]; then
    [[ "$QUIET" -eq 1 ]] && exit 0
    echo "FAIL: missing $REPO_DIR/$HOOKS_DIR/$hook" >&2
    exit 1
  fi
  chmod +x "$REPO_DIR/$HOOKS_DIR/$hook" 2>/dev/null || true
done

CURRENT="$(git -C "$REPO_DIR" config --get core.hooksPath 2>/dev/null || true)"
if [[ "$CURRENT" != "$HOOKS_DIR" ]]; then
  if ! git -C "$REPO_DIR" config core.hooksPath "$HOOKS_DIR" 2>/dev/null; then
    [[ "$QUIET" -eq 1 ]] && exit 0
    echo "FAIL: could not set core.hooksPath to $HOOKS_DIR" >&2
    exit 1
  fi
fi

if [[ "$QUIET" -eq 0 ]]; then
  echo "Installed git hooks path: $HOOKS_DIR (pre-commit, pre-push, post-merge active)"
fi
