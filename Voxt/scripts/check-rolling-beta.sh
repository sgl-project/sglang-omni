#!/usr/bin/env bash
# Checks that the fixed link of the docs and READMEs downloads the disk image
# of the beta just built.
#
#   scripts/check-rolling-beta.sh OWNER/REPO DMG
#
# It tries five times, 10 s apart: right after update-rolling-beta.sh renames
# the assets, the link can answer 404 or the older file for a moment.
set -euo pipefail

if (($# != 2)); then
  echo "usage: check-rolling-beta.sh OWNER/REPO DMG" >&2
  exit 2
fi

url="https://github.com/$1/releases/download/voxt-beta-latest/Voxt-beta-arm64.dmg"
dmg="$2"

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/voxt-beta-check.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT

problem=""
for try in 1 2 3 4 5; do
  if ! curl -fsSL --max-time 600 -o "$work_dir/got.dmg" "$url"; then
    problem="does not download"
  elif ! cmp -s "$dmg" "$work_dir/got.dmg"; then
    problem="gives another file than $(basename "$dmg")"
  else
    echo "$url downloads $(basename "$dmg")"
    exit 0
  fi
  if ((try < 5)); then
    sleep 10
  fi
done
echo "::error::The beta download link $problem: $url" >&2
exit 1
