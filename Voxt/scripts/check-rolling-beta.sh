#!/usr/bin/env bash
# Checks that the fixed link of the docs and READMEs downloads the disk image
# of the beta just built.
#
#   scripts/check-rolling-beta.sh OWNER/REPO DMG
#
# It retries: right after update-rolling-beta.sh renames the assets, the link
# can answer 404 for a moment.
set -euo pipefail

if (($# != 2)); then
  echo "usage: check-rolling-beta.sh OWNER/REPO DMG" >&2
  exit 2
fi

url="https://github.com/$1/releases/download/voxt-beta-latest/Voxt-beta-arm64.dmg"
dmg="$2"

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/voxt-beta-check.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT

if ! curl -fsSL --retry 5 --retry-delay 10 --retry-all-errors --max-time 600 \
  -o "$work_dir/got.dmg" "$url"; then
  echo "::error::The beta download link does not download: $url" >&2
  exit 1
fi
if ! cmp -s "$dmg" "$work_dir/got.dmg"; then
  echo "::error::The beta download link gives another file than $(basename "$dmg"): $url" >&2
  exit 1
fi
echo "$url downloads $(basename "$dmg")"
