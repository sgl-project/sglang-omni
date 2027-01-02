#!/usr/bin/env bash
# Creates or updates the rolling `voxt-beta-latest` prerelease with fixed asset
# names (`Voxt-beta-arm64.dmg` and `Voxt-beta-arm64.dmg.sha256`) so docs and
# READMEs can link straight to the newest signed macOS beta DMG.
#
#   scripts/update-rolling-beta.sh VERSION SHA OWNER/REPO ARTIFACTS_DIR
#
# - `voxt-beta-latest` does not start with `voxt-v`, so update feeds,
#   KEEP_BETAS pruning, and voxt-v* triggers ignore it.
# - The git tag is never force-moved (preventing `git fetch --tags` conflicts);
#   the release title and notes record the current VERSION and SHA, and
#   `gh release edit --draft=false --target "$SHA"` recovers any leftover draft.
# - Updates upload under temporary `.tmp-<version>` names (keeping `.dmg` for
#   Content-Type) before deleting the old asset and PATCH-renaming the new one,
#   so a failed or cancelled upload leaves the live DMG untouched.
# - Only an explicit "release not found" from `gh release view` creates the
#   release; transient or auth errors fail loudly with stderr intact.
set -euo pipefail

if (($# != 4)); then
  echo "usage: update-rolling-beta.sh VERSION SHA OWNER/REPO ARTIFACTS_DIR" >&2
  exit 2
fi

version="$1"
sha="$2"
repo="$3"
artifacts_dir="$4"
tag="voxt-beta-latest"
final_dmg="Voxt-beta-arm64.dmg"
final_sha="Voxt-beta-arm64.dmg.sha256"
src_dmg="$artifacts_dir/Voxt-$version-arm64.dmg"

if [[ ! -f "$src_dmg" ]]; then
  echo "update-rolling-beta.sh: missing source disk image: $src_dmg" >&2
  exit 1
fi

sha256_file() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1"
  else
    sha256sum "$1"
  fi
}

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/voxt-beta-latest.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT

cp "$src_dmg" "$work_dir/$final_dmg"
(cd "$work_dir" && sha256_file "$final_dmg" > "$final_sha")

notes="$work_dir/notes.md"
cat > "$notes" <<NOTES
Always points to the newest signed macOS beta built from main.

- Current beta: [Voxt v$version](https://github.com/$repo/releases/tag/voxt-v$version) (commit $sha)
- Direct DMG: $final_dmg (identical to Voxt-$version-arm64.dmg)
NOTES
title="Voxt Beta (latest: v$version)"

view_err="$work_dir/view.err"
if view_out="$(gh release view "$tag" --repo "$repo" --json databaseId,isDraft 2>"$view_err")"; then
  exists=true
  release_id="$(jq -r '.databaseId' <<< "$view_out")"
elif grep -qi "release not found" "$view_err"; then
  exists=false
  release_id=""
else
  cat "$view_err" >&2
  exit 1
fi

if [[ "$exists" == "false" ]]; then
  # Create as a draft so an interrupted first upload never exposes a partial
  # release; the edit below publishes it once both assets are in place.
  gh release create "$tag" --repo "$repo" --target "$sha" \
    --draft --prerelease --latest=false \
    --title "$title" --notes-file "$notes" \
    "$work_dir/$final_dmg" "$work_dir/$final_sha"
  gh release edit "$tag" --repo "$repo" \
    --draft=false --prerelease --latest=false --target "$sha" \
    --title "$title" --notes-file "$notes"
  exit 0
fi

if [[ -z "$release_id" || "$release_id" == "null" ]]; then
  echo "update-rolling-beta.sh: could not determine databaseId for $tag" >&2
  exit 1
fi

# Upload under versioned temporary names (keeping the .dmg suffix so GitHub
# sets application/x-apple-diskimage). --clobber only ever replaces a matching
# temp asset from a retry of this same version, never the live DMG.
tmp_dmg="Voxt-beta-arm64.tmp-$version.dmg"
tmp_sha="Voxt-beta-arm64.tmp-$version.dmg.sha256"
cp "$work_dir/$final_dmg" "$work_dir/$tmp_dmg"
cp "$work_dir/$final_sha" "$work_dir/$tmp_sha"

gh release upload "$tag" --repo "$repo" --clobber \
  "$work_dir/$tmp_dmg" "$work_dir/$tmp_sha"

assets_json="$(gh api "repos/$repo/releases/$release_id/assets?per_page=100")"

new_dmg_id="$(jq -r --arg n "$tmp_dmg" '[.[] | select(.name == $n and .state == "uploaded") | .id][0] // empty' <<< "$assets_json")"
new_sha_id="$(jq -r --arg n "$tmp_sha" '[.[] | select(.name == $n and .state == "uploaded") | .id][0] // empty' <<< "$assets_json")"
if [[ -z "$new_dmg_id" || -z "$new_sha_id" ]]; then
  echo "update-rolling-beta.sh: uploaded temporary assets not found on $tag (dmg=$new_dmg_id sha=$new_sha_id)" >&2
  exit 1
fi

# Swap the checksum first, then the DMG, deleting each old asset only right
# before renaming the already-uploaded replacement into its final name.
for pair in "$final_sha:$new_sha_id" "$final_dmg:$new_dmg_id"; do
  final_name="${pair%%:*}"
  new_id="${pair#*:}"
  old_id="$(jq -r --arg n "$final_name" '[.[] | select(.name == $n) | .id][0] // empty' <<< "$assets_json")"
  if [[ -n "$old_id" && "$old_id" != "$new_id" ]]; then
    gh api -X DELETE "repos/$repo/releases/assets/$old_id" >/dev/null
  fi
  gh api -X PATCH "repos/$repo/releases/assets/$new_id" -f name="$final_name" >/dev/null
done

# Sweep leftover temporary assets from earlier cancelled runs.
jq -r --arg dmg "$new_dmg_id" --arg sha "$new_sha_id" \
  '.[] | select((.name | startswith("Voxt-beta-arm64.tmp-")) and ((.id | tostring) != $dmg) and ((.id | tostring) != $sha)) | .id' \
  <<< "$assets_json" | while read -r stale_id; do
    [[ -n "$stale_id" ]] || continue
    gh api -X DELETE "repos/$repo/releases/assets/$stale_id" >/dev/null
  done

# Publish a leftover draft from a cancelled first run, and leave the existing
# git tag untouched once created.
gh release edit "$tag" --repo "$repo" \
  --draft=false --prerelease --latest=false --target "$sha" \
  --title "$title" --notes-file "$notes"
