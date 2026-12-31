#!/usr/bin/env bash
# Publish the built Sphinx documentation to gh-pages while preserving PR previews.
#
# Docs Publish (.github/workflows/publish-docs.yaml) and Docs Preview
# (.github/workflows/docs-preview.yaml) both push to gh-pages. When a preview
# push wins the race, this script fetches the updated gh-pages tip, reapplies
# the built site without disturbing pr-preview/, and retries the push.
#
#   publish_docs.sh <site_dir> <gh_pages_dir> <head_sha>
set -euo pipefail
shopt -s dotglob nullglob

MAX_ATTEMPTS="${MAX_ATTEMPTS:-5}"

site="${1:?site dir}"
pages="${2:?gh-pages dir}"
head_sha="${3:?head sha}"

[[ "$MAX_ATTEMPTS" =~ ^[1-9][0-9]*$ ]] || { echo "MAX_ATTEMPTS must be a positive integer: $MAX_ATTEMPTS" >&2; exit 1; }
[[ "$head_sha" =~ ^[0-9a-f]{40}$ ]] || { echo "head sha must be 40 hex digits: $head_sha" >&2; exit 1; }
[ -d "$site" ] || { echo "site dir does not exist: $site" >&2; exit 1; }
[ -d "$pages" ] || { echo "gh-pages dir does not exist: $pages" >&2; exit 1; }

# Resolve site before changing into the gh-pages checkout.
site="$(cd "$site" && pwd)"

apply_site() {
  find . -mindepth 1 -maxdepth 1 ! -name .git ! -name pr-preview -exec rm -rf -- {} +
  local entry name
  for entry in "$site"/*; do
    name="${entry##*/}"
    case "$name" in
      .git|pr-preview) continue ;;
    esac
    cp -RL -- "$entry" .
  done
}

cd "$pages"
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

message="deploy: ${head_sha}"

# Docs Preview also pushes to gh-pages; refresh and retry on a lost race.
for ((attempt = 1; attempt <= MAX_ATTEMPTS; attempt++)); do
  apply_site
  git add -A
  if git diff --cached --quiet; then
    echo "gh-pages already up to date"
    exit 0
  fi
  git commit -q -m "$message"
  if git push -q origin HEAD:gh-pages; then
    echo "pushed on attempt $attempt"
    exit 0
  fi
  if [ "$attempt" -lt "$MAX_ATTEMPTS" ]; then
    echo "push rejected, retrying ($attempt/$MAX_ATTEMPTS)"
    git fetch -q --depth=1 origin gh-pages
    git reset -q --hard FETCH_HEAD
    git clean -fdq
  fi
done
echo "could not push to gh-pages after $MAX_ATTEMPTS attempts" >&2
exit 1
