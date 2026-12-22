#!/bin/sh
# Xcode build phase of project.local.yml, before signing: bundles VOXT_MODEL_CATALOG as catalog.json and, if
# set, VOXT_MODEL_CATALOG_SMALL as catalog-small.json. Unset, what an earlier build left in the build folder is
# removed. The base URL and the catalog come together.
set -eu
out="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH"
rm -f "$out/catalog.json" "$out/catalog-small.json"
base="${VOXT_MODEL_BASE_URL:-}" catalog="${VOXT_MODEL_CATALOG:-}" small="${VOXT_MODEL_CATALOG_SMALL:-}"
[ -z "$base$catalog$small" ] && exit 0
if [ -z "$base" ] || [ -z "$catalog" ] || [ ! -f "$catalog" ]; then
	echo "error: set VOXT_MODEL_BASE_URL and VOXT_MODEL_CATALOG (an existing catalog.json) together, or neither" >&2
	exit 1
fi
if [ -n "$small" ]; then cp "$small" "$out/catalog-small.json"; fi
cp "$catalog" "$out/catalog.json"
