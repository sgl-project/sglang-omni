#!/bin/sh
# Xcode build phase of project.local.yml, before signing: bundles VOXT_MODEL_CATALOG as catalog.json. Unset, the
# catalog an earlier build left in the same build folder is removed. The base URL and the catalog come together.
set -eu
out="$TARGET_BUILD_DIR/$UNLOCALIZED_RESOURCES_FOLDER_PATH/catalog.json"
rm -f "$out"
base="${VOXT_MODEL_BASE_URL:-}" catalog="${VOXT_MODEL_CATALOG:-}"
[ -z "$base$catalog" ] && exit 0
if [ -z "$base" ] || [ -z "$catalog" ] || [ ! -f "$catalog" ]; then
	echo "error: set VOXT_MODEL_BASE_URL and VOXT_MODEL_CATALOG (an existing catalog.json) together, or neither" >&2
	exit 1
fi
cp "$catalog" "$out"
