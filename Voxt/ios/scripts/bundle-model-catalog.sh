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
# A catalog that offers the 0.8B offers the files coreai-08b.sha256 pins, no others.
if grep -q '"coreai-08b/' "$catalog"; then
	python3 -I - "$catalog" "$(dirname "$0")/coreai-08b.sha256" <<'EOF' || exit 1
import json, sys

with open(sys.argv[1], encoding="utf-8") as f:
    files = json.load(f)["files"]
with open(sys.argv[2], encoding="utf-8") as f:
    pins = dict(line.split()[::-1] for line in f if not line.startswith("#"))
found = {p: v["sha256"] for p, v in files.items() if p.startswith("coreai-08b/")}
wrong = sorted(p for p in pins.keys() | found.keys() if pins.get(p) != found.get(p))
if wrong:
    sys.exit("error: VOXT_MODEL_CATALOG has another Qwen3.5-0.8B than coreai-08b.sha256: " + ", ".join(wrong))
EOF
fi
cp "$catalog" "$out"
