#!/usr/bin/env bash
# Local fixtures only. No panel activation, microphone access, hotkeys or network.
set -euo pipefail
cd "$(dirname "$0")/../search-panel"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
flags=(-swift-version 5 -warnings-as-errors -parse-as-library -target arm64-apple-macos15)
xcrun swiftc "${flags[@]}" State.swift tests/LastRoute.swift -o "$tmp/state"
"$tmp/state" > "$tmp/messages.jsonl"
python3 - "$tmp/messages.jsonl" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    events = [json.loads(line) for line in f]
assert [msg["Op"] for msg in events] == ["query", "cancel", "stop", "query", "cancel", "stop"]
assert [msg["Request"]["Query"] for msg in events if msg["Op"] == "query"] == [
    "follow up",
    "complete question",
]
PY
xcrun swiftc "${flags[@]}" -D PANEL_TEST ./*.swift tests/PanelDrag.swift -o "$tmp/panel"
"$tmp/panel"
echo "Voice Search tests passed"
