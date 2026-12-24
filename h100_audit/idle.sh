#!/usr/bin/env bash
set -euo pipefail
cards=$(nvidia-smi --query-gpu=name --format=csv,noheader)
[[ $(grep -c H100 <<< "$cards") == 2 && $(wc -l <<< "$cards") == 2 ]]
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$apps" ]]; then
  echo "::error::GPU already has active compute processes. Leaving it untouched."
  exit 1
fi
