#!/usr/bin/env bash
# Checks that an SGLive runtime works where it is: everything that --desktop
# needs loads, and the gateway starts, says so, and ends with its input. It
# reads no screen and asks for no permission.
#
#   scripts/sglive/check.sh DIR   # DIR/bin/python3.12
set -euo pipefail

python="${1:?the directory of the runtime}/bin/python3.12"
# Only these variables: the release build has secrets in others.
run() { env -i HOME="$HOME" TMPDIR="${TMPDIR:-/tmp}" PATH=/usr/bin:/bin "$python" -I -B "$@"; }

run -c '
from gateway import config
config.settings = config.from_command_line(["--desktop", "--no-status-bar"])
import gateway.desktop.permissions, gateway.server
'
pipes="$(mktemp -d)"
trap 'rm -rf "$pipes"' EXIT
mkfifo "$pipes/input"
# Port 9 has no model server.
unused=http://127.0.0.1:9/v1
run -m gateway --supervised --client-screen --executor-base-url "$unused" --asr-base-url "$unused" \
  <"$pipes/input" >"$pipes/output" 2>"$pipes/errors" &
gateway=$!
exec 3>"$pipes/input"
printf '{"token": "%s"}\n' "$(openssl rand -hex 16)" >&3
for ((tenths = 0; tenths < 600; tenths++)); do
  [[ -s "$pipes/output" ]] && break
  kill -0 "$gateway" 2>/dev/null || break
  sleep 0.1
done
exec 3>&-
status=0
wait "$gateway" || status=$?
ready="$(cat "$pipes/output")"
if ((status)) || [[ ! "$ready" =~ ^\{\"event\":\ \"ready\",\ \"port\":\ [1-9][0-9]*\}$ ]]; then
  cat "$pipes/errors" >&2
  echo "the gateway did not start and end as it should: exit $status, output: $ready" >&2
  exit 1
fi
