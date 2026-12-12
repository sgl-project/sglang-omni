#!/usr/bin/env bash
set -euo pipefail

VOXT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${VOXT_FEDORA_OUT:-$VOXT_DIR/build/fedora}"
GO_BIN="${GO:-$(command -v go || echo "$HOME/.local/go/bin/go")}"

if [[ ! -x "$GO_BIN" ]]; then
  echo "error: go binary not found (set GO=/path/to/go)" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

echo "==> Building Voxt Fedora GUI (CUDA catalog)..."
(cd "$VOXT_DIR" && CGO_ENABLED=0 "$GO_BIN" build -tags cuda -o "$OUT_DIR/voxt.tmp" ./app)
mv -f "$OUT_DIR/voxt.tmp" "$OUT_DIR/voxt"

echo "==> Building Linux voxtnew-helper..."
(cd "$VOXT_DIR" && CGO_ENABLED=0 "$GO_BIN" build -o "$OUT_DIR/voxtnew-helper.tmp" ./cmd/voxtnew-helper)
mv -f "$OUT_DIR/voxtnew-helper.tmp" "$OUT_DIR/voxtnew-helper"

echo "==> Linking CUDA omni runtime..."
ln -sfn "$VOXT_DIR/cuda-runtime" "$OUT_DIR/omni"

cp -f "$VOXT_DIR/internal/trayicon/voxt.png" "$OUT_DIR/voxt.png"

cat > "$OUT_DIR/run-voxt.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
DIR="\$(cd "\$(dirname "\$0")" && pwd)"
export VOXTNEW_HELPER="\$DIR/voxtnew-helper"
export VOXTNEW_OMNI_RUNTIME="\$DIR/omni"
# On GNOME Wayland, run GTK via XWayland when DISPLAY is available so floating
# recording pills and cards stay always-on-top at exact coordinates without
# stealing keyboard focus from the target app.
# A systemd user service can inherit XDG_SESSION_TYPE=tty from login.
if [[ -z "\${GDK_BACKEND:-}" && -n "\${DISPLAY:-}" && ( "\${XDG_SESSION_TYPE:-}" == "wayland" || -n "\${WAYLAND_DISPLAY:-}" ) && "\${XDG_CURRENT_DESKTOP:-}" == *GNOME* ]]; then
  export GDK_BACKEND=x11
fi
exec "\$DIR/voxt" "\$@"
EOF
chmod +x "$OUT_DIR/run-voxt.sh"

echo "==> Done! Launch with:"
echo "    $OUT_DIR/run-voxt.sh"
