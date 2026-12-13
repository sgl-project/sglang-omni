# Voxt on Fedora Linux (CUDA)

Native Fedora Workstation (GNOME Wayland) build of Voxt backed by a local CUDA Qwen3-ASR + Silero VAD runtime (tested on Fedora 43 + NVIDIA RTX 2070 Super, Turing `sm_75`).

## Architecture

1. **GUI & Core (`voxt`)**: Pure Go + vendored MyGo Linux backend (`GTK 3 + WebKitGTK + libappindicator3 + libsecret`, loaded via `purego` without CGO).
2. **Linux Helper (`cmd/voxtnew-helper`)**: Pure Go implementation of Helper Protocol 1 over stdin/stdout JSON lines:
   - Audio capture via PipeWire (`pw-record` / `pactl`, including system output `.monitor` capture)
   - Global shortcuts (including modifier-only chords like Right Option/Alt, double-tap, long-press, cancel) via `/dev/input/event*`
   - Paste & selection via Wayland clipboard (`wl-copy` / `wl-paste`) and `/dev/uinput`
   - System output mute claims & recovery via `pactl`
3. **CUDA Speech Runtime (`cuda-runtime/`)**: Supervised Python 3.12 + PyTorch CUDA (`cu126`, FP16 + SDPA for Turing `sm_75+`) server implementing Voxt's `omni` HTTP/WebSocket protocol:
   - `POST /v1/audio/transcriptions` (SSE stream with heartbeats)
   - `WS /v1/realtime` (live preview + `transcription.done`)
   - `POST /v1/vad/speech_timestamps` and `WS /v1/vad/stream` (Silero VAD v6 ONNX on CPU)

## Prerequisites for this draft

The build script compiles the GUI and helper. It expects a local Python environment in `cuda-runtime/.venv` and previously downloaded model weights. It does not configure device permissions or install a desktop entry. The tested setup uses Toshy and GNOME Window Calls Extended.

**Credential storage** — This experimental version falls back to a plaintext JSON file in the user data directory if `secret-tool` is unavailable or fails to store a credential. Avoid saving API keys in this build.

## Build & Run

```bash
cd Voxt
./scripts/build-fedora.sh
./build/fedora/run-voxt.sh
```

If you have installed the desktop entry, launch **Voxt** from the GNOME application menu (`~/.local/share/applications/voxt.desktop`).

## Smoke & E2E Tests

```bash
# Full packaged app smoke test (helper + CUDA runtime + SQLite library)
./build/fedora/run-voxt.sh --smoke /tmp/voxt-smoke

# Live CUDA ASR + Silero VAD E2E test against sample-zh-en.wav
VOXTNEW_LINUX_CUDA_E2E=1 go test -tags cuda -v -run TestLinuxCUDARuntimeE2E ./internal/omni
```

## Notes for RTX 2070 Super (8 GB VRAM, `sm_75`)

- Uses `torch.float16` + PyTorch SDPA (`attn_implementation="sdpa"`) for native Turing FP16 Tensor Core acceleration without FlashAttention-2 (`sm_80+`) errors.
- `Qwen3-ASR 0.6B` uses ~1.8 GB VRAM; `Qwen3-ASR 1.7B` uses ~4.5 GB VRAM.
- Silero VAD runs on CPU via ONNX Runtime so the full 8 GB VRAM stays available for ASR.
- Global hotkeys and synthetic paste require read access to keyboard devices under `/dev/input/event*` and write access to `/dev/uinput`.

## GNOME and Toshy

The launcher uses GTK on XWayland on GNOME Wayland when `DISPLAY` is available. The recording capsule and answer card open without taking keyboard focus from the app you are dictating into. The helper uses the GNOME Window Calls Extended extension, when available, to identify that app and choose its paste shortcut. For Warp and other recognized terminals it uses Ctrl+Shift+V, and for editors it uses Ctrl+V.

Voxt listens to the input events delivered by Toshy and reopens its virtual keyboard after a Toshy reload. The Right Option binding uses the Right Alt event. The helper's separate paste device sends native shortcuts without going through Toshy's application remaps. The dictation shortcut ignores Wayland's persistent primary selection. Selection-based actions can read the current selection via the target app's Copy shortcut when their copy policy allows it.
