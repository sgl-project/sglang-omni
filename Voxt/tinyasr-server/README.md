# tinyasr-server

Supervised local HTTP/SSE speech-to-text server wrapping [`dkaraush/tinyasr`](https://github.com/dkaraush/tinyasr) for Voxt.

## Protocol

Implements the Omni loopback HTTP protocol used by Voxt's `internal/omni` client:

- CLI flags: `--supervised --host 127.0.0.1 --port 0 --model-directory <dir> --model-kind tinyasr`
- Stdout readiness event: `{"event":"ready","port":<port>}`
- Stdin shutdown command: `{"command":"shutdown"}`
- HTTP endpoints: `GET /health`, `GET /v1/models`, `POST /v1/audio/transcriptions`

## Build

```bash
bash scripts/build-tinyasr.sh
```

The script performs a sparse checkout of `dkaraush/tinyasr` into `Voxt/build/deps/`, builds the release binary, and stages `resources/darwin-arm64/omni/bin/tinyasr_server`.

## License Notice

`dkaraush/tinyasr` and its `TelegramMessenger/TinyASR` model weights are distributed under **GPL-3.0-or-later** (with an App Store exception). `tinyasr_server` is built and executed as an independent optional subprocess separate from Voxt's Apache-2.0 application binary.
