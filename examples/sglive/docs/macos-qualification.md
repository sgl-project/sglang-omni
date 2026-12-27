# SGLive macOS qualification

Run from examples/sglive on an Apple Silicon Mac with uv and the repository's desktop dependencies installed.

```bash
uv run --no-project --python 3.12 --with pytest --with httpx --with 'pydantic>=2.7' \
  --with pyyaml --with fastapi --with uvicorn --with websockets --with pillow \
  --with playwright==1.58.0 --with anthropic --with pyobjc-framework-Cocoa \
  --with pyobjc-framework-Quartz --with pyobjc-framework-ApplicationServices \
  --with pyobjc-framework-ScreenCaptureKit python scripts/qualify_macos.py --output qualification.json
```

Install the matching Playwright Chromium browser first using the same environment with `python -m playwright install chromium` in place of the script invocation. The runner reports test correctness and elapsed test time per phase. It does not measure live task latency or establish a speedup.

For live qualification, compare fresh baseline and candidate gateway launches in interleaved order on the same Mac. Keep the models, endpoints, task inputs, permissions and concurrency identical. Record startup, memory, speech-to-first-action, action intervals, errors and task correctness. Test interruption, permission revocation, secure fields and clipboard restoration manually. Separate local Apple Silicon inference from remote inference.
