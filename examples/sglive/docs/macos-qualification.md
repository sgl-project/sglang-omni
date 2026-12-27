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

## Live pipeline qualification

Use two clean worktrees on the same Mac with identical Python dependencies,
permissions, display layout and model endpoints. Grant Screen Recording and
Accessibility to the terminal running the gateway. This runner operates the
real foreground desktop. Use an isolated test account and close sensitive windows.

Provide a fixture JSON file next to a 16 kHz mono signed 16-bit PCM WAV.

```json
{
  "wav": "request.wav",
  "transcript": "Type hello into the test document",
  "scripted_actions": ["type hello", "done finished"],
  "prepare": ["/absolute/path/to/prepare-fixture", "{workdir}"],
  "check": ["/absolute/path/to/check-fixture", "{workdir}"],
  "timeout_s": 120
}
```

The prepare command must reset and focus the test application for every trial.
The check command must independently verify the resulting task and exit zero
only on success. Use the same scripts for both arms. Set `cancel_after` to an
action count for interruption trials and verify the expected partial result.
Scripted lines must match the configured line-mode grammar and fixture screen.
PCM is injected over WebSocket, so microphone and native bar latency are excluded.

From the candidate's `examples/sglive` directory, use the gateway dependency
environment and a shared YAML configuration with the desired models and endpoints.

```bash
python scripts/qualify_pipeline.py --baseline /absolute/path/to/baseline \
  --candidate /absolute/path/to/candidate --config /absolute/path/to/shared.yaml \
  --fixture /absolute/path/to/fixture.json --mode scripted --repeats 4 \
  --allow-desktop --output /absolute/path/to/scripted-report.json
python scripts/qualify_pipeline.py --baseline /absolute/path/to/baseline \
  --candidate /absolute/path/to/candidate --config /absolute/path/to/shared.yaml \
  --fixture /absolute/path/to/fixture.json --mode real --repeats 4 \
  --allow-desktop --output /absolute/path/to/real-report.json
```

Each repeat launches a fresh gateway per arm, alternates arm order, and runs
first and warm tasks on that gateway. Startup is process startup with uncontrolled
OS and model caches. The report includes source SHAs, raw events, timing
percentiles and gateway process CPU and RSS samples. A dispatch without a
posted Quartz event uses native action entry time as a fallback, including AX
actions. Inspect `event_posted` before interpreting that measurement. Draft
counts track sent replies adopted or discarded by the instrumented prefill
owner. Events delivered after a terminal response can be absent from the report.
Test permission revocation, secure fields, display changes and clipboard
restoration separately. Separate local and remote inference results.
