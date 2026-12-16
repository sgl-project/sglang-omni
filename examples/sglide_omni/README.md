# SGLide-Omni

Talk to your computer: you speak, an agent looks at the screen and operates a browser or the real Windows desktop, and
you can change your mind or stop it at any time by voice. Speech recognition, intent routing and the optional
full-duplex front are served by sglang-omni / SGLang; the screen executor takes any OpenAI-compatible vision model or a
Claude model.

```
 mic ─► web client ─ws─► gateway ─┬─► Qwen3-ASR       /v1/audio/transcriptions (what the user said)
 screen, captions ◄──────────────┤ ├─► Qwen3.8-27B     /v1/chat/completions     (intent routing, fast path)
                                  │ ├─► vision model    screenshot (+ UI tree)  → action lines (VISION_MODEL)
                                  │ ├─► MiniCPM-o 4.5   /v1/realtime             (optional full-duplex front, FRONT_WS)
                                  │ └─► Playwright Chromium (fresh profile), or the desktop with DESKTOP=1
```

The cascade is the point: every stage is a separate OpenAI-compatible endpoint, so swapping a model is a config change.

## Run

Model services (one GPU box; ports are loopback only):

```bash
WORK_DIR=/path/to/work bash scripts/serve_models.sh   # MiniCPM-o :28900, Qwen3-ASR :28902, Qwen3.8-27B :28903
```

Gateway and client, from this folder, on the machine whose screen should be operated:

```bash
pip install playwright httpx fastapi "uvicorn[standard]" websockets pillow anthropic pynput comtypes
playwright install chromium
python -m uvicorn gateway.server:app --port 8900      # then open http://127.0.0.1:8900
```

If the models are on another machine, forward the ports first
(`ssh -N -L 28900:127.0.0.1:28900 -L 28902:127.0.0.1:28902 -L 28903:127.0.0.1:28903 <box>`).

Environment:

* `EXECUTOR_BASE_URL`, `EXECUTOR_MODEL`: the router and fast path (default Qwen3.8-27B on :28903).
* `VISION_MODEL`: the screenshot executor. A `claude-*` name uses the Anthropic API (`ANTHROPIC_API_KEY`); anything else
  goes to `EXECUTOR_BASE_URL`. Defaults to `EXECUTOR_MODEL`.
* `DESKTOP=1`: operate the real Windows desktop instead of the isolated browser. Any physical key or click stops the task.
* `ASR_BASE_URL`, `ASR_MODEL`, `FRONT_WS` (off by default), `START_URL`, `VOCABULARY` (names the recognizer tends to
  mangle), `HEADED=1` to watch the browser window, `DUMP_DIR` to keep screenshots and the action log.

Without a microphone: `python tests/voice_run.py ws://127.0.0.1:8900/ws <wav dir> form_confirm` plays recorded
utterances at real-time pace (`tests/make_wavs.py` synthesizes them with a Qwen3-TTS server).

## How it works

* **Router** (`gateway/router.py`): each utterance goes to ASR, then one text-only call decides: stop, chat, a fast
  action (open an app, a key, dictation), or a screen task. A new or revised task cancels the old one, in-flight model
  request included, and continues from the current screen.
* **Executor** (`gateway/executor.py`): screenshot → a few action lines per call, each run as soon as it is complete.
  Card games with number keys get a whole turn per call.
* **Emergency stop**: the STOP button, Esc, a physical key or click on the desktop, or saying "停" / "等等" / "stop".
* **Confirmation**: send / submit / delete / pay controls pause for a spoken and on-screen confirmation.
* **Isolation**: in browser mode the gateway drives only the Chromium it launched, with an empty profile. `DESKTOP=1`
  operates your real desktop; run it on a machine and account you are willing to hand over.

## Results, gaps

* Measured latency, executor model bench and what is not verified: [docs/RESULTS.md](docs/RESULTS.md)
* What sglang-omni lacks for this to be a first-class feature: [docs/GAPS.md](docs/GAPS.md)
