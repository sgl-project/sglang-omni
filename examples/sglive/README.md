# SGLive

Talk to your computer: you speak, an agent looks at the screen and operates a browser or the real macOS or Windows desktop, and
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

The script runs with `HF_HUB_OFFLINE=1`, so download every model into `$WORK_DIR/hf` first, including the ASR draft
model `wilsonzheng0327/Qwen3-ASR-1.7B-dflash` that Qwen3-ASR loads on CUDA.

Gateway and client, from this folder, on the machine whose screen should be operated:

```bash
pip install playwright httpx fastapi "pydantic>=2.7" "uvicorn[standard]" websockets pillow anthropic
playwright install chromium
python -m uvicorn gateway.server:app --port 8900      # then open http://127.0.0.1:8900
```

If the models are on another machine, forward the ports first
(`ssh -N -L 28900:127.0.0.1:28900 -L 28902:127.0.0.1:28902 -L 28903:127.0.0.1:28903 <box>`).

Environment:

* `EXECUTOR_BASE_URL`, `EXECUTOR_MODEL`: the router and fast path (default Qwen3.8-27B on :28903).
* Set `EXECUTOR_API_KEY` to the raw token if the Chat Completions server requires Bearer authentication. Both the router and the screenshot executor use it for requests to `EXECUTOR_BASE_URL` in line and tools modes. Leave it unset for servers without authentication. ASR, realtime and the Anthropic SDK use separate connections.
* `VISION_MODEL`: the screenshot executor. A `claude-*` name uses the Anthropic API (`ANTHROPIC_API_KEY`); anything else
  goes to `EXECUTOR_BASE_URL`. Defaults to `EXECUTOR_MODEL`.
* The router accepts Chat Completions `message.tool_calls` and Qwen XML. Multiple routing calls or a length-limited reply fall back to `look`.
* Set `EXECUTOR_STYLE=tools` for a vision model that streams function calls. The executor assembles argument fragments by index and pairs each result with its call ID. Coordinates accept numbers or numeric strings. Desktop clicks can omit the element description. The default executor still uses action lines.
* Set `DESKTOP=1` to operate the Mac or Windows desktop. See [Desktop setup](#desktop-setup) for permissions and additional dependencies.
* `ASR_BASE_URL`, `ASR_MODEL`, `FRONT_WS` (off by default), `START_URL`, `VOCABULARY` (names the recognizer tends to
  mangle), `HEADED=1` to watch the browser window, `DUMP_DIR` to keep screenshots and the action log.

Without a microphone: `python tests/voice_run.py ws://127.0.0.1:8900/ws <wav dir> form_confirm` plays recorded
utterances at real-time pace (`tests/make_wavs.py` synthesizes them with a Qwen3-TTS server).

## Desktop setup

Use the gateway dependencies above. Install the additional packages for the machine you want to control. Desktop mode does not need a Chromium download.

On macOS 14 or later, run these commands from this folder.

```bash
pip install pyobjc-framework-Cocoa pyobjc-framework-Quartz pyobjc-framework-ApplicationServices pyobjc-framework-ScreenCaptureKit
DESKTOP=1 python -m uvicorn gateway.server:app --host 127.0.0.1 --port 8900
```

In System Settings → Privacy & Security, give the terminal or app that launches the gateway access to Accessibility, Screen & System Audio Recording, and Input Monitoring. Restart that app after granting access. The browser requests microphone permission separately.

On Windows, use PowerShell.

```powershell
pip install pynput comtypes
$env:DESKTOP = "1"
python -m uvicorn gateway.server:app --host 127.0.0.1 --port 8900
```

Connect one client at `http://127.0.0.1:8900`. Keep the server on loopback and use a dedicated account. Desktop mode controls real applications. Screenshots include the entire display with the largest overlap with the foreground window on macOS. The configured vision service receives screenshots, actions and visible control labels. If enabled, the realtime service also receives screen frames and microphone audio. Close private windows before connecting.

On a Mac, try “打开文本编辑”, then “新建文档”, then “开始听写，今天下午三点开会” and “结束听写”. The gateway uses Accessibility for named controls and editable selections, Quartz for pointer and shortcut events, and the pasteboard when a field requires pasting. A key press, click, Esc or disconnect stops a running task. For a confirmation, keep the target in front and say “确认” or “取消”. Changes to the target can invalidate the action. Confirmation uses labels and shortcuts and cannot identify every sensitive operation.

To run checks without model services, install `pytest` and run `python -m pytest tests/test_desktop.py`. For an opt-in Mac smoke test, run `DESKTOP=1 python -m tests.macos_run`. It opens a temporary AppKit window, captures the current display in memory, types test text, operates a checkbox and posts an unmarked Escape. Keep the keyboard and mouse idle during that test.

## How it works

* **Router** (`gateway/router.py`): each utterance goes to ASR, then one text-only call decides: stop, chat, a fast
  action (open an app, a key, dictation), or a screen task. A new or revised task cancels the old one, in-flight model
  request included, and continues from the current screen.
* **Executor** (`gateway/executor.py`): screenshot → a few action lines per call, each run as soon as it is complete.
  Card games with number keys get a whole turn per call.
* **Emergency stop**: the STOP button, Esc, a physical key or click on the desktop, or saying "停" / "等等" / "stop".
* **Confirmation** pauses actions recognized as send, submit, delete or pay, and in browser mode Enter in a form that posts. Only a
  plain yes ("确认", "yes") approves; any other reply declines and is not taken as a new request. The browser mode also
  accepts a button click.
* **Isolation**: in browser mode the gateway drives only the Chromium it launched, with an empty profile. `DESKTOP=1`
  operates your real desktop; run it on a machine and account you are willing to hand over.

## Known limitations

* The gateway's VAD advances on incoming audio. The web client streams continuously; a client that stops sending in
  the middle of a sound leaves the executor paused until audio resumes.
* Natural pauses longer than 0.6 s split one spoken request into several tasks, each replacing the last.
* Rare names are often misheard (for example "SGLang"); `VOCABULARY` helps the executor fix them only when it can
  recognize the mangled form.
* The MiniCPM-o front does not know what the executor did (see gap 2 in [docs/GAPS.md](docs/GAPS.md)), so its words
  can contradict the actions, and frames can hit `buffer_overflow` at the default frame period.
* The executor's final answer is the model's claim and can disagree with the page.
* If the isolated browser page is closed, restart the gateway.

## Results, gaps

* Measured latency, executor model bench and what is not verified: [docs/RESULTS.md](docs/RESULTS.md)
* What sglang-omni lacks for this to be a first-class feature: [docs/GAPS.md](docs/GAPS.md)
