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
* Set `EXECUTOR_PREFILL=1` to prefill screenshots while a click settles. In browser mode, in line style, with a non-Claude model, the executor sends each new frame with the next step's prompt and `max_tokens=1`, keeping at most two in flight. The next step that sends one of those frames reuses its KV cache.
* Set `EXECUTOR_STYLE=tick` to hand every request, word for word, to the streaming tick policy instead of the router and screenshot executor: it watches a phone-sized page as video and decides every 0.2 s (see [Tick executor](#tick-executor)). `TICK_BASE_URL` and `TICK_MODEL` name its server (default `http://127.0.0.1:28904/v1`, `gui-duplex-agent-tick`). Browser only.
* Set `DESKTOP=1` to operate the Mac or Windows desktop. See [Desktop setup](#desktop-setup) for permissions and additional dependencies.
* `ASR_BASE_URL`, `ASR_MODEL`, `FRONT_WS` (off by default), `START_URL`, `VOCABULARY` (names the recognizer tends to
  mangle), `HEADED=1` to watch the browser window (with the status bar of [Desktop setup](#desktop-setup)), `DUMP_DIR` to keep screenshots and the action log.
* `MEMORY_RECENT_EVENTS` (16) and `MEMORY_BUDGET_CHARACTERS` (2000): how many of the newest session events are kept word for word, which is all the router reads, and the size limit of the whole session context that the executor reads. A larger limit keeps more of a long session in view and makes the executor's prompt longer; see the session memory section of [docs/RESULTS.md](docs/RESULTS.md).
* Set `SPECULATE=1` to start the first screenshot step while the router decides. It acts only when the route is `look` on a finished utterance and is discarded otherwise, at the cost of one extra executor request per discarded utterance.

Without a microphone: `python tests/voice_run.py ws://127.0.0.1:8900/ws <wav dir> form_confirm` plays recorded
utterances at real-time pace (`tests/make_wavs.py` synthesizes them with a Qwen3-TTS server).

## Tick executor

The screenshot executor works in turns: screenshot, reply, act, look again. What appears and is gone between two
screenshots never reaches it. The tick executor (`gateway/tick.py`) runs a policy trained for a live screen,
[gui-duplex-agent-tick-r3991-it120](https://huggingface.co/gui-duplex-agent/gui-duplex-agent-tick-r3991-it120), a
Qwen3-VL-4B fine-tune. Every 0.2 s the page's newest screencast frame joins a window of the last 4. When the previous
request has returned, the policy gets the request, its event log (earlier actions and memos with their times) and the
window, and answers `<ANSWER>WAIT, an action or COMPLETE</ANSWER><MEMO>a short note</MEMO>`; otherwise the tick is
skipped. The reply is streamed and the action runs as soon as `</ANSWER>` arrives, while the memo is still decoding.
The page is a 360 x 800 phone screen with touch input, the screen the policy was trained on.

```bash
python -m sglang.launch_server --model-path gui-duplex-agent/gui-duplex-agent-tick-r3991-it120 \
    --served-model-name gui-duplex-agent-tick --dtype bfloat16 --mem-fraction-static 0.3 \
    --context-length 65536 --max-running-requests 16 --host 127.0.0.1 --port 28904
EXECUTOR_STYLE=tick START_URL="file://$PWD/testpage/call.html" python -m uvicorn gateway.server:app --port 8900
```

Without the gateway, on any page:

```bash
python -m gateway.tick "The courier will call any second now. Answer the call." \
    --start-url testpage/call.html --base-url http://127.0.0.1:28904/v1 --out episode.json
```

`testpage/call.html` rings `?at=` milliseconds after it loads (3000 by default) and can be answered only while the
call is on screen, `?for=` milliseconds (1200). `bench/tick_vs_turn.py` plays it with the tick policy and the
turn-based executor at the same time over several seeds and records them side by side; `testpage/code.html`, a
sign-in code shown for a moment, is its other page.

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

Desktop mode shows a status bar above the Dock or the taskbar, over every window: one line for what was heard and one for what the agent is doing, including a confirmation it is waiting for. On macOS it follows the screen that the frontmost application's window is on, which is the one the executor captures; on Windows it stays on the primary monitor. The bar takes no click and no focus, and screenshots leave it out (on Windows this needs Windows 10 version 2004 or later, and Python's tkinter). Set `STATUS_BAR=0` to run without it. Browser mode shows the same bar when the browser has a window of its own (`HEADED=1`), which covers the client page as an application does. That needs `pyobjc-framework-Cocoa` and `pyobjc-framework-Quartz` on macOS and tkinter on Windows; without them, and on Linux, the browser runs without the bar. A headless browser gets none: the client page mirrors it and shows the captions.

Connect one client at `http://127.0.0.1:8900`. Keep the server on loopback and use a dedicated account. Desktop mode controls real applications. Screenshots include the entire display with the largest overlap with the foreground window on macOS. The configured vision service receives screenshots, actions and visible control labels. If enabled, the realtime service also receives screen frames and microphone audio. Close private windows before connecting.

On a Mac, try “打开文本编辑”, then “新建文档”, then “开始听写，今天下午三点开会” and “结束听写”. The gateway uses Accessibility for named controls and editable selections, Quartz for pointer and shortcut events, and the pasteboard when a field requires pasting. A key press, click, Esc or disconnect stops a running task. For a confirmation, keep the target in front and say “确认” or “取消”. Changes to the target can invalidate the action. Confirmation uses labels and shortcuts and cannot identify every sensitive operation.

To run checks without model services, install `pytest` and run `python -m pytest tests/test_desktop.py tests/test_session_memory.py tests/test_status_bar.py`. For an opt-in Mac smoke test, run `DESKTOP=1 python -m tests.macos_run`. It opens a temporary AppKit window, captures the current display in memory, types test text, operates a checkbox and posts an unmarked Escape. Keep the keyboard and mouse idle during that test.

## How it works

* **Router** (`gateway/router.py`): each utterance goes to ASR, then one text-only call decides: stop, chat, a fast
  action (open an app, a key, dictation), or a screen task. A new or revised task cancels the old one, in-flight model
  request included, and continues from the current screen. The router call carries a priority, so on a server started
  with `--enable-priority-scheduling` it does not wait behind queued executor steps. Run that server on sglang 1.0.1 or later
  (`LLM_PYTHON` in `scripts/serve_models.sh`): 1.0.0 reuses no prefix of a request that carries a screenshot.
* **Executor** (`gateway/executor.py`): screenshot → a few action lines per call, each run as soon as it is complete.
  Card games with number keys get a whole turn per call.
* **Session memory** (`gateway/memory.py`): what was said and done in the session so far. The newest events stay word for word, and the router reads only those, as before. The executor reads all of it: an older request folds to its instruction, in full, and one line for its outcome, and consecutive dictation folds to one line. Over the size limit the memory gives up interrupted requests first, then dictation, then the detail of outcomes (a finished request keeps a `you: done` line), and the oldest instructions last. No model is called for this. The memory is cleared when the last client disconnects.
* **Status bar** (`gateway/bar.py`): in desktop mode the page with the captions is behind the application being operated, so a small process of its own draws them above every window. The gateway sends it the events it sends the client. A browser started with `HEADED=1` gets the same bar.
* **Emergency stop**: the STOP button, Esc, a physical key or click on the desktop, or saying "停" / "等等" / "stop".
* **Confirmation** pauses actions recognized as send, submit, delete or pay. The browser mode also accepts a button click.
* **Isolation**: in browser mode the gateway drives only the Chromium it launched, with an empty profile. `DESKTOP=1`
  operates your real desktop; run it on a machine and account you are willing to hand over.

## Results, gaps

* Measured latency, executor model bench and what is not verified: [docs/RESULTS.md](docs/RESULTS.md)
* What sglang-omni lacks for this to be a first-class feature: [docs/GAPS.md](docs/GAPS.md)
