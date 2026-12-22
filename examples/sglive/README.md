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
SGLIVE_DEVICE=xpu WORK_DIR=/path/to/work bash scripts/serve_models.sh   # the same services on six Intel XPUs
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
  goes to `VISION_BASE_URL`, which defaults to `EXECUTOR_BASE_URL`. `VISION_MODEL` defaults to `EXECUTOR_MODEL`.
* The router accepts Chat Completions `message.tool_calls` and Qwen XML. Multiple routing calls or a length-limited reply fall back to `look`.
* Set `EXECUTOR_STYLE=tools` for a vision model that streams function calls. The executor assembles argument fragments by index and pairs each result with its call ID. Coordinates accept numbers or numeric strings. Desktop clicks can omit the element description. The default executor still uses action lines.
* Set `EXECUTOR_PREFILL=1` to prefill screenshots while a click settles. In browser mode, in line style, with a non-Claude model, the executor sends each new frame with the next step's prompt and `max_tokens=1`, keeping at most two in flight. The next step that sends one of those frames reuses its KV cache.
* Set `DESKTOP=1` to operate the Mac or Windows desktop. See [Desktop setup](#desktop-setup) for permissions and additional dependencies.
* `ASR_BASE_URL`, `ASR_MODEL`, `FRONT_WS` (off by default), `START_URL`, `VOCABULARY` (names the recognizer tends to
  mangle), `HEADED=1` to watch the browser window (with the status bar of [Desktop setup](#desktop-setup)), `DUMP_DIR` to keep screenshots and the action log, `CLICK_MARK=1` to leave a ring on the page where the last click landed (browser mode).
* `FRONT_VOICE_DIR`: a folder of voices for the front, offered in the voice selector of the [Intel XPU web client](#intel-xpu-web-client). Each PCM16 WAV in it (8-48 kHz,
  more than 0 and at most 30 s, at most 1 MiB) is one voice named after its file; MiniCPM-o 4.5 ships some in its `assets/`
  folder. `FRONT_VOICE`: the WAV the front starts with. Unset, the front speaks in the model's own voice. A voice is sent as
  the session's `reference_audio`, to the front server only.
* `START_URL`: the page the browser opens at startup, the bundled form by default. Set it empty to start without a browser.
* `MEMORY_RECENT_EVENTS` (16) and `MEMORY_BUDGET_CHARACTERS` (2000): how many of the newest session events are kept word for word, which is all the router reads, and the size limit of the whole session context that the executor reads. A larger limit keeps more of a long session in view and makes the executor's prompt longer; see the session memory section of [docs/RESULTS.md](docs/RESULTS.md).
* Set `SPECULATE=1` to start the first screenshot step while the router decides. It acts only when the route is `look` on a finished utterance and is discarded otherwise, at the cost of one extra executor request per discarded utterance.
* Set `LISTEN_AHEAD=1` (browser mode only) to draft the first step from partial transcripts while the user is still talking. The draft runs once the utterance ends if it still matches the final transcript and the page; a step that could submit, send or delete never runs from a draft. Use it together with `SPECULATE=1`: alone, the first action comes sooner but the whole task takes longer. It needs about 1.6x the model calls of `SPECULATE=1` per voice request, and a speech recognizer that serves requests concurrently: with one that takes them one at a time, a partial still running when the user stops delays the final transcript.

## Intel XPU web client

`client_xpu/index.html`, served at `http://127.0.0.1:8900/xpu`, shows only what the gateway reports. The original page, `client/index.html` at `http://127.0.0.1:8900`, is unchanged.

* **Browser**: the selector lists the Playwright engines installed next to the gateway, plus attaching to a Chromium-based browser that you started with `--remote-debugging-port=9222`. Only Chromium was tested, launched and attached; Firefox and WebKit are listed when installed. Attaching is limited to an address on 127.0.0.1 and operates that browser's real profile, so use a dedicated one. `Connect` replaces the operated browser, `Go` opens an address in it, and a click on a tab brings that tab to the front. `Disconnect` closes a launched browser and only detaches from an attached one. Without a browser the voice conversation goes on, and spoken or typed tasks are not acted on; the page says so once. The page title, address and the time since the screen last changed sit under the picture; an unchanged screen is not sent again.
* **Listening**: `Start listening` asks for the microphone and `Stop listening` releases it without ending the session; what you said before stopping is still acted on. The meter is the level of the captured audio, and the line under it says whether audio is reaching the gateway. A denied permission or a missing device is reported there.
* **Voice** (with `FRONT_WS`): the selector lists `Model default` and the voices of `FRONT_VOICE_DIR`, and the pill next to it says whether the front speaks in the chosen one. MiniCPM-o reads its reference voice only when a session opens, so a change reopens the front session, which takes about 2 s and drops what the front heard so far; the session memory of the router and executor stays. `Play sample` plays the chosen voice's recording. `Use a recording…` converts a file the browser can decode into 16 kHz mono WAV, at most its first 30 s, and the gateway keeps it in memory until it restarts, as `<name> (uploaded)`. A voice the front refuses is undone, and the page shows the reason.
* **Subtitles**: with `LIVE_CAPTION_S=1`, the speech so far is transcribed about once a second while you speak, for display. It is off by default, because it sends the recognizer one more request per second of speech. The transcript that is acted on replaces it in the same bubble. The front's reply text is appended to one bubble per reply as it is spoken.
* **Timing**: each request lists the seconds from the end of speech to the transcript, the task, the first action, the first spoken audio and the result, from the gateway's own clock.
* The page reconnects by itself when the gateway restarts. `Clear session` stops the task and empties the session memory.

Client messages over `/ws`: `text`, `stop`, `mic_off`, `confirm`, `goto` (`url`), `browser` (`engine`, `address`), `browser_close`, `tab` (`index`), `voice` (`voice`, empty for the model's own), `voice_upload` (`name`, `wav` in base64), `voice_sample` (`voice`), `reset`, and binary 16 kHz PCM. The gateway opens with a `session` event (models, browser choices and state, voices), reports `browser` and `voice` state changes, answers `voice_sample` to the asking client only, sends `no_browser` for a request it could not act on, and marks each front reply with `front_response`.

Without a microphone: `python tests/voice_run.py ws://127.0.0.1:8900/ws <wav dir> form_confirm` plays recorded
utterances at real-time pace (`tests/make_wavs.py` synthesizes them with a Qwen3-TTS server). It prints the latency from the end of speech to the first action, and with the same `CDP_PORT` as the gateway's, `form_confirm`, `form_interrupt_stop`, `wiki` and `wiki_interrupt` end with `RESULT PASS` or `FAIL` read from the page. Start a new gateway for every judged run: the page and the latency samples of an earlier run stay in it.

## Intel XPU, step by step

Validated on Linux with six 24 GB Intel Arc Pro B60 cards (compute runtime 26.27.39122.11, Level Zero 1.28.0), `torch==2.14.0+xpu` and SGLang 1.0.0 for the models, and Python 3.13 with Playwright 1.55 for the gateway. Qwen3.8-27B runs TP4 on cards 0-3, the MiniCPM-o thinker on card 4, and its other stages and Qwen3-ASR on card 5. The [XPU recipe](../../docs/other_platforms/installation_xpu.md#sglive-voice-computer-use-six-xpus) explains each flag.

1. Choose a folder with about 80 GB free for the environment, models, Hugging Face cache and logs:

   ```bash
   export W=/path/to/sglive
   mkdir -p $W/src $W/models $W/hf
   git clone https://github.com/sgl-project/sglang-omni.git $W/src/sglang-omni
   ```

2. Create the model environment at `$W/venv` as the [XPU installation guide](../../docs/other_platforms/installation_xpu.md) describes: sglang-omni with `scripts/xpu/install_xpu.sh`, then SGLang v1.0.0 from source. Do not source oneAPI. Then check that it sees the cards:

   ```bash
   $W/venv/bin/python -c "import torch; print(torch.__version__, torch.xpu.device_count())"   # 2.14.0+xpu, and 6 or more
   ```

3. Download the models into `$W`; the launch script then runs offline from there:

   ```bash
   export HF_HOME=$W/hf
   hf download Qwen/Qwen3.8-27B
   hf download Qwen/Qwen3-ASR-1.7B
   hf download openbmb/MiniCPM-o-4_5 --local-dir $W/models/MiniCPM-o-4_5
   cat $W/hf/hub/models--Qwen--Qwen3.8-27B/refs/main $W/hf/hub/models--Qwen--Qwen3-ASR-1.7B/refs/main
   head -1 $W/models/MiniCPM-o-4_5/.cache/huggingface/download/config.json.metadata
   ```

   The validated revisions are `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (52 GB), `7278e1e70fe206f11671096ffdd38061171dd6e5` (4.4 GB) and `eb4141de24550a3a1a4082f718be58f46b761728` (19 GB).

4. Start the model services in a terminal of their own. The script stays in the foreground and writes `llm.log`, `asr.log` and `minicpmo.log`, with a `.pid` file each, to `$W/logs`. `LLM_BASE_GPU`, `FRONT_GPU` and `SHARED_GPU` move the services to other cards.

   ```bash
   SGLIVE_DEVICE=xpu WORK_DIR=$W bash $W/src/sglang-omni/examples/sglive/scripts/serve_models.sh
   ```

   With a warm kernel cache all three answered after about 2 minutes. Check them from another terminal; if an HTTP proxy is set, set `NO_PROXY=127.0.0.1,localhost` first.

   ```bash
   curl -fsS http://127.0.0.1:28903/v1/models; curl -fsS http://127.0.0.1:28902/v1/models
   curl -fsS http://127.0.0.1:28900/v1/realtime/capabilities          # "native_full_duplex":true
   grep -h "set xpu device to" $W/logs/asr.log $W/logs/minicpmo.log   # every stage on an XPU card
   ```

5. Start the gateway in a second terminal. It runs on the CPU:

   ```bash
   cd $W/src/sglang-omni/examples/sglive
   pip install playwright httpx fastapi "pydantic>=2.7" "uvicorn[standard]" websockets pillow anthropic
   playwright install chromium
   FRONT_WS=ws://127.0.0.1:28900/v1/realtime FRONT_VOICE_DIR=$W/models/MiniCPM-o-4_5/assets LIVE_CAPTION_S=1 \
     python -m uvicorn gateway.server:app --host 127.0.0.1 --port 8900
   ```

   Add `FRONT_VOICE=/path/to/voice.wav` to start in a voice of your own. The front serves one session, so run one gateway per front.

6. Open `http://127.0.0.1:8900/xpu` and allow the microphone; browsers allow it on `127.0.0.1` without HTTPS. From another machine, forward the port first (`ssh -N -L 8900:127.0.0.1:8900 <xpu-host>`). The pills read `Connected: chromium`, `Voice replies: ready` and `In use`.

7. Voice: choose one in the selector. The pill reads `Applying…`, then `In use`. `Use a recording…` takes a recording of one speaker. If the browser cannot decode the file, convert it first, for example `ffmpeg -i me.m4a -ac 1 -ar 16000 me.wav`. The recording goes only to the gateway and the front server.

8. Browser: `Connect` with `Chromium` launches a fresh Chromium. To operate a browser that is already running, start a Chromium-based one with `--remote-debugging-port=9222` and a dedicated profile, choose `A running browser` and connect to `http://127.0.0.1:9222`. `Disconnect` lets the browser go.

9. Try it end to end:
   1. Ask "What is the capital of France?". The subtitles show your words, and the front answers aloud in the chosen voice.
   2. Say "Fill in the form: name Ada Lovelace, email ada@example.com, choose the Agents track", then "submit it". The actions appear on the screenshot, and the gateway asks before submitting: say "confirm" or "cancel".
   3. Choose another voice and ask again.
   4. Press `Disconnect` and ask a question: the front still answers, and the page notes that no browser is connected. `Connect` again and give it a task.

10. Unit tests run on the CPU, from this folder, with `pytest` installed; the page tests also need `node` and skip without it:

    ```bash
    python -m pytest tests -q
    ```

11. Stop the gateway with Ctrl+C, then the script, the services and their stage workers, which share one process group:

    ```bash
    kill -TERM -- -$(ps -o pgid= -p $(cat $W/logs/llm.pid) | tr -d ' ')
    ```

Troubleshooting:

* `serve_models.sh: card N is not among the M visible XPU cards`: set `LLM_BASE_GPU`, `FRONT_GPU` and `SHARED_GPU` to cards that exist.
* A service stops at startup for lack of memory: another process holds memory on its card.
* The gateway reports `front: ConnectionRefusedError` every second: the front is not up yet, or the `ssh` tunnel lacks port 28900.
* The voice pill reads `Refused`: the front rejected the recording. The note under the subtitles gives its reason, and the previous voice stays.
* `curl` to `127.0.0.1` returns an HTML 403: the request went through the proxy. Set `NO_PROXY=127.0.0.1,localhost`.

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
