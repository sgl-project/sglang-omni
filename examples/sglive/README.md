# SGLive

Talk to your computer: you speak, an agent looks at the screen and operates a browser or the real macOS or Windows desktop, and
you can change your mind or stop it at any time by voice. Speech recognition, intent routing and the optional
full-duplex front are served by sglang-omni / SGLang; the screen executor takes any OpenAI-compatible vision model or a
Claude model.

```
 mic ─► web client ─ws─► gateway ─┬─► Qwen3-ASR       /v1/audio/transcriptions (what the user said)
 screen, captions ◄──────────────┤ ├─► Qwen3.8-27B     /v1/chat/completions     (intent routing, fast path)
                                  │ ├─► vision model    screenshot (+ UI tree)  → action lines (--vision-model)
                                  │ ├─► MiniCPM-o 4.5   /v1/realtime             (optional full-duplex front, --front-ws)
                                  │ └─► Playwright Chromium (fresh profile), or the desktop with --desktop
```

The cascade is the point: every stage is a separate OpenAI-compatible endpoint, so swapping a model is a config change.

## Run

Model services (one GPU box; ports are loopback only):

```bash
WORK_DIR=/path/to/work bash scripts/serve_models.sh   # MiniCPM-o :28900, Qwen3-ASR :28902, Qwen3.8-27B :28903
```

The script runs with `HF_HUB_OFFLINE=1`, so download every model into `$WORK_DIR/hf` first, including the ASR draft
model `wilsonzheng0327/Qwen3-ASR-1.7B-dflash` that Qwen3-ASR-1.7B loads by default on CUDA.

Gateway and client, from this folder, on the machine whose screen should be operated:

```bash
pip install playwright httpx fastapi "pydantic>=2.7" "uvicorn[standard]" websockets pillow anthropic
playwright install chromium
python -m gateway      # then open http://127.0.0.1:8900
```

Use **暂停预览** to pause this page's screen preview and **恢复预览** to resume it. Pausing the preview does not stop the agent or prevent it from reading the screen.

WebSocket clients receive previews by default. Send `{"type":"hello","frames":false}` to opt out on this connection, or `true` to resume. A frame already in flight can still arrive. When nobody needs previews, the gateway skips preview screenshots and tab titles. The vision executor and the optional voice front still get the screenshots they need.

If the models are on another machine, forward the ports first
(`ssh -N -L 28900:127.0.0.1:28900 -L 28902:127.0.0.1:28902 -L 28903:127.0.0.1:28903 <box>`).

### Settings

`python -m gateway --help` lists every launch argument with its default. Only write the ones you change:

```bash
python -m gateway --port 8900 --desktop --vision-model claude-sonnet-5-5 --max-steps 40
```

Or keep them in a YAML file and run `python -m gateway --config sglive.yaml`. The names are the same, with underscores:

```yaml
desktop: true
vision_model: claude-sonnet-5-5
max_steps: 40
vocabulary: SGLang, SGLive, vLLM
```

A launch argument wins over the file. A misspelled name stops the start. API keys (`EXECUTOR_API_KEY`, `VISION_API_KEY`, `ANTHROPIC_API_KEY`) and the experimental switches written as `NAME=1` below are read from the environment; nothing else is.

* `--executor-base-url`, `--executor-model`: the router and fast path (default Qwen3.8-27B on :28903).
  For a Claude router, pass `--executor-base-url https://api.anthropic.com/v1`, a `claude-*` model as `--executor-model`, and set
  `EXECUTOR_API_KEY` to the Anthropic key; the router then omits `temperature`, which that endpoint rejects, and
  `priority`, which is for an SGLang server.
* Set `EXECUTOR_API_KEY` to the raw token if the Chat Completions server requires Bearer authentication. Both the router and the screenshot executor use it for requests to `--executor-base-url` in line and tools modes. Leave it unset for servers without authentication. ASR, realtime and the Anthropic SDK use separate connections.
* `--vision-model`: the screenshot executor. A `claude-*` name uses the Anthropic API (`ANTHROPIC_API_KEY`); anything else
  goes to `--vision-base-url`. Defaults to `--executor-model`.
* `--vision-base-url`, `VISION_API_KEY`: a separate Chat Completions server for the screenshot executor, so the vision model can run on another host than the router. `--vision-base-url` defaults to `--executor-base-url`; `VISION_API_KEY` is used only when the two differ, otherwise `EXECUTOR_API_KEY` applies.
* `--vision-reasoning`: a `reasoning_effort` (for example `low`) for a reasoning vision model. It replaces the thinking switch in the request and adds 2000 to `max_tokens`, since the thinking shares that budget. Unset by default, which leaves thinking on at DeepSeek's hosted API; `none` turns it off there and keeps the larger limit, which a long typed text needs.
* `--executor-reasoning`: the same for `--executor-model`, on the requests that carry no screenshot: the router and the `LISTEN_AHEAD` check, whose `max_tokens` does not grow with `none`. Set it to `none` when DeepSeek's hosted API serves the router, which otherwise thinks before every route.
* Set `EXPLICIT_CLICK_COUNT=1` to let the router request an explicit total of identical clicks or ordered click groups (off by default). Totals and group widths range from 2 to `--max-steps`. The executor matches ordered coordinates and model-provided names in the same tab or desktop window. For desktop `click #N`, it matches the role and native handle within the window, even when the label or button size changes. Without a handle it matches role and bounds, so resizing can reset the count and a replacement in the same place can look identical. Changes to the URL within a tab or to the page's live button text do not reset the count. Only successfully dispatched clicks advance it. Skipped inputs do not count. Failed or uncertain dispatches cancel the count. Reaching the total stops the request even if the application ignored a click. It never generates clicks. Only repeated single clicks can defer the no-effect stop. A wrong count may cut a task short or delay loop detection.
  With `LISTEN_AHEAD=1`, an accepted draft bypasses the router result, so the executor gets no `click_count` and cannot enforce the requested total for that utterance.
* The router accepts Chat Completions `message.tool_calls` and Qwen XML. Multiple routing calls or a length-limited reply fall back to `look`.
* Set `SGLIVE_CLICK_SEQUENCE_HINT=1` to report consecutive rounds of identical ordered clicks within a request. From the third round the model sees the count. A round must involve two or more distinct positions. Multiple complete rounds in a reply count separately. The count is appended to existing feedback, including `NO EFFECT` and `SMALL CHANGE`. Refreshing the macOS controls alone preserves the count. Only byte-identical consecutive screenshots trigger extra guidance about possible stalls and requested repeats. Background animation can hide a stall. The count describes inputs already executed. It cannot interrupt a reply in progress, enforce a requested limit, or determine task success. Off by default.
* Pass `--executor-style tools` for a vision model that streams function calls. The executor assembles argument fragments by index and pairs each result with its call ID. Coordinates accept numbers or numeric strings. Desktop clicks can omit the element description. The default executor still uses action lines.
* Set `SGLIVE_REVIEW_REPEAT=1` to review a possible repeat on the second step of a request (off by default). For OpenAI-compatible line mode with multi-image support, a reply starting with the first click sequence or its final click is discarded before dispatch. If the first reply contains complete identical rounds such as A B A B, the next A B is enough to trigger review. An explicitly expected group keeps its requested width. The next step uses a fresh screen and before/after crops around the last click. This costs one extra model request within the step limit and may delay an intentional repeat. The model can still choose to repeat. Tools mode and the Claude SDK are unchanged.
* Set `EXECUTOR_PREFILL=1` to prefill a screenshot while a click settles. In browser mode, in line style, with a non-Claude model, the executor sends an early frame with the next step's prompt and `max_tokens=1`. If the next step sends the same frame, it reuses its KV cache. When SGLang's `/v1/loads` shows other requests, nothing is sent, because on a busy server a prefill slows every session down.
* Set `EXECUTOR_DRAFT=1` with `EXECUTOR_PREFILL=1` to let that request write its whole reply. The next step uses the finished reply only if it would send exactly the same request, with every action check and confirmation unchanged. The step's `action` and `done` events then carry `drafted`, and `cached_tokens` is the drafted request's own count, so it is low on a hit.
* Pass `--executor-notes` for requests that need facts from several pages or desktop windows. In line style, the executor can write `note TEXT` before it leaves a page or window, and every later step of the request shows all notes. The first `tab`, `goto` or `open` away from a page or window without a note is held once to ask for one, which can cost one extra step. On the desktop, a click or shortcut that already switched windows is reported next to the notes instead, so the model can go back. Notes last for one request.
* Pass `--desktop` to operate the Mac or Windows desktop. See [Desktop setup](#desktop-setup) for permissions and additional dependencies.
* `--asr-base-url`, `--asr-model`, `--front-ws` (off by default), `--start-url`, `--vocabulary` (names the recognizer tends to
  mangle), `--headed` to watch the browser window (with the status bar of [Desktop setup](#desktop-setup)), `--dump-dir` to keep screenshots and the action log, `CLICK_MARK=1` to leave a ring on the page where the last click landed (browser mode),
  `--vad-trace <file>` to log the microphone level and each transcript, with every utterance sent to ASR saved as a WAV
  in an `utterances/` folder beside it, never deleted.
* `--session-log-dir`: the folder for the session logs of browser mode (default `results/sessions` in this folder). Set it when the gateway runs from a folder that must not change, such as a signed Mac app.
* `--vad-rms` (500): how loud a microphone chunk must be to count as speech. When the microphone has gone 12 s without a 0.6 s pause below it, usually because people talk nearby, speech must also be 8 times as loud as the quietest moments of those 12 s to start and 3 times to continue, so that the talkers do not hold the agent. One loud voice next to you, such as a video, and loud typing still count as your speech.
* Set `SPECULATE=1` to start the first screenshot step while the router decides. It acts only when the route is `look` on a finished utterance and is discarded otherwise, at the cost of one extra executor request per discarded utterance.
* Set `LISTEN_AHEAD=1` (browser mode only) to draft the first step from partial transcripts while the user is still talking. The draft runs once the utterance ends if it still matches the final transcript and the page; a step that could submit, send or delete never runs from a draft. Use it together with `SPECULATE=1`: alone, the first action comes sooner but the whole task takes longer. It needs about 1.6x the model calls of `SPECULATE=1` per voice request, and a speech recognizer that serves requests concurrently: with one that takes them one at a time, a partial still running when the user stops delays the final transcript.

Without a microphone: `python tests/voice_run.py ws://127.0.0.1:8900/ws <wav dir> form_confirm` plays recorded
utterances at real-time pace (`tests/make_wavs.py` synthesizes them with a Qwen3-TTS server). It prints the latency from the end of speech to the first action, and with `CDP_PORT` set to the gateway's `--cdp-port`, `form_confirm`, `form_interrupt_stop`, `wiki` and `wiki_interrupt` end with `RESULT PASS` or `FAIL` read from the page. Start a new gateway for every judged run: the page and the latency samples of an earlier run stay in it.

To compare executors on a task with one right answer at every step, start the gateway with `--cdp-port 9222` and run `CDP_PORT=9222 python tests/minesweeper_run.py ws://127.0.0.1:8900/ws 0 solo`. Close the web client first: the session memory is cleared only when no client is connected, so with it open the next game's model reads the clicks of the last one. The script plays one of three fixed Minesweeper boards (`0` easy, `1` medium, `2` hard), either alone (`solo`) or one requested cell at a time (`guided`, which leaves out the reasoning), and prints the first wrong click and whether the model chose the wrong cell or missed the one it named, the distance from the cell's centre, the time of each step and `RESULT PASS` or `FAIL`.

### Concurrent browser sessions

Run the same typed click task on independent offline Chromium pages sharing one OpenAI-compatible router and vision endpoint. Start the model server first. From this folder, run

```bash
python tests/shared_run.py --base-url http://127.0.0.1:28903/v1 --model Qwen/Qwen3.8-27B \
  --sessions 1 2 4 8 16 --modes off speculate draft --rounds 3 --collect-loads
```

Each wave starts after all pages are ready. `off` disables speculation, `speculate` runs the first vision step alongside routing, `draft` enables prefill and drafting during the wait after a click, and `both` combines them. The mode order rotates between rounds. Add `--late-change` to change the page 260 ms after the click, when an early screenshot may already have been taken. Drafting checks the server's `/loads` endpoint when available.

Each JSON line reports a wave and its individual sessions. Success requires a completed task and exactly one click on the requested button. Times in milliseconds cover routing, submission to the first gateway action event, and submission to task termination. Missing events are excluded from that metric's sample count. Total time includes failures and timeouts. The script counts attempted model POSTs, prefills sent and events using a draft. This measures typed requests without speech, preview streaming or WebSocket transport.

Use `--collect-loads` on SGLang to poll `/v1/loads` with one sampler per wave, waiting 200 ms between polls. The `load` field reports successful samples, errors and the peak running and waiting request counts summed over workers per sample. Peaks can miss short bursts. Unsupported endpoints give null peaks instead of zero. Polls do not count as model POSTs.

For an independent ABBA comparison, start a fresh dedicated model server on the same GPUs for each of four runs. Use identical model, priority, cache and concurrency settings. After each startup, run the same unmeasured warm-up with `--sessions 1 --modes off`. Then run the command above with `--rounds 1` and a single mode in turn, `off`, `speculate`, `speculate`, `off`. Repeat separately with `draft` in place of `speculate`. Keep the session order fixed and record startup and memory separately. Rotating modes with `--rounds` alone keeps the server warm and does not restart it.

## Desktop setup

Use the gateway dependencies above. Install the additional packages for the machine you want to control. Desktop mode does not need a Chromium download.

On macOS 14 or later, run these commands from this folder.

```bash
pip install pyobjc-framework-Cocoa pyobjc-framework-Quartz pyobjc-framework-ApplicationServices pyobjc-framework-ScreenCaptureKit
python -m gateway --desktop
```

In System Settings → Privacy & Security, give the terminal or app that launches the gateway access to Accessibility, Screen & System Audio Recording, and Input Monitoring. Restart that app after granting access. The browser requests microphone permission separately.

For a native-only macOS session, also pass `--native-client`. The floating capsule connects through a local background client, so no browser window is needed and the preview page is not served. Microphone capture starts only when its icon is clicked; text input works while it is muted. If the floating controls exit unexpectedly, the native client stops microphone capture and disconnects. The included microphone component uses system AVFoundation and is built with `swiftc` on first use. An existing compatible capture helper can instead be selected with `--native-capture-helper`. Keep `--front-ws` off in native-only mode; realtime audio playback requires the browser client.

On Windows, use PowerShell.

```powershell
pip install pynput comtypes
python -m gateway --desktop
```

Mac desktop mode shows one compact floating capsule when a client connects. Click its status to type a command in place, then press Enter to submit it. The single icon on the right starts or mutes listening while idle, and stops the current task while working. Hover over the capsule to reveal ×, which ends the session and closes the microphone. Drag the background to move the capsule. Esc always stops the current task. The browser preview hides duplicate controls while native controls are available and restores the sidebar if the native bar exits. On Windows, the status bar stays on the primary monitor and displays the live transcript and task status. The status bar does not activate other windows and is excluded from screen capture (on Windows this needs Windows 10 version 2004 or later, and Python's tkinter). Pass `--no-status-bar` to use the browser controls instead. Headed browser mode (`--headed`) also shows the status bar, with `pyobjc-framework-Cocoa` and `pyobjc-framework-Quartz` on macOS and tkinter on Windows. A headless browser or a platform without those dependencies uses only the browser client.

The executor can show a short progress update or ask for missing information. Subtitles appear beside the agent pointer overlay on macOS and beside its animated pointer in the browser preview. They flip to the other side near an edge and stay inside the display or preview; before the agent pointer has a position, the preview uses a quiet corner fallback. They never follow the physical mouse. Progress and successful final results disappear after eight seconds. Failures do not appear as subtitles; the existing task status remains available. Questions remain visible and pause the task until answered. Click the capsule to type a reply, or speak if microphone capture is already active. In the browser, use the existing text field. A reply continues the same task with a fresh screen observation; it is not typed into the application being controlled. Esc, stop, and session end cancel a waiting question. There is no added speech synthesis or automatic microphone activation.

To try clarification, ask: “先问我需要哪个日期范围，再帮我整理这份表格。” The model should ask for the range before continuing. Replies belong to the displayed question; a late answer to an older question cannot answer a newer one. Dangerous-action confirmation remains a separate step: answering a model question does not approve sending, deleting, or paying.

On Windows, a pending question wraps above the existing read-only status bar. If it exceeds the available desktop height, an ellipsis and a hint direct you to the full question in the browser. Use the browser text field or an already active microphone to answer. Ordinary clicks and keys do not cancel a task while its question is waiting; Esc still stops it, and normal physical-input interruption resumes after the answer. When a browser draft predates the current question, submitting keeps the draft for review instead of sending it to a different question; edit it before submitting again. While answering by voice, standalone fillers such as “嗯” keep the question open.

Typed and spoken replies use the same cancellation and task-replacement rules. A bare “算了” or “never mind” cancels the waiting task. With any following text, these phrases stay intact as answers, including “算了，打开第二个吧” and “never mind, open YouTube”. To start another task, use an explicit marker followed by punctuation, such as “换个任务，打开 YouTube” or “new task: open YouTube”. This keeps relative choices, search-result descriptions, and phrases such as “换个任务名，叫 demo” from cancelling the current task. Ordinary answers do not invoke the router.

On macOS desktop mode also displays a standard agent pointer. It animates toward completed action targets independently of dispatch, briefly presses on a successful click or twice for a double-click, and stays at the last displayed location between actions. The browser preview shows the same pointer feedback. A slow or unavailable overlay never delays input.

Connect one client at `http://127.0.0.1:8900`. Keep the server on loopback and use a dedicated account. Desktop mode controls real applications. Screenshots include the entire display with the largest overlap with the foreground window on macOS. The configured vision service receives screenshots, actions and visible control labels. If enabled, the realtime service also receives screen frames and microphone audio. Close private windows before connecting.

On a Mac, try “打开文本编辑”, then “新建文档”, then “开始听写，今天下午三点开会” and “结束听写”. In English, say “Start dictation” and “Stop dictation”, each as a sentence of its own. The gateway uses Accessibility for named controls and editable selections, Quartz for pointer and shortcut events, and the pasteboard when a field requires pasting. A key press, click, Esc or disconnect stops a running task. For a confirmation, keep the target in front and say “确认” or “取消”. The native capsule shows these reply instructions above the complete, wrapping action description; descriptions longer than the available screen height can be scrolled. Changes to the target can invalidate the action. Confirmation uses labels and shortcuts and cannot identify every sensitive operation.

To run checks without model services, install `pytest` and run `python -m pytest tests/test_desktop.py tests/test_session_memory.py tests/test_status_bar.py`. For an opt-in Mac smoke test, run `python -m tests.macos_run`. It opens a temporary AppKit window, captures the current display in memory, types test text, operates a checkbox and posts an unmarked Escape. Keep the keyboard and mouse idle during that test.

## How it works

* **Router** (`gateway/router.py`): each utterance goes to ASR, then one text-only call decides: stop, chat, a fast
  action (open an app, a key, dictation), or a screen task. A new or revised task cancels the old one, in-flight model
  request included, and continues from the current screen. The router call carries a priority, so on a server started
  with `--enable-priority-scheduling` it does not wait behind queued executor steps. Run that server on sglang 1.0.1 or later
  (`LLM_PYTHON` in `scripts/serve_models.sh`): 1.0.0 reuses no prefix of a request that carries a screenshot.
  With `LLM_PYTHON` set, the script also serves Qwen3.8-27B with its own MTP head as the draft model. On one H200 the first action of a spoken task then came after 694 ms instead of 794 ms (p50, one session). On 4x RTX 4090 D it costs about 1.5 GB per card, and the server takes 11 requests at once instead of 16.
* **Executor** (`gateway/executor.py`): screenshot → a few action lines per call, each run as soon as it is complete.
  Card games with number keys get a whole turn per call.
* **Literal text**: in line mode, `type_json JSON_STRING` enters literal text, replacing the focused browser field or typing at the native cursor. Browser mode also offers `append_json JSON_STRING` to add text at the end of the focused field. For example, `type_json "Quiz\nquestion 1 of 5\nprogress report"` enters all three lines without asking a question or showing a progress message. Multiline text must use the corresponding JSON-string form; existing single-line text commands remain supported. A JSON string accidentally written after plain `type` or `append` receives corrective feedback instead of entering its quotes and escaped newlines. An incomplete JSON string enters nothing and asks the model to retry with shorter complete chunks. Browser line breaks, including a trailing newline, are inserted as text rather than pressing Enter. Tool and XML modes keep their existing text fields.
* **Model messages**: `progress TEXT` reports an observed milestone, and `question TEXT` asks for missing information. Tool mode has matching `progress` and `question` functions with a `text` argument. A question ends the current model stream before waiting for a reply and discards the remaining actions from that response. The next observation includes the reply and the task's clarification history. The gateway binds each reply to its question and owning executor; stop and cancellation take priority.
* **Warm-up** (`gateway/warmup.py`): when the gateway starts, it sends the model servers a few small requests, with blank screenshots and silence, so that yours does not meet a cold server. It runs once, so start the servers first, and it ends for good when you speak or type. Only servers at `localhost` or a loopback or private IP address are warmed, because a hosted endpoint may charge for each request. A chat server whose `/v1/loads` shows other requests within 0.2 s is skipped.
* **Session memory** (`gateway/memory.py`): what was said and done in the session so far. The newest 16 events stay word for word, and the router reads only those, as before. The executor reads all of it: an older request folds to its instruction, in full, and one line for its outcome, and consecutive dictation folds to one line. Over the size limit of 2000 characters the memory gives up interrupted requests first, then dictation, then the detail of outcomes (a finished request keeps a `you: done` line), and the oldest instructions last. No model is called for this. The memory is cleared when the last client disconnects.
* **Status bar** (`gateway/bar.py`): in desktop mode the page with the captions is behind the application being operated, so a small process of its own draws them above every window. The gateway sends it the events it sends the client. A browser started with `--headed` gets the same bar.
* **Emergency stop**: the STOP button, Esc, a physical key, click or scroll on the desktop, or saying "停" / "等等" / "stop".
* **Confirmation** pauses actions recognized as send, post, submit, order, transfer, delete or pay. Only a plain yes ("确认", "好的", "yes", "OK") approves; any
  other reply declines and is not taken as a new request. The browser mode also accepts a button click.
* **Who may connect**: only the page the gateway serves, or a script, which sends no `Origin`. From the same machine that
  page must be opened as `localhost`, `127.0.0.1` or `::1`, so a local reverse proxy with another host name is refused.
* **Isolation**: in browser mode the gateway drives only the Chromium it launched, with an empty profile. `--desktop`
  operates your real desktop; run it on a machine and account you are willing to hand over.

## Results, gaps

* Measured latency, executor model bench and what is not verified: [docs/RESULTS.md](docs/RESULTS.md)
* What sglang-omni lacks for this to be a first-class feature: [docs/GAPS.md](docs/GAPS.md)
