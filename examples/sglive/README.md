# SGLive

Talk to your computer: you speak, an agent looks at the screen and operates a browser or the real macOS or Windows desktop, and you can change your mind or stop it at any time by voice. Speech recognition, intent routing, optional voice replies and the optional full-duplex front are served by sglang-omni / SGLang; the screen executor takes any OpenAI-compatible vision model or a Claude model.

```
 mic ─► web client ─ws─► gateway ─┬─► Qwen3-ASR       /v1/audio/transcriptions (what the user said)
 screen, captions, audio ◄────────┼─► Qwen3.8-27B     /v1/chat/completions     (intent routing, fast path)
                                  ├─► vision model    screenshot (+ UI tree)  → action lines (--vision-model)
                                  ├─► Qwen3-TTS       /v1/audio/speech         (optional voice replies, --tts-base-url)
                                  ├─► MiniCPM-o 4.5   /v1/realtime             (optional full-duplex front, --front-ws)
                                  └─► Playwright Chromium (fresh profile), or the desktop with --desktop
```

The cascade is the point: every stage is a separate OpenAI-compatible endpoint, so swapping a model is a config change.

## Run

Model services (one GPU box; ports are loopback only):

```bash
WORK_DIR=/path/to/work bash scripts/serve_models.sh   # MiniCPM-o :28900, Qwen3-ASR :28902, Qwen3.8-27B :28903
SGLIVE_DEVICE=xpu WORK_DIR=/path/to/work bash scripts/serve_models.sh   # the same services on six Intel XPUs
```

The script runs with `HF_HUB_OFFLINE=1`, so download every model into `$WORK_DIR/hf` first, including the ASR draft
model `wilsonzheng0327/Qwen3-ASR-1.7B-dflash` that Qwen3-ASR-1.7B loads by default on CUDA.

Gateway and client, from this folder, on the machine whose screen should be operated:

```bash
pip install playwright httpx fastapi "pydantic>=2.7" "uvicorn[standard]" "websockets>=15" pillow anthropic numpy onnxruntime kaldi-native-fbank huggingface_hub
playwright install chromium
python -m gateway      # then open http://127.0.0.1:8900
```

The first start downloads a 28 MB speaker model from Hugging Face in the background, so that other people in the room do not change a task. Without a connection SGLive works as usual and listens to everybody.

While a task runs, SGLive listens to the person who asked for it by voice and to those who changed it. Longer speech of others is ignored unless it names SGLive (小助手) or is a clear stop, such as "stop" or "停下来". Nobody has to record their voice first, and voices are only kept in memory. A voice cannot be told from less than a second of speech, so a short "stop" or "yes" counts whoever says it. A task that was typed listens to everybody.

The page is in Chinese or English. It follows the browser's language until you choose **中文** or **English** at the top, which also works in the middle of a task.

Use **Pause preview** (**暂停预览**) to pause this page's screen preview and **Resume preview** (**恢复预览**) to resume it. Pausing the preview does not stop the agent or prevent it from reading the screen.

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

Semantic judgments can use a separate model and endpoint through `--decision-model` and `--decision-base-url`. See [model settings](docs/settings.md#models) for credentials and reasoning.

A launch argument wins over the file. A misspelled name stops the start. API keys (`EXECUTOR_API_KEY`, `DECISION_API_KEY`, `VISION_API_KEY`, `ANTHROPIC_API_KEY`, `TTS_API_KEY`) and the experimental switches written as `NAME=1` in [docs/settings.md](docs/settings.md) are read from the environment; nothing else is.

What each setting does: [docs/settings.md](docs/settings.md)

To run speech recognition and the router on an Apple-silicon Mac, see [docs/local-mac.md](docs/local-mac.md).

Once the microphone is on, the page lists the microphones and speakers and remembers your choice. If the chosen microphone delivers no sound at all for 3 s, for example because the browser's default is a virtual device, the page says so and names it. The speaker applies to spoken replies (`--front-ws` or `--tts-base-url`); its list is hidden in a browser that cannot choose one.

While SGLive works on a screen task, try saying “SGLive, what is 17 plus 26?” or “小助手，两个小时是多少分钟？”.
If the router treats the question as unrelated to the task, SGLive can show a short answer while the task continues.
A separate request sends just the question to the router model, without the screen, task history or tools.
The answer appears as text only so the microphone cannot pick it up as a reply to a confirmation.
A new utterance cancels a pending answer. Confirmations and clarification questions take precedence.

Without a microphone: `python tests/voice_run.py ws://127.0.0.1:8900/ws <wav dir> form_confirm` plays recorded
utterances at real-time pace (`tests/make_wavs.py` synthesizes them with a Qwen3-TTS server). It prints the latency from the end of speech to the first action, and with `CDP_PORT` set to the gateway's `--cdp-port`, `form_confirm`, `form_interrupt_stop`, `wiki` and `wiki_interrupt` end with `RESULT PASS` or `FAIL` read from the page. Start a new gateway for every judged run: the page and the latency samples of an earlier run stay in it.

To compare executors on a task with one right answer at every step, start the gateway with `--cdp-port 9222` and run `CDP_PORT=9222 python tests/minesweeper_run.py ws://127.0.0.1:8900/ws 0 solo`. Close the web client first: the session memory is cleared only when no client is connected, so with it open the next game's model reads the clicks of the last one. The script plays one of three fixed Minesweeper boards (`0` easy, `1` medium, `2` hard), either alone (`solo`) or one requested cell at a time (`guided`, which leaves out the reasoning), and prints the first wrong click and whether the model chose the wrong cell or missed the one it named, the distance from the cell's centre, the time of each step and `RESULT PASS` or `FAIL`.

Adaptive WAIT (`EXECUTOR_EVENT_DRIVEN=1`), Executor Draft (`--draft-steps`), routing speculation (`--speculate`), Listen Prefill (`LISTEN_PREFILL=1`) and Listen Ahead (`LISTEN_AHEAD=1`) are independently configurable within their supported modes. Listen Prefill can warm the multimodal prefix while the user speaks. An eligible Listen Ahead partial takes over further speculative work for that utterance. Short utterances without an eligible partial can still reuse the warmed prefix.

Normal Voxt launches use persistent ScreenCaptureKit, AX batching and valid native observation reuse. Post-action Draft is enabled by default. Adaptive WAIT, Listen Prefill and Listen-Ahead are disabled by default. When explicitly enabled, eligible self-hosted Prefill takes precedence over Ahead. Hosted Prefill is disabled by policy, and opt-in Hosted Ahead has a bounded speculative request budget. Voxt filters inherited environment variables in `Voxt/internal/sglive/gateway.go`, so shell exports of experimental flags do not enable them in a standard Voxt launch.

Local or private endpoints use two early settle previews and the native load guard. The first preview attempts admission, a matching second preview retries through native deduplication, and a mismatch cancels obsolete work without a replacement. Hosted endpoints sample at 0, 0.06, 0.125 and 0.25 seconds, sending at most one request after a changed page becomes still and is no longer loading. They do not query server load. Replay requires the exact committed request. Ordinary action observation works with Draft on or off. Browser line-mode terminal verification can confirm DONE after the last successful action without extending the action-capable budget.

Set `EXECUTOR_EVENT_DRIVEN=1` to let explicit browser WAIT wake on a visible change, including after successful ordinary actions in the same reply. This is off by default. It applies to browser line mode with Listen Ahead, Listen Prefill and Executor Draft enabled independently. Observation pressure and a time credit that resets on confirmed progress pace repeated wakes. A first late observation remains provisional and can use one early wake per episode when ordinary credit is insufficient. That wake adds its actual saved time to the debt, subject to the existing total limit. Mixed WAITs briefly coalesce weak changes when a local action effect is still provisional. A later WAIT can add up to 0.5 seconds to its normal 1.5-second deadline to repay saved time. With two or three decisions left and outstanding debt, a WAIT with same-surface action context can continue for up to one additional WAIT timeout. Confirmed progress releases it immediately. A Pure WAIT can use the age of its observed frame to advance its first strong-only probe, retaining the original schedule if that probe cannot release. When event-driven observation is enabled, ordinary browser actions may finish settling early when the next frame provides sufficient visual evidence. The frame is reused for the next decision. Otherwise, the existing settle deadline applies. This does not change explicit WAIT accounting.

### What changed while the user was speaking?

With the ASR and vision servers running and `pytest` installed, try a spoken stop or a remark to someone else. Use one utterance per 16 kHz mono PCM16 WAV. The script starts its own gateway in process and opens a fresh offline Chromium page.

```bash
PYTHONPATH=. python tests/interrupt_run.py /path/to/stop.wav --after 4
```

By default, the running task gets spoken corrections in its next screen step, just as in the browser. Use `--no-speech-in-steps` to replay with the separate router. The JSON field `speech_in_steps` records the setting. If the task continues without a gateway `ignored` event, `verdict` and `pending` can be `null`.

The typed request is to check ten boxes from top to bottom. When four are checked, the next 128 ms packet starts the recording. More boxes can change before the gateway detects speech. The JSON row is `eligible` only if there was one speech onset, the original task was still active and 1–9 boxes were checked at onset. Compare `checked_at_onset`, `checked_at_decision` and `checked_at_end`. A stop can arrive after the last box was checked.

Each window counts non-wait calls to the executor's `execute` and checkbox `change` events separately. A click can change the page even if cancellation prevents its `action` reply. `pending` runs from speech detection to the gateway's voice stop call or its `ignored` event. For a stop, `stopping` covers cleanup through the `stopped` notification and `after_stop` covers the remaining observation, including one second after the gateway goes idle.

`events` gives milliseconds from speech detection (from the first event if no speech was detected), the event and its detail. The script estimates the page clock offset from the shortest round trip to Chromium. A change within `clock_error_ms` of a boundary makes the affected count `null`. Missing windows are also `null`.

For a correction like “check only the fifth one”, compare `checked_items_at_end` with `[5]`. If the executor returns an answer, `done_answer` follows `done` in `events` at the same timestamp.

Look for `asr_request` and `asr_returned` in `events`. The first request and the first return split `pending` into `before_first_asr_request`, `waiting_for_first_asr_return` and `after_first_asr_return`. A partial request (`partial_asr`) and a regular request (`asr`) can overlap. An `asr_cancelled` or `asr_raised` event does not count as a return.

A return marks the end of an HTTP call. The speaker can keep talking after a pause, so even a regular request can cover only part of the sentence. Check `user_text` for the transcript and `verdict` for the decision.

Replay the same clip with one delay at a time, then both together. Compare runs with the same `checked_at_onset` and verdict.

```bash
for asr in 0 300; do
  for click in 0 250; do
    PYTHONPATH=. python tests/interrupt_run.py /path/to/stop.wav --after 4 \
      --asr-delay-ms "$asr" --click-delay-ms "$click"
  done
done
```

Both delays default to zero. `--asr-delay-ms` holds each successful transcription response after the body arrives, including partials. `--click-delay-ms` waits before the executor's final permission check for each click after the page reaches `--after`. A stop during that wait can still prevent the click. The delays affect only this replay. To measure the resulting click intervals without speech, use a silent WAV and compare consecutive `change` events after the trigger.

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

## Intel XPU

Validated on Linux with 24 GB Intel Arc Pro B60 cards, `torch==2.14.0+xpu` and SGLang 1.0.0 for the models, and Playwright 1.66 for the gateway. The [XPU guide](../../docs/other_platforms/installation_xpu.md#sglive-voice-computer-use-six-xpus) explains each flag.

1. Create the model environment at `$W/venv` as the [XPU guide](../../docs/other_platforms/installation_xpu.md) describes, with the repository at `$W/src/sglang-omni`, and download the models into `$W`:

   ```bash
   export W=/path/to/sglive HF_HOME=/path/to/sglive/hf
   hf download Qwen/Qwen3.8-27B
   hf download Qwen/Qwen3-ASR-1.7B
   hf download openbmb/MiniCPM-o-4_5 --local-dir $W/models/MiniCPM-o-4_5
   ```

   Then replace the oneCCL 2022.1.1 that `torch==2.14.0+xpu` pins. With it, the decode graphs of the 27B lose the all-reduce between the four cards, and the replies are garbage. The two exports are for an environment outside conda, and must be set when you start the services:

   ```bash
   $W/venv/bin/python -m pip install --no-deps oneccl==2022.1.2 oneccl-devel==2022.1.2
   export CCL_ROOT=$W/venv LD_LIBRARY_PATH=$W/venv/lib:$LD_LIBRARY_PATH
   ```

2. Start the services. Qwen3.8-27B takes cards 0-3, the MiniCPM-o thinker card 4, and its other stages and Qwen3-ASR card 5; `LLM_BASE_GPU`, `FRONT_GPU`, `SHARED_GPU` and `ASR_GPU` choose others. With a seventh card, `ASR_GPU=6` keeps speech recognition from slowing the voice. Logs are in `$W/logs`.

   ```bash
   SGLIVE_DEVICE=xpu WORK_DIR=$W bash $W/src/sglang-omni/examples/sglive/scripts/serve_models.sh
   ```

   For faster responses, set `LLM_PYTHON` to the Python of a separate environment with SGLang 1.0.1 and the same oneCCL. The 27B then keeps its prefix cache and drafts tokens, and the first action comes about 1.9 s after the end of speech instead of 5.4-6.0 s.

3. Start the gateway from this folder and open the [Intel XPU client](client_xpu/README.md) at `http://127.0.0.1:8900/xpu`, or the page above at `http://127.0.0.1:8900`:

   ```bash
   python -m gateway --front-ws ws://127.0.0.1:28900/v1/realtime
   ```

### Voice of the front

MiniCPM-o speaks in the voice of a reference recording, a PCM16 WAV of at most 30 s and 1 MiB. Load `gateway/front_voice.py` to choose one: `FRONT_VOICE` names the recording to start with, and `FRONT_VOICE_DIR` a folder that the Intel XPU client offers. The model ships some in its `assets` folder. A recording goes to the front server only.

```bash
FRONT_VOICE=$W/models/MiniCPM-o-4_5/assets/nezha.wav python -m gateway \
  --front-ws ws://127.0.0.1:28900/v1/realtime --front-hooks gateway.front_voice:VoiceFront
```

## Sophon-Realtime v2 as the voice and the brain

[Sophon-Realtime v2](https://github.com/adventists-ai/sophon-realtime) is a full-duplex speech model that thinks while it speaks. It plugs in through `--front-hooks` (`gateway/sophon.py`); point `--front-ws` at its `/v1/realtime` endpoint and pick `SOPHON_MODE` (Sophon's own options are environment variables):

* `front`: the ASR, router and executor stay as they are; Sophon is the voice and is told what the executor did (in its instructions, never spoken), so what it says matches what was done.
* `brain`: no ASR and no router. Sophon hears the user and decides with three tools: `computer_task(instruction)` (a new call replaces the running task), `stop_task()` and `answer_confirmation(approve)`. Words spoken during a task pause the executor until Sophon decides (`SOPHON_DECIDE_S`, 4 s). The confirmation question and the outcome are spoken verbatim (`sglang.say`), in the language of the request. An approval given in a pause counts only if the user says nothing more before the utterance ends ("confirm … no, wait" does not submit), and a stop by the button drops what the voice was saying. After its own `stop_task` Sophon's reply is not cancelled, so a later call of the same round ("wait, do X instead") is never lost; the stop is confirmed by what Sophon says in that reply, or, if it says nothing within `SOPHON_STOP_FOLLOW_S` (0.5 s) and neither calls again nor hears the user, by "OK, I've stopped."

```bash
SOPHON_MODE=brain python -m gateway --port 8900 \
  --front-hooks gateway.sophon:SophonFront --front-ws ws://<sophon-host>/v1/realtime \
  --executor-base-url http://<sophon-host>/v1 --executor-model sophon-v2-executor
```

* The executor can be any vision model; Sophon's own thinker serves it as `sophon-v2-executor` on the same server. `SOPHON_API_KEY` is sent to `--front-ws` if set, and `SOPHON_VOICE` picks a built-in voice.
* When a task ends, `SOPHON_ANNOUNCE` decides what is said: `smart` (default) says the executor's answer when at least `SOPHON_REPEAT_THRESHOLD` (0.5) of its words are new, not in the request or what Sophon already said, and otherwise "Done."; `quiet` says nothing for such a repeat; `all` always says the answer. Unfinished, refused and failed tasks are always announced.
* The voice reaches the page at most `SOPHON_AUDIO_LEAD_S` (0.3 s) ahead of playback, so little is left to hear when the user talks over it.
* Tests without model services: `python -m pytest tests/test_sophon.py`.

## MiniCPM-o 5.5 as the voice and the brain

[MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) can do all of SGLive's work: it hears the user and speaks in one full-duplex call, and does the steps on the screen. There is no ASR and no router (`gateway/minicpm55.py`, built on Sophon's `brain` mode). This is an experiment and can miss requests: in tests with recorded speech, 13 of 64 were ignored, so say it again when nothing happens.

Start its full-duplex server and its chat server from the repository root, with the model path set in both files, then the gateway from this folder:

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_duplex_fc.yaml --enable-realtime --port 28950
sgl-omni serve --config examples/configs/minicpm_o5_5_chat.yaml --port 28951
python -m gateway --port 8900 --front-frames-on-change \
  --front-hooks gateway.minicpm55:MiniCPMFront --front-ws ws://<duplex-host>:28950/v1/realtime \
  --executor-base-url http://<chat-host>:28951/v1 --executor-model <name in /v1/models> --vision-reasoning low
```

* The model hears the user and decides with three tools: `computer(request)`, `answer(words)` and `stop(words)`. A call stays open until its task ends or asks something, and its result tells the model what to say.
* The served model name must contain `minicpm-o-5.5` or a similar spelling, because the settings for this model are looked up by name (`gateway/model_profiles.py`). `--vision-reasoning low` turns its thinking on, limited to 400 tokens a step.
* What the microphone hears is also sent to the chat server, which says whether the words were for SGLive, so that most talk to other people in the room starts no task. Everything said within 3 s of each other is judged as one talk, so pause for a moment between a talk to somebody and a request.
* A payment or a permanent deletion waits for a yes that was meant for SGLive. A yes to somebody else, for example on the phone, does not count, and while SGLive waits, what is said within 20 s of each other is judged as one talk. When it is not clear whom the yes was for, SGLive asks again.
* Use headphones, so that it does not hear itself.
* Tests without model services: `python -m pytest tests/test_minicpm55.py`.

## Tick executor

The screenshot executor works in turns: screenshot, reply, act, look again. In the browser with action lines, each screenshot comes with a list of the controls on it and their state, and with the text that is out of sight or was on earlier pages. Passwords, codes and card numbers are left out. What appears and is gone between two screenshots never reaches it. The tick executor (`gateway/tick.py`) runs a policy trained for a live screen, [gui-duplex-agent-tick-r3991-it120](https://huggingface.co/gui-duplex-agent/gui-duplex-agent-tick-r3991-it120), a Qwen3-VL-4B fine-tune. Every 0.2 s the page's newest screencast frame joins a window of the last 4. When the previous request has returned, the policy gets the request, its event log (earlier actions and memos with their times) and the window, and answers `<ANSWER>WAIT, an action or COMPLETE</ANSWER><MEMO>a short note</MEMO>`. A request that returns up to 0.1 s after the tick starts it late, with the screen of that moment; otherwise the tick is skipped. The reply is streamed and the action runs as soon as `</ANSWER>` arrives, while the memo is still decoding. The page is a 360 x 800 phone screen with touch input, the screen the policy was trained on.

```bash
SGLANG_VIT_ENABLE_CUDA_GRAPH=1 python -m sglang.launch_server \
    --model-path gui-duplex-agent/gui-duplex-agent-tick-r3991-it120 \
    --served-model-name gui-duplex-agent-tick --dtype bfloat16 --mem-fraction-static 0.3 \
    --context-length 65536 --max-running-requests 16 --enable-precise-embedding-interpolation \
    --speculative-algorithm NGRAM --speculative-num-draft-tokens 20 --mm-io-worker-num 1 \
    --host 127.0.0.1 --port 28904
python -m gateway --executor-style tick --start-url "file://$PWD/testpage/call.html"
```

A task runs until the policy completes it, for at most 120 s. An action that can send, buy or delete asks for a confirmation as in the other styles, and a no ends the task. Every tap, press and newline is judged on its own, so a text that ends with a newline is typed before the question. While you speak nothing is decided or done. A request needs no router, but words during a task go to it, so that a remark such as "one moment" does not replace the task and an unrelated request waits until the task is over; without a router every such utterance but a filler such as "嗯" is a new request.

Without the gateway, on any page:

```bash
python -m gateway.tick "The courier will call any second now. Answer the call." \
    --start-url testpage/call.html --base-url http://127.0.0.1:28904/v1 --out episode.json
```

`testpage/call.html` rings `?at=` milliseconds after it loads (3000 by default) and can be answered only while the call is on screen, `?for=` milliseconds (1200). `bench/tick_vs_turn.py` plays it with the tick policy and the turn-based executor at the same time over several seeds and records them side by side; `testpage/code.html`, a sign-in code shown for a moment, is its other page.

## Desktop setup

Use the gateway dependencies above. Install the additional packages for the machine you want to control. Desktop mode does not need a Chromium download.

On macOS 14 or later, run these commands from this folder.

```bash
pip install pyobjc-framework-Cocoa pyobjc-framework-Quartz pyobjc-framework-ApplicationServices pyobjc-framework-libdispatch pyobjc-framework-ScreenCaptureKit
python -m gateway --desktop
```

In System Settings → Privacy & Security, give the terminal or app that launches the gateway access to Accessibility, Screen & System Audio Recording, and Input Monitoring. Restart that app after granting access. macOS asks for the microphone the first time you turn it on.

The floating capsule connects through a local background client, so no browser window is needed and the preview page is not served. Only one client can connect: pass `--no-native-client` to use the web page or [Voxt](../../Voxt/docs/sglive.md) instead. The web page also stays when `--client-screen` is set, with `--no-status-bar` or `--port 0`, or with a `--host` that is not a loopback or wildcard address. Microphone capture starts only when its icon is clicked; text input works while it is muted. If the floating controls exit unexpectedly, the native client stops microphone capture and disconnects. On macOS the included microphone component uses system AVFoundation voice processing to reduce speaker echo and is built with `swiftc` on first use, unless a built `sglive-native-mic` lies beside `native_client.py`, as inside Voxt. Pass `--no-native-mic-voice-processing` for raw capture with headphones or an incompatible device. An existing compatible capture helper can instead be selected with `--native-capture-helper`; its echo processing is independent of this option. The capsule also plays spoken replies (`--tts-base-url`) and the realtime front (`--front-ws`) on the default speaker.

On Windows, use PowerShell.

```powershell
pip install pynput comtypes
python -m gateway --desktop
```

The floating capsule and its local client work as on a Mac. The included microphone component records the default input device as it is, without echo cancellation, so use headphones when sound plays, or pass `--no-tts-barge-in` so that a spoken reply does not interrupt itself. If Windows blocks the microphone, turn on Settings → Privacy & security → Microphone → Let desktop apps access your microphone.

Desktop mode shows one compact floating capsule when a client connects. Click its status to type a command in place, then press Enter to submit it. The single icon on the right starts or mutes listening while idle, and stops the current task while working. × ends the session and closes the microphone; on a Mac it appears when you hover over the capsule. Drag the capsule to move it; on Windows it stays on the primary monitor. In desktop mode, Esc always stops the current task. The capsule is in Chinese or English: it follows the switch at the top of the browser page, or the language of the system with `--native-client`. The browser preview hides duplicate controls while native controls are available and restores the sidebar if the native bar exits. The status bar does not activate other windows and is excluded from screen capture (on Windows this needs Windows 10 version 2004 or later, and Python's tkinter). Pass `--no-status-bar` to use the browser controls instead. Headed browser mode (`--headed`) also shows the capsule and the captions while a page is connected, and the page keeps its own controls. The microphone button of the capsule then opens the microphone of the first page on this computer. It needs `pyobjc-framework-Cocoa` and `pyobjc-framework-Quartz` on macOS and tkinter on Windows. A headless browser or a platform without those dependencies uses only the browser client.

On a Mac the capsule stays 508 points wide at the default size when the display allows it. While you speak it shows your words as they are recognized, below the status and controls: one line at first, more as they come, and from six lines on it scrolls. The bar grows upward, and its lower edge stays in place. Once you have finished, the capsule returns to one line that only says the state: transcribing, understanding, thinking, working.

The last request that SGLive took is in a box of its own right under the capsule, and nothing else ever goes there. The next one replaces it, but only once SGLive has taken it. A long request shows its last six lines; scroll in the box to read the rest, while the task goes on. Words that are no request for SGLive change nothing but the capsule, which says for a few seconds that they were skipped. An answer to a question from SGLive goes into the box too, and so does what you say or type to confirm or cancel an action. The question itself is only in a caption. The capsule stays where you put it, and only a drag moves it. The box goes with it. You can drag the capsule as far as the longest request still fits under it, with as much room over it for a caption, and a longer caption scrolls. Only a confirmation that does not fit over the capsule pushes it down, and it then stays there.

Two captions show the rest. The main caption has everything you should read: a line for each progress update and confirmed action, answers, questions, the final reply, and why a task failed. It is over the capsule until the agent has acted on the screen, and then beside the agent's pointer, which it follows. It stays where it is while your pointer is at it, and for the rest of the task once you have dragged it. It is as high as its text, up to 60% of the screen and at most 640 points, and then shows its end and scrolls. A reply is typed out at 100 characters a second. Drag over the text to select it and click Copy beside it; drag an empty place to move the caption. Drag its edges to change its size (a lower height is only for the text it shows), or click its × to close it until there is something new; a question cannot be closed. After a task it stays until the next one has something to say. The step caption is one short line with the current step. It follows your pointer until the agent acts and then the agent's pointer, and clicks go through it. When the agent draws, the main caption is over the capsule and the step caption is hidden from the first stroke, so that neither covers the drawing. While you are asked to confirm an action, only the confirmation shows. The browser preview shows subtitles beside its animated pointer instead, and there progress and results disappear after eight seconds. Questions remain visible and pause the task until answered. Click the capsule to type a reply, or speak if microphone capture is already active. In the browser, use the existing text field. A reply continues the same task with a fresh screen observation; it is not typed into the application being controlled. Esc, stop, and session end cancel a waiting question. Voice replies are optional (`--tts-base-url`) and never activate the microphone.

To try clarification, ask: “先问我需要哪个日期范围，再帮我整理这份表格。” The model should ask for the range before continuing. Replies belong to the displayed question; a late answer to an older question cannot answer a newer one. Dangerous-action confirmation remains a separate step: answering a model question does not approve sending, deleting, or paying.

With `--no-status-bar`, use the browser text field or an already active microphone to answer; ordinary clicks and keys then do not cancel a task while its question is waiting. Esc still stops it, and normal physical-input interruption resumes after the answer. When a browser draft predates the current question, submitting keeps the draft for review instead of sending it to a different question; edit it before submitting again. While answering by voice, standalone fillers such as “嗯” keep the question open.

Typed and spoken replies use the same cancellation and task-replacement rules. A bare “算了” or “never mind” cancels the waiting task. With any following text, these phrases stay intact as answers, including “算了，打开第二个吧” and “never mind, open YouTube”. To start another task, use an explicit marker followed by punctuation, such as “换个任务，打开 YouTube” or “new task: open YouTube”. This keeps relative choices, search-result descriptions, and phrases such as “换个任务名，叫 demo” from cancelling the current task. Ordinary answers do not invoke the router.

On macOS, desktop mode and headed browser mode also display a standard agent pointer, which follows the pen while the agent draws. It animates toward completed action targets independently of dispatch, briefly presses on a successful click or twice for a double-click, and stays at the last displayed location between actions. The browser preview shows the same pointer feedback. A slow or unavailable overlay never delays input.

Connect one client at `http://127.0.0.1:8900`. Keep the server on loopback and use a dedicated account. Desktop mode controls real applications. Screenshots include the entire display with the largest overlap with the foreground window on macOS; while the front app has no window, they stay on the display shown last. The configured vision service receives screenshots, actions and visible control labels. With more than one display on a Mac, it also receives the names of applications that have a window on the other displays. If enabled, the realtime service also receives screen frames and microphone audio, and the optional speech service receives the text it reads aloud (including confirmation action descriptions). Close private windows before connecting.

On a Mac, try “打开文本编辑”, then “新建文档”, then “开始听写，今天下午三点开会” and “结束听写”. In English, say “Start dictation” and “Stop dictation”, each as a sentence of its own. These phrases need no model. Other wordings, such as “turn dictation on” or “关掉听写”, are left to the router model. The gateway uses Accessibility for named controls and editable selections, Quartz for pointer and shortcut events, and the pasteboard when a field requires pasting. Your own clicks, keys and scrolling do not stop a running task: an action that meets them is cut short, and SGLive looks at the screen again once you pause. The stop button, Esc, a spoken stop or a disconnect stops it. Windows does the same. For a confirmation, keep the target in front and say “确认” or “取消”. The native capsule shows these reply instructions above the complete, wrapping action description; descriptions longer than the available screen height can be scrolled. Changes to the target can invalidate the action. Confirmation uses labels and shortcuts and cannot identify every sensitive operation.

To run checks without model services, install `pytest` and run `python -m pytest tests/test_desktop.py tests/test_session_memory.py tests/test_status_bar.py`. For an opt-in Mac smoke test, run `python -m tests.macos_run`. It opens a temporary AppKit window, captures the current display in memory, types test text, operates a checkbox and posts an unmarked Escape. Keep the keyboard and mouse idle during that test.

For the [Mac desktop acceptance cases](https://github.com/sgl-project/sglang-omni/issues/5646), install Chromium with `python -m playwright install chromium` and run `python -m tests.macos_chromium_run` from this directory. Repeat with `--by-id` to start with a numbered control. The test opens a disposable Chromium window and uses the real Mac desktop, including screen capture, pointer input and the pasteboard. Keep the keyboard and mouse idle. It uses scripted replies and a local page to check clicks, typing, dictation and stop, without a model or microphone. The page counts its own clicks. The empty-space check prints the screen feedback separately because other parts of the display can change.

## How it works

The code is in `gateway/`:

* `server.py`: the web server and its WebSocket.
* `session/`: what one session does. Speech, spoken phrases, routing, questions, the status bar's buttons, the realtime voice, memory and listen-ahead each have a file.
* `executor/`: what one task does. Prompts, action parsing, screenshot comparison, page scripts, model calls, checks before an action, and clicking and typing each have a file. `executor.py` has the loop.
* `desktop/` and `bar/`: the parts for macOS and Windows.
* `remote.py`: the screen of a connected Voxt app, with `--client-screen`.


* **Router** (`gateway/router.py`): each utterance goes to ASR, then one text-only call decides: stop, chat, a fast
  action (open an app, a key, dictation), or a screen task. A new or revised task cancels the old one, in-flight model
  request included, and continues from the current screen. The router call carries a priority, so on a server started
  with `--enable-priority-scheduling` it does not wait behind queued executor steps. Run that server on sglang 1.0.1 or later
  (`LLM_PYTHON` in `scripts/serve_models.sh`): 1.0.0 reuses no prefix of a request that carries a screenshot.
  With `LLM_PYTHON` set, the script also serves Qwen3.8-27B with its own MTP head as the draft model. On one H200 the first action of a spoken task then came after 694 ms instead of 794 ms (p50, one session). On 4x RTX 4090 D it costs about 1.5 GB per card, and the server takes 11 requests at once instead of 16.
  It also records the linear-attention prefill in the CUDA graphs and, where the cards can access each other's memory, keeps screenshots on the GPU. On 4x H200 with four tasks at a time, the first action of a typed request then came after 290 ms instead of 444 ms (p50). A spoken request starts no sooner, because it waits for 0.6 s of silence. Cards without that access, such as the RTX 4090, send screenshots through the host as before. 4x RTX 4090 D are not measured.
* **Executor** (`gateway/executor/`): screenshot → a few action lines per call, each run as soon as it is complete.
  Card games with number keys get a whole turn per call.
  In browser mode, `draw X Y WHAT` asks the model once more, for the drawing alone, and moves the pen along the SVG
  path it answers. When thinking is off or the server sends it apart, the first strokes are drawn while the model still
  writes the rest. `hold X Y MS NAME` keeps the mouse button down on a control, for at most 10 seconds.
* **Page annotations** (browser line mode): Ask to highlight a phrase, circle a word, enclose a passage or point to text with a labeled arrow. For example, `annotate arrow HTTP | protocol` points to the first visible match. Use `annotate highlight TEXT`, `annotate circle TEXT`, `annotate ring TEXT` or `annotate clear`. Marks follow ordinary HTML text as the page scrolls or reflows and disappear on navigation. Labels are visible to the page. Frames, canvas pixels and text inside shadow roots are unsupported.
* **Desktop annotations** (`--desktop --annotate`, opt-in, Windows overlay): Shares the same `annotate` command with screen coordinates instead of DOM text: `annotate highlight X1 Y1 X2 Y2 [| LABEL]`, `annotate circle X1 Y1 X2 Y2 [| LABEL]`, `annotate arrow X1 Y1 [X2 Y2] [| LABEL]`, and `annotate clear`. Each streamed mark renders immediately onto a click-through, capture-excluded overlay (`Esc` clears it), using a platform-neutral Pillow renderer in `gateway/bar/annotate.py`.
* **Literal text**: in line mode, `type_json JSON_STRING` enters literal text, replacing the focused browser field, or only the selected part of a multi-line text in it, or typing at the native cursor. Browser mode also offers `append_json JSON_STRING` to add text at the end of the focused field. For example, `type_json "Quiz\nquestion 1 of 5\nprogress report"` enters all three lines without asking a question or showing a progress message. Multiline text must use the corresponding JSON-string form; existing single-line text commands remain supported. A JSON string accidentally written after plain `type` or `append` receives corrective feedback instead of entering its quotes and escaped newlines. In browser mode, a text of more than about 40 characters is typed in parts while the model is still writing it, and typing ends as soon as its field loses the keyboard focus. An editor that is not an `input` or `textarea` gets an `append` in one go, as does a text that replaces a selected part, and a text whose lines it did not keep is typed again at once when it is complete. When the reply breaks off inside such a text, the parts before the break stay in the field and the model is asked to continue after them. An incomplete JSON string of which nothing was typed yet, and always on the desktop, enters nothing and asks the model to retry with shorter complete chunks. Browser line breaks, including a trailing newline, are inserted as text rather than pressing Enter. Tool and XML modes keep their existing text fields.
* **Model messages**: `progress TEXT` reports an observed milestone, and `question TEXT` asks for missing information. Tool mode has matching `progress` and `question` functions with a `text` argument. A question ends the current model stream before waiting for a reply and discards the remaining actions from that response. The next observation includes the reply and the task's clarification history. The gateway binds each reply to its question and owning executor; stop and cancellation take priority.
* **Warm-up** (`gateway/warmup.py`): when the gateway starts, it sends the model servers a few small requests, with blank screenshots and silence, so that yours does not meet a cold server. It runs once, so start the servers first, and it ends for good when you speak or type. Only servers at `localhost` or a loopback or private IP address are warmed, because a hosted endpoint may charge for each request. A chat server whose `/v1/loads` shows other requests within 0.2 s is skipped.
* **Session memory** (`gateway/session/memory.py`): when the router decides whether the executor needs the session, it reads the same bounded history the executor would get. Only an explicit no for `look_back` leaves that history out. After a stop or a question, during a task, when dictation continues in the same window, and with `LISTEN_AHEAD`, the executor keeps the history and the router reads only the 16 most recent events. The history includes older requests, each folded to its original instruction, answered clarification questions with their replies, and one line for the outcome. Progress messages drop out and consecutive dictation folds to one line. To stay within 2000 characters, the memory gives up the oldest folded question and reply together first, then interrupted requests, dictation, the detail of finished outcomes (keeping a `you: done` line), and finally the oldest instructions. No model is called for this. A client can name the conversation of a request, and each conversation then has a memory of its own. The memory is cleared when the last client disconnects.
* **Status bar** (`gateway/bar/`): in desktop mode the page with the captions is behind the application being operated, so a small process of its own draws them above every window. The gateway sends it the events it sends the client. A browser started with `--headed` gets the same bar.
* **Emergency stop**: the STOP button, Esc, or saying "停" / "等等" / "stop". Inside Voxt only its SGLive shortcut, the stop button of the bar and quitting Voxt stop a task.
* **Confirmation** pauses only what spends money or cannot be undone: a payment, an order, a transfer of money, a permanent deletion, or a second press of the same Send button. On a checkout or payment page, known by its address in the browser mode and on a Mac, it also pauses any button except one that leaves the page, such as Back or Cancel, and Enter in a one-line field. In line mode the model can also put `ask` in front of an action (`ask click X Y Subscribe`). That only adds a question, and only where the screen mentions a cost or a loss, or cannot be read. A marked Send goes back to the model once, and asks if the model marks it again. `--approve-all` drops the questions about a screen that cannot be read and about marked sends, never those about money or a permanent deletion. Answering a question with "我确认一切" or "don't ask me again" does the same for the rest of that task. It does not answer a question about money or a permanent deletion. Moving to the Trash and closing a window do not ask. Only a plain yes ("确认", "好的", "yes", "OK") approves; any
  other reply declines and is not taken as a new request. The browser mode also accepts a button click.
* **System dialogs** on a Mac or Windows: while the OS asks for a permission, a password, UAC elevation, SmartScreen or credentials, only the user may answer. The
  gateway then takes no picture and does nothing, and the task ends with a sentence that says so. The dialogs are known by the
  process or system dialog window class that shows them (`gateway/desktop/system_prompts.py`), and on Windows also when the input desktop switches to the secure desktop. The question whether an app may send notifications is not among them, because the same
  process shows every notification.
* **Who may connect**: only the page the gateway serves, or a script, which sends no `Origin`. From the same machine that
  page must be opened as `localhost`, `127.0.0.1` or `::1`, so a local reverse proxy with another host name is refused.
* **Isolation**: in browser mode the gateway drives only the Chromium it launched, with an empty profile unless `--browser-profile` names one.
  What it downloads is kept in the Downloads folder of the account that runs the gateway. `--desktop`
  operates your real desktop; run it on a machine and account you are willing to hand over.

## Results, gaps

* Measured latency, executor model bench and what is not verified: [docs/RESULTS.md](docs/RESULTS.md)
* Everyday browser tasks that compare two versions or settings of the gateway: [bench/common_tasks](bench/common_tasks/README.md)
* What sglang-omni lacks for this to be a first-class feature: [docs/GAPS.md](docs/GAPS.md)
