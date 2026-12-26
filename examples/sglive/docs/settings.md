# Settings

The README shows [how to pass these](../README.md#settings). Defaults are in `python -m gateway --help`.

## Models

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

* The router accepts Chat Completions `message.tool_calls` and Qwen XML. Multiple routing calls or a length-limited reply fall back to `look`.

* `--tts-base-url`, `--tts-model`, `--tts-voice`, `--tts-ref-audio`, `--tts-ref-text`, `TTS_API_KEY`: optional streaming voice replies through any OpenAI-compatible `/v1/audio/speech` server that streams 16-bit PCM (off by default; pass `--tts-base-url off` to disable a YAML value). The browser plays progress updates, questions, confirmation prompts and successful answers at the server's `X-Sample-Rate`, stops immediately when you speak or press Stop, and records an estimate of what you heard in session memory. Pass `--tts-ref-audio` (and optionally `--tts-ref-text`) for voice-cloning checkpoints such as Qwen3-TTS Base, CosyVoice3 or Drama 3. Leave it unset with `--native-client`, which has no audio playback, and use headphones or browser echo cancellation when the microphone is open.

## Executor

* The default line-style reply budget is 4096 tokens, before reasoning allowances. Literal `type_json` and `append_json` commands must fit as complete JSON strings; split longer text into short complete chunks.

* In browser line mode, `--max-steps` keeps the same action-capable decision budget. After a successful real action in the last step, one read-only terminal decision may confirm `done`. It cannot execute another action.

* Set `EXPLICIT_CLICK_COUNT=1` to let the router request an explicit total of identical clicks or ordered click groups (off by default). Totals and group widths range from 2 to `--max-steps`. The executor matches ordered coordinates and model-provided names in the same tab or desktop window. For desktop `click #N`, it matches the role and native handle within the window, even when the label or button size changes. Without a handle it matches role and bounds, so resizing can reset the count and a replacement in the same place can look identical. Changes to the URL within a tab or to the page's live button text do not reset the count. Only successfully dispatched clicks advance it. Skipped inputs do not count. Failed or uncertain dispatches cancel the count. Reaching the total stops the request even if the application ignored a click. It never generates clicks. Only repeated single clicks can defer the no-effect stop. A wrong count may cut a task short or delay loop detection.
  With `LISTEN_AHEAD=1`, an accepted draft bypasses the router result, so the executor gets no `click_count` and cannot enforce the requested total for that utterance.

* Set `SGLIVE_CLICK_SEQUENCE_HINT=1` to report consecutive rounds of identical ordered clicks within a request. From the third round the model sees the count. A round must involve two or more distinct positions. Multiple complete rounds in a reply count separately. The count is appended to existing feedback, including `NO EFFECT` and `SMALL CHANGE`. Refreshing the macOS controls alone preserves the count. Only byte-identical consecutive screenshots trigger extra guidance about possible stalls and requested repeats. Background animation can hide a stall. The count describes inputs already executed. It cannot interrupt a reply in progress, enforce a requested limit, or determine task success. Off by default.

* Pass `--executor-style tools` for a vision model that streams function calls. The executor assembles argument fragments by index and pairs each result with its call ID. Coordinates accept numbers or numeric strings. Desktop clicks can omit the element description. The default executor still uses action lines.

* Set `SGLIVE_REVIEW_REPEAT=1` to review a possible repeat on the second step of a request (off by default). For OpenAI-compatible line mode with multi-image support, a reply starting with the first click sequence or its final click is discarded before dispatch. If the first reply contains complete identical rounds such as A B A B, the next A B is enough to trigger review. An explicitly expected group keeps its requested width. The next step uses a fresh screen and before/after crops around the last click. This costs one extra model request within the step limit and may delay an intentional repeat. The model can still choose to repeat. Tools mode and the Claude SDK are unchanged.

* `--executor-check` (off by default): in the browser, with action lines, a `done` first has to pass a check. The next step writes one line for each part of the request with what the screenshot shows, then either finishes or goes on with what is missing. What the page does not say counts as answered once the user is told so. After such a `done`, an action that needs a confirmation is asked about only if the user has confirmed nothing for this request yet. Otherwise the request ends there as not finished, and the user is told what was done and what is missing. One request is checked at most twice, and the `done` after that counts. A check is one more short reply, unless the `done` came with actions, which are looked at again anyway. On 72 browser tasks with Qwen3.8-27B, more runs passed (50% instead of 42%), but a task took about 1 s longer and slightly more runs did something nobody asked for.

* Pass `--executor-notes` for requests that need facts from several pages or desktop windows. In line style, the executor can write `note TEXT` before it leaves a page or window, and every later step of the request shows all notes. The first `tab`, `goto` or `open` away from a page or window without a note is held once to ask for one, which can cost one extra step. On macOS, this also applies to a plain `click #N` on a native tab marked as unselected. Other desktop clicks and shortcuts that switch windows are reported next to the notes after the switch, so the model can go back. Notes last for one request.

## Speed

* `--draft-steps` (on by default): in browser line mode with a non-Claude model, local or private servers attempt a speculative request at the first of two previews at 0 and 0.125 s, subject to the native load guard. A matching second preview retries admission through native deduplication, and a mismatch cancels obsolete work without replacement. Hosted endpoints preview at 0, 0.06, 0.125 and 0.25 s and send at most one request after a changed page becomes still and is no longer loading, without a load query. Fixed settling retains its full duration for hosted endpoints. Replay requires the exact committed request. Ordinary observation and early release remain independent of Draft admission. The step's `action` and `done` events carry `drafted`, and `cached_tokens` is the drafted request's own count, so it is low on a hit.

* Set `EXECUTOR_EVENT_DRIVEN=1` (off by default) for adaptive observation of explicit WAIT commands in browser line mode. WAIT can wake on localized structural or chromatic progress and retains its credit and debt accounting. It works independently of Listen Ahead, Listen Prefill and `--draft-steps`. Ordinary action observation supports Draft on or off.

* Set `LISTEN_PREFILL=1` to prefill the current screen and session text while the user speaks, so the first screenshot step mostly prefills the new words. It serves microphone requests in browser mode and line style, and only when `--vision-base-url` is a loopback or private address, so a hosted endpoint never gets these requests. Each new frame costs up to two extra image requests, and none are sent while the server has other requests. At most 12 are sent per utterance, and a request with a 0.6 s pause in it, or a correction, is more than one utterance. With `LISTEN_AHEAD=1`, screen prefill stops for the utterance as soon as an eligible partial starts planning. A server with a small Mamba state pool may gain nothing.

* `--speculate` (on by default): the first screenshot step starts while the router decides. It acts only when the route is `look` on a finished utterance and is discarded otherwise, at the cost of one extra executor request per discarded utterance. Pass `--no-speculate` to save those requests, for example at an endpoint that charges for each one.
  Inspect `GET /metrics/speculation` for gateway-lifetime counters. Missing counter keys mean zero occurrences. This endpoint contains no prompts, images or user identifiers.
  * `started`, `adopted` and `discarded` count speculative executor runs. Adoption means routing released the speculative run. It does not imply a successful user action. `tasks_cancelled` overlaps these outcomes.
  * `requests_started` counts visual stream attempts begun before adoption, excluding prefill and listen-ahead drafts. An executor cancelled during capture may make no request. Retries may start more than one. Counts reflect client attempts, not provider receipt.
  * The `adopted_` and `discarded_` counters are attributed once both the routing decision and stream closure are known. Within each group, `requests` splits into `closed`, `cancelled` and `failed`. A client cancellation does not confirm server cancellation.
  * Within each group, `consumer_closed` is a subset of `closed`. Missing usage is split by the last stream evidence into `missing_before_chunk`, `missing_during_stream` and `missing_after_finish`. A closed stream does not prove the model stopped.
  * Independently, `complete`, `partial` and `missing` count streams by usage coverage. Only terminal usage with both counts contributes to `prompt_tokens` and `completion_tokens`. Partial snapshots go to separate `partial_prompt_tokens` and `partial_completion_tokens` counters. Unknown consumption cannot be inferred from missing reports. These are provider-reported token counts, not costs or saved compute.

* Set `LISTEN_AHEAD=1` (browser mode only) to draft the first step from partial transcripts while the user is still talking. The draft runs once the utterance ends if it still matches the final transcript and the page; a step that could submit, send or delete never runs from a draft. Keep `--speculate` on with it: alone, the first action comes sooner but the whole task takes longer. It needs about 1.6x the model calls of `--speculate` per voice request, and a speech recognizer that serves requests concurrently: with one that takes them one at a time, a partial still running when the user stops delays the final transcript.

## Voice

* Words spoken during a screen task are judged against that task. A change restarts it with everything you asked for so far, a stop ends it, and talk with other people leaves it alone. A status question such as “到哪一步了？” or “Are you done yet?” is answered with the latest progress message or attempted action; an attempted action alone does not confirm its result. An unrelated request waits: when the task is over SGLive asks whether to start it, and a plain yes within a minute does.
* `--task-progress` is off by default. If the task ends while a status question is still being recognized, it keeps that question from being taken as a new request. It works without a realtime front, where optional TTS can read the reply aloud. The native client displays subtitles only.

* The included macOS microphone component enables Apple voice processing to reduce speaker echo. Other audio uses the minimum ducking level with speech-dependent ducking, rather than fixed attenuation while the microphone is open. Pass `--no-native-mic-voice-processing` to use raw microphone capture with headphones or an incompatible input/output device. A failure to enable voice processing stops microphone startup and leaves text input available; it does not silently switch to raw capture. This setting does not configure an external `--native-capture-helper`, whose processing depends on that helper.

* `--vad-rms` (500): how loud a microphone chunk must be to count as speech. When the microphone has gone 12 s without a 0.6 s pause below it, usually because people talk nearby, speech must also be 8 times as loud as the quietest moments of those 12 s to start and 3 times to continue, so that the talkers do not hold the agent. One loud voice next to you, such as a video, and loud typing still count as your speech.
* `--tts-barge-in` (on): let speech interrupt a spoken reply. Pass `--no-tts-barge-in`, or set `tts_barge_in: false` in YAML, to let a reply finish when the microphone picks up notification sounds or the reply itself. Stop and Esc still interrupt immediately, and a spoken stop phrase stops the task after its transcript is routed.
* `--tts-barge-in-min-seconds` (0): with barge-in enabled, seconds of continuous speech required before a spoken reply is interrupted. A short notification sound can still produce a transcript, but it does not cut off the reply until it lasts this long. A shorter stop phrase still stops the task after its transcript is routed. Set it to about 1 to ignore short notification sounds; pressing Stop or Esc still interrupts immediately.

## Screen, logs and the rest

* Pass `--desktop` to operate the Mac or Windows desktop. See [Desktop setup](../README.md#desktop-setup) for permissions and additional dependencies.
* Pass `--client-screen` to let the connected [Voxt](../../../Voxt/docs/sglive.md) app act on its Mac in place of this process, which then needs no permissions, browser or status bar (an experiment, off by default). So far it can type dictated text, and look at the screen and click the listed controls for a task. The other actions of a task fail, and single keys end with an error. It needs `--executor-style line`.

* `--asr-base-url`, `--asr-model`, `--front-ws` (off by default), `FRONT_DELEGATE=1` (opt in when `--front-ws` points to a Realtime-Venus session with `delegate` function calls; declares `delegate` in `session.tools` without overriding the checkpoint's prompt, routes `response.function_call_arguments.done` directly to the executor without a duplicate idle ASR + router pass, and returns results via `conversation.item.create` `function_call_output`; while idle, starting dictation by voice requires typed text or leaving `FRONT_DELEGATE` off), `--start-url`, `--vocabulary` (names the recognizer tends to
  mangle), `--headed` to watch the browser window (with the status bar of [Desktop setup](../README.md#desktop-setup)), `--dump-dir` to keep every screenshot and, in `log.txt`, what the model was told at each step, how much the screen had changed, any reply that had no command and what was done (in desktop mode the session log goes there too; it all shows your screen and your words), `CLICK_MARK=1` to leave a ring on the page where the last click landed (browser mode),
  `--vad-trace <file>` to log the microphone level and each transcript, with every utterance sent to ASR saved as a WAV
  in an `utterances/` folder beside it, never deleted.

* `--front-hooks` (`module:Class`, off by default): hooks for a front that does more than talk; see `gateway/front_hooks.py` and the Sophon section of the [README](../README.md).
* `--browser-profile` (browser mode): a folder that keeps the browser's cookies and sign-ins between runs. Start once with `--headed` and sign in to the sites you want to use by voice. Use a folder of its own, never the profile of your everyday browser, and protect it like a password: a copy or a synced backup gives the sign-ins away. It needs a loopback `--host`. The agent then acts with your accounts: actions recognized as send, submit, delete or pay still ask first, everything else does not.

* `--supervised`: for a program that starts the gateway as its child, with `--desktop` or `--client-screen`. With `--desktop --native-client` it runs the floating bar and the microphone too, and the other program can turn the microphone on or off or hold it. It chooses the port, so `--host` and `--port` are refused. [The gateway inside Voxt](../../../Voxt/docs/sglive.md#the-gateway-inside-voxt-for-mac) describes the start and the end. Without it nothing changes.

* `--permissions` (macOS): prints whether this process has the permissions of `--desktop`, as `{"accessibility": true, "screen_recording": false, "input_monitoring": false}`, and exits. It opens no dialog, takes no screenshot and needs no key. macOS counts the permissions for the app that started the process.

* `--session-log-dir`: the folder for the session logs of browser mode (default `results/sessions` in `examples/sglive`). Set it when the gateway runs from a folder that must not change, such as a signed Mac app.
