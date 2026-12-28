# Results

## Setup

| | |
|---|---|
| Box | One rented 8x RTX 4090 D (24 GB) box, 7 cards used |
| Front | MiniCPM-o 4.5, `--variant session`, `max_sessions 1`, 2 cards |
| Executor and router | Qwen3.8-27B, bf16, TP=4, thinking off, 4 cards |
| ASR | Qwen3-ASR-1.7B, 1 card |
| sglang-omni | 53b87cf (2026-10), SGLang 0.5.22 |
| Browser | Playwright headless Chromium, 1280x800, JPEG quality 70, in the same container |
| Voice input | Recorded utterances (Qwen3-TTS, Chinese and English) played at real-time pace into the gateway's microphone socket |

The gateway, browser and test client all ran on the GPU box, so no number below includes a network hop.

## Acceptance

| # | Criterion | Status |
|---|---|---|
| 1 | "打开 Wikipedia 搜 SGLang，把第一段读给我听" | **Not met as written** (see the H200 section: real Wikipedia has no SGLang article). The 4090 box cannot reach Wikipedia. The same flow passes on a local two-article stand-in (`testpage/wiki`): search, open the result, return the first paragraph. The paragraph is spoken by the client's speech synthesis, not by MiniCPM-o (see GAPS 2). |
| 2 | Mid-task "等等，改搜 vLLM": old actions stop, new task starts, same session | **Passes** on the stand-in wiki and on the form ("等等，名字改成 Grace Hopper，赛道选 Training"). |
| 3 | Form task with three or more steps on a local page | **Passes.** Four fields by voice, 8 actions, spoken "确认" before submit, submitted values read back from the page. |
| 4 | Measured numbers | Below. Live-microphone numbers are missing. |
| 5 | 1 to 2 minute screen recording | **Done without sound and without a live speaker**, driven by recorded speech (recording not included in the repo). |

## One H200 (current code, sglang-omni a2e80bb = main of 2026-12-16)

All three services share one H200 (141 GB): MiniCPM-o 4.5 and Qwen3-ASR hold 39 GB, Qwen3.8-27B (no TP,
`--mem-fraction-static 0.88`, 20 GB of KV) brings the card to 134 GB. The gateway, the browser and the web client run
on a laptop and reach the models through an ssh tunnel that adds about 250 ms to every request.

| Metric | Value | Note |
|---|---|---|
| Executor step, measured on the node | 228 ms (first token 94 ms, 10 output tokens) | median of 8, front idle |
| Executor step, measured from the laptop | p50 464 ms, p90 599 ms | 42 steps, includes the tunnel |
| Action interval from the laptop | p50 467 ms, p90 695 ms | 32 |
| End of speech → first action from the laptop | p50 1.33 s | 10 tasks; the first one after start-up took 4.4 s (cold ASR 1.7 s, cold model 1.9 s) |
| ASR from the laptop | p50 315 ms | 13 |

Per output token the H200 is only a little faster than TP=4 on 4090s (about 13 ms against 18 ms), so the step went
from about 300 ms to about 230 ms, not to a fraction of it.

**Real Wikipedia** (acceptance 1 and 2, recorded speech): the executor opened Wikipedia and looked for SGLang. Wikipedia
has no SGLang article, and the executor said so instead of reading a paragraph. After "等等，改搜 vLLM" it searched
again and returned a "first paragraph of the vLLM article". Wikipedia has no vLLM article either (the title redirects
to a section of "Transformer (deep learning)"), so **that answer was at least partly made up** and the criterion is
not met as written: there is no first paragraph to read for either term.

On this version `response.cancel` is accepted by the MiniCPM-o session and the sliding window keeps a long session
alive; the front read out page content on its own (a donation banner, the "no article" notice).

Recording (not included in the repo; web client, no audio, recorded speech as input): form with spoken
confirmation, spoken change of plan and spoken stop, Wikipedia with a follow-up, STOP button.

## Holo4-27B as the executor (one H200, gateway and browser on the node)

`--executor-style tools` drives Hcompany/Holo4-27B (a GUI fine-tune of Qwen3.8-27B, weights CC BY-NC 4.0) the way its
documentation asks: function calling, screenshots in `<observation>` tags, a multi-turn history. Two deliberate
deviations for speed: thinking is off (with thinking one step took 12 s) and one screenshot is kept instead of three.

| Scenario | Qwen3.8-27B, one-line format | Holo4-27B, function calling |
|---|---|---|
| 2048 "start a game and keep playing" | **Fails**: clicks only, never presses a key | **Plays**: arrow keys, score 232 with a 32 tile in 36 moves; the moves are a fixed cycle, not board reading |
| 2048 "only left and down from now on" | Passes | Passes, and reports when neither direction can move |
| Form, spoken confirmation, change of plan, spoken stop | Pass | Pass |
| Real Wikipedia search | Passes in 1 to 8 steps | **Poor**: loops or scrolls for dozens of steps before answering |
| Step time on the node | 228 ms | 640 ms (2400 prompt tokens, 25 output tokens) |
| Action rate | about 3 per second | about 1.5 per second |

Holo4 with the one-line format behaves like Qwen (clicks only on 2048), so the difference comes from the prompt format.

Image requests never got a partial prefix-cache hit on this model (`#cached-token: 0` on every step, default settings
and `--hybrid-cache-checkpoints-level 3 --chunked-prefill-size 512` alike; only an identical repeat hits). Every step
therefore prefills the whole prompt, which is why the history is capped at 8 turns.

Also fixed here: two front loops could start and fight over the server's single session slot (HTTP 503, and the loser
dropped the winner's connection).

The front model invents content: asked to read the SGLang article it said "SGL-AXAG 是一种通用的预训练语言模型架构"
before the executor had found anything.


## Latency after the three changes (current code)

Changes: no separate routing call (the executor's first step decides whether the words are a request), one-line
actions instead of JSON (about 8 output tokens instead of 24), and speculative ASR plus first step after 0.25 s of
silence, committed at 0.6 s and discarded if the user keeps talking. Same box, same recordings, one run per scenario.

| Metric | Before | After | Samples (after) |
|---|---|---|---|
| End of speech → first action | 2.0 to 3.0 s | 0.74 to 1.06 s | 6 tasks |
| Executor model time per step, p50 | 0.58 to 0.84 s | 0.30 to 0.56 s | 4 runs |
| Action interval, p50 | 0.56 to 0.88 s | 0.33 to 0.61 s | 4 runs |
| Interruption: end of the correction → old task stopped | 1.20 to 1.66 s | 0.68 to 1.05 s | 3 |
| Voice stop: start of "停下来" → stopped | 1.46 s | 0.84 s | 1 |
| Actions started while the user was speaking | 0 | 0 (one action already in flight landed 4 ms before speech was detected) | 3 interruptions |
| Actions after an emergency stop | 0 | 0 | 1 |

All four scenarios still pass. Step time is bimodal (about 0.3 s or about 0.6 s for the same kind of action); the cause
was not investigated. The first version of this change let the old task keep acting while the user spoke, because a
result computed from a partial utterance released it; that was caught by the test and fixed before these numbers.

The sections below describe the first version and are kept for the breakdown.

## Latency before the changes

| Metric | Value | Samples |
|---|---|---|
| End of speech → first action | 2.0 to 3.0 s | 9 tasks |
| of which: silence the VAD waits for | 0.6 s (fixed) | |
| of which: ASR | 0.11 to 0.45 s | 12 utterances |
| of which: intent routing (one Qwen3.8-27B call) | 0.49 to 0.97 s | 9 |
| of which: first executor step | 0.5 to 0.9 s | |
| Executor model time per step | p50 0.58 to 0.84 s, p90 0.76 to 1.14 s | 5 runs, 3 to 8 steps each |
| Action interval | p50 0.56 to 0.88 s, p90 0.97 s without a navigation; 3.0 s across a page navigation | same |
| Interruption: end of the spoken correction → old task stopped | 1.20 to 1.66 s | 5 |
| Actions started between the first sound of the correction and the new task | 0 | 5 |
| Emergency stop, button: message received → stopped | 0.3 to 0.9 ms | 3 |
| Emergency stop, voice "停下来": start of the word → stopped | 1.46 s | 1 |
| Actions after an emergency stop (watched for 3 to 4 s) | 0 | 2 |
| Visual tokens per step | about 960 to 1000 (prompt 1223 to 1490 tokens, 260 of them text) | |

The 300 ms requirement holds for the button and the key. For voice, no action starts from the moment speech is
detected, so nothing new happens while "停" is being said, but the stop itself is confirmed only after the VAD's 0.6 s
of silence plus ASR. Since then steps that can be undone go on until the words are judged. Enter, a confirmation, a
question, the end of the task, and any button whose name does not say that it only opens, moves around, searches or
starts a reply wait for the verdict.

## GPU memory

| Service | Cards | Used |
|---|---|---|
| MiniCPM-o 4.5 duplex | 2 | 19.9 GB + 10.8 GB |
| Qwen3.8-27B TP=4 (`--mem-fraction-static 0.85`, mostly preallocated KV) | 4 | 23.4 + 23.0 + 23.0 + 23.0 GB |
| Qwen3-ASR-1.7B (`--mem-fraction-static 0.25`) | 1 | 9.0 GB |

## Where the time goes

1. **Before the first action, most of the wait is not the GUI model.** Of about 2.3 s, 0.6 s is the fixed VAD silence
   and 0.5 to 1.0 s is the routing call. Routing exists only because the front model cannot emit a task (GAPS 1). A
   front that produced the instruction itself, or a streaming ASR with semantic end-of-turn, would remove about half.
2. **A step is bound by decoding, not by the screenshot.** Measured with streaming on the form page (median of 5):

   | Screenshot | Prompt tokens | Output tokens | First token | Whole step |
   |---|---|---|---|---|
   | 1280x800 | 1264 | 24 | 119 ms | 561 ms |
   | 960x600 | 834 | 24 | 107 ms | 547 ms |
   | 640x400 | 504 | 24 | 86 ms | 522 ms |

   Prefilling about 1000 image tokens costs roughly 0.1 s; the other 0.44 s is decoding 24 tokens of action JSON at
   about 18 ms per token. Shrinking the image saves almost nothing. A shorter action format and faster decoding are
   what shorten a step. Executor KV reuse through SGLang streaming sessions was **not implemented**; at this prefill
   cost it would save at most about 0.1 s a step.
3. **TP=4 on 4090s is slow for a 27B model.** This is a property of the box; the same loop on one H200 was not measured.
4. **Page navigation costs up to 3 s** in this setup: a screenshot taken during a navigation fails and is retried
   after a 2 s timeout.

## Problems found along the way

| Problem | What happened | Fix |
|---|---|---|
| Native `<select>` popups are not in page screenshots | The model clicked where it guessed the option was and hit Submit (caught by confirmation) | A `select` action that sets the option by label |
| ASR heard "agent's track" for "Agents track" | `select` failed for 30 s | Failed actions go back to the model with the real option list; it corrected itself on the next step |
| TTS/ASR turned "SGLang" into "s g l a g n" | Wrong search term | The router gets a small vocabulary of expected names |
| Front session died after about 110 s | `context_exhausted` at 8192 tokens with one screen frame per second | One unsliced frame every 4 s; the gateway reopens a closed front session |
| The front answers on its own | It described a made-up place called "SGLAGN", and said "Now I'm clicking submit" before anything was clicked | Not fixed; see GAPS 2 |

## Router, instant grammar and a streamed multi-line planner (2026-12-16)

After reading Freefall (github.com/walidboulanouar/freefall, MIT) three of its ideas were ported to the gateway: exact
phrasings resolved with no model call, a text-only routing call before any screenshot, and a planner that writes several
action lines per turn, each executed the moment it is complete. One H200, text requests injected over the WebSocket
(no microphone, no ASR in these numbers), gateway on the laptop behind an SSH tunnel (0.13 to 0.25 s a round trip).

Isolated browser, mail form then 2048, the same request sequence for every row:

| executor | format | mail form filled (6 actions) | 2048 pace | subject typed |
|---|---|---|---|---|
| Holo4-27B | function calls, one per step | 6.5 s | 1.1 moves/s | wrong twice ("主题", "周会" for "周报") |
| Qwen3.8-27B | function calls, one per step | 6.4 s | 1.2 moves/s | correct |
| Qwen3.8-27B | lines, up to 4 per step, streamed | 2.1 s | about 5 moves/s | correct |

Neither model batches calls in the function-call format, whatever the prompt says. Holo4 also miscopies Chinese text
(it garbled dictated text in the routing call too), so dictated text is cut from the transcript and never regenerated.

Same sequence, line format: a spoken revision while the send confirmation is pending declines the send and switches
tab in 0.6 s; "换成只用右和上" mid-game changes the moves; "在正文后面再写一句谢谢" appends; "把主题改成月报" replaces.

Real Windows desktop (`--desktop`), text requests, checked on a screenshot afterwards:

| request | path | time to action |
|---|---|---|
| 打开记事本 | instant grammar, Start search | 1.8 to 2.9 s |
| dictation (three sentences) | instant grammar, pasted | 0.41 to 0.53 s |
| 换行 | instant grammar | 0.42 s |
| 嗯好的 | routing call, ignored | 0.40 to 0.55 s |
| 点一下编辑菜单 | routing call, then one screenshot step | 1.9 s |
| 把记事本窗口最大化 | routing call, key press | 1.1 s |

Not measured here: the microphone path (VAD and ASR add to every number above), Esc and physical-input preemption on
the desktop (implemented, never exercised), the risky-action confirmation on the desktop, UI Automation element tables
(not implemented), and anything on the desktop beyond Notepad.

## UI Automation control table on the desktop (2026-12-16)

`gateway/desktop/uia.py` reads the named, enabled, on-screen controls of the foreground window (one cached `FindAll`, at most
60 controls) and the executor lists them next to the screenshot; `click #N` lands on the control's own centre and the
confirmation check reads the control's own name. Needs `comtypes`.

| window | controls read | read time |
|---|---|---|
| Notepad (Windows 11) | 22 | 40 to 72 ms |
| a custom drawn chat app | 0 (nothing exposed) | 11 to 29 ms |

Real desktop, Notepad, text requests: "点一下加粗按钮", "再点一下斜体按钮" and "点一下新建标签页的加号" each clicked the
control of that name ("Bold (Ctrl+B)", "Italic (Ctrl+I)", "Add New Tab") in 1.5 to 1.7 s. The last one was clicked
twice: the model repeated the click on its second turn, so two tabs were added. Not measured: a browser window, any
window with more than 60 controls, and whether the table changes the result on requests that worked without it.

The same session fixed 2048 on the desktop: asked to play, the model clicked the board twice, pressed one key and
declared the request done (the browser prompt said to keep playing, the desktop prompt did not), and a reply with no
command line looped silently to the step cap. A dry run of the two failing requests on a 2048 screenshot now returns
four arrow keys each; it was not replayed on the real desktop.

## Demo script rehearsal on the real desktop (2026-12-16)

`tests/desktop_demo.py --new-desktop`, text requests, Qwen3.8-27B. Open Notepad 1.8 s; three dictation steps 0.42 to
0.45 s each; "点一下加粗按钮" 2.0 s; "打开浏览器" 1.8 s; opening play2048.co 4.0 s (4 actions); "帮我玩 2048" first key at
1.7 s, 28 keys in 8 s; "换成只用左和下" first key at 1.4 s, only left and down afterwards; "停" stopped at once. The
board was checked afterwards (score 452, a 64 tile).

Three things went wrong or differently from the plan:
* A rule added against repeated clicks ("never repeat a previous action") made the model declare 2048 done after about
  4 s. The rule now excludes game keys; the numbers above are from the rerun.
* Chrome was already running, so "打开浏览器" raised its existing window outside the new virtual desktop, off the
  primary monitor. The executor's screenshot covers the primary monitor only, so the model played 2048 without
  seeing the board.
* Chrome showed its profile picker and the model picked a profile without asking.

## Slay the Spire 2 with a Claude screenshot executor (2026-12-16)

Routing stays on the self-served Qwen3.8-27B; only the screenshot executor changes (`--vision-model`).

Next-action bench (`bench/sts_steps.py`, 7 game states x 2 runs: play a card, 0 energy so end turn, enemy turn so
wait, enemy just died, event choice, map node):

| Model | Correct | First action p50 | Cost per step |
|---|---|---|---|
| claude-fable-5-2 | 14/14 | 0.7 s | $0.018 |
| claude-opus-5-5 | 14/14 | 1.1 s | $0.011 |
| claude-sonnet-5-5 | 12/14 | 1.2 s | $0.005 |
| claude-haiku-5-5 | 8/14 | 0.9 s | $0.0002 |
| qwen/qwen3.8-max-0902 | 13/14 | 7.6 s | |
| deepseek-v4.1-flash-1214, gpt-5.6-luna, gpt-5.6-terra, kimi-k3.1-pro | 11/14 | 1.6-3.2 s | |
| z-ai/glm-5.4 | 9/14 | 0.5 s | |
| gemini-3.8-flash | 8/14 | 4.3 s | |
| inkling-2-small / inkling | 7/14 / 1/14 (empty replies) | | |
| Qwen3.8-27B (self-served) | 4/14 | 0.4 s | |

DeepSeek has no image input on its Pro line; v4.1-flash-1214 is the newest DeepSeek that reads screenshots.

Real games, from the map to the loot screen, no wasted actions in any of them:

| Executor | Fight | Time | Model time per step |
|---|---|---|---|
| claude-fable-5-2 | 2 fights back to back incl. rewards and map | 115 s | 0.4-1.0 s, rare 2-3 s |
| claude-opus-5-5 | 3 enemies | 104 s | 1-4 s, up to 6.5 s |
| claude-sonnet-5-5 | 1 enemy | 70 s | ~1 s, but picks a wrong card on 2/14 states |

Fixes that made the game playable: clicks hover 0.15 s and hold the button 0.08 s (the game drops a press and release
in one frame, which left every card selected but unplayed); "no effect" is judged by screen difference since games
animate their background; a `wait` command for the enemy turn; Claude calls retry when the connection drops before
any text; the VAD keeps two chunks before speech starts and accepts a 0.1 s utterance (a one-syllable "停" was
dropped, then heard as "赢").

Voice rehearsal (`tests/voice_seq.py`, Windows TTS voice through the real VAD, Qwen3-ASR and router): collect rewards,
"停" (stopped at once), go on, "帮我打这场战斗", "这回合别打了，全用防御，然后结束回合" (two blocks, end turn, done),
"停", "继续把这场打完" (won). First action 1.5-1.9 s after the end of speech; every sentence recognized exactly.

Not verified: a physical key stop inside the game (injected keys are filtered out by design; note that Esc also opens
the game menu), a live microphone in the room, and the new click timing on Notepad and 2048 (they use keys and the
fast route, so it should not matter).

## Session memory replay (2026-12-17)

`python -m bench.memory_replay` replays seeded synthetic sessions through the plain log tail and through the session memory (`gateway/session/memory.py`) at the same size limit, and builds the context before every request as the executor gets it. The log tail is the raw lines the gateway kept before, the newest that fit. No model is called and no GPU is used. A session mixes screen tasks of 1 to 20 actions (one in five interrupted), single key presses and dictation runs. Retention is the share of earlier, uninterrupted instructions that are still in the context, by how many requests back they were given.

200 sessions of 60 requests:

| Context | Retention, all | 1-5 back | 6-20 back | 21+ back | Characters, mean | p95 | max | Build, p50 | Record, mean |
|---|---|---|---|---|---|---|---|---|---|
| Log tail, 2000 characters | 18.2% | 92.7% | 8.1% | 0.0% | 1860 | 1998 | 2000 | 3.5 us | 0.2 us |
| Session memory, 2000 characters (default) | 86.5% | 100.0% | 100.0% | 69.3% | 1709 | 1997 | 2000 | 15 us | 26 us |
| Log tail, 4000 characters | 35.2% | 100.0% | 47.9% | 0.0% | 3536 | 3998 | 4000 | 6.6 us | 0.2 us |
| Session memory, 4000 characters | 100.0% | 100.0% | 100.0% | 100.0% | 2673 | 3967 | 4000 | 18 us | 21 us |

100 sessions of 200 requests, where both limits are reached: the log tail keeps 5.5% of the instructions at 2000 characters and 11.2% at 4000. The session memory keeps 33.6% at 2000 characters (all of the last 20 requests, 18.0% of older ones) and 69.7% at 4000 (all of the last 20, 62.5% of older ones), and the context never exceeds its limit.

A finished request whose outcome has been given up keeps a `you: done` line, so that it does not read as a request nobody answered. The marks take room: a first version that left only the instruction line kept 96.8% at 2000 characters in the 60-request sessions, against 86.5% now.

Build is one call that renders the context; record is the cost added to every logged event, which is where older events are folded and the size limit is applied. Times are CPython 3.12 on one core of a Threadripper PRO 7955WX that was busy with other jobs.

With real models (same day): Qwen3.8-27B-FP8 as router and executor on SGLang 1.0.0 (`--mem-fraction-static 0.70`, one running request, a KV pool of 20,498 tokens) next to Qwen3-ASR-1.7B on one RTX A6000 that another job was also using. Browser mode, typed requests, a fresh gateway for every session. The model server was not restarted between sessions.

`python tests/memory_run.py ws://127.0.0.1:8900/ws` plays 11 requests on three tabs. The first gives a name and an email address for the signup form, the form is reloaded, and the last asks to type "the email address I gave for the signup form" into the mail page, 34 session lines later. With the log tail the executor gave up on the last request in 3 of 3 sessions and typed nothing. With the session memory it typed the right address in 3 of 3 sessions when the router and the executor both read the memory, and in 3 of 3 again with the change as it is now, where only the executor reads it. The ten requests before it ended the same way in all nine sessions. The session context stayed small in this session (591 characters at the median, 820 at the 90th percentile). The first six sessions were interleaved between two gateways from the same commit with and without the session memory, and took 68 to 79 s with the log tail and 73 to 78 s with the session memory, which did two more actions.

Cost of a larger context in a model call, measured on the routing call while it still read the whole memory: 12 of the synthetic 60-request sessions per row, each context passed once to `gateway.router.route_request`, the two contexts of a session called back to back in alternating order.

| Size limit | Log tail: characters | prompt tokens | route, median | Session memory: characters | prompt tokens | route, median | Memory against tail in a pair, median |
|---|---|---|---|---|---|---|---|
| 4000 | 601 | 1238 | 1.11 s | 3874 | 2623 | 3.18 s | 2.4x |
| 4000, repeated | 601 | 1238 | 1.26 s | 3874 | 2623 | 3.14 s | 2.3x |
| 2000 | 601 | 1238 | 1.05 s | 1980 | 1921 | 1.66 s | 1.7x |

The server took only the 896 tokens of the system prompt and the tool list from its prefix cache in every one of these calls, also in a separate check where a context had only grown at its end, so on this server the time of the call follows the prompt size. Single calls ranged from 0.83 to 2.00 s with the log tail and from 2.06 to 4.75 s at 4000 characters: the card was shared, and the times came in two groups about a factor of two apart. All 72 calls were routed to the screen executor.

Every request waits for the routing call, so the router now reads only the newest events, which is what the 16-line log tail gave it: its prompt is the same as before this change. The executor reads the whole memory, and its default limit is 2000 characters and not 4000 for the same reason.

Not verified: the time of an executor step with a context at the size limit (the table is the routing call); a server with more memory or several GPUs, where a prefix cache that holds the session part would change the cost; the tools executor style; spoken input and desktop mode; and a real-model session long enough to reach the size limit.

## Prefix cache of the executor on SGLang 1.0.1 (2026-12-24)

A new screenshot should cost only the image and the text after it, because the system prompt before it is the same in every step. On SGLang 1.0.1 with its default `--hybrid-cache-checkpoints-level 2`, about one step in eight of a single session found nothing cached and prefilled all of its roughly 1,900 tokens. The server drops the state saved at token 704, just before the screenshot, when a step on an unchanged screen resumes from a deeper state and its longer action history passes another multiple of 64 tokens. The next new screenshot then starts from zero. This is sgl-project/sglang#55741, fixed after 1.0.1. `--hybrid-cache-checkpoints-level 3` has no such limit, and `scripts/serve_models.sh` passes it when `LLM_PYTHON` is set.

The 18 quick tasks of the common tasks benchmark (#5857) in browser mode, with Qwen3.8-27B bf16 as router and executor on one H200 (TP=1, otherwise the launch line of `scripts/serve_models.sh` with MTP drafting). Levels were interleaved in the order of the rows, with a fresh server for each. Times are the server's own, from its request log.

| Tasks at a time | Level | Steps with nothing cached | First token, median | p90 | Tasks passed |
|---|---|---|---|---|---|
| 1 | 2 | 10 of 89 | 167 ms | 232 ms | 6 of 18 |
| 1 | 3 | 1 of 98 | 155 ms | 177 ms | 6 of 18 |
| 1 | 2 | 12 of 94 | 168 ms | 224 ms | 6 of 18 |
| 1 | 3 | 1 of 101 | 155 ms | 188 ms | 6 of 18 |
| 4 | 2 | 10 of 200 | 232 ms | 385 ms | 12 of 36 |
| 4 | 3 | 1 of 180 | 216 ms | 411 ms | 12 of 36 |
| 4 | 2 | 12 of 191 | 218 ms | 359 ms | 12 of 36 |
| 4 | 3 | 2 of 222 | 190 ms | 313 ms | 13 of 36 |

With one task at a time the same six tasks passed in every run. The time of a whole task did not change measurably: the median of the passing tasks was 3.4 and 2.5 s at level 2 and 2.5 and 2.6 s at level 3. The server started in 72 to 78 s at both levels. Replaying 106 recorded steps, the pool of saved states peaked at 4% at both; at level 3 with four tasks at a time it reached 24%.

Not verified: TP=4 as in the script, more than four tasks at a time, and desktop mode.
