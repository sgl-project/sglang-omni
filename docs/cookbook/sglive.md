# SGLive: Voice Computer Use

SGLive is a voice computer-use agent built as a cascade on SGLang-Omni. You speak; the agent looks at the screen
and operates an isolated browser or the real macOS or Windows desktop. You can change the request mid-task or stop it by voice
at any time, because the gateway keeps listening while the agent acts.

Each stage is a separate OpenAI-compatible endpoint, so any stage can be swapped by changing one setting:

| Stage | Default model | Served by | Endpoint |
| --- | --- | --- | --- |
| Listen | Qwen3-ASR-1.7B | SGLang-Omni | `/v1/audio/transcriptions` |
| Decide (routing, fast path) | Qwen3.8-27B | SGLang | `/v1/chat/completions` |
| Act (screenshot executor) | `--vision-model`: any OpenAI-compatible vision model, or a `claude-*` model | your choice | `/v1/chat/completions` or the Anthropic API |
| Optional full-duplex front | MiniCPM-o 4.5 | SGLang-Omni | `/v1/realtime` |

The code is in [`examples/sglive`](https://github.com/sgl-project/sglang-omni/tree/main/examples/sglive).

For MUSA, see the [SGLive MUSA recipe](../other_platforms/installation_musa.md#sglive): the default Qwen3-ASR-1.7B and Qwen3.8-27B cascade uses one 80 GiB MTT S5000 per model.

## Serve the models

On one GPU box, from a checkout of this repository:

```bash
sgl-omni serve --model-path Qwen/Qwen3-ASR-1.7B --host 127.0.0.1 --port 28902 --mem-fraction-static 0.06
python -m sglang.launch_server --model-path Qwen/Qwen3.8-27B --host 127.0.0.1 --port 28903 --mem-fraction-static 0.44
```

Both fit on one H200 next to each other. `examples/sglive/scripts/serve_models.sh` starts the same two services
plus the MiniCPM-o front on an 8-GPU box. If the models run on another machine, forward the ports to the machine whose
screen should be operated:

```bash
ssh -N -L 28902:127.0.0.1:28902 -L 28903:127.0.0.1:28903 <gpu-box>
```

## Start the gateway

On the machine whose screen should be operated:

```bash
cd examples/sglive
pip install playwright httpx fastapi "uvicorn[standard]" websockets pillow anthropic
playwright install chromium
python -m gateway
```

Open `http://127.0.0.1:8900`, allow the microphone, and speak. By default the agent drives a fresh Chromium window
with an empty profile; it cannot reach your desktop or your existing browser.

To pick the screenshot executor, pass `--vision-model` when starting the gateway. A `claude-*` name uses the Anthropic
API (`ANTHROPIC_API_KEY`); any other name is sent to `--vision-base-url`, with `VISION_API_KEY`. `--vision-base-url`
defaults to `--executor-base-url`, the router's endpoint, which is called with `EXECUTOR_API_KEY`.

For an authenticated Chat Completions endpoint, pass the URL ending in `/v1` as `--executor-base-url` and the model ID as `--executor-model`, and set `EXECUTOR_API_KEY` to the token without the `Bearer` prefix. The router accepts OpenAI `tool_calls`. The screenshot executor uses action lines by default. Pass `--executor-style tools` for streamed function calls. The key is optional and only applies to Chat Completions requests.

## Operate the desktop

With the gateway dependencies installed, pass `--desktop` to operate real applications. The gateway selects macOS or Windows automatically. Use one local client on a dedicated account. Only use model endpoints you trust with screenshots, control labels and speech. The optional realtime endpoint also receives screen frames.

On macOS 14 or later, grant Accessibility, Screen & System Audio Recording and Input Monitoring to the terminal or app launching the gateway. Restart it and run the following from `examples/sglive`.

```bash
pip install pyobjc-framework-Cocoa pyobjc-framework-Quartz pyobjc-framework-ApplicationServices pyobjc-framework-libdispatch pyobjc-framework-ScreenCaptureKit
python -m gateway --desktop
```

On Windows, install `pynput` and `comtypes`, then run `python -m gateway --desktop`.

* Any physical key press or click stops the running task. Keep your hands off the mouse and keyboard while it works.
* Saying "停", "等等" or "stop" stops it from the router, without waiting for the executor.
* For recognized sensitive actions, keep the target window in front and say “确认” to approve or “取消” to decline. The label and shortcut checks can miss actions.

Try these voice commands.

* On a Mac, say "打开文本编辑", then "新建文档", then "开始听写，今天下午三点开会".
* "打开记事本，帮我记一下：周六下午三点，带爸妈去体检"
* "开始听写" … "结束听写"
* "帮我打这场战斗" in a card game, then "这回合先防御", then "停"

## Act on a live screen: the tick executor

The screenshot executor works in turns: it takes a screenshot, waits for the model's reply, acts, and looks again. Whatever has to be done while it is on screen, such as answering a call that rings for a second, is over before the reply arrives.

`--executor-style tick` replaces the router and the screenshot executor with a policy trained to watch the screen as video, [gui-duplex-agent-tick-r3991-it120](https://huggingface.co/gui-duplex-agent/gui-duplex-agent-tick-r3991-it120) (a Qwen3-VL-4B fine-tune):

* Every 0.2 s the page's newest frame joins a window of the last 4 frames.
* When the previous request has returned, the policy gets the request, its event log (earlier actions and short memos, with their times) and the window. A request that returns up to 0.1 s after the tick starts it late, with the screen of that moment. Otherwise the tick is skipped, so at most one request is in flight.
* It answers `<ANSWER>WAIT, an action or COMPLETE</ANSWER><MEMO>a note of up to 24 characters</MEMO>`. The reply is streamed, and the action runs as soon as `</ANSWER>` arrives, while the memo is still being decoded.
* The page is a 360 x 800 phone screen with touch input, the screen the policy was trained on.

Serve the policy with SGLang and start the gateway in tick style:

```bash
SGLANG_VIT_ENABLE_CUDA_GRAPH=1 python -m sglang.launch_server \
    --model-path gui-duplex-agent/gui-duplex-agent-tick-r3991-it120 \
    --served-model-name gui-duplex-agent-tick --dtype bfloat16 --mem-fraction-static 0.3 \
    --context-length 65536 --max-running-requests 16 --enable-precise-embedding-interpolation \
    --speculative-algorithm NGRAM --speculative-num-draft-tokens 20 --mm-io-worker-num 1 \
    --host 127.0.0.1 --port 28904
cd examples/sglive
python -m gateway --executor-style tick --start-url "file://$PWD/testpage/call.html"
```

Every request goes to the policy word for word, so the router model is not needed for it. With a router, words during a task that are no request, such as "one moment", leave the task running; without one, everything but a filler such as "嗯" replaces it. Stop words work as in the other styles. An action that can send, buy or delete asks for a confirmation, and a no ends the task. A task ends after 120 s at the latest. The tick style drives the browser only.

To run the policy on a page without the gateway:

```bash
python -m gateway.tick "The courier will call any second now. Answer the call." \
    --start-url testpage/call.html --base-url http://127.0.0.1:28904/v1 --out episode.json
```

`--out` writes every request with its decision latency, and `--video DIR` records the page.

### Measured on SGLang

DynaCU-Bench (the 49 tasks without audio x 3 trials, scored by each page at the end of its time limit), `sglang==1.0.1` with the command above, one H200 serving the policy for 4 episodes at a time:

| Metric | Value |
| --- | --- |
| Success | 0.50 |
| Decision latency (request sent to decision decoded), p50 / p90 | 0.20 s / 0.30 s |
| Request with its memo, p50 / p90 | 0.22 s / 0.32 s |
| Decode | 1.0 ms per token (p50) |
| Ticks skipped because a request was still running | 28% |

The score is in the range of the policy's reference runs, 0.50 to 0.55. The frames of skipped ticks still reach the policy in the next window. One episode at a time skipped no tick in 3 x 60 s of recorded screens.

What the launch options are for:

* `--speculative-algorithm NGRAM` drafts the reply from the prompt and from earlier replies, which often repeat. Leave `--speculative-ngram-max-bfs-breadth` at its default: with 1, SGLang 1.0.1 accepts wrong tokens.
* `SGLANG_VIT_ENABLE_CUDA_GRAPH=1` speeds up the vision encoder. It needs `--enable-precise-embedding-interpolation`: without it the encoder resizes its position embeddings differently and the policy's decisions change.
* `--mm-io-worker-num 1` keeps one JPEG decoder. With the default of 16 threads, SGLang creates decoders while it serves, and a request can wait for one for several seconds. The first request after a start still waits 1 to 2 s; the gateway sends it when it starts.

For four browsers sharing one H200 with SGLang 1.0.1, try setting `SGLANG_VLM_CACHE_SIZE_MB=128` and adding `--mm-feature-transport cuda_ipc --prefill-decode-interval 0` to the server command. Successive windows often share three frames. The cache lets the encoder reuse their embeddings. Set CUDA IPC explicitly to keep the same transport when caching is on. A zero interval lets the scheduler consider new frames on each round, which can slow down decoding for requests already in flight.

The event log has no cap. When the policy acted on nearly every tick, the prompt grew by up to 230 tokens per second, so an episode like that fills the 65,536-token context after about 5 minutes. From about 28,000 tokens on, 3% of the replies were not valid actions, for example `SUBMIT`, and did nothing. A task in the gateway ends after 120 s, before that point.

### Side by side with the turn-based executor

`examples/sglive/bench/tick_vs_turn.py` plays a test page twice per seed at the same moment, once with the tick policy and once with the turn-based screenshot executor, scores both by the page and records them. `--video` puts a pair side by side in `OUT/side_by_side.mp4`:

```bash
cd examples/sglive
python bench/tick_vs_turn.py --tick-url http://127.0.0.1:28904/v1 --turn-url http://127.0.0.1:30001/v1 \
    --turn-model Qwen/Qwen3.8-27B --page call --show 0.5 0.8 1.2 2 --budget 10 \
    --out results/tick_vs_turn --video
```

## Measured results

Recorded or synthesized speech, one H200 serving the ASR and router, gateway on a laptop behind an SSH tunnel that adds
about 250 ms per request:

| Metric | Value |
| --- | --- |
| ASR | p50 315 ms |
| Qwen3.8-27B step, on the node | 228 ms |
| End of speech to first action | p50 1.33 s |

Screenshot executor bench, 14 Slay the Spire 2 game states:

| `--vision-model` | Correct | First action p50 |
| --- | --- | --- |
| claude-fable-5-2 | 14/14 | 0.7 s |
| claude-opus-5-5 | 14/14 | 1.1 s |
| claude-sonnet-5-5 | 12/14 | 1.2 s |
| Qwen3.8-27B (self-served) | 4/14 | 0.4 s |

With a Claude executor on the desktop, end of speech to first action is 1.5 to 1.9 s.

Not verified: a live microphone in a room (every number above uses recorded or synthesized speech), and the desktop
confirmation and physical-input stop on real risky actions. Details and the full model bench are in
`examples/sglive/docs/RESULTS.md`; the SGLang-Omni features this example works around are in
`examples/sglive/docs/GAPS.md`.
