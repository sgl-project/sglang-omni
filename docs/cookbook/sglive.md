# SGLive: Voice Computer Use

SGLive is a voice computer-use agent built as a cascade on SGLang-Omni. You speak; the agent looks at the screen
and operates an isolated browser or the real macOS or Windows desktop. You can change the request mid-task or stop it by voice
at any time, because the gateway keeps listening while the agent acts.

Each stage is a separate OpenAI-compatible endpoint, so any stage can be swapped by changing one setting:

| Stage | Default model | Served by | Endpoint |
| --- | --- | --- | --- |
| Listen | Qwen3-ASR-1.7B | SGLang-Omni | `/v1/audio/transcriptions` |
| Decide (routing, fast path) | Qwen3.8-27B | SGLang | `/v1/chat/completions` |
| Act (screenshot executor) | `VISION_MODEL`: any OpenAI-compatible vision model, or a `claude-*` model | your choice | `/v1/chat/completions` or the Anthropic API |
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
python -m uvicorn gateway.server:app --port 8900
```

Open `http://127.0.0.1:8900`, allow the microphone, and speak. By default the agent drives a fresh Chromium window
with an empty profile; it cannot reach your desktop or your existing browser.

To pick the screenshot executor, set `VISION_MODEL` before starting the gateway. A `claude-*` name uses the Anthropic
API (`ANTHROPIC_API_KEY`); any other name is sent to `EXECUTOR_BASE_URL`, the same endpoint as the router unless you
point it elsewhere.

For an authenticated Chat Completions endpoint, set `EXECUTOR_BASE_URL` to the URL ending in `/v1`, `EXECUTOR_MODEL` to the model ID, and `EXECUTOR_API_KEY` to the token without the `Bearer` prefix. The router accepts OpenAI `tool_calls`. The screenshot executor uses action lines by default. Set `EXECUTOR_STYLE=tools` for streamed function calls. The key is optional and only applies to Chat Completions requests.

## Operate the desktop

With the gateway dependencies installed, set `DESKTOP=1` to operate real applications. The gateway selects macOS or Windows automatically. Use one local client on a dedicated account. Only use model endpoints you trust with screenshots, control labels and speech. The optional realtime endpoint also receives screen frames.

On macOS 14 or later, grant Accessibility, Screen & System Audio Recording and Input Monitoring to the terminal or app launching the gateway. Restart it and run the following from `examples/sglive`.

```bash
pip install pyobjc-framework-Cocoa pyobjc-framework-Quartz pyobjc-framework-ApplicationServices pyobjc-framework-ScreenCaptureKit
DESKTOP=1 python -m uvicorn gateway.server:app --host 127.0.0.1 --port 8900
```

On Windows, install `pynput` and `comtypes`, then set `$env:DESKTOP = "1"` in PowerShell before starting the gateway.

* Any physical key press or click stops the running task. Keep your hands off the mouse and keyboard while it works.
* Saying "停", "等等" or "stop" stops it from the router, without waiting for the executor.
* For recognized sensitive actions, keep the target window in front and say “确认” to approve or “取消” to decline. The label and shortcut checks can miss actions.

Try these voice commands.

* On a Mac, say "打开文本编辑", then "新建文档", then "开始听写，今天下午三点开会".
* "打开记事本，帮我记一下：周六下午三点，带爸妈去体检"
* "开始听写" … "结束听写"
* "帮我打这场战斗" in a card game, then "这回合先防御", then "停"

## Measured results

Recorded or synthesized speech, one H200 serving the ASR and router, gateway on a laptop behind an SSH tunnel that adds
about 250 ms per request:

| Metric | Value |
| --- | --- |
| ASR | p50 315 ms |
| Qwen3.8-27B step, on the node | 228 ms |
| End of speech to first action | p50 1.33 s |

Screenshot executor bench, 14 Slay the Spire 2 game states:

| `VISION_MODEL` | Correct | First action p50 |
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
