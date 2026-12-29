# MiniCPM-o

[MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) accepts text, images, audio, and video, and can respond with text or speech. It also supports live full-duplex conversations:

| Mode | Endpoint | Use it for |
|---|---|---|
| Chat | `/v1/chat/completions` | One request, one reply, in text or speech |
| Text to speech | `/v1/audio/speech` | Generate speech from text |
| Full duplex | `/v1/realtime` (WebSocket) | A live voice or video call where the model listens and speaks at the same time |
| Full-duplex Agent (FC) | `/v1/realtime` (WebSocket) | A live call where the model calls your tools while it listens and speaks |

## Quick start

### Installation requirements

Follow [Installation](../get_started/installation.md) and install the `minicpm-o` extra before starting the default speech-enabled server (for a source install, run `uv pip install --prerelease=allow -e '.[minicpm-o]'`), with the host's FFmpeg libraries available. Then run the commands on this page from the repository root. For Intel GPUs, follow the [MiniCPM-o XPU recipe](../other_platforms/installation_xpu.md#minicpm-o-45-omni-chat-and-speech-single-xpu). For Ascend, see [Ascend NPU](#ascend-npu).

### Start the server and check readiness

```bash
sgl-omni serve --model-path openbmb/MiniCPM-o-4_5 --port 8000
```

This serves chat with speech output. Add `--text-only` to serve text output only.

Code2Wav runs in its own process, and CUDA MPS (`mps: auto`) lets the stage processes on one GPU run their kernels at the same time. For one request at a time, `--mps off` is faster.

In another terminal, check readiness:

```bash
curl -fS http://localhost:8000/health
```

The server is ready when this returns HTTP 200 with `"status": "healthy"`. During startup, the endpoint may return HTTP 503 or refuse the connection.

### Ascend NPU

Follow the [NPU installation guide](../other_platforms/installation_npu.md) and start the speech server from the repository root.

```bash
python -m sglang_omni.cli serve \
  --model-path openbmb/MiniCPM-o-4_5 \
  --config examples/configs/minicpm_o_npu.yaml \
  --port 8000
```

The [MiniCPM-o installation notes](../other_platforms/installation_npu.md#minicpm-o) list the tested software versions and explain how the encoders use NPU streams.

For single-rank, non-speculative full-duplex Talker decode on Ascend, add `--talker.env.SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS 0` to the session command below. Leave this variable unset in the parent shell and keep decode graphs enabled. The Talker reads sequence lengths from the device during graph replay. This requires `paged_mtp_attention_decode` from sgl-kernel-npu (tested with 2026.11.0.post4). The first capture can take longer to compile, and floating-point differences from FIA can change sampled audio. Remove the Talker override and restart to restore the default. You can enable the Speech Flow graph independently.

For native full-duplex Speech Flow graph replay on Ascend, enable the opt-in NPU setting. It requires FP32 Speech and graph-compatible Host queues in the Speech worker. Queue level 2 is only for eager Speech. Graph capture uses the configured `speech.n_timesteps`. The example uses the default of five steps to match the performance measurements.

```bash
env -u TASK_QUEUE_ENABLE -u PER_STREAM_QUEUE -u ASCEND_LAUNCH_BLOCKING \
  sgl-omni serve --model-path openbmb/MiniCPM-o-4_5 \
    --variant session --enable-realtime --port 8000 \
    --speech.dtype float32 --speech.n_timesteps 5 \
    --speech.enable_chunk_npu_graph true \
    --speech.env.PER_STREAM_QUEUE 1 --speech.env.TASK_QUEUE_ENABLE 1 \
    --speech.env.ASCEND_LAUNCH_BLOCKING 0
```

By default this records graphs for one stream. To replay batched Flow on Ascend, add `--speech.chunk_npu_graph_max_streams 4` and set `--max_sessions 4`. The limit accepts 1 through 4 and is capped by the session count. At four streams the worker captures widths 1, 2 and 4, padding a three-stream batch to four rows. Batches over the limit and histories longer than the default prompt plus the bounded streaming tail run eagerly.

The shared attention window grows in proportion to the widest captured batch. Padding can change floating-point results and the generated waveform compared with eager execution. To restore single-stream capture, remove the width override and restart.

The Speech worker disables NPU internal formats before loading the vocoder for this graph path. To return to eager Speech, set `--speech.enable_chunk_npu_graph false` and restart. Existing shell environment variables take precedence over stage environment settings, which is why the launch clears them.

### Send a chat request

```bash
curl -fS http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Please say hello."}],
    "modalities": ["text"]
  }'
```

The answer is in `choices[0].message.content`.

For a spoken reply, set `modalities` and `audio` in the same request:

```json
{
  "messages": [{"role": "user", "content": "Please say hello."}],
  "modalities": ["text", "audio"],
  "audio": {"format": "wav"}
}
```

The reply contains base64-encoded WAV audio in `message.audio.data` and a transcript in `message.audio.transcript`. To clone a voice, add `audio.ref_audio` as a base64 audio data URI, using a clip such as `docs/_static/audio/male-voice.wav`.

For video input, use inline `video_url` content parts or the top-level `videos` field. To include the video's audio, set `use_audio` (inline) or `use_audio_in_video` (top-level). See [Video and Audio Input](../basic_usage/omni.md#video-and-audio-input) for an example and `video_max_frames` for frame limits.

## Text to speech

Use `/v1/audio/speech` to generate speech from text. In the shared [cURL example](../basic_usage/tts.md#use-curl), omit the Qwen3-TTS-specific `model` and `voice` fields; MiniCPM-o uses the served model and default voice. Set `language` to `Chinese` for Chinese text, or provide a base64 audio data URI as `ref_audio` for voice cloning. Output is non-streaming, and sampling fields such as `temperature`, `top_p`, and `max_new_tokens` apply to the Talker.

## Full duplex

MiniCPM-o 4.5 serves live voice and video calls on `/v1/realtime` with its `session` variant:

```bash
sgl-omni serve --model-path openbmb/MiniCPM-o-4_5 --variant session --enable-realtime --port 8000
```

The server is ready when `curl --fail http://localhost:8000/v1/realtime/capabilities` returns JSON containing `"native_full_duplex":true`. Then start the browser demo:

```bash
python playground/realtime/app.py --api-base http://127.0.0.1:8000 --port 8080
```

Once the terminal prints `Running on`, open <http://localhost:8080> and click **Start talking**; the camera can be turned on during the call. Open the page through `localhost`, or the browser will not grant microphone access. Settings, the protocol, and benchmarking are in the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-minicpm-o).

### Partial audio delivery

Set `--speech.stream_decode_chunks true --speech.deliver_partial_audio true` with the session variant to let realtime clients receive synthesized audio before the input unit finishes. Both options default to false. Early audio may already have reached the client if the rest of the unit fails. With chunk decoding enabled but partial delivery disabled, audio and reply state are buffered until the unit completes; cancelling an unfinished unit does not keep its buffered fragments in conversation history.

### Realtime-Venus checkpoints

[Realtime-Venus](https://huggingface.co/inclusionAI/Realtime-Venus) provides two MiniCPM-o 4.5 fine-tuned checkpoints: Realtime-Venus-Omni for audio-video calls and Realtime-Venus-Audio for audio-only conversations. Both keep the MiniCPM-o weight layout and serve with the commands on this page.

Download them with the repository's script, which keeps the shared `config.yaml` beside the model directories. `--model audio` downloads Realtime-Venus-Audio instead.

```bash
hf download inclusionAI/Realtime-Venus download_models.py --local-dir .
python download_models.py --model omni --local-dir Realtime-Venus
```

Pass the model directory, not the repository id:

```bash
sgl-omni serve --model-path Realtime-Venus/Realtime-Venus-Omni --variant session --enable-realtime --port 8000
```

### Realtime-Venus delegated tasks

Realtime-Venus hands off what it cannot answer by itself, such as today's weather, as a task: it says a short holding line, keeps listening, and speaks the result once it arrives. Each task leaves the model as a `delegate` function call.

The client runs the task. The session sends `response.function_call_arguments.done` with the name `delegate` and the arguments `{"task": "..."}`, and the client answers with the result:

```json
{"type": "conversation.item.create", "item": {"type": "function_call_output", "call_id": "<call_id>", "output": "It is sunny and 15 degrees in Shanghai."}}
```

The output must not be blank and holds at most 3000 characters. The model reads it once it is idle, so a reply it is speaking goes on, then speaks it.

A client may declare the function in `session.tools` along with its other settings, as OpenAI Realtime clients do: `{"type": "function", "name": "delegate", "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}}`. The session calls `delegate` whether the client declares it or not, and refuses any other function and any `tool_choice` but `auto`, since the model alone decides when it hands off a task.

## Full-duplex Agent (FC)

The full-duplex protocol above is the continuous-stream protocol: the model listens and speaks in one-second units, and on Realtime-Venus checkpoints it can hand a task to the client with the built-in `delegate` call. [MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) Omni Agent checkpoints add a tool-calling loop to the same endpoint with the FC slot protocol. In each one-second unit the thinker writes a spoken slot and a non-spoken slot; a tool call written in the non-spoken slot is executed by the client, and its output is fed into a later unit.

Use the ordinary full-duplex protocol for conversation, narration and Realtime-Venus delegated tasks. Use the FC agent protocol when the model must choose and call client tools, read their outputs, and keep speaking in the same stream. The two protocols are not interchangeable. FC needs a checkpoint whose tokenizer carries the FC slot tokens (`<ai_non_spoken_slot>`, `<input_event_slot>`, `<tool_call>` and the related tokens) and a deployment whose sampling sets `duplex_protocol: fc`. The deployment setting decides whether the server accepts client tool schemas in `session.tools`; a deployment without it refuses tools other than `delegate` and serves the chat protocol unless a session overrides its sampling.

### Server configuration

Start an FC server with the example configuration:

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_duplex_fc.yaml \
  --enable-realtime --port 8000
```

The configuration uses `MiniCPMODuplexPipelineConfig`:

```yaml
config_cls: MiniCPMODuplexPipelineConfig
model_path: /path/to/MiniCPM-o-5_5
max_sessions: 2
reference_audio: /path/to/MiniCPM-o-5_5/assets/HT_ref_audio.wav
window:
  sliding_window_mode: basic
  basic_window_high_tokens: 8000
  basic_window_low_tokens: 6000
  cut_strategy: kv_only
sampling:
  duplex_protocol: fc
  greedy: true
  max_new_tokens_per_unit: 24
  non_spoken_budget_while_listening: 45
  non_spoken_budget_while_speaking: 25
  tts_pad_protocol: revised
  force_listen_count: 0
  strict_unit: true
  log_prob: true
  listen_speak_decision_mode: binary
  speak_threshold: 0.3
speech:
  n_timesteps: 5
stages:
  perception:
    gpu: 1
    gpu_memory_fraction: 0.12
  thinker:
    gpu: 0
    gpu_memory_fraction: 0.85
    engine:
      disable_radix_cache: true
  talker:
    gpu: 1
    gpu_memory_fraction: 0.15
    engine:
      disable_radix_cache: true
  speech:
    gpu: 1
    gpu_memory_fraction: 0.15
```

The FC settings in `sampling` are:

| Setting | Value | Meaning |
|---|---|---|
| `duplex_protocol` | `fc` | Selects the FC prompt layout, slot sampler and tool-call parser. It also makes the deployment accept client tool schemas in `session.tools` |
| `greedy` | `true` | Draw each FC token greedily instead of sampling |
| `max_new_tokens_per_unit` | 24 | Spoken-slot content budget per unit; the thinker can still write up to the active non-spoken budget in the same unit |
| `non_spoken_budget_while_listening` | 45 | Token budget of the non-spoken slot (`think` and `tool_call` tokens) in a unit where the model listens |
| `non_spoken_budget_while_speaking` | 25 | Token budget of the non-spoken slot in a unit where the model speaks |
| `tts_pad_protocol` | `revised` | Keeps the spoken slot open when the thinker emits `<|tts_pad|>`; `legacy` closes the spoken slot at the first pad |
| `force_listen_count` | 0 | With a positive value, the first N FC spoken-slot decisions force a listen while no turn is open; the calibrated preset uses none |
| `strict_unit` | `true` | Keeps the chat protocol's strict unit decision setting in the calibrated preset; FC enforces its own slot boundaries in the sampler |
| `log_prob` | `true` | Reports the decision probability on the chat sampler's legacy path; FC computes `speak_probability` at the spoken-slot decision and sends it in `sglang.unit.decision` |
| `listen_speak_decision_mode` | `binary` | `binary` decides the FC spoken slot by comparing P(speak) over {`<|listen|>`, `<|speak|>`} with `speak_threshold`, and locks `<|speak|>` while a turn is open; `legacy` draws the spoken-slot token directly from the vocabulary |
| `speak_threshold` | 0.3 | P(speak) above this value picks `<|speak|>` in binary decisions |

`speech` is the top-level `MiniCPMODuplexSpeech` configuration, not a stage entry. `speech.n_timesteps` is the number of flow-matching steps per speech chunk and must match the checkpoint; the example uses 5. Stage placement stays in `stages`: the thinker runs on GPU 0, and perception, talker and speech share GPU 1. The window and hybrid-backbone radix-cache settings mean the same thing as in the ordinary full-duplex deployment; see the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-minicpm-o). `max_sessions` limits concurrent sessions; keep it at 1 when a client drives FC lock-step.

On a 2x H100 80GB server, `examples/configs/minicpm_o5_5_duplex_fc_tp2.yaml` runs the thinker as one TP=2, EP=2 engine across GPU 0 and GPU 1. Perception and speech share GPU 0 with thinker rank 0, and the talker runs alone on GPU 1 beside thinker rank 1; `mps` stays off because the colocated stages time-slice the GPUs without an MPS daemon.

### FC session and tool flow

An FC session receives its prompt around the reference audio in `session.update`:

| Session field | Role in FC |
|---|---|
| `instructions` | Prefix text placed after `<|im_start|>system\n`, before the reference audio |
| `sglang.reference_audio` | Input reference audio (base64 PCM16 WAV). If omitted, the deployment `reference_audio` applies |
| `sglang.post_audio_instructions` | Task prompt and tool definitions placed after the reference audio, before `<|im_end|>` |
| `sglang.tts_reference_audio` | Output voice reference; falls back to `reference_audio` |
| `session.tools` | JSON schemas for the client tools. The server uses them to type tool arguments; it accepts these names only on an FC deployment |
| `sglang.sampling` | The FC settings above. Sampling and tools are fixed when the session opens |

Put the tool definitions the model should read in the prompt text (`instructions` or `sglang.post_audio_instructions`) and declare the same functions in `session.tools` with their JSON schemas. The server does not render `session.tools` into the prompt. Use the checkpoint's reference audio: the FC prompt layout expects the prefix text, the reference audio and then the post-audio task prompt.

The FC protocol differs from the continuous stream in each one-second unit:

1. The thinker writes the spoken slot `<ai_spoken_slot> ... </ai_spoken_slot>`, then the non-spoken slot `<ai_non_spoken_slot> ... </ai_non_spoken_slot>`. The spoken slot starts with `<|listen|>` or `<|speak|>`; spoken content after it goes to the talker and speech stages and its text is the response transcript.
2. The non-spoken slot carries reasoning and `<tool_call>` blocks. Its budget is 45 tokens while the model listens and 25 tokens while it speaks. Reaching the budget emits `<|non_spoken_budget_reached|>` and closes the slot; `<|no_action|>`, `<|non_spoken_eos|>`, `<|non_spoken_hold|>` and `<|non_spoken_abort|>` close it early.
3. A `<tool_call>` block can span units. The adapter keeps the partial block across unit boundaries and emits the call when `</tool_call>` arrives. Inside the block, the MiniCPM4 XML format names the tool with `<function name="NAME">` and each argument with `<param name="KEY">VALUE</param>`; values may be plain text with XML escapes, CDATA or newlines. The adapter also accepts the legacy Qwen-style `<function=NAME><parameter=KEY>VALUE</parameter></function>` format. Arguments are converted using the matching `session.tools` schema.
4. The server sends each completed call as `response.function_call_arguments.done` with `call_id`, `name` and JSON `arguments`. The client runs the tool and returns the result with `conversation.item.create`, an item of type `function_call_output` with that `call_id` and a non-blank `output` of at most 3000 characters. The `call_id` must name a call still awaiting output.
5. The server queues the result and inserts it in the next unit's input after that unit's audio and before its spoken slot, inside `<input_event_slot>` with `<tool_response_event>`, `<tool_call_id>` and `<tool_response>`.

FC is lock-step. Send one unit's audio, wait for the events and `sglang.unit.done` for that unit, answer any tool calls, and then send the next unit. A client drives one session at a time, so a run is a single-conversation serial measurement; `max_sessions` does not make concurrent sessions lock-step or turn the run into a throughput test. The benchmark for this mode is described in [Full-Duplex-Bench v3](../developer_reference/full_duplex_bench_v3.md).

### Minimal WebSocket client

The client uses the same `/v1/realtime` endpoint and events as the continuous-stream protocol. The helpers `run_tool`, `play_pcm`, and `main`'s audio loading are omitted; the rest is the event flow.

```python
import asyncio
import base64
import json
import websockets

async def run_unit(ws, unit_pcm16_16k):
    seq = 0
    for offset in range(0, len(unit_pcm16_16k), 1280):
        frame = unit_pcm16_16k[offset : offset + 1280]
        await ws.send(json.dumps({
            "type": "input_audio_buffer.append",
            "event_id": f"audio-{seq}",
            "audio": base64.b64encode(frame).decode(),
            "sglang": {"seq": seq, "t_start_ms": offset / 32},
        }))
        seq += 1
    while True:
        event = json.loads(await ws.recv())
        kind = event["type"]
        if kind == "response.function_call_arguments.done":
            # Run the tool locally and return its output before the next unit.
            output = run_tool(event["name"], json.loads(event["arguments"]))
            await ws.send(json.dumps({
                "type": "conversation.item.create",
                "event_id": f"tool-{event['call_id']}",
                "item": {
                    "type": "function_call_output",
                    "call_id": event["call_id"],
                    "output": output,
                },
            }))
        elif kind == "response.output_audio.delta":
            play_pcm(base64.b64decode(event["delta"]))  # 24 kHz mono PCM16
        elif kind == "response.output_text.delta":
            print(event["delta"], end="")
        elif kind == "sglang.unit.decision":
            pass  # speak_probability, is_listen, end_of_turn; is_listen is absent for an empty turn end
        elif kind == "sglang.unit.done":
            return
        elif kind == "error":
            raise RuntimeError(event["error"])

async def main(unit_pcm16_16k, reference_wav, voice_wav):
    async with websockets.connect("ws://localhost:8000/v1/realtime") as ws:
        assert json.loads(await ws.recv())["type"] == "session.created"
        await ws.send(json.dumps({
            "type": "session.update",
            "event_id": "cfg-1",
            "session": {
                "instructions": "You are a helpful voice agent.",
                "output_modalities": ["audio", "text"],
                "tools": [{
                    "type": "function",
                    "name": "get_weather",
                    "description": "Look up the weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }],
                "sglang": {
                    "post_audio_instructions": "<task prompt and tool definitions>",
                    "reference_audio": {
                        "media_type": "audio/wav",
                        "data": base64.b64encode(reference_wav).decode(),
                    },
                    "tts_reference_audio": {
                        "media_type": "audio/wav",
                        "data": base64.b64encode(voice_wav).decode(),
                    },
                    "sampling": {
                        "duplex_protocol": "fc",
                        "greedy": True,
                        "max_new_tokens_per_unit": 24,
                        "non_spoken_budget_while_listening": 45,
                        "non_spoken_budget_while_speaking": 25,
                        "tts_pad_protocol": "revised",
                        "force_listen_count": 0,
                        "strict_unit": True,
                        "log_prob": True,
                        "listen_speak_decision_mode": "binary",
                        "speak_threshold": 0.3,
                    },
                },
            },
        }))
        assert json.loads(await ws.recv())["type"] == "session.updated"
        await run_unit(ws, unit_pcm16_16k)
        await ws.send(json.dumps({
            "type": "sglang.input_audio.end", "event_id": "end-1",
        }))
        while True:
            event = json.loads(await ws.recv())
            if event["type"] == "sglang.input_audio.drained":
                break
        await ws.send(json.dumps({"type": "session.close", "event_id": "close-1"}))
```

## Speculative decoding

On one CUDA GPU, the Thinker serves with its multimodal [DSpark draft](https://huggingface.co/Qun1023/MiniCPM-o-4_5-thinker-DSpark-mm) by default, at the revision `sglang_omni/speculative/draft_registry.py` pins, in the text and speech variants launched from `openbmb/MiniCPM-o-4_5`. The full-duplex session variant serves no draft. To serve without it:

```bash
sgl-omni serve --model-path openbmb/MiniCPM-o-4_5 --port 8000 \
  --thinker.engine.disable_speculative_decoding true
```

On one H100, the draft raised speech throughput 1.26–1.46x at 1 to 32 concurrent requests on Seed-TTS English voice cloning, and text throughput 1.13–1.21x at 1 to 4 concurrent requests on MMSU.

Add `"return_spec_tokens_details": true` to a chat request to get the acceptance statistics in `sglext.spec_tokens_details`.

### MiniCPM-o 5.5

The MiniCPM-o 5.5 Thinker can serve with a [DFlash draft](https://huggingface.co/wilsonzheng0327/MiniCPM-o-5.5-thinker-dflash). It is off by default.

Without the draft:

```bash
sgl-omni serve --model-path openbmb/MiniCPM-o-5_5 --text-only --port 8000
```

With the draft:

```bash
sgl-omni serve --model-path openbmb/MiniCPM-o-5_5 --text-only \
  --thinker.engine.speculative_draft_model_path wilsonzheng0327/MiniCPM-o-5.5-thinker-dflash \
  --port 8000
```

- **Settings.** The draft registry supplies the algorithm, the block size (8) and the draft's revision. Set `--thinker.engine.speculative_dflash_block_size` to change the block size; the draft's own config says 16.
- **Memory.** Each request reserves about nine times as much hybrid state with the draft as without it. `examples/configs/minicpm_o5_5_chat_dflash.yaml` is the text chat config with a bounded KV pool and at most 32 running requests.
- **Mask token.** The draft repository's `mask_embedding.pt` holds the embedding of the draft's mask token. SGLang writes it into the served model's embedding table, so keep it beside the weights in a local copy.
- **Scheduling.** Verify rounds overlap with host work by default. Add `--thinker.factory.enable_async_decode false` to run them synchronously.
- **Speech output.** To serve speech too, replace `--text-only` with `--thinker.engine.max_running_requests 32`: on one H200, the default of 64 leaves the Thinker no KV cache with the draft. The draft speeds up the Thinker only. Read-aloud requests (`/v1/audio/speech`) generate no Thinker text, so they gain nothing.

## Talker speculative decoding

Use a DSpark draft to propose several codec tokens per Talker step:

```bash
sgl-omni serve --model-path openbmb/MiniCPM-o-4_5 --variant speech \
  --talker.engine.speculative_algorithm DSPARK \
  --talker.engine.speculative_draft_model_path Qun1023/MiniCPM-o-4_5-talker-DSpark
```

Talker DSpark requires the PyTorch sampling backend and static verification. The verifier preserves the Talker's codec mask, sliding repetition penalty, minimum output length, temperature, top-k and top-p. Drafts use a filtered proposal distribution, and rejection sampling corrects them against the target distribution. The block size comes from the draft checkpoint. Async decode is enabled by default. Set `--talker.factory.enable_async_decode false` to run the Talker synchronously. Native full-duplex sessions use the ordinary Talker.

On non-streaming speech requests, `seed` controls the Talker's codec proposal, acceptance and residual or bonus draws. Each speculative round keys these draws by the number of committed codec tokens. Single-request checkpoint tests reproduced the codec sequence with the same seed. The codec sequence can differ when the request decodes in a mixed batch. Code2Wav uses a separate noise stream, so the final WAV can differ even when the codec tokens match.

## Known limitations

- `/v1/audio/speech` output is non-streaming.
- With a draft, requests with `frequency_penalty` are rejected, and so are logprobs except under DFlash. On CUDA, DSpark and DFlash apply `presence_penalty` exactly to every verified position, over the output so far and the drafted tokens before it, and over the retained output when a prefill follows a retraction; EAGLE3 and a draft off CUDA reject a non-zero value. With speculative decoding enabled, sampled requests can use `seed` and `min_p` only with DSpark at TP=1 with static verification; other drafts reject a sampled `min_p`. On CUDA, DSpark and DFlash support `repetition_penalty`. Single-token requests (`max_tokens=1`) are exempt.
- DSpark uses static verification by default; `SGLANG_RAGGED_VERIFY_MODE=compact` (with `--thinker.engine.speculative_dspark_sps_table_path`) also rejects `length_penalty`, `presence_penalty` and `repetition_penalty`.
- The limits shared by all omni models are in [Known Limitations](../basic_usage/omni.md#known-limitations).

## Next steps

For more request examples, see [Omni Model Usage](../basic_usage/omni.md). Its examples use `qwen3-omni` on port 8008; use port 8000 for MiniCPM-o. You can omit `model` in raw HTTP requests, while the OpenAI Python SDK requires the served model ID from `/v1/models`.
