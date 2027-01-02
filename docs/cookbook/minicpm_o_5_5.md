# MiniCPM-o 5.5

[MiniCPM-o 5.5](https://huggingface.co/openbmb/MiniCPM-o-5_5) is a native full-duplex omni-modal agent model from OpenBMB with a 35B-A3B MoE hybrid backbone. It accepts text, images, audio, and video, and responds with text or speech. In one continuous full-duplex stream it can reason, speak, and call tools. It supports the same chat, text-to-speech, and full-duplex endpoints as [MiniCPM-o 4.5](minicpm_o_4_5.md), and its Omni Agent checkpoints add the full-duplex Agent (FC) tool-calling protocol.

Installation requirements, chat requests, [Text to speech](minicpm_o_4_5.md#text-to-speech), and the continuous-stream [Full duplex](minicpm_o_4_5.md#full-duplex) protocol are the same as for MiniCPM-o 4.5. See the [MiniCPM-o 4.5 cookbook](minicpm_o_4_5.md) for those sections. The [Realtime-Venus checkpoints](minicpm_o_4_5.md#realtime-venus-checkpoints) and the speculative decoding drafts in that cookbook are for MiniCPM-o 4.5 only and do not apply to MiniCPM-o 5.5. MiniCPM-o 5.5 has its own [speculative decoding drafts](#speculative-decoding).

MiniCPM-o 5.5 uses the example configurations under `examples/configs/minicpm_o5_5_*.yaml`. The hybrid backbone needs about 72 GB for BF16 weights and cannot restore its linear-attention state from the radix cache, so the single-GPU configurations target a large-memory GPU, the TP=2 configurations spread the thinker across 2x H100 80GB servers, and every configuration disables the radix cache. Replace each `model_path` placeholder with the local MiniCPM-o 5.5 checkpoint directory before launching.

| Mode | Example configuration |
|---|---|
| Chat (text output) | `examples/configs/minicpm_o5_5_chat.yaml` or `examples/configs/minicpm_o5_5_chat_tp2.yaml` |
| Chat with DSpark draft | `examples/configs/minicpm_o5_5_chat_dspark.yaml` |
| Chat with DFlash draft | `examples/configs/minicpm_o5_5_chat_dflash.yaml` |
| Text to speech | `examples/configs/minicpm_o5_5_speech.yaml` or `examples/configs/minicpm_o5_5_speech_tp2.yaml` |
| Native full duplex | `examples/configs/minicpm_o5_5_session.yaml` |
| Full-duplex Agent (FC) | `examples/configs/minicpm_o5_5_duplex_fc.yaml` or `examples/configs/minicpm_o5_5_duplex_fc_tp2.yaml` |

## Speculative decoding

Two drafts are pinned for the MiniCPM-o 5.5 thinker, and both are off by default: OpenBMB's [DSpark draft](#dspark-draft) for text and vision prompts, and a [DFlash draft](#dflash-draft) that was also trained on audio prompts. Use them for simplex chat, not full-duplex sessions.

Add `"return_spec_tokens_details": true` to a chat request to get the acceptance statistics in `sglext.spec_tokens_details`.

### DSpark draft

MiniCPM-o 5.5 simplex chat can use the [VL-only DSpark draft](https://huggingface.co/openbmb/MiniCPM-o-5_5-VL-only-DSpark) for text and vision prompts. This draft is for simplex chat, not full-duplex sessions, and it does not apply to MiniCPM-o 4.5. It stays off by default because it has not been validated on GPU. The draft revision is pinned in `sglang_omni/speculative/draft_registry.py`.

Start a simplex text chat server with the draft:

```bash
sgl-omni serve --config examples/configs/minicpm_o5_5_chat_dspark.yaml --port 8000
```

Or pass the draft to a simplex text chat server on the command line. `--text-only` selects the text-output variant. The engine fills the pinned revision for this draft path:

```bash
sgl-omni serve --model-path openbmb/MiniCPM-o-5_5 --text-only --port 8000 \
  --thinker.engine.speculative_algorithm DSPARK \
  --thinker.engine.speculative_draft_model_path openbmb/MiniCPM-o-5_5-VL-only-DSpark
```

The draft has a 15-token block and verifies 16 tokens per step, so the thinker reserves 32 extra KV slots per request. Speculative thinker decoding turns mixed chunk off. The draft weights and its KV cache also need GPU memory beside the target model: on a single GPU, lower `--thinker.engine.max_total_tokens` or `--thinker.engine.max_running_requests` if the server runs out of memory. To serve without the draft, add `--thinker.engine.disable_speculative_decoding true`.

### DFlash draft

The [DFlash draft](https://huggingface.co/wilsonzheng0327/MiniCPM-o-5.5-thinker-dflash) was trained on the thinker's answers to text, image and audio prompts. Start a text-output server with it:

```bash
sgl-omni serve --model-path openbmb/MiniCPM-o-5_5 --text-only \
  --thinker.engine.speculative_draft_model_path wilsonzheng0327/MiniCPM-o-5.5-thinker-dflash \
  --port 8000
```

- **Settings.** The draft registry supplies the algorithm, the block size (8) and the draft's revision. Set `--thinker.engine.speculative_dflash_block_size` to change the block size; the draft's own config says 16.
- **Memory.** Each request reserves about nine times as much hybrid state with the draft as without it. `examples/configs/minicpm_o5_5_chat_dflash.yaml` is the text chat config with a bounded KV pool and at most 32 running requests.
- **Mask token.** The draft repository's `mask_embedding.pt` holds the embedding of the draft's mask token. SGLang writes it into the served model's embedding table, so keep it beside the weights in a local copy.
- **Scheduling.** Verify rounds overlap with host work by default. Add `--thinker.factory.enable_async_decode false` to run them synchronously.
- **Speech output.** To serve speech too, replace `--text-only` with `--thinker.engine.max_running_requests 32`: on one H200, the default of 64 leaves the thinker no KV cache with the draft. The draft speeds up the thinker only. Read-aloud requests (`/v1/audio/speech`) generate no thinker text, so they gain nothing.

## Thinking in chat

Set `"chat_template_kwargs": {"enable_thinking": true, "thinking_budget": 400}` in a chat request to let the model think before it answers. `thinking_budget` is optional and limits the thought to that many tokens, after which the answer starts. It is refused on a server with a draft model, and together with a `beam_width` above 1. The thought comes back in `reasoning_content` and the answer in `content`, also when streaming.

## Full-duplex Agent (FC)

In the continuous-stream full-duplex protocol in the [MiniCPM-o 4.5 cookbook](minicpm_o_4_5.md#full-duplex), the model listens and speaks in one-second units, and on Realtime-Venus checkpoints it can hand a task to the client with the built-in `delegate` call. MiniCPM-o 5.5 Omni Agent checkpoints add a tool-calling loop to the same endpoint with the FC slot protocol. In each one-second unit the thinker writes a spoken slot and a non-spoken slot; a tool call written in the non-spoken slot is executed by the client, and its output is fed into a later unit.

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
reference_audio: /path/to/MiniCPM-o-5_5/assets/ref_audio_en.wav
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
  dtype: float16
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

## Known limitations

The MiniCPM-o limitations are listed under [MiniCPM-o 4.5 Known limitations](minicpm_o_4_5.md#known-limitations). The limits shared by all omni models are in [Known Limitations](../basic_usage/omni.md#known-limitations).

## Next steps

For more request examples, see [Omni Model Usage](../basic_usage/omni.md). Its examples use `qwen3-omni` on port 8008; use port 8000 for MiniCPM-o 5.5. You can omit `model` in raw HTTP requests, while the OpenAI Python SDK requires the served model ID from `/v1/models`. For installation, chat, text to speech and the continuous-stream full-duplex protocol, see [MiniCPM-o 4.5](minicpm_o_4_5.md).
