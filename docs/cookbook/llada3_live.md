# LLaDA3.0-Live

Serve LLaDA3.0-Live through the [native full-duplex protocol](../developer_reference/full_duplex_guide.md#native-full-duplex-protocol). The model consumes 400 ms of microphone audio per decision, including while it is speaking. The Thinker defaults to autoregressive greedy decoding with retained SGLang session state. The Talker streams 24 kHz speech with multi-token prediction.

## Start the server

Follow the [CUDA installation guide](../get_started/installation.md). Use BF16-capable NVIDIA GPUs and a local LLaDA3.0-Live checkpoint with sibling `thinker/` and `talker/` directories. Each component needs its own `config.json`, `model.safetensors` and tokenizer files. The Thinker configuration must include the 400 ms duplex protocol and the default system prompt. The inference code runs from SGLang-Omni without executing Python files from the checkpoint.

Run the following command from the repository root. Point `--model-path` at the Thinker directory if the bundle has no top-level configuration.

```bash
sgl-omni serve \
  --config examples/configs/llada3_live.yaml \
  --model-path /path/to/LLaDA3.0-Live/thinker \
  --enable-realtime --host 127.0.0.1 --port 8080
```

The example places the Thinker on GPU 0 and the Talker on GPU 1. The eight-session limit controls admission. Capacity depends on the hardware and workload. On a single GPU with enough memory, use the following settings in a copy of the example configuration.

```yaml
max_sessions: 2
stages:
  thinker:
    gpu: 0
    gpu_memory_fraction: 0.55
  talker:
    gpu: 0
    gpu_memory_fraction: 0.32
```

For memory-constrained GPUs, set `talker_compact_graphs: true` at the top level. This captures one batch width (up to two rows) at two cache lengths and pads single rows when needed. Longer inputs fall back to eager execution. It does not change the session limit or the context window. The default configuration captures more shapes for higher concurrency.

On NVIDIA GPUs, pass `--thinker.engine.cuda_graph_backend_prefill breakable` to replay Thinker prefills of 10 to 180 tokens from CUDA graphs captured at startup. This covers the audio blocks of eight sessions in one batch. Longer prefills run eagerly. The capture makes startup longer, and it is off by default.

The server warms up the prompt and audio paths before reporting readiness. Check the negotiated frame size and audio rates with `curl -fsS http://127.0.0.1:8080/v1/realtime/capabilities`.

## Stream a conversation

1. Connect to `ws://127.0.0.1:8080/v1/realtime`. After `session.created`, send a session update and wait for `session.updated`. Set `session.instructions` to replace the entire checkpoint prompt. For a custom persona, retain the default duplex and task instructions and append your changes. A task-only prompt can make the model speak before the user finishes or even during initial silence.
2. Send little-endian mono PCM16 at 16 kHz. Each 400 ms unit contains 6,400 samples or 12,800 bytes. Send silence during pauses so that the model can continue deciding when to answer. Set `sglang.seq` to consecutive integers starting at zero.
3. Consume text and `response.output_audio.delta` concurrently with microphone input. Decode the audio as mono PCM16 at 24 kHz. Track `sglang.unit.done` for input progress. The server paces playback with `max_output_lead_ms`, which defaults to 400 ms.
4. Send `response.cancel` for a manual interruption. Immediately clear buffered playback and ignore in-flight audio for the cancelled response while awaiting `response.done`. Keep consuming tool calls and subsequent responses. The model can also yield to the user while it is speaking.

```json
{"type":"session.update","event_id":"setup","session":{"output_modalities":["text","audio"],"audio":{"input":{"format":{"type":"audio/pcm","rate":16000}}}}}
```

```json
{"type":"input_audio_buffer.append","event_id":"mic-0","sglang":{"seq":0},"audio":"<base64-encoded PCM16>"}
```

Each `sglang.unit.decision` reports the probability of speaking, conditioned on the four dialogue states. It sums the probabilities of a response and a backchannel. Use the `llada3-live` profile with the shared duplex benchmark client in `benchmarks/duplex/client.py`.

## Run a local example

Send a mono PCM16 WAV at 16 kHz and record the assistant's audio to a separate 24 kHz WAV. The example streams another 15 seconds of silence by default. Increase the tail for a long reply. The output contains the assistant audio received before the input drains.

```bash
python examples/run_llada3_live.py question.wav --output reply.wav --tail-seconds 30
```

## Configure speech generation

Set sampling parameters in the opening session update. The default temperature is zero and the default repetition penalty is one. A nonzero temperature samples spoken words. State decisions, protocol markers and private delegation tokens remain greedy. The penalty covers up to 128 recent speech tokens in the current answer. It resets at a new turn.

```json
{"type":"session.update","event_id":"setup","session":{"output_modalities":["text","audio"],"sglang":{"sampling":{"temperature":0.55,"top_p":0.9,"top_k":25,"repetition_penalty":1.08}}}}
```

## Return a background task result

A complete delegation produces a `response.function_call_arguments.done` event for `start_task`. Parse its `arguments` JSON string to read `content`. Keep streaming audio while the application handles the task. Validate any requested action in your application. The server never runs generated commands. The spoken acknowledgement can drain independently of the task.

`response.cancel` stops the current speech and discards speech already queued for playback. The Thinker continues processing audio. Results received after the stop can start a new spoken response. A task can arrive on that response before the cancellation is acknowledged. A delegation that finishes after the acknowledgement arrives in a separate response without speech. The client decides whether to run the task and handles cancellation of any dispatched job.

Return one plain-text summary per call using the exact `call_id` you received. Empty results, unknown or already answered IDs and results longer than 2,048 characters are rejected. The server inserts each accepted result after the audio in a subsequent block, in arrival order. Continue sending live input or silence so the Thinker can respond.

```json
{"type":"conversation.item.create","event_id":"result-1","item":{"type":"function_call_output","call_id":"<call_id>","output":"The next train leaves at noon."}}
```

To exercise this path without an external service, use a recording that asks for a lookup. The example returns the supplied fixture only when the model delegates.

```bash
python examples/run_llada3_live.py train-question.wav --task-result "The next train leaves at noon."
```

## Session limits

The audio tower retains up to eight preceding convolution outputs per session. The Thinker retains its prompt and dialogue up to 32,768 tokens. Start a new session when the context fills. The Talker uses a separate stream per reply, with shared microbatches and CUDA graphs for common cache lengths.
