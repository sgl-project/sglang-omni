# MiniCPM-o 4.5

[MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) accepts text, images, audio, and video, and can respond with text or speech. It also supports live full-duplex conversations:

| Mode | Endpoint | Use it for |
|---|---|---|
| Chat | `/v1/chat/completions` | One request, one reply, in text or speech |
| Text to speech | `/v1/audio/speech` | Generate speech from text |
| Full duplex | `/v1/realtime` (WebSocket) | A live voice or video call where the model listens and speaks at the same time |

For the MiniCPM-o 5.5 Omni Agent (FC) tool-calling protocol, see [MiniCPM-o 5.5](minicpm_o_5_5.md#full-duplex-agent-fc).

## Quick start

### Installation requirements

Follow [Installation](../get_started/installation.md) and install the `minicpm-o` extra before starting the default speech-enabled server (for a source install, run `uv pip install --prerelease=allow -e '.[minicpm-o]'`), with the host's FFmpeg libraries available. Then run the commands on this page from the repository root. For Intel GPUs, follow the [MiniCPM-o XPU recipe](../other_platforms/installation_xpu.md#minicpm-o-45-omni-chat-and-speech-single-xpu). For Ascend, see [Ascend NPU](#ascend-npu). For Intel Xeon CPUs, see [Intel CPU](#intel-cpu).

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

### Intel CPU

MiniCPM-o 4.5 runs on Intel Xeon CPUs with AMX. Install `sglang-omni` as in the [Intel CPU installation guide](../other_platforms/installation_cpu.md); its CPU dependencies cover MiniCPM-o, so no extra is needed. A manual install also needs the [tcmalloc and Intel OpenMP preload](../other_platforms/installation_cpu.md#preload). The checkpoint takes 20 GB of disk.

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve --model-path openbmb/MiniCPM-o-4_5 --port 8000
```

Add `--text-only` for text output only, or `--variant session --enable-realtime` for [full duplex](#full-duplex). The requests on this page work unchanged: text, image, audio and video input, text and speech output, and realtime sessions. [Realtime-Venus-Omni](#realtime-venus-checkpoints) serves the session variant the same way.

On an Intel Xeon 6980P (two sockets of 128 cores) with PyTorch 2.14.0+cpu and SGLang 1.0.0, one request at a time:

| Metric | Result |
|---|---:|
| Text reply, first token / each later token | 0.1 s / 77 ms |
| Image question, first token, new / cached image | 2.3 s / 0.2 s |
| Audio question, first token | 0.1-0.3 s |
| Text to speech, time per second of audio | 0.5 s |
| Peak resident memory, speech server / full-duplex server | 51 GiB / 34 GiB |

A full-duplex conversation works, but its speech falls behind the live audio. With all stages on one otherwise idle socket (`--talker.gpu 0 --speech.gpu 0`), each second of input took 0.2-0.4 s while the model listened and about 1.3 s while it spoke, so a 6 s reply ended 3.5 s late and shorter replies about 2-3 s late before the conversation caught up. Two conversations at once fell further behind, and so does one when other jobs use the same cores.

The Thinker and the Talker run in bf16 with AMX, without graphs, `torch.compile` or async decode. The vocoder's flow runs in bf16 for chat and text to speech, where `--code2wav.factory.dtype float32` restores fp32, and in fp32 for full duplex. Each model process takes a quarter of a NUMA node's cores as OpenMP threads, at most 32: `--thinker.env.OMP_NUM_THREADS`, and the same flag for `perception`, `talker`, `code2wav` or `speech`, changes it, but 64 threads were slower than 32 in every test. The Thinker accepts 16 chat requests at a time and its KV pool holds that many contexts of 8192 tokens, 18 GiB, instead of a share of host memory; `--thinker.engine.max_running_requests`, `--thinker.engine.max_total_tokens` or `--thinker.engine.kv_cache_bytes` overrides it.

SGLang runs DSpark drafts on CUDA, NPU and XPU only, so the server starts without one and refuses a draft given on the command line.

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

## Audio encoder CUDA graphs

On CUDA, the text and speech variants capture the audio encoder as CUDA graphs at startup and replay them for each batch. The default batch limit gives 24 graphs, about 0.5 GiB of GPU memory and 3 to 4 seconds of startup. A batch without a matching graph runs the eager encoder. The full-duplex session variant does not use these graphs. To run the encoder eagerly:

```bash
sgl-omni serve --model-path openbmb/MiniCPM-o-4_5 --port 8000 \
  --audio_encoder.factory.enable_encoder_cuda_graph false
```

## Speculative decoding

On one CUDA GPU, the Thinker serves with its multimodal [DSpark draft](https://huggingface.co/Qun1023/MiniCPM-o-4_5-thinker-DSpark-mm) by default, at the revision `sglang_omni/speculative/draft_registry.py` pins, in the text and speech variants launched from `openbmb/MiniCPM-o-4_5`. The full-duplex session variant serves no draft. To serve without it:

```bash
sgl-omni serve --model-path openbmb/MiniCPM-o-4_5 --port 8000 \
  --thinker.engine.disable_speculative_decoding true
```

On one H100, the draft raised speech throughput 1.26–1.46x at 1 to 32 concurrent requests on Seed-TTS English voice cloning, and text throughput 1.13–1.21x at 1 to 4 concurrent requests on MMSU.

Add `"return_spec_tokens_details": true` to a chat request to get the acceptance statistics in `sglext.spec_tokens_details`.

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

For more request examples, see [Omni Model Usage](../basic_usage/omni.md). Its examples use `qwen3-omni` on port 8008; use port 8000 for MiniCPM-o. You can omit `model` in raw HTTP requests, while the OpenAI Python SDK requires the served model ID from `/v1/models`. For MiniCPM-o 5.5, see [MiniCPM-o 5.5](minicpm_o_5_5.md).
