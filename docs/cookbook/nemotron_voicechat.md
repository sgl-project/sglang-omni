# NemotronLabs VoiceChat

[NVIDIA-NemotronLabs-VoiceChat-11B](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B) is an 11B end-to-end full-duplex speech-to-speech model. It is frame-locked at 12.5 Hz: every 80 ms of caller audio advances a Fast Conformer perception encoder, a Nemotron-H thinker that emits one text token and one function token per frame, an EAR-TTS talker that turns each text token into 31 RVQ codes, and an RVQ-VAE codec that renders the codes to 22.05 kHz audio. The model decides when to speak; there is no external VAD.

SGLang-Omni supports offline recordings and live duplex conversations over `/v1/realtime`. The offline example runs the pipeline in-process without a server; live conversations need a server with the `session` variant or the tool-calling configuration. The session protocol is in the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-nemotron-voicechat).

## Prerequisites

The checkpoint is a single 44 GB fp32 `model.safetensors` with a NeMo-style `config.json`. Download it with:

```bash
hf download nvidia/NVIDIA-NemotronLabs-VoiceChat-11B
```

The checkpoint ships neither an HF tokenizer nor the backbone `config.json`; both come from the sibling repo named in its config (`model.stt.model.pretrained_llm`, currently `nvidia/NVIDIA-Nemotron-Nano-9B-v2`), about 17 MB of files and no weights. In offline environments, download those files too:

```bash
hf download nvidia/NVIDIA-Nemotron-Nano-9B-v2 config.json tokenizer.json tokenizer_config.json special_tokens_map.json
```

If they are missing and the Hub is unreachable, start-up fails when it loads them.

By default on a GPU, the four stages share one device. Measured on one H200 (143.8 GB), the offline pipeline peaks at about 129 GB: the talker engine reserves `mem_fraction_static=0.35` (about 47 GB, most of it KV pool) and the thinker takes what remains (about 73 GB, 17.7 GB of it bf16 weights). Lower `--talker.engine.mem_fraction_static` if the GPU is smaller or shared; the perception encoder and codec need only a few GB each. On CPU, the engines have no default memory fraction; see [Intel CPU](#intel-cpu).

## Server configuration

The offline example under [Running the offline example](#running-the-offline-example) starts no server; it starts the four stages itself and sends one request through an in-process client. Live conversations use the `session` variant, which serves only `/v1/realtime` and refuses to start without `--enable-realtime`:

```bash
python -m sglang_omni.cli serve \
  --model-path nvidia/NVIDIA-NemotronLabs-VoiceChat-11B --variant session \
  --enable-realtime --port 8000
```

The HTTP port opens after the stages load. During the silent warmup session, `/health` returns HTTP 503. It returns HTTP 200 when startup has finished and the coordinator reports running. This checks readiness only. Try the conversation below to verify inference.

`SGLANG_OMNI_WARMUP_TIMEOUT` bounds warmup in seconds and defaults to 600. With `--skip-server-warmup`, the first conversation may compile kernels on live audio and fail with `session append timed out`. Run this check in another terminal and wait for HTTP 200.

```bash
curl -fS http://localhost:8000/health
```

To hold a first conversation, start the guide's browser demo against this server:

```bash
python playground/realtime/app.py --api-base http://127.0.0.1:8000 --port 8080
```

Once the terminal prints `Running on`, open <http://localhost:8080> and click **Start talking**. The [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-nemotron-voicechat) describes an additional readiness check on `/v1/realtime/capabilities`, the settings and the protocol.

On CUDA and Intel XPU, the `session` variant enables decode graphs for both the thinker and the talker by default.

### Session capacity and KV budgets

The `session` variant accepts one connection by default. Set `--max_sessions` to change the limit. The thinker and talker each get `max_sessions + 1` request slots. The extra slot lets the engine retain session KV while it processes a request.

On every device except CPU, such as CUDA and Intel XPU, the thinker defaults to `mem_fraction_static=0.40` and the talker to `0.25`. On CPU, both fractions are unset; see [Intel CPU](#intel-cpu). Each engine sets its own KV budget. With its default fraction and neither `kv_cache_bytes` nor `max_total_tokens` set, the engine requests `(max_sessions + 1) × 6144` positions. An explicit `max_total_tokens` overrides that budget. Changing the fraction without setting a token limit leaves the stage default of 16,384 positions, below the formula for two or more sessions. Actual capacity depends on available memory.

Both engines accept `max_total_tokens`. The hybrid Nemotron-H thinker refuses `kv_cache_bytes` at startup on every device. The talker accepts a byte budget instead of `max_total_tokens`, but not both. Off CPU, a talker byte budget also needs its default memory fraction cleared, for example `--talker.engine.mem_fraction_static none --talker.engine.kv_cache_bytes 8GiB`. The talker still defaults to a token cap of 16,384. With a byte budget it keeps that cap, which is below the formula for two or more sessions.

## Running the offline example

```bash
python examples/run_nemotron_voicechat.py \
  --model-path /path/to/NVIDIA-NemotronLabs-VoiceChat-11B \
  --audio /path/to/NVIDIA-NemotronLabs-VoiceChat-11B/turn_taking.wav \
  --out reply.wav
```

The example builds `NemotronVoiceChatPipelineConfig`, starts the four stages with `MultiProcessPipelineRunner`, sends one request and writes the reply as 16-bit PCM at 22.05 kHz. Pick the GPU with `CUDA_VISIBLE_DEVICES`. Start-up takes about a minute once the checkpoint is in the page cache; the 41 s `turn_taking.wav` sample renders in roughly real time.

Two input conventions matter:

- The recording is resampled to 16 kHz and **channel 0 is used** (a two-party recording carries the agent on channel 1); it is zero-padded to a multiple of 1280 samples (80 ms).
- Leave trailing silence after the caller's last words. The model answers only while it hears silence, so a clip that ends immediately after the question yields a short or empty reply.

The reply text is the thinker's spoken tokens only; frames where the model is listening carry a marker token and are dropped from the text.

The offline talker enables decode graphs by default on CUDA and Intel XPU. The offline thinker decodes eagerly by default. On one H100 with the offline pipeline, the talker graph cuts end-to-end latency 1.66–1.76x on 8–44 s inputs and keeps the reply text identical. The reply audio stays within run-to-run variation but is not bit-identical to eager decode after about 7 s: past that context length the graph's attention reduces in a different order, and the code sampler breaks near-ties differently. Set `--talker.engine.disable_cuda_graph true` to decode the talker eagerly.

`--thinker.engine.disable_cuda_graph false` captures the thinker as well, roughly halving its decode step and the time to first text. Greedy reply text can then change where two candidate tokens tie in bf16 (7 of 44 test clips), so it is off by default. On CPU, both engines run without graphs.

For Intel GPUs, follow the [Nemotron VoiceChat XPU recipe](../other_platforms/installation_xpu.md#nemotron-voicechat-speech-to-speech-two-xpus). For Intel CPUs, see [Intel CPU](#intel-cpu).

### Streaming codec chunk sizes

The offline pipeline enables the `(1, 1, 1, 1, 2, 2, 4)` chunk ramp by default to reduce decoder calls and audio transfers. To disable the ramp and decode one codec frame at a time, set the code2wav factory's `chunk_frames`:

```bash
python examples/run_nemotron_voicechat.py \
  --model-path /path/to/NVIDIA-NemotronLabs-VoiceChat-11B \
  --audio /path/to/NVIDIA-NemotronLabs-VoiceChat-11B/turn_taking.wav \
  --out reply.wav \
  --code2wav.factory.chunk_frames '[1]'
```

The equivalent YAML setting, for commands that take `--config`, is:

```yaml
config_cls: NemotronVoiceChatPipelineConfig
model_path: /path/to/NVIDIA-NemotronLabs-VoiceChat-11B
stages:
  code2wav:
    factory:
      chunk_frames: [1]
```

CLI settings override YAML settings. Preview the resolved schedule and its source:

```bash
sgl-omni config resolve --config voicechat.yaml \
  --code2wav.factory.chunk_frames '[1, 2, 4]'
sgl-omni config explain stages.code2wav.factory.chunk_frames \
  --config voicechat.yaml --code2wav.factory.chunk_frames '[1, 2, 4]'
```

Each entry is the number of **new** codec frames to collect for a decode; the last entry repeats for the rest of the request. The default ramp emits four small chunks before growing to two frames and then four (320 ms of audio per steady chunk). `(1,)` restores the previous single-frame cadence. The schedule restarts for each request, and end-of-stream flushes a partially filled chunk.

Larger chunks trade playback arrival frequency for fewer decoder calls. Measure both first-chunk latency and playback underruns with the intended client buffer when choosing a schedule. This setting does not control the native realtime duplex pipeline. Chunk sizes must be positive integers and leave enough history in the 16-frame decode window for the checkpoint's causal decoder and held-back tail; empty or null schedules and non-positive or non-integer entries fail during configuration resolution. The decoder-dependent window limit is checked when the code2wav scheduler is created.

## Intel CPU

Install `sglang-omni` as in the [Intel CPU installation guide](../other_platforms/installation_cpu.md); VoiceChat needs no extra packages on CPU. It needs an Intel Xeon with AMX and refuses to start without it, or with `float32` engines. Download the files in [Prerequisites](#prerequisites), then run the offline example with the CPU engine:

```bash
SGLANG_USE_CPU_ENGINE=1 python examples/run_nemotron_voicechat.py \
  --model-path /path/to/NVIDIA-NemotronLabs-VoiceChat-11B \
  --audio /path/to/NVIDIA-NemotronLabs-VoiceChat-11B/turn_taking.wav \
  --out reply.wav
```

The thinker and talker backbones run in bf16, without graphs; perception, the talker's sampling head and the codec stay in fp32. In the `session` and tool-calling variants the thinker's linear layers run in INT8 instead, converted from the checkpoint at startup, because a live frame leaves no time to read the bf16 weights from memory. `--thinker.engine.quantization unquant` restores bf16 there, and `--thinker.engine.quantization w8a8_int8` selects INT8 for offline runs.

Each stage runs in its own process with a quarter of a NUMA node's cores as OpenMP threads, at most 32. Set `--thinker.env.OMP_NUM_THREADS`, or the same flag for `perception`, `talker` or `code2wav`, to change it. An engine runs two OpenMP pools, so keep its thread count at no more than half of the cores it may use: beyond that OpenMP threads sleep at every barrier, and a 14 s clip took 82 s with 96 thinker threads against 24 s with 32. The same limit applies to a core list you set in `SGLANG_CPU_OMP_THREADS_BIND`.

Only `tp_size=1` is supported, on every device.

The KV pools hold `max_running_requests` contexts of 6144 tokens rather than a share of host memory. An explicit `--talker.engine.max_total_tokens` or `--talker.engine.kv_cache_bytes` takes precedence. For the thinker, use `--thinker.engine.max_total_tokens`: the hybrid thinker refuses `kv_cache_bytes` on CPU as well. See [Session capacity and KV budgets](#session-capacity-and-kv-budgets).

Measured on an Intel Xeon 6980P (2 sockets, 256 cores) with PyTorch 2.14.0+cpu and SGLang 1.0.0, on an otherwise idle host. Offline values cover three runs each of `interruptions.wav` (30 s) and `turn_taking.wav` (41 s):

| Metric | bf16 thinker | INT8 thinker |
|---|---:|---:|
| Offline RTF | 1.62-1.68 | 1.17-1.22 |
| Offline time to first audio, 30 s clip | 14.2-15.3 s | 13.1-14.3 s |
| Offline time to first audio, 41 s clip | 18.9-20.6 s | 17.4-18.7 s |
| Realtime session, time per 80 ms unit | 104 ms | 71 ms |
| Resident memory while serving | 30 GiB | 23 GiB |

With the INT8 thinker one live conversation keeps up on this host: over recordings of 14 to 84 s the reply stayed about 285 ms behind the input. It uses about 75 cores. Two conversations at once take 1.7 times as long as the speech they cover, and one conversation with the server limited to 48 cores 1.4 times, so both fall steadily behind.

INT8 changes the reply where bf16 has two nearly equal choices for the next token: given the same history, the two differ on 9 of 875 frames, all with bf16 logits at most 0.25 apart. The replies are then worded differently.

## Realtime conversation

The `session` variant serves live conversations on `/v1/realtime`. Its rules beyond the shared protocol:

- Audio is 16 kHz mono PCM16 in and 22.05 kHz out, in 80 ms units; the server pads a trailing partial unit.
- The server refuses nonempty `instructions`. An empty string leaves the checkpoint's system prompt in place.
- `response.cancel` and `conversation.item.truncate` are not supported: the capabilities report `supports_cancel` and `supports_truncate` as `false`, and the [browser demo](../developer_reference/full_duplex_guide.md#browser-demo)'s stop button is a local mute.
- At the `max_sessions` connection limit (1 by default), the server rejects further WebSocket upgrades with HTTP 503 even if `/health` returns HTTP 200.
- A conversation that fills its 6144 positions ends with `context_exhausted`; see [Known limitations](#known-limitations).

For launch flags, settings and the full protocol, see the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-nemotron-voicechat).

## Offline request parameters

| Parameter | Effect |
|---|---|
| `temperature`, `top_p`, `top_k` | **Ignored.** The thinker always decodes greedily so that the tokens it streams to the talker are the tokens it committed to; a non-zero `temperature` logs a warning. |
| `max_new_tokens` | Ignored; the frame count is fixed by the input length (one token per 80 ms). |

Audio randomness is governed by the checkpoint's own settings, read from `config.json` (`inference_noise_scale`, `inference_top_p_or_k`): the talker samples its codes with Gumbel-max component selection and Gaussian noise inside the MoG head, so two runs on the same input produce different code sequences and slightly different audio even though the text is identical. There is no `seed` control yet.

## Tool calling

VoiceChat can call configured Python functions during a conversation and use their results in its spoken replies. Tool calling is optional; no tools are enabled by default.

To try the random-number example, run this command from the repository root:

```bash
PYTHONPATH=. sgl-omni serve --config examples/nemotron_voicechat/tool.yaml --enable-realtime --port 8000
```

Connect your realtime client and ask, for example, "Give me a random number between one and fifty." The server executes the tool and returns its result to the model automatically; the client does not need to handle tool calls.

To use your own tools, copy `examples/nemotron_voicechat/tool.yaml` and update:

- `tools.<name>.function`: the OpenAI function schema, whose name must match the registry key.
- `tools.<name>.implementation`: the importable Python function path.

Each tool is declared once. Set `tool_names` to a list of registered names to offer a subset; otherwise all registered tools are offered.

Each function accepts an argument dictionary and returns finite JSON data with string object keys and valid UTF-8 strings. Integers must be between `-2**63` and `2**64 - 1`, inclusive. Tuples become arrays, and results may nest up to 64 levels. Tool exceptions and invalid results become `{"error": "tool failed"}` for that call, preserving sibling results. Arguments, results and exception text are omitted from tool execution logs.

See `examples/nemotron_voicechat/tools.py` for an example. Make your tool module importable in the server environment, then launch with `--config` pointing to your configuration file.

Keep the realtime audio stream running, including silence while waiting for a reply. Stopping audio input can prevent the model from finishing its response.

## Known limitations

- The offline pipeline handles one request at a time (`max_running_requests=1` for both engines), without a barge-in or interrupt API. Native duplex sessions have independent state but do not yet batch perception or codec work across conversations.
- A conversation holds at most 6144 positions in the thinker and in the talker: the system prompt, then one per 80 ms frame, so about eight minutes; a duplex session that reaches it ends with `context_exhausted`. The checkpoint was trained on conversations of at most about two minutes, and context beyond that may not be retained reliably.
- Single speaker (`Aria`, the checkpoint's baked-in prompt latents).
- Classifier-free guidance is off (`guidance_scale=0`) although the checkpoint config enables it at 0.2.
- Talker output is not bit-identical to NeMo's offline script even with deterministic sampling on both sides (about 82 % of quantizer cells and 63 of 150 frames agree on a 12 s fixture; transcripts and amplitude envelopes match). Known causes: the backbone and KV cache run in bfloat16 because SGLang's attention backends and `sgl_kernel`'s Gemma RMSNorm have no fp32 path, while NeMo runs the whole talker in fp32; NeMo's offline script enables classifier-free guidance by default; and NeMo's offline recipe walks the system-prompt region before frame 0 (realtime convention here). The thinker is frame-exact with NeMo.
- NeMo decodes the perception encoder's flush row as a 151st frame; this pipeline computes it but does not decode it, so replies are one frame (80 ms) shorter.

## Tests

`tests/unit_test/nemotron_voicechat/` runs on CPU without weights: request frame counts, streaming codec equivalence with whole-utterance decoding, and checkpoint-shim isolation.

The session variant and tool calling are covered by `test_duplex_config.py`, `test_duplex_realtime.py`, `test_duplex_ar.py`, `test_duplex_hooks.py`, `test_duplex_decode_promotion.py`, `test_tools.py` and the session codec cases in `test_streaming_codec.py`. Together they cover session capacity and warmup, the WebSocket framing, the per-session adapter and hook state, decode promotion, and the tool protocol. Cases that need a CUDA or Intel GPU carry the `accelerator` marker; on a CPU-only host, deselect them with `-m "not accelerator"` as CI does.

```bash
pytest tests/unit_test/nemotron_voicechat/ -q -m "not accelerator"
```
