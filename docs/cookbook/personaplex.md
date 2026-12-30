# PersonaPlex

[nvidia/personaplex-7b-v1](https://huggingface.co/nvidia/personaplex-7b-v1) is a 7B full-duplex speech-to-speech model built on [Moshi](https://arxiv.org/abs/2410.00037): every 80 ms it reads one text token and 16 [Mimi](https://huggingface.co/kyutai/mimi) codes (8 for what it says, 8 for what it hears) and writes the next frame. A voice prompt and a `<system>` role prompt set the persona, and the model decides for itself when to speak; there is no VAD.

SGLang-Omni serves it two ways: an **offline** pipeline (one recording of the caller's side in, the agent's reply as text and 24 kHz audio of the same length out) and a **session** variant that holds live full-duplex sessions over `/v1/realtime` (see [Full duplex](#full-duplex)).

## Prerequisites

The checkpoint is gated; accept the license on the model page and log in (`hf auth login`), then:

```bash
hf download nvidia/personaplex-7b-v1
```

It ships the 7B weights, the Mimi codec, the SentencePiece text model and `voices.tgz`, which is unpacked into `voices/` next to the checkpoint on first use, or into the temp directory when that folder cannot be written. Recorded voice prompts (`--voice some.wav`) also need `pip install pyloudnorm`; the packaged `.pt` voices do not.

On a GPU, everything runs on one device. On an H200 the LM engine reserves `mem_fraction_static=0.3` and the two Mimi instances stay under 1 GB each. This value is a fraction of total device memory, so a smaller-memory device can need a higher fraction to fit the model weights. On CPU, the LM has no default memory fraction; see [Intel CPU](#intel-cpu).

The Mimi encoder stage loads only its encoding path, and Code2Wav loads only its
decoding path. Both retain the codebooks and quantizer projections their path
needs, reducing the combined FP32 codec weights and buffers by about 302 MiB.

<span id="serving-over-http"></span>

## Server configuration

The default pipeline answers one recording per request on `POST /generate` and `POST /v1/chat/completions`:

```bash
python -m sglang_omni.cli serve --model-path nvidia/personaplex-7b-v1 --port 8000
```

Run the following check in another terminal. Wait for HTTP 200, which means the server reports ready. Send the request below to check inference.

```bash
curl -fS http://localhost:8000/health
```

Send the recording as the `prompt` of `POST /generate` (a path, URL or `data:` URI, with `"return_logprob": false`), or as the single entry of `audios` in `POST /v1/chat/completions` with `"modalities": ["text", "audio"]`; the reply audio comes back base64-encoded as WAV. Options with no request field of their own go under `stage_params`: `voice` and `text_prompt` under `preprocessing`, `audio_temperature`, `audio_top_k` and `seed` under `lm`.

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "nvidia/personaplex-7b-v1",
  "messages": [{"role": "user", "content": ""}],
  "audios": ["/path/to/caller.wav"],
  "modalities": ["text", "audio"],
  "stage_params": {"preprocessing": {"voice": "NATM1"}, "lm": {"audio_temperature": 0.8}}
}'
```

For live conversations, use the `session` variant in [Full duplex](#full-duplex).

## Running the offline example

```bash
python examples/run_personaplex.py \
  --model-path nvidia/personaplex-7b-v1 \
  --audio /path/to/caller.wav \
  --voice NATF2 \
  --text-prompt "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way." \
  --out reply.wav
```

Five stages run under `MultiProcessPipelineRunner` (preprocessing, Mimi encode, the LM engine, text decode, streaming code2wav). Pick the GPU with `CUDA_VISIBLE_DEVICES`; stage settings take the same dotted flags as `serve`, such as `--lm.engine.mem_fraction_static 0.25`. Input conventions:

- The recording is resampled to 24 kHz and **channel 0 is used**.
- The reply is exactly as long as the input, offset by one frame: the model answers while it listens, so leave silence after the caller's last words if you want a full answer.
- Prompt plus reply must fit the LM context, 8192 positions by default (about 10.8 minutes); a longer recording is rejected with the limit in the message and needs `--lm.engine.context_length`.
- The reply text is the model's inner monologue with the frame markers (`PAD`, `EPAD`, `BOS`, `EOS`) removed.

For Intel GPUs, follow the [PersonaPlex XPU recipe](../other_platforms/installation_xpu.md#personaplex-speech-to-speech-single-xpu). For Intel CPUs, see [Intel CPU](#intel-cpu).

<span id="native-full-duplex-ability"></span>

## Full duplex

The `session` variant holds live full-duplex voice sessions on `/v1/realtime`. It is for live sessions only: send recordings over `POST /generate` and `POST /v1/chat/completions` to the default pipeline in [Server configuration](#server-configuration). It refuses to start without `--enable-realtime`. Its launch command, settings and protocol are in the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-personaplex). A session can choose only a packaged voice; see [Known limitations](#known-limitations).

## Kyutai Moshi

The ungated [Kyutai Moshi](moshi.md) base checkpoints (`kyutai/moshiko-pytorch-bf16` and `kyutai/moshika-pytorch-bf16`) are detected automatically and served on the same `session` and offline pipelines without a voice or role prompt. See the [Moshi Cookbook](moshi.md) for commands and framing differences.

## Intel CPU

PersonaPlex and Moshi run on Intel Xeon CPUs with AMX, and refuse to start without it. Install `sglang-omni` as in the [Intel CPU installation guide](../other_platforms/installation_cpu.md); no extra packages are needed. A manual install also needs the [tcmalloc and Intel OpenMP preload](../other_platforms/installation_cpu.md#preload).

Serve recordings over HTTP, with the requests of [Server configuration](#server-configuration):

```bash
SGLANG_USE_CPU_ENGINE=1 python -m sglang_omni.cli serve \
  --model-path nvidia/personaplex-7b-v1 --port 8000
```

Or hold a live conversation, with the protocol of the [Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-personaplex):

```bash
SGLANG_USE_CPU_ENGINE=1 python -m sglang_omni.cli serve \
  --model-path nvidia/personaplex-7b-v1 --variant session \
  --enable-realtime --port 8000
```

The LM and the Depformer run in bf16 and Mimi in fp32, without graphs. For live conversations the LM's backbone runs in INT8, converted from the checkpoint at startup, and each stage works on its own 80 ms unit at the same time as the others. `--lm.engine.quantization unquant` restores bf16 there, and `--lm.engine.quantization w8a8_int8` selects INT8 for recordings.

Tested with `kyutai/moshiko-pytorch-bf16`, which has the same architecture; the PersonaPlex weights themselves have not been run on CPU yet. On one otherwise idle socket of an Intel Xeon 6980P (128 cores) with PyTorch 2.14.0+cpu and SGLang 1.0.0:

| Metric | bf16 | INT8 |
|---|---:|---:|
| Recording of 10 to 22 s, time per second of reply | 1.0-1.3 s | 0.7-0.8 s |
| Live conversation, time per 80 ms unit | 91 ms | 63 ms |
| Resident memory, live conversation server | 25 GiB | 19 GiB |

With INT8 one conversation keeps up on that socket: over a 4.5 minute call its speech stayed about 120 ms behind the input, 180 ms at most, using about 95 cores. It does not keep up with two conversations at once (1.6 times as long as the audio), with 48 cores (1.3 times), or when other jobs use the same cores. The first conversation after startup starts up to 2 s behind and catches up.

INT8 can word a reply differently: given the same history, it picked the same most likely text token as bf16 on all of 150 frames, and a different most likely audio code in 17 of 1200.

The KV pool holds `max_running_requests` contexts of `context_length` positions, 0.5 GiB per 1024 positions, instead of a share of host memory. `--lm.engine.max_total_tokens` or `--lm.engine.kv_cache_bytes` overrides it. Each model stage takes a quarter of a NUMA node's cores as OpenMP threads, at most 32; `--lm.env.OMP_NUM_THREADS`, or the same flag for `mimi_encode` or `code2wav`, changes it.

### Duplex serving benchmark

The shared recorder supports `--profile personaplex`: 80 ms input units, mono 24 kHz PCM16 input and output, and continuous output. Dataset audio is resampled before sessions start; `input.pcm`, `input.wav` and the input manifest describe the actual transmitted audio. Replay checks one extra 80 ms output frame at the start of each nonempty call, including calls whose final input unit needs padding. The empty end-of-input unit contributes no audio.

For a single-call protocol check, start the session server above and pass a mono 16 kHz PCM16 WAV with trailing silence as `--audio`:

```bash
python -m benchmarks.eval.benchmark_duplex \
  --url ws://localhost:8000/v1/realtime \
  --profile personaplex --audio caller.wav --output personaplex-smoke \
  --server-revision "$SERVER_REVISION" --model nvidia/personaplex-7b-v1
python -m benchmarks.duplex.artifacts personaplex-smoke
```

Set `SERVER_REVISION` to the server checkout's full commit SHA. For an FDB v1.5 serving run, set `FDB_ROOT` to the dataset directory, set `FDB_REVISION` to its release or archive digest, and keep the requested concurrency within the server's `--max_sessions`:

```bash
python -m benchmarks.eval.benchmark_duplex_serving sweep \
  --dataset v1.5 --concurrency 1 --output personaplex-serving -- \
  --url ws://localhost:8000/v1/realtime --profile personaplex \
  --dataset-root "$FDB_ROOT" --dataset-revision "$FDB_REVISION" \
  --server-revision "$SERVER_REVISION" \
  --model nvidia/personaplex-7b-v1
```

The serving report counts input units at 24 kHz, measures lag from input-send completion, and excludes empty end-of-input units. Inspect `serving.json` and `SERVING.md` for the 80 ms serving deadline verdict. FDB `reference-export` requires 16 kHz recorded input and rejects this profile.

For 360-second PersonaPlex inputs, add `--timeout 600` after the sweep command's `--` separator. Choose a finite, positive timeout that covers the input and the time needed to drain the final output. Other profiles retain the 230-second limit.

## Request parameters

These parameters apply to recordings, offline or over HTTP. For `/v1/realtime` sessions, see [Full duplex](#full-duplex).

| Parameter | Effect |
|---|---|
| `voice` | A packaged voice name (`NATF0..3`, `NATM0..3`, `VARF0..4`, `VARM0..4`), a `.pt` file, or a recording. Default `NATF2`; an empty string runs without a voice prompt. |
| `text_prompt` (or `instructions`) | The role prompt, wrapped in `<system>` tags. Default: the reference assistant prompt. |
| `temperature`, `top_k` | Text sampling, defaults 0.7 / 25. `temperature=0` is greedy. |
| `audio_temperature`, `audio_top_k` | Code sampling in the depformer; defaults 0.8 / 250. |
| `seed` | Makes both draws reproducible (a child seed each for text and audio). |
| `max_new_tokens` | Ignored; the frame count is fixed by the input length. |

### Stage sampling

Fields left out of `stage_sampling.lm` keep the PersonaPlex text defaults.
For example, `{"seed": 7}` keeps temperature 0.7 and top-k 25, while
`{"temperature": 1.0, "top_k": -1}` samples at temperature 1.0 with no top-k
filtering. The same holds for `SamplingParams` objects passed to the Python
client: `SamplingParams(seed=7)` in `stage_sampling.lm` sets only the seed.

Text sampling uses `stage_sampling.lm`, then `stage_params.lm`, then top-level
request values. Stage sampling also takes precedence for `seed`.
`top_p`, `min_p`, and `repetition_penalty` apply to the text sampler only;
`audio_temperature` and `audio_top_k` continue to control the audio sampler.
The fixed caller-frame budget still determines the number of generated frames.


## Opt-in FP8 inference

BF16 is the default. Two LM engine flags switch the backbone to FP8, separately or together; the text head, embeddings, Depformer and Mimi keep their precision.

| Flags | Backbone weights | KV positions in 8 GiB | Audio s/s, C1 / C8 | First audio, C1 / C8 |
|---|---:|---:|---:|---:|
| None (BF16) | 13.15 GB | 16,384 | 6.95 / 44.40 | 58.2 / 172.7 ms |
| `--lm.engine.quantization fp8` | 6.58 GB | 16,384 | 8.23 / 50.66 | 66.5 / 179.1 ms |
| `--lm.engine.kv_cache_dtype fp8_e4m3` | 13.15 GB | 32,768 | 6.82 / 44.68 | 59.8 / 171.8 ms |
| Both | 6.58 GB | 32,768 | 7.89 / 50.14 | 69.3 / 176.6 ms |

*Offline requests on one H100 with FA3, SGLang 0.5.22, `--lm.engine.max_running_requests 8`.*

FP8 weights are the speed option: they halve the weight memory and raise throughput by 14–18%, at 6–10 ms more first-audio latency. On A100 they run as weight-only Marlin and raise C1 throughput by 27%. FP8 KV is the capacity option: a KV budget holds twice the positions, with no speed gain. On 416 English prompts at C8, every FP8 option stayed within 0.10 UTMOS and 1 WER point of BF16.

These results cover offline requests, not full-duplex sessions. FP8 KV was tested only on H100 with FA3, and its scales are fixed at 1.0.

## Known limitations

### All platforms

- Offline, one request at a time by default (`max_running_requests=1`). If you raise `--lm.engine.max_running_requests`, the requests in a batch share one depformer pass per frame, and each seeded request still draws from its own generator. A seeded reply repeats exactly only with one request in flight, because batched kernels can round differently.
- Streaming Mimi decode follows `--code2wav.factory.chunk_ramp_frames` (default `[1, 4]`: the first frame alone, then four at a time; a finished stream flushes its shorter remainder). Ready requests whose chunks share a width decode in one batched step of up to `max_batch_size` (default 8), each at its own decode position. `num_decode_slots` resident decode states default to the LM's effective `max_running_requests`, and a smaller explicit value is rejected; a stream that finds every slot taken while another stream's tail drains waits for the next free slot, so sustained overload is not bounded by this queue.
- The temporal attention window follows the streaming ring, including the masked oldest slot once its 3000-position cache fills. Boundary tests check this rule; they do not measure long-input audio quality.
- Radix caching stays off: the stage refuses `--lm.engine.disable_radix_cache false` at startup. The prompt ids do not identify the voice, so a radix hit could reuse another voice's prompt KV.
- Over `/v1/realtime`, `sglang.voice` must be one of the packaged voices listed by `/v1/realtime/capabilities`. A custom `.pt` file, a recording or an empty string works only as the deployment `--voice`.

### CUDA

- On CUDA, the Depformer's RMSNorm and SiLU-gate run as fused Triton kernels whose outputs match the eager operations bit for bit; other devices use the eager operations.
- On CUDA the backbone's decode step and all 8 Depformer steps replay CUDA graphs. At startup, offline serving captures the default audio-sampling layout for every configured batch bucket through the smallest bucket that covers the effective `max_running_requests`; session serving captures the same buckets with the deployment's resolved audio sampling. Other sampling layouts and batch shapes run eagerly. `--lm.engine.disable_cuda_graph true` disables both backbone and Depformer graphs, while `--lm.factory.depformer_cuda_graph_batch_sizes '[]'` disables only Depformer graphs. Seeded requests preserve their per-request RNG draws.
- Decode feedback stays on device. On CUDA, `--lm.factory.enable_async_decode true` launches the next decode before collecting the previous result and can add 16–21% throughput with identical audio; synchronous decode remains the default. Other platforms, requests needing host token history for sampling, and requests returning log probabilities use the synchronous path. When any request reaches its caller-frame budget, the whole batch uses synchronous decode for that step.
- On CUDA, Mimi decode graphs cover every batch size up to `min(max_batch_size, num_decode_slots)` and every chunk width up to `max_graph_frames` (the widest ramp entry unless set; `0` turns the graphs off), 8 × 4 = 32 graphs at LM concurrency 16; other shapes and platforms decode eagerly with the same states.
- On CUDA, streaming Mimi decode uses a dedicated stream. The stage accepts CPU codes only; transfers and decode-slot reset/replay stay on that stream, so waveform collection does not drain queued LM forwards. Other devices retain their normal execution context.
- On a CUDA platform with resolved `device=cuda` and `page_size=1`, window KV releases expired positions for reuse. Steady decode holds about 3.1k positions (1.5 GiB of BF16 KV) per long request with the default eviction interval; prefill and retract replay can temporarily hold more. CPU stages, other platforms and other page sizes use the full KV pool. Context and request-length limits remain unchanged, and returning slots does not shrink the preallocated pool. Set `--lm.engine.disable_hybrid_swa_memory true` to use the full pool explicitly.

### Ascend NPU

- On Ascend NPU the backbone graph is off by default; pass `--lm.engine.disable_cuda_graph false` to replay the backbone's NPU graph.
- On Ascend NPU, the platform enables the same Mimi graph ladder; the capture temporarily disables internal formats so Mimi's convolutions run through [aclnn](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/API/aolapi/context/ops-math/op_api_list.md).

### Intel XPU

- On Intel XPU the backbone's decode step and all 8 Depformer steps replay XPU graphs, with the same buckets and the same flags to disable them as on CUDA.

## Tests

`tests/unit_test/personaplex/` runs on CPU without weights: the delayed timeline, chunked Mimi against whole-sequence Mimi, the depformer, checkpoint weight routing, the model-runner hooks, the streaming codec stage, the checkpoint shim, preprocessing and voice unpacking, and request lowering. The session path is covered mainly by:

- `test_realtime.py` checks what the `/v1/realtime` deployment grants, that a session is one response, and the events a WebSocket session streams.
- `test_lm_session.py` steps a session unit by unit through the LM session adapter and compares it with the offline request.
- `test_session_hooks.py` checks the per-session codec state of the stages around the LM, batched decode, and the start-up warm-up.
- `test_stages.py` checks the session stage route, its per-stage overlap on CPU, synchronous decode, that the stages around the LM hold `max_sessions` conversations while the LM gets `max_sessions + 1` slots, and that fewer LM slots are rejected.

```bash
pytest tests/unit_test/personaplex/ -q
```

### Reference parity

Two opt-in tests compare against an [NVIDIA/personaplex](https://github.com/NVIDIA/personaplex) checkout. Its `moshi` package pins `torch < 2.5`, so it needs its own environment, separate from the serving one:

```bash
git clone https://github.com/NVIDIA/personaplex.git /path/to/personaplex
uv venv /path/to/personaplex/.venv -p 3.12
uv pip install --python /path/to/personaplex/.venv/bin/python /path/to/personaplex/moshi/
```

Then run the tests from the serving environment. They need CUDA, skip unless both variables are set, and run one file per command:

```bash
export PERSONAPLEX_REFERENCE_SOURCE=/path/to/personaplex
export PERSONAPLEX_REFERENCE_PYTHON=/path/to/personaplex/.venv/bin/python
python -m pytest tests/test_model/test_personaplex_parity.py -v -s
python -m pytest tests/test_model/test_personaplex_components.py -v -s
```

- `test_personaplex_parity.py`: greedy replies to the reference's two test recordings must have the input's length, match it for at least the first 100 frames, and agree in text over that prefix; greedy and seeded replies must also repeat. **This is not full-output parity.**
- `test_personaplex_components.py`: Mimi, the input embeddings and the depformer logits on the public `kyutai/moshiko-pytorch-bf16` base. The last depformer step matches only with the reference's ring behavior emulated, which diagnoses a known difference rather than proving a match.

`PERSONAPLEX_PARITY_CHECKPOINT` and `PERSONAPLEX_MOSHI_CHECKPOINT` override the checkpoints, `PERSONAPLEX_STAGE_ARGS` forwards pipeline flags such as `'--lm.engine.mem_fraction_static 0.5'`, and `PERSONAPLEX_REFERENCE_REPO` sets the reference CLI's config lookup. Reference outputs are regenerated on every run under pytest's temporary directory.
