# Nemotron 3.5 ASR

[Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
is a multilingual speech-recognition model with a FastConformer encoder and
an RNN-T decoder. SGLang-Omni transcribes complete files through the
OpenAI-compatible `/v1/audio/transcriptions` endpoint and transcribes live PCM
through the native, cache-aware `/v1/realtime` WebSocket session. Shared request fields,
response formats, SSE streaming, and the Python client are covered in
[ASR Model Usage](../basic_usage/asr.md). This page keeps the Nemotron launch
recipe, its native streaming path, its tuning options, and its limits.

## Prerequisites

Install `sglang-omni` by following [Installation](../get_started/installation.md),
then run the examples from the repository root. Use the repository's pinned
Transformers version; the Nemotron compatibility implementation is included.

For Intel GPUs, follow the [Nemotron 3.5 ASR XPU recipe](../other_platforms/installation_xpu.md#nemotron-35-asr-speech-to-text-single-xpu).

## Server Configuration

The default pipeline runs one ASR stage on one GPU in `float32`:

```bash
sgl-omni serve \
  --model-path nvidia/nemotron-3.5-asr-streaming-0.6b \
  --port 8000
```

Add `--enable-realtime` when the server should also accept live audio; see
[Native Streaming](#native-streaming). Startup captures the streaming encoder
CUDA graphs, so wait in another terminal until `/health` returns HTTP 200:

```bash
curl -fS http://localhost:8000/health
```

The stage options, from the encoder right context to the session budgets, are
listed under [Tuning](#tuning); the defaults serve one GPU as they are.

Within each scheduler batch, complete-file requests with the same
`max_new_tokens` value share one model `generate()` call. Different token limits
are processed in separate batches to preserve each request's output limit.

### Ascend NPU

Follow the [NPU installation guide](../other_platforms/installation_npu.md),
then start the single-stage pipeline with the BF16 example:

```bash
sgl-omni serve \
  --config examples/configs/nemotron3_5_asr_npu.yaml \
  --port 8000
```

The example enables `enable_encoder_cuda_graph: true`, so startup captures the
streaming encoder graphs. On NPU the encoder attention is pinned to `sdpa`
because the eager attention mask performs a synchronous host-to-device copy
inside capture. Set `enable_encoder_cuda_graph: false` to run entirely eager.
The first eager request compiles CANN kernels and can take tens of seconds;
later windows reuse them for the lifetime of the process. On hosts with a
small system-memory cgroup, serialize TBE compilation with `TBE_PARALLEL_COMPILER=0`
and `MAX_COMPILE_CORE_NUMBER=1` to avoid compile-process OOM.

Offline transcription and native `/v1/realtime` use the same model path; add
`--enable-realtime` to mount the WebSocket endpoint. Results recorded for this
model used a single Ascend 910B4 (A2, 32 GB HBM), and every performance claim
should name the tested SKU.

### Intel CPU

Install the CPU environment from [Installation — Intel CPU](../other_platforms/installation_cpu.md), then start the server inside it:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path nvidia/nemotron-3.5-asr-streaming-0.6b \
  --enable-realtime \
  --port 8000
```

Transcribe a complete file with the request from [Transcribe Audio](#transcribe-audio), for example as plain text:

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F model=nvidia/nemotron-3.5-asr-streaming-0.6b \
  -F file=@tests/data/query_to_cars.wav \
  -F response_format=text
```

For live audio, run the [Native Streaming](#native-streaming) client unchanged against the same server.

The model runs eager in `float32` with PyTorch SDPA attention. The streaming encoder does not capture graphs on CPU, so `enable_encoder_cuda_graph` has no effect. Nemotron does not run on an SGLang engine, so SGLang's CPU attention backends such as `intel_amx` do not apply.

The ASR process starts with `OMP_NUM_THREADS=32`, or with the usable CPU count when that is smaller. A larger OpenMP team slows this model down: on a 512-CPU Xeon 6980P, the 512 threads the process would otherwise get ran one realtime session at RTF 2.1, against 0.55 with 32 threads. To use another count, export `OMP_NUM_THREADS` before `sgl-omni serve`; an `env_defaults` entry in a pipeline config also takes precedence over the default.

These results used one Intel Xeon 6980P host (2 sockets, 512 CPUs) with the CPU builds of PyTorch 2.14.0 and SGLang 1.0.0 and the default `float32` and `num_lookahead_tokens=3`. Validated: complete-file transcription in `json`, `verbose_json`, `text`, and SSE; native realtime sessions, one and four at a time; and FLEURS clips in German, French, Spanish, Japanese, and Korean. Other CPU models, other dtypes, and other lookahead values were not tested.

## Transcribe Audio

Upload a complete audio file; the server converts it to mono 16 kHz audio:

```bash
curl http://localhost:8000/v1/audio/transcriptions \
  -F model=nvidia/nemotron-3.5-asr-streaming-0.6b \
  -F file=@tests/data/query_to_cars.wav \
  -F language=auto \
  -F response_format=verbose_json
```

The response has the OpenAI verbose shape. `text` is the transcript with its
locale tags removed. `language` is the detected locale, or the requested
language when the model tagged none and the request did not use `auto`. The
single segment spans the whole file rather than carrying a model-derived
timestamp:

```json
{
  "task": "transcribe",
  "language": "en-US",
  "duration": 4.62,
  "text": "...",
  "segments": [{"id": 0, "start": 0.0, "end": 4.62, "text": "..."}],
  "usage": {"type": "duration", "seconds": 5}
}
```

With `language=auto`, `language` is present only when the model emits one
unambiguous locale tag. `response_format=text` returns the transcript alone,
and `json` returns `text` and `usage`.

The Python client and the SSE delta stream in
[ASR Model Usage](../basic_usage/asr.md#use-python) work as written after one
substitution: replace the `model` value `Qwen/Qwen3-ASR-1.7B` with
`nvidia/nemotron-3.5-asr-streaming-0.6b`. Setting `stream=true` streams the
response to a complete uploaded file and accepts only the `json` and `text`
formats. It does not select native PCM input; for live audio, use
[Native Streaming](#native-streaming).

## Request Parameters

The table lists only Nemotron-specific behavior. For the shared fields `file`,
`model`, and `stream`, see
[ASR Model Usage](../basic_usage/asr.md#request-parameters).

| Parameter | Default | Description |
|---|---|---|
| `language` | `auto` | Checkpoint-defined locale or language code, matched case-insensitively; `auto` enables language detection |
| `response_format` | `json` | `json`, `verbose_json`, or `text`; streaming responses accept only `json` or `text` |
| `temperature` | `0` | Greedy RNN-T decoding only; non-zero values are rejected |
| `max_new_tokens` | model default | Optional positive output-token limit |
| `prompt` | unset | Text prompts are unsupported; non-empty values are rejected |

Supported language values come from the checkpoint's prompt dictionary, and
unsupported values fail before model inference.

## Native Streaming

Start the server with `--enable-realtime`, then connect to
`/v1/realtime?model=nvidia/nemotron-3.5-asr-streaming-0.6b`. This uses the
shared native path (default `intent=conversation`) for ASR text. It does not
add support for `intent=transcription`, VAD, manual commit, or conversation
generation.

A session accepts 16 kHz mono PCM16 and returns text. Language is `auto` and
decoding uses the model default: the shared session schema has no `language`
or `max_new_tokens` fields, and `instructions` are rejected. The file
transcription parameters above do not apply to a session.

Run this example with a mono 16 kHz PCM16 WAV file:

```python
import asyncio
import base64
import json
import wave

import websockets


async def transcribe(path: str) -> None:
    with wave.open(path, "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (1, 2, 16000)
        pcm = audio.readframes(audio.getnframes())
    url = "ws://localhost:8000/v1/realtime?model=nvidia/nemotron-3.5-asr-streaming-0.6b"
    async with websockets.connect(url) as websocket:
        assert json.loads(await websocket.recv())["type"] == "session.created"
        await websocket.send(json.dumps({
            "event_id": "configure", "type": "session.update",
            "session": {"output_modalities": ["text"]},
        }))
        assert json.loads(await websocket.recv())["type"] == "session.updated"

        async def receive() -> None:
            while True:
                event = json.loads(await websocket.recv())
                if event["type"] == "error":
                    raise RuntimeError(event)
                elif event["type"] == "response.output_text.delta":
                    print(event["delta"], end="", flush=True)
                elif event["type"] == "response.output_text.done":
                    print("\nFinal:", event["text"])
                elif event["type"] == "sglang.input_audio.drained":
                    return
                else:
                    pass

        reader = asyncio.create_task(receive())
        for sequence, offset in enumerate(range(0, len(pcm), 640)):
            await websocket.send(json.dumps({
                "event_id": f"audio-{sequence}", "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm[offset:offset + 640]).decode(),
                "sglang": {"seq": sequence},
            }))
            await asyncio.sleep(0.02)
        await websocket.send(json.dumps({
            "event_id": "end", "type": "sglang.input_audio.end",
        }))
        await reader
        await websocket.send(json.dumps({
            "event_id": "close", "type": "session.close",
        }))
        while json.loads(await websocket.recv())["type"] != "session.closed":
            pass


asyncio.run(transcribe("tests/data/query_to_draw.wav"))
```

The client follows the native event sequence from the
[Full-Duplex Guide](../developer_reference/full_duplex_guide.md#native-full-duplex-protocol).
It configures the session after `session.created` and appends audio as it is
captured. It then sends `sglang.input_audio.end`, waits for
`sglang.input_audio.drained`, and closes. The session rules specific to
Nemotron are:

- One session is one recognition stream. Open a new session for another
  recognition stream.
- The end of input flushes a residual window and emits exactly one final
  transcript, including an empty final for an empty stream. Audio sent after
  the end is rejected.
- Closing or disconnecting cancels the stream and releases its state; it does
  not flush.
- Clearing the input buffer discards only the PCM still pending in the realtime
  runtime. An active unit and the model caches already submitted to the stage
  are preserved.
- The 20 ms native unit is an input operation, not a model window or a first
  text latency guarantee. Short units complete without waiting for a future
  window; long appends drain all currently runnable windows. Deployment callers
  can configure `native_unit_ms` on `create_realtime_deployment`.

## Tuning

Tune the ASR stage with `--asr.factory.*` flags:

| Option | Default | Description |
|---|---|---|
| `dtype` | `float32` | Model dtype |
| `num_lookahead_tokens` | `3` | Encoder right context; the checkpoint supports `0`, `3`, `6`, and `13` |
| `max_batch_size` | `8` | Maximum number of requests in a scheduler batch |
| `max_batch_wait_ms` | `2.0` | Maximum wait to form a batch, in milliseconds |
| `enable_encoder_cuda_graph` | `true` | Capture steady-state streaming encoder batches at startup |
| `encoder_graph_max_batch_size` | `16` | Maximum captured batch size, capped by `max_batch_size` and pool capacity |
| `session_max_concurrency` | `max(4, max_batch_size)` | Concurrent hooks/ordinary requests per ASR replica |
| `max_open_sessions` | `64` | Open streams per ASR replica |
| `max_state_bytes` | `8 GiB` | Total reserved session state budget, excluding shared model weights |
| `max_pcm_bytes` | `2 MiB` | Buffered PCM per session; consumed audio is discarded except overlap |
| `max_history_tokens` | `16384` | Bounded token/duration history; excess fails the session |
| `max_text_bytes` | `2 MiB` | Combined raw/clean transcript limit |

For example:

```bash
sgl-omni serve \
  --model-path nvidia/nemotron-3.5-asr-streaming-0.6b \
  --asr.factory.num_lookahead_tokens 3 \
  --asr.factory.max_batch_size 8 \
  --asr.factory.max_batch_wait_ms 2 \
  --port 8000
```

### Batching across sessions

Each ASR replica owns one engine and one model thread. Different sessions
share model batches while retaining separate attention, convolution and RNN-T
caches. `session_max_concurrency` hook threads plus one inbox bridge thread
feed that engine; when the concurrency is smaller than `max_batch_size`, the
public path cannot submit a full batch. Replicas do not share batches.

Offline and streaming work alternate at batch boundaries when both are ready;
a long offline forward cannot be preempted. `max_batch_wait_ms` is a
collection deadline, not an end-to-end latency bound.

### Session budgets

Model task, PCM, cache reservation, token history and text budgets are
bounded by the options above. Usage reports the actual persistent cache,
history and PCM bytes; batch temporaries and shared weights are measured
separately at process level.

- When an explicit internal-session token limit is reached, later PCM is
  validated and counted toward duration without further inference or
  buffering.
- Budget errors after stage acceptance terminate the stream; they are not a
  promise that retrying the same `seq` is safe.
- Public admission rejection follows the shared runtime's sequence/retry
  contract.

### Persistent encoder state pool

Streaming preallocates a bounded pool for attention and convolution history.
Each session leases one slot, and batches address state by slot ID, preserving
stable device storage across audio windows.

Capacity is limited by `max_open_sessions` and `max_state_bytes`; a budget too
small for one slot fails at startup. Completion, cancellation, failure and
shutdown release slots, which are cleared before reuse. The pool is the sole
streaming encoder state representation. Offline transcription is unchanged.

### Streaming encoder CUDA graphs

At startup, the accelerator captures every exact subsequent-window batch size from
`min(encoder_graph_max_batch_size, max_batch_size, pool_capacity)` down to 1,
largest first, in one shared graph memory pool. The defaults capture B8 through
B1. First windows and uncovered shapes use the pooled eager encoder. A bucket
that fails to capture is logged and stays eager while the remaining buckets keep
their graphs; set `enable_encoder_cuda_graph=false` to run entirely eager.
CUDA, Intel XPU and Ascend NPU all capture. Every other device logs once and
runs entirely eager, including the accelerators whose platforms do record
graphs, until their capture is measured.

Graphs update persistent attention, convolution and frame-count state by slot ID.
History length therefore needs no additional buckets or Python cache packing.
Graph workspaces and static inputs and outputs are outside `max_state_bytes`.

## Known Limitations

- Nemotron supports transcription only; `/v1/audio/translations` returns
  HTTP 400. See [Audio Translations](../basic_usage/audio_translations.md#model-support).
- Decoding is greedy RNN-T. Non-zero `temperature` values and non-empty
  `prompt` values are rejected.
- Segment timestamps, SRT/VTT output, and speaker diarization are not
  supported.
- The native session has no `intent=transcription`, VAD, manual commit,
  conversation generation, `language`, or `max_new_tokens`; `instructions` are
  rejected.
- `stream=true` on `/v1/audio/transcriptions` streams a complete upload and
  does not select native PCM input.
- Streaming encoder graphs are captured on CUDA and Intel XPU only; other
  devices run the encoder eager.
