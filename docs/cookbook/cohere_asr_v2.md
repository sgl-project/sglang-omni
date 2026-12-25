# Cohere Transcribe 2 Nano

[Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) is a 450M-parameter speech recognition model for 14 languages. A FastConformer audio encoder feeds a Transformer decoder through cross-attention, and the decoder writes the transcript. It is served through the OpenAI-compatible `/v1/audio/transcriptions` endpoint and returns verbatim transcripts.

The endpoint semantics, response formats, SSE lifecycle and long-audio flags that this model shares with the other ASR models are in [ASR Model Usage](../basic_usage/asr.md). This page keeps what is specific to this checkpoint.

## Prerequisites

Install `sglang-omni` by following the [CUDA installation](../get_started/installation.md), then download the model at a pinned revision:

```bash
MODEL_REVISION=5c711e69110b7a9759876fe2e1ad4d831ab7bdc8
MODEL_PATH="$(
  hf download CohereLabs/cohere-transcribe-2.0-nano \
    --revision "${MODEL_REVISION}" \
    --quiet
)"
```

For Intel XPU installation and launch, see the [Cohere Transcribe 2 Nano XPU recipe](../other_platforms/installation_xpu.md#cohere-transcribe-2-nano-speech-to-text-single-xpu).

## Apple Silicon

`cohere2_transcribe_server` from the native MLX runtime (`sglang_omni_mlx/native`) serves Cohere Transcribe 2 and this Nano through the same `/v1/audio/transcriptions` API as one C++ process without PyTorch or Python, plus `/v1/realtime`. It loads the official BF16 checkpoints, runs the encoder in FP16 and quantizes the decoder to 8 bits at load, and decodes greedily by default.

```bash
sglang_omni_mlx/native/scripts/build_runtime.sh ~/omni-runtime

hf download CohereLabs/cohere-transcribe-2.0-nano config.json model.safetensors tokenizer.json \
  --revision 5c711e69110b7a9759876fe2e1ad4d831ab7bdc8 --local-dir cohere-transcribe-2-nano

~/omni-runtime/bin/cohere2_transcribe_server --model-path cohere-transcribe-2-nano \
  --model-name CohereLabs/cohere-transcribe-2.0-nano --port 8000
```

For the 2B model, use `CohereLabs/cohere-transcribe-2.0` at revision `48365bd792a8542f8a833ee468c261106a9dc80d`.

The sections from [Server Configuration](#server-configuration) on describe the `sgl-omni` server. The MLX server takes 16 kHz mono WAV files, and `language` and `temperature` with the same values. It differs in the rest:

| Field | Default | Description |
|---|---|---|
| `transcript_mode` | `verbatim` | `clean` leaves out fillers and false starts. `--transcript-mode` changes the default |
| `chunk_duration` | `35` | Longest chunk in seconds, 2 to 35. Longer audio is cut at the quietest 100 ms of the 5 seconds before each limit, with at least 4 seconds in the last chunk, and the texts are joined |
| `max_new_tokens` | each chunk's remaining decoder length | One budget for the whole request, spent in chunk order |
| `stream` | `false` | Send the finished transcript as one `transcript.text.done` event instead of JSON; there are no deltas |
| `include_generation_metadata` | `false` | With `stream=true`, add the token count, the finish reason and each chunk's text |

`response_format` and `prompt` are accepted and have no effect: a response without `stream` is always `{"text": ...}`.

`/v1/realtime` takes 16 kHz mono PCM16 in `input_audio_buffer.append` events, and `language` and `transcript_mode` in `session.update`. It sends a preview of the open segment for each second of new audio, and a final when the segment reaches 30 seconds, cut at a quiet point, or when the client sends `input_audio_buffer.commit` or `transcription.done`. `--first-decode-ms`, `--decode-interval-ms` and `--max-segment-seconds` change the pace.

## Server Configuration

Start the server with the downloaded checkpoint:

```bash
sgl-omni serve \
  --model-path "${MODEL_PATH}" \
  --model-name CohereLabs/cohere-transcribe-2.0-nano \
  --port 8000
```

The pipeline is one ASR stage on one CUDA GPU. Audio decoding runs on worker threads. Resampling, log-mel features, the encoder and the decoder run on the GPU. The default dtype follows the checkpoint, which is BF16.

The stock settings serve up to 64 requests at once. Lower the limit with `--asr.engine.max_running_requests`, which also sets the decode CUDA graph batch sizes:

```bash
sgl-omni serve \
  --model-path "${MODEL_PATH}" \
  --model-name CohereLabs/cohere-transcribe-2.0-nano \
  --asr.engine.max_running_requests 32 \
  --port 8000
```

Each request's encoder frames enter the decoder in one prefill, so the engine runs with `chunked_prefill_size=0` and the radix cache off. A positive `--asr.engine.chunked_prefill_size` fails at startup.

The decoder captures its prefill and decode CUDA graphs at startup. The encoder captures one CUDA graph per batch size and audio-length bucket the first time it sees that shape, so the first request of each new shape takes longer than later ones.

## Transcribe Audio

The examples below use `tests/data/query_to_cars.wav` and return `How many cars are there in the picture?`.

1. Use curl

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=CohereLabs/cohere-transcribe-2.0-nano \
  -F file=@tests/data/query_to_cars.wav \
  -F language=en \
  -F response_format=json
```

2. Use Python

```python
import requests

with open("tests/data/query_to_cars.wav", "rb") as audio_file:
    response = requests.post(
        "http://127.0.0.1:8000/v1/audio/transcriptions",
        data={
            "model": "CohereLabs/cohere-transcribe-2.0-nano",
            "language": "en",
            "response_format": "json",
        },
        files={"file": ("query_to_cars.wav", audio_file, "audio/wav")},
        timeout=180,
    )

response.raise_for_status()
print(response.json()["text"])
```

## Language

`language` takes one of the 14 checkpoint languages: `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi` and `zh`. Case and a region suffix are ignored, so `en-US` and `EN` mean `en`, and `cn` means `zh`. The code fills the language slot of the decoder prompt.

Without `language`, the model detects the language itself. The model card reports that detection degrades on clips shorter than about 4 seconds, so set `language` when it is known, above all for short clips.

Any other value is HTTP 400:

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=CohereLabs/cohere-transcribe-2.0-nano \
  -F file=@tests/data/query_to_cars.wav \
  -F language=xx
```

The response is `Unsupported language: 'xx'. Use one of ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh, or omit it to detect the language.`

## Request Parameters

| Parameter | Default | Description |
|---|---|---|
| `language` | none | One of the 14 languages above; omit it to detect the language |
| `response_format` | `json` | `json`, `text` or `verbose_json`. `srt` and `vtt` are HTTP 400 because this pipeline does not return timestamps |
| `temperature` | `0` | `0` is greedy decoding; a positive value samples |
| `max_new_tokens` | the decoder's remaining length | Caps the transcript tokens. A capped transcript reports `finish_reason` `length`, also in the `X-Finish-Reason` header |
| `stream` | `false` | Return SSE transcript deltas |

`prompt` is accepted and has no effect. `verbose_json` adds the duration and one segment per transcribed chunk, and `language` when the request set one.

## Stream Transcription

Set `stream=true` to receive incremental transcript text as server-sent events. Use `curl -N` so curl does not buffer the response:

```bash
curl -N -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=CohereLabs/cohere-transcribe-2.0-nano \
  -F file=@tests/data/query_to_cars.wav \
  -F language=en \
  -F stream=true
```

The response is:

```text
data: {"type":"transcript.text.delta","delta":"How"}

data: {"type":"transcript.text.delta","delta":" many cars are there in the picture?"}

data: {"type":"transcript.text.done","text":"How many cars are there in the picture?","usage":{"type":"duration","seconds":5}}

data: [DONE]
```

The first text is sent at once and later text at most every 50 ms (`--asr.factory.stream_emit_interval_s`). The deltas join to the `text` of the done event. A delta never ends inside a character, including characters the tokenizer spells as several byte tokens.

A stream request runs as one engine request, so it accepts up to 30 seconds of audio. A longer upload with `stream=true` is HTTP 400; send it with `stream=false`.

## Long Audio

The decoder covers one clip of up to 30 seconds. A longer upload with `stream=false` is split into chunks of at most 30 seconds, each chunk is transcribed as its own request, and the transcripts are joined in order. No final chunk is shorter than 4 seconds, because language detection degrades on shorter clips.

| Flag | Default | Meaning |
|---|---|---|
| `--audio_chunking.max_audio_clip_s` | `30` | Chunk length in seconds. It can only be lowered |
| `--audio_chunking.max_concurrent_chunks` | `8` | Chunks of one upload that run at once |
| `--audio_chunking.max_total_audio_s` | `3600` | Longest upload in seconds; a longer one is HTTP 400 |
| `--audio_chunking.max_concurrent_long_audio_requests` | `4` | Long uploads admitted at once; one more is HTTP 503. Short uploads are never gated |

The last default is `max_running_requests // (2 × max_concurrent_chunks)`, so it changes with those two settings. [ASR Model Usage](../basic_usage/asr.md#long-audio) explains how the flags bound memory and engine slots.

## Audio Handling

The server decodes WAV, FLAC, MP3 and the other formats the shared audio loader reads, mixes them to mono, and resamples them to 16 kHz. An upload shorter than 0.01 seconds (160 samples at 16 kHz) is HTTP 400.

## Platform Configuration

### Ascend NPU

See [Cohere Transcribe 2 Nano on Ascend NPU](../other_platforms/installation_npu.md#cohere-transcribe-2-nano) for the installation note. After following the [Ascend NPU installation guide](../other_platforms/installation_npu.md), start the server with the shared example:

```bash
sgl-omni serve --config examples/configs/cohere_asr_v2_npu.yaml --port 8000
```

Pass `--model-path` for a local checkpoint. The example selects the `ascend` attention backend and BF16, and sets the NPU defaults that this checkpoint needs:

- The decoder decodes eagerly (`disable_decode_cuda_graph: true`), because the Ascend attention backend has no cross-attention path for a captured decode graph. The prefill graph (one six-token bucket for the decoder prompt) and the per-shape encoder graphs stay on.
- The stage serializes requests on NPU (`max_running_requests: 1`) and disables mixed prefill/decode (`mixed_prefill_decode: false`). The engine builder also enforces these on NPU as a safety guard and logs a warning if a different value is configured. Once the SGLang fixes for encoder-decoder paged KV allocation and the NPU varlen extend KV range are available, change the example back to `max_running_requests=64` and `mixed_prefill_decode=True` and remove the guard. The prompt, log-mel frontend and encoder keep their CPU and NPU split from the CUDA path.

On one Ascend 910, `tests/data/query_to_cars.wav` and `Voxt/testdata/speech/sample-zh-en.wav` plus the two clips that `tests/data/npu_asr/cases.json` pins by URL transcribe as expected: CER 0 on the Chinese clip and on `query_to_cars`, and CER 0.036 on the English clip, all against the reference transcripts the case file ships. Sequential requests took 0.154 s, 0.273 s, 0.607 s and 0.444 s for 4.62 s, 4.204 s, 15.051 s and 10.5 s of audio (RTFx 30.1, 15.4, 24.8 and 23.7); four concurrent clients shared the serialized decoder at 2.82 requests/s and got the same transcripts. The server was ready in 37.7 s.

Batched decoding stays disabled on NPU until the SGLang fixes for encoder-decoder paged KV allocation and the NPU varlen extend KV range are available. With both fixes, change the example to `max_running_requests=64` and `mixed_prefill_decode=True` (and remove the safety guard); over the four clips above, that configuration reached 2.72, 4.19, 3.69, 2.74 and 2.41 requests/s at concurrency 1, 8, 16, 32 and 64 with the upstream unfused model kernels (no decode graph and no batched cross-attention kernel).

## Benchmarking

The shared ASR benchmark sweeps concurrency on SeedTTS reference audio. With the server from [Server Configuration](#server-configuration) running:

```bash
# Download the test set once:
python -m benchmarks.dataset.prepare --dataset seedtts

# Sweep SeedTTS EN (1088 clips), 3 repeats per concurrency:
python -m benchmarks run asr/seedtts-en \
  --base-url http://127.0.0.1:8000 \
  --model CohereLabs/cohere-transcribe-2.0-nano \
  --revision 27f4c1adee83b5b29b7c4b375f6b976324bda308 \
  --model-revision 5c711e69110b7a9759876fe2e1ad4d831ab7bdc8 \
  --concurrency 1,8,16,32,64 \
  --repeats 3 --cache warm \
  --monitor-utilization --fingerprint
```

Run `asr/seedtts-zh` the same way for the Chinese set. The [ASR benchmark runbook](../developer_reference/asr_bench.md) has the full flag set.

## Benchmark Results

Measured on 2026-12-11 on one H100 80 GB HBM3 with the default launch above (BF16, `max_running_requests=64`, encoder, prefill and decode CUDA graphs on), SGLang 1.0.0 and torch 2.14.1+cu130. Each level ran one untimed warm pass over the measured clips and then 3 measured repeats; each row is their mean. Every request completed at every level, with none failed or rejected. RTFx is successful input-audio seconds divided by wall-clock seconds (higher is better).

SeedTTS EN (1088 clips). Corpus WER was 1.33% at every level:

| Concurrency | Throughput (req/s) | Mean latency (ms) | p95 latency (ms) | p99 latency (ms) | RTFx | Mean GPU utilization |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 44.0 | 23 | 28 | 35 | 208 | 55% |
| 8 | 186.6 | 43 | 61 | 80 | 884 | 64% |
| 16 | 260.1 | 61 | 87 | 104 | 1232 | 67% |
| 32 | 362.2 | 88 | 122 | 148 | 1716 | 71% |
| 64 | 470.9 | 133 | 192 | 226 | 2230 | 69% |

SeedTTS ZH (2020 clips). Corpus CER was 5.61% to 5.62% at every level:

| Concurrency | Throughput (req/s) | Mean latency (ms) | p95 latency (ms) | p99 latency (ms) | RTFx | Mean GPU utilization |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 38.1 | 26 | 33 | 40 | 178 | 57% |
| 8 | 178.8 | 45 | 60 | 70 | 837 | 67% |
| 16 | 246.7 | 65 | 88 | 104 | 1155 | 68% |
| 32 | 341.2 | 93 | 127 | 147 | 1597 | 73% |
| 64 | 440.1 | 144 | 198 | 226 | 2061 | 72% |

Throughput across the 3 repeats stays within about 5% of the mean at every level, and it is still rising at concurrency 64. Most of the Chinese errors are homophones, and about 58 clips write numbers as digits (`1.5`) where the reference spells them out.

The warm pass sends the same audio as the timed repeats, but the numbers do not depend on a cache keyed on audio content: a fresh server warmed only on SeedTTS ZH served SeedTTS EN without a warm pass at 352.7 req/s at concurrency 32 and 454.6 req/s at 64, within 3% to 4% of the table. A fresh server with no warmup at all reached 259 req/s at concurrency 32 on its first pass, because the encoder captures each CUDA graph shape on first use.

## Known Limitations

These apply to the `sgl-omni` server on CUDA GPUs, Intel XPUs and Ascend NPUs. The [MLX server](#apple-silicon) for Apple silicon serves clean transcripts, live audio and longer stream requests, but no `verbose_json`, word timestamps or translations either.
- Only verbatim transcripts are served. The checkpoint's clean transcript mode, word timestamps and forced alignment are not exposed, so `srt` and `vtt` are HTTP 400.
- `/v1/audio/translations` is HTTP 400.
- Live audio through `/v1/realtime` is not supported.
- A stream request accepts up to 30 seconds of audio.
