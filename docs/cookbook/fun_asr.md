# Fun-ASR-Nano

[Fun-ASR-Nano](https://arxiv.org/abs/2509.12508) is a multilingual audio
transcription model served
through the OpenAI-compatible `/v1/audio/transcriptions` endpoint. It accepts
one uploaded audio file per request and returns text.

Fun-ASR does not support `/v1/audio/translations`; that endpoint returns HTTP 400. Use `/v1/audio/transcriptions`.

## Prerequisites

Install `sglang-omni` by following [Installation](../get_started/installation.md),
then download the model:

```bash
# Use the -hf variant
hf download FunAudioLLM/Fun-ASR-Nano-2512-hf
```

## Apple Silicon

Fun-ASR runs on Apple Silicon through a Torch/MPS compatibility path or the native MLX runtime. Both load the official `FunAudioLLM/Fun-ASR-Nano-2512-hf` checkpoint with unquantized BF16 weights; no converted artifact is needed.

### Torch/MPS

Install with the [Apple Silicon installer](../other_platforms/installation_apple_silicon.md) and follow its environment-activation and `DYLD_LIBRARY_PATH` steps; TorchCodec needs Homebrew's keg-only FFmpeg libraries on the path before the server starts.

Inference runs one request at a time and additional requests queue. Use `temperature=0` and upload audio segments no longer than 30 seconds. JSON and SSE transcription are supported; quantized checkpoints are not.

```bash
sgl-omni serve \
  --model-path FunAudioLLM/Fun-ASR-Nano-2512-hf --port 8000
```

### Native MLX runtime

`funasr_server` from the native MLX runtime (`sglang_omni_mlx/native`) serves the same `/v1/audio/transcriptions` API as one C++ process without PyTorch or Python. It decodes greedily, cuts audio longer than 30 seconds into windows at quiet points and joins their text, and leaves the checkpoint's `/sil` pause marker out of the transcript.

```bash
sglang_omni_mlx/native/scripts/build_runtime.sh ~/omni-runtime

hf download FunAudioLLM/Fun-ASR-Nano-2512-hf config.json model.safetensors \
  processor_config.json tokenizer.json \
  --revision 7ef6cafdc445b5beff0b730cbeb51952c793ca6e --local-dir fun-asr-nano

~/omni-runtime/bin/funasr_server --model-path fun-asr-nano \
  --model-name FunAudioLLM/Fun-ASR-Nano-2512-hf --port 8000
```

Requests take `language`, `prompt` as comma-separated hotwords, `max_new_tokens` as one budget for the whole request, `repetition_penalty`, `stream` and `include_generation_metadata`. There is no realtime API.

## Server Configuration

The default profile runs a single ASR stage on one accelerator.

```bash
sgl-omni serve \
  --model-path FunAudioLLM/Fun-ASR-Nano-2512-hf \
  --port 8000
```

### Encoder Compilation on SM120

On SM120 GPUs such as the RTX 5080 and RTX 5090 the audio encoder layers run through `torch.compile` inside the encoder CUDA graphs, with or without the DFlash draft. The server compiles and captures the batch and length buckets before the first request, as far as the free memory allows. Each capture starts only with at least 3 GB free, and a bucket without a graph runs eager. With less than 3 GB free after the engine loads, the server skips the compile and the whole encoder runs eager. The compile adds about 2 minutes to the first start on an RTX 5080, and about 7 s to later starts, which reuse the disk cache. Other GPUs capture uncompiled graphs with the first requests.

With less than 14 GB free at launch, the server also makes the KV pool smaller to leave room for the graphs: `max_running_requests` requests at the full context length. A smaller pool keeps fewer cached prefixes, which can reduce prefix reuse. The pool stays small even if the server then skips the compile. Set `--asr.engine.max_total_tokens` or `--asr.engine.kv_cache_bytes` to size it yourself.

With compiled encoder graphs in use, the encoder does not wait to fill a batch. In all other cases it waits up to 10 ms. `--asr.factory.pre_lm_max_batch_wait_ms` sets the wait yourself. To go back to the uncompiled encoder and its 10 ms wait:

```bash
sgl-omni serve \
  --model-path FunAudioLLM/Fun-ASR-Nano-2512-hf \
  --asr.factory.enable_encoder_torch_compile false \
  --port 8000
```

### Ascend NPU

Prepare the runtime using the [NPU installation guide](../get_started/installation_npu.md). The NPU example uses a pipeline configuration to collect the recommended NPU settings in one reusable launch command.

```bash
# Recommended: use the model path from the config file
sgl-omni serve \
  --config examples/configs/fun_asr_npu.yaml \
  --port 8000

# Optional: override the config model_path with a local checkpoint
sgl-omni serve \
  --config examples/configs/fun_asr_npu.yaml \
  --model-path /path/to/Fun-ASR-Nano-2512-hf \
  --port 8000
```

The stage's `gpu` value selects a logical device among the visible NPUs; for example, add `--asr.gpu 1` to select the second visible NPU.

### Intel CPU

Follow the [Intel CPU installation guide](../other_platforms/installation_cpu.md). Audio preprocessing, the audio encoder and the Qwen3 decoder all run on CPU: SGLang selects `intel_amx` attention and falls back to `torch_native` when AMX is unavailable, the encoder runs eager, decode is synchronous, and no DFlash draft is loaded. To force `torch_native`, add `--asr.engine.attention_backend torch_native`.

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path FunAudioLLM/Fun-ASR-Nano-2512-hf \
  --port 8000
```

On builds without the [CPU binding fix](https://github.com/sgl-project/sglang-omni/pull/4733), the audio encoder can time out if it is pinned to one core. If that happens, use `taskset -apc <allowed-cpu-list> <asr-worker-pid>` to widen the running ASR worker’s affinity before retrying. Choose multiple CPUs within your host or container’s allocation. The validation below used a widened CPU affinity mask.

By default the KV pool is capped at `max_running_requests` requests at the full context length plus two pages of SGLang admission headroom each, 64 × 288 = 18,432 tokens or about 2 GiB, rather than sized from host RAM. SGLang allocates less on a host without that much free memory, which leaves fewer full-context slots. Set `--asr.engine.max_total_tokens` or `--asr.engine.kv_cache_bytes` to size it yourself. English and Chinese transcription, hotwords, all three response formats and SSE streaming were validated on an AMX-capable Intel Xeon CPU with `intel_amx` and with `torch_native` forced; a CPU without AMX and Japanese are not yet validated.

### Experimental Prefill and Decode

Select the CUDA PD profile to run audio encoding and Prefill on visible GPU 0 and Decode on GPU 1.

```bash
sgl-omni serve --config examples/configs/fun_asr_nano_pd.yaml
```

Both stages use the same checkpoint, TP=1, one token per KV page, and disabled RadixCache and speculative decoding. The handoff transfers prompt KV, the first sampled token, and the transcription state used by the existing JSON and streaming output paths.

## Transcribe Audio

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=FunAudioLLM/Fun-ASR-Nano-2512-hf \
  -F file=@tests/data/query_to_cars.wav \
  -F language=en \
  -F response_format=json
```

```python
import requests

with open("tests/data/query_to_cars.wav", "rb") as f:
    resp = requests.post(
        "http://localhost:8000/v1/audio/transcriptions",
        data={
            "model": "FunAudioLLM/Fun-ASR-Nano-2512-hf",
            "language": "en",
            "response_format": "json",
        },
        files={"file": ("query_to_cars.wav", f, "audio/wav")},
        timeout=300,
    )

resp.raise_for_status()
print(resp.json()["text"])
```

## Stream Transcription

Set the multipart `stream` field to `true` and keep `response_format` as
`json` or `text` to receive Server-Sent Events (SSE):

```bash
curl -N -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=FunAudioLLM/Fun-ASR-Nano-2512-hf \
  -F file=@tests/data/query_to_cars.wav \
  -F language=en \
  -F response_format=json \
  -F stream=true
```

The response contains zero or more `transcript.text.delta` events, followed
by one `transcript.text.done` event with the complete post-processed
transcript, then `data: [DONE]`. Streaming primarily reduces time to first
text; it does not change the final transcript.

## Request Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `file` | file | required | Audio file uploaded as multipart form data |
| `model` | string | server default | Model identifier |
| `language` | string | unset | Language hint. `en`/`english`/`英文` transcribe to English; `zh`/`cn`/`chinese`/`中文` (or unset) transcribes to Chinese; other values pass through as the target language |
| `response_format` | string | `json` | `json`, `verbose_json`, or `text` |
| `stream` | boolean | `false` | Emit SSE text deltas. Streaming accepts only `json` or `text` response formats |
| `temperature` | float | `0.0` | Sampling temperature; `0.0` (greedy) is the correct decoding mode for Fun-ASR-Nano and the default. A negative value returns HTTP 422 |
| `max_new_tokens` | integer | duration-based | Generation budget scaled to the audio duration. Explicit values must be between 1 and 200 |

## Speculative Decoding

On one CUDA GPU, Fun-ASR-Nano serves with its DFlash draft, [`wilsonzheng0327/Fun-ASR-Nano-dflash`](https://huggingface.co/wilsonzheng0327/Fun-ASR-Nano-dflash), by default, at the revision `sglang_omni/speculative/draft_registry.py` pins. This holds when the model path that launches, from `--model-path` or a config file, is `FunAudioLLM/Fun-ASR-Nano-2512-hf`, with or without an `@<revision>` pin, or a Hugging Face cache snapshot of it. Apple Silicon, Ascend NPUs and other platforms serve without the draft, and so do a stage with `tp_size` above 1 and a copy outside the Hugging Face cache. The [two-replica H100 MPS profile](../basic_usage/mps_dp.md) turns it off, since it was validated without it. To serve without the draft, add `--asr.engine.disable_speculative_decoding true`:

```bash
sgl-omni serve \
  --model-path FunAudioLLM/Fun-ASR-Nano-2512-hf \
  --asr.engine.disable_speculative_decoding true \
  --port 8000
```

- **Accuracy.** The decoder verifies every proposed token. On SeedTTS, corpus WER is 1.86% in both modes for EN, and 1.44% without the draft against 1.42% with it for ZH.
- **Sampling.** `temperature` and `repetition_penalty` work. Verify applies the penalty exactly to every token it checks, so realtime transcription, which sets it once a session carries a transcript prefix, also serves with the draft.
- **Latency.** Fun-ASR holds a ready prefill until 16 requests are ready or 24 ms have passed. With the draft it stops holding while decode runs, since each decode round is a whole verify round; `--asr.factory.prefill_coalesce_after_builds_during_decode true` keeps the hold. Streamed first text p95 on one H200 is within 2 ms of no draft at concurrency 1, 35–39% lower at 4, and 4–7% higher at 16 on SeedTTS EN and ZH.
- **Compilation.** The draft turns off Torch compile for the decoder only. The audio encoder still compiles on SM120, see [Encoder Compilation on SM120](#encoder-compilation-on-sm120). On SGLang 0.5.23 the compiled decoder makes the draft half as fast as no draft at concurrency 1. Without a draft the decoder compile stays on, since it speeds up concurrency 1 by about 17%. A server with the draft therefore starts in about 30 s, against about 3 minutes without it.
- **Cost.** The draft's KV takes about 15% of the pool, and async decode is off.
- **Acceptance.** Send the form field `return_spec_tokens_details=true` to get `sglext.spec_tokens_details` (`spec_accept_length`, `spec_accept_rate`, the draft counts and the per-verify histogram) on `json` and `verbose_json` responses and on the streamed `transcript.text.done` event. Audio long enough to be transcribed in chunks returns none.

The 70-layer audio encoder takes a large share of each request, so the gain is well below the draft's accept length of about 5.3 tokens per verify. Speedup over the same config without the draft, on one H200 with SGLang 0.5.23, two fresh servers per side in A B B A order, and 600 SeedTTS clips per language with the prefix cache off:

| Concurrency | SeedTTS EN | SeedTTS ZH |
|---:|---:|---:|
| 1 | 1.34x | 1.28x |
| 4 | 1.61x | 1.42x |
| 8 | 1.29x | 1.20x |
| 16 | 1.08x | 1.06x |
| 32 | 1.13x | 1.10x |
| 64 | 1.11x | 1.07x |

SeedTTS clips average 4.7 s. SeedTTS EN at concurrency 1 goes from 32.4 to 43.2 samples per second, and p95 latency is 2 to 39% lower at every concurrency in both languages.

## Benchmarking

SeedTTS EN/ZH concurrency/WER benchmarking for Fun-ASR-Nano runs through
`python -m benchmarks run asr/seedtts-en` (or `asr/seedtts-zh`). Pass the
Fun-ASR-Nano model name with `--model`.

```bash
# Download the test set once:
python -m benchmarks.dataset.prepare --dataset seedtts

# Launch Fun-ASR-Nano:
sgl-omni serve --model-path FunAudioLLM/Fun-ASR-Nano-2512-hf --port 8000

# Sweep the full SeedTTS EN set (1088 clips) at 1..64 concurrency, 3 repeats:
python -m benchmarks run asr/seedtts-en \
  --model FunAudioLLM/Fun-ASR-Nano-2512-hf --base-url http://127.0.0.1:8000 \
  --concurrency 1,2,4,8,16,32,64 --repeats 3

# Quick smoke on a 20-sample subset:
python -m benchmarks run asr/seedtts-en \
  --model FunAudioLLM/Fun-ASR-Nano-2512-hf --base-url http://127.0.0.1:8000 \
  --max-samples 20 --concurrency 2 --repeats 1

# Measure text TTFT and inter-chunk latency through the SSE endpoint:
python -m benchmarks run asr/seedtts-en \
  --model FunAudioLLM/Fun-ASR-Nano-2512-hf --base-url http://127.0.0.1:8000 \
  --max-samples 20 --concurrency 2 --repeats 1 --stream
```

## Benchmark Results

Measured on a single H100 80 GB (bf16, DP=1) against the full SeedTTS sets,
with the pre-coalescing stage defaults (`max_running_requests=32`,
`request_build_max_pending=16`, prefill coalescing off). Each row is the mean
of 3 runs with one discarded warmup pass per level. RTF is processing time
divided by audio duration (lower is better). RTFx is successful input-audio
seconds divided by wall-clock seconds (higher is better).

SeedTTS EN (1088 clips, mean clip length 4.69 s). Corpus WER was 0.0171 at
every level through concurrency 32:

| Concurrency | Throughput (samples/s) | Mean latency (s) | p95 latency (s) | RTF mean | RTFx |
|---:|---:|---:|---:|---:|---:|
| 1 | 26.44 | 0.038 | 0.047 | 0.0082 | 124 |
| 2 | 42.55 | 0.047 | 0.058 | 0.0102 | 200 |
| 4 | 62.35 | 0.064 | 0.088 | 0.0139 | 293 |
| 8 | 90.24 | 0.088 | 0.121 | 0.0192 | 423 |
| 16 | 127.46 | 0.125 | 0.167 | 0.0270 | 598 |
| 32 | 127.44 | 0.249 | 0.334 | 0.0539 | 598 |
| 64 | 137.98 | 0.453 | 0.542 | 0.0988 | 647 |

SeedTTS ZH (2020 clips, mean clip length 4.68 s). Corpus WER, effectively
character level after normalization, was 0.0135 at every level through
concurrency 32:

| Concurrency | Throughput (samples/s) | Mean latency (s) | p95 latency (s) | RTF mean | RTFx |
|---:|---:|---:|---:|---:|---:|
| 1 | 26.96 | 0.037 | 0.048 | 0.0080 | 126 |
| 2 | 45.97 | 0.043 | 0.056 | 0.0094 | 215 |
| 4 | 58.28 | 0.069 | 0.093 | 0.0148 | 273 |
| 8 | 79.76 | 0.100 | 0.138 | 0.0216 | 373 |
| 16 | 138.23 | 0.116 | 0.160 | 0.0249 | 647 |
| 32 | 167.42 | 0.190 | 0.264 | 0.0410 | 784 |
| 64 | 165.75 | 0.381 | 0.475 | 0.0825 | 776 |

A single worker sheds requests with HTTP 503 by design once the
request-build backlog is full; the current default admits at most 32 pending
builds per worker. Under the pre-coalescing defaults above (16 pending
builds) that cost roughly 2 to 5 percent of requests at concurrency 64.
Qwen3-ASR shows the same shedding behavior at this level. For higher client
concurrency, serve behind the DP=2 managed router, matching the ASR CI
topology.

## Known Limitations

- The endpoint accepts one uploaded file per request.
- Each uploaded audio segment must be 30 seconds or shorter, matching the
  official Fun-ASR VAD segment limit. Split longer recordings before upload.
- `prompt` carries context biasing: a comma-separated list of terms likely to
  appear in the audio (names, jargon). Each term becomes a hotword in the
  model's prompt. Biasing raises the model's preference for the supplied
  terms; it does not force them, and an irrelevant list can hurt accuracy.
- `itn` and explicit `hotwords` remain available to in-process callers of the
  request builder; explicit `hotwords` take precedence over `prompt`.
- Audio is resampled to 16 kHz before transcription.
- bf16 is strongly recommended; fp16 can overflow to NaN in the adaptor path.
