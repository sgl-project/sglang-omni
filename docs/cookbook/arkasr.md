# ARK-ASR-3B

[ARK-ASR-3B](https://huggingface.co/AutoArk-AI/ARK-ASR-3B) (AutoArk-AI, Apache-2.0)
is a multilingual open ASR model served through the OpenAI-compatible
`/v1/audio/transcriptions` endpoint. It accepts one uploaded audio file per
request and returns text. Shared request fields, SSE streaming, and the Python
client are covered in [ASR Model Usage](../basic_usage/asr.md). This page keeps
the ARK-ASR launch recipe, its request behavior, its tuning options, and its
limits.

Architecturally it is a Whisper-style audio tower (RoPE self-attention) plus an
MLP frame-merge adapter feeding a dense Qwen2 LM, so it runs on the same
single-stage batched ASR pipeline as Qwen3-ASR and reuses SGLang's native Qwen2
decoder.

## Prerequisites

Install `sglang-omni` by following [Installation](../get_started/installation.md), then download the model:

```bash
hf download AutoArk-AI/ARK-ASR-3B
```

The checkpoint's tokenizer and config are loaded with `trust_remote_code=True`
(the served `ServerArgs` also sets it), so the first launch will prompt to
execute the checkpoint's bundled code.

## Server Configuration

ARK-ASR runs a single ASR stage on one GPU, in `bfloat16` by default. On CUDA with TP=1, serving `AutoArk-AI/ARK-ASR-3B`, a pinned `AutoArk-AI/ARK-ASR-3B@<revision>` specification, or its Hugging Face cache snapshot enables synchronous DFlash with the registry-pinned draft. Other devices, TP sizes and unregistered checkpoints keep plain decoding unless a draft is explicitly configured.

```bash
sgl-omni serve \
  --model-path AutoArk-AI/ARK-ASR-3B \
  --port 8000
```

Wait in another terminal until `/health` returns HTTP 200; it returns HTTP 503
while the server is starting:

```bash
curl -fS http://localhost:8000/health
```

The default launch needs no further flags. Request concurrency, memory
headroom, the decoding modes, and the audio encoder options are covered under
[Tuning](#tuning).

### Apple Silicon

On macOS arm64, ARK-ASR-3B runs through the existing Torch/MPS compatibility
path without a converted checkpoint or model-specific code changes:

```bash
export DYLD_LIBRARY_PATH="$(brew --prefix ffmpeg@7)/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
sgl-omni serve \
  --model-path AutoArk-AI/ARK-ASR-3B \
  --model-name AutoArk-AI/ARK-ASR-3B \
  --asr.engine.max_running_requests 1 \
  --port 8000
```

This path was validated on a MacBook Air with an M4 and 16 GB of unified
memory using the official checkpoint and `tests/data/query_to_cars.wav`. The
server returned the expected transcript through `/v1/audio/transcriptions`.

### Intel CPU

Install `sglang-omni` with the [Intel CPU installation guide](../other_platforms/installation_cpu.md), then serve with the CPU engine:

```bash
SGLANG_USE_CPU_ENGINE=1 sgl-omni serve \
  --model-path AutoArk-AI/ARK-ASR-3B \
  --port 8000
```

On CPU the engine runs eager with no decode, prefill, or encoder graphs, serves no DFlash draft, keeps async decode, and uses the `intel_amx` attention backend. The ASR stage defaults to 64 running requests, and the engine caps the KV pool at one full 1,764-token context for each: 112,896 tokens, or 3.9 GiB of host RAM, where the uncapped pool was sized from free host RAM and took 404 GiB and 456 GiB in two launches on a 1 TB host. `--asr.engine.max_running_requests` resizes the pool with it, and `--asr.engine.max_total_tokens` or `--asr.engine.kv_cache_bytes` replaces the cap.

This has been validated on two Intel Xeon 6980P (256 physical cores, 512 logical CPUs, AMX BF16/INT8/tile, 1 TB RAM) with Ubuntu 25.04, kernel 6.17, PyTorch 2.14.0+cpu and SGLang 1.0.0, running the model in BF16. Transcripts of 31 test clips and of FLAC, MP3, OGG, M4A and 48 kHz stereo MP3 uploads are byte-identical to an Intel XPU server, and JSON, text, verbose JSON and streamed responses work unchanged.

The engine used only 64 physical cores of NUMA node 1 (`SGLANG_CPU_OMP_THREADS_BIND=128-191`), so these numbers describe that slice and not the whole machine:

| Measure | Main | With the cap |
|---|---:|---:|
| Ready time | 102 s | 26-39 s |
| Process memory | 464.9 GiB | 12.4 GiB |
| Latency, 4 s clip | 1.48 s | 1.43-1.51 s |
| Latency, 29 s clip | 3.77 s | 3.84-4.43 s |
| Decode speed | 28.0 tok/s | 28.3 tok/s |
| Two concurrent requests | 15-19.5 s | 15-19 s |

Each run used a fresh server on a host checked to be quiet, with an external thread-widening workaround that [#4733](https://github.com/sgl-project/sglang-omni/pull/4733) has since replaced, and counted ready time from launch to the first HTTP 200 from `/health`, Python imports included. A streaming client sent one cold request and then clips of 3.9, 4.2, 7.7, 19.1 and 29.3 s three times each, calling `/flush_cache` before every request, and counted decoded tokens with the checkpoint tokenizer. It then sent two concurrent pairs twice each. Runs with async decode on and off were interleaved against an unmodified main, and transcripts were identical across repeats and runs.

The cap removes 97% of the process memory and leaves single-request latency where it was. With two rounds per configuration, small differences are not conclusive. The table measures one request at a time: throughput under high concurrency has not been validated, and two overlapping requests are already far slower than two sequential ones, on main as with the cap, so send requests one at a time.

The table predates #4733, which keeps stage threads from collapsing onto one core, so a launch needs no workaround now. One launch on a base that includes it, with the same binding and no workaround, held the same 12.4 GiB and returned identical transcripts, but was slower: a 4 s clip took 7.0 s and a 29 s clip 25.3 s, decoding about 3.3 tokens/s. The cap does not change decode speed, so that difference comes from the base and not from the cap.

### Ascend NPU

ARK-ASR-3B runs on Ascend 910 with the provided NPU configuration:

```bash
sgl-omni serve \
  --model-path AutoArk-AI/ARK-ASR-3B \
  --config examples/configs/arkasr_npu.yaml \
  --port 8000
```

See the [NPU installation guide](../other_platforms/installation_npu.md) for environment setup.

## Transcribe Audio

Upload a complete audio file:

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=AutoArk-AI/ARK-ASR-3B \
  -F file=@tests/data/query_to_cars.wav \
  -F language=en \
  -F response_format=json
```

The `json` response carries the transcript in `text`;
[Response Formats](#response-formats) shows each shape. The Python client in
[ASR Model Usage](../basic_usage/asr.md#use-python) works as written after one
substitution: replace the `model` value `Qwen/Qwen3-ASR-1.7B` with
`AutoArk-AI/ARK-ASR-3B`.

### Stream Transcription

Set the multipart `stream` field to `true` and keep `response_format` as
`json` or `text` to receive Server-Sent Events (SSE). The curl command and
event sequence in [ASR Model Usage](../basic_usage/asr.md#stream-transcription)
and the Python delta consumer in
[Consume the Delta Stream](../basic_usage/asr.md#consume-the-delta-stream) work
with the same `model` substitution. Streaming primarily reduces time to first
text; it does not change the final transcript.

Treat `transcript.text.done` as the authoritative transcript: it is the same
post-processed string as the non-stream `text` field. Incremental
`transcript.text.delta` events are a live preview. Concatenating them may
differ from `done` by leading or trailing whitespace (the final adapter
`.strip()`s the full decode). Persist `done.text`, not `"".join(deltas)`.

## Request Parameters

The table lists only ARK-ASR-specific behavior. For the shared fields `file`,
`model`, and `stream`, see
[ASR Model Usage](../basic_usage/asr.md#request-parameters).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `language` | string | `en` | Language hint recorded on the request. The transcription instruction is a fixed English prompt (`Please transcribe this audio.`); ARK-ASR auto-detects the spoken language, so this field does not switch prompt templates. |
| `response_format` | string | `json` | `json`, `verbose_json`, or `text` |
| `temperature` | float | `0` (greedy) | Sampling temperature. When unset or `0`, SGLang's sampling normalization selects greedy decoding (`top_k=1`); no non-zero temperature is substituted. A negative value returns HTTP 422. |
| `max_new_tokens` | integer | `256` | Output-token limit for the request; must be at least `1`. |
| `prompt` | string | unset | Accepted for OpenAI compatibility and ignored; the transcription instruction is fixed. |

### Response Formats

The three `response_format` values return different shapes:

- **`text`** — the raw transcript as `text/plain`.
- **`json`** — `{"text": "...", "usage": {"type": "duration", "seconds": <int>}}`.
- **`verbose_json`** — the OpenAI verbose shape, built by the default transcription
  adapter (whole transcript as a single segment):

  ```json
  {
    "task": "transcribe",
    "language": "en",
    "duration": 12.34,
    "text": "...",
    "segments": [{"id": 0, "start": 0.0, "end": 12.34, "text": "..."}],
    "usage": {"type": "duration", "seconds": 13}
  }
  ```

`language` and `usage` are omitted when unknown (`exclude_none`). If the uploaded
audio's duration cannot be probed, `duration` and the segment end time are `0.0`.

## Audio Handling

- Audio is resampled to **16 kHz** before feature extraction.
- Features use a 128-bin log-mel front end (stock `WhisperFeatureExtractor`).
- The feature extractor truncates at the **30-second Whisper boundary**
  (`n_samples = 480000`); audio longer than 30 s is truncated to its first 30 s.
  Mel padding is `"longest"`, so short clips do not pay the full 30 s of FFT.
- The audio-token count fed to the LM is `(mel_frames + 1) // 2 // merge_factor`
  with `merge_factor = 4` (conv2 stride-2 down-sampling, then a 4-frame merge).

## dtype

- Default serving dtype is **`bfloat16`**. This is the validated path: the native
  audio-encoder reimplementation was checked for parity against the reference
  `transformers` implementation on identical mel inputs.
- A `float16` path is also exposed. The encoder layers clamp the post-residual
  activations under fp16 (matching the reference `modeling_audio.py`) so large
  activations stay finite; this clamp is a no-op under `bfloat16`.

## Marker-Token Suppression

The stock checkpoint ships no `bad_words_ids`, so plain `skip_special_tokens=True`
decoding can leak non-special added markers (e.g. `<tool_call>`, `<|audio|>`) on
adversarial / OOD audio. The request builder defensively suppresses every reserved
marker (all special + `<...>`-added ids except EOS) at sampling via `logit_bias`
and strips them on decode. This is a verified no-op on clean speech.

## Tuning

The sections below cover request concurrency and memory headroom, the
decoding modes, and the audio encoder.

### Concurrency and Memory

Request concurrency and audio-encoder batching are controlled separately:

- `max_running_requests` defaults to `64` and limits requests admitted by the ASR scheduler. With a cap of 32, a full cap admitted queued requests one or two per prefill: on one H200 the server without a draft served 141 SeedTTS English clips/s at 64 concurrent requests, against 263 with a cap of 64, and the two caps match from 1 to 32 requests.
- `encoder_max_batch_size` defaults to `8` and limits the number of uncached
  audio items processed by one encoder forward. Larger cache-miss batches are
  processed as sequential encoder microbatches, so request concurrency does
  not directly create an unbounded encoder batch.

The encoder activation memory is in addition to the model weights and KV
cache. For long clips or high concurrency, leave additional runtime headroom
by lowering SGLang's static memory fraction, for example:

```bash
sgl-omni serve \
  --model-path AutoArk-AI/ARK-ASR-3B \
  --mem-fraction-static 0.75 \
  --port 8000
```

`mem_fraction_static` controls the SGLang memory budget for model weights and
the KV-cache pool; it does not replace `encoder_max_batch_size`. The two
settings protect different parts of the serving path. ARK does not override
SGLang's default static memory fraction; use `0.75` when long clips or high
concurrency still need additional encoder headroom and the reduced KV-cache
capacity is acceptable.

### Speculative Decoding

The default decoder verifies tokens proposed by the 19-language DFlash draft [`wilsonzheng0327/ARK-ASR-3B-dflash`](https://huggingface.co/wilsonzheng0327/ARK-ASR-3B-dflash) on one CUDA GPU. Its revision is pinned in the draft registry. Use the stage's disable switch to serve without a draft:

```bash
sgl-omni serve \
  --model-path AutoArk-AI/ARK-ASR-3B \
  --asr.engine.disable_speculative_decoding true \
  --port 8000
```

On one Intel XPU card the draft is opt-in: serve it with the explicit form below. On Arc Pro B60 it is about twice as fast as plain decoding at one concurrent request and slower from 32. On that 24 GB card it takes 23% of the KV pool (173,139 tokens against 224,562) plus a 0.82 GB draft pool, more than the 13% measured on an H200 below. On XPU the draft decodes synchronously and verifies greedily, so a request with `temperature` above 0 and `max_new_tokens` above 1 returns HTTP 400 while the draft is on; a one-token request samples its token in the target prefill and is served. See [speculative decoding on XPU](../other_platforms/installation_xpu.md#speculative-decoding-dflash-and-dspark-drafts).

The explicit form is below; use the same draft flags when serving a local checkpoint outside the Hugging Face cache:

```bash
sgl-omni serve \
  --model-path AutoArk-AI/ARK-ASR-3B \
  --asr.engine.speculative_algorithm DFLASH \
  --asr.engine.speculative_draft_model_path wilsonzheng0327/ARK-ASR-3B-dflash \
  --port 8000
```

DFlash decodes synchronously by default. Without a draft, async decode overlaps host-side result processing with the next GPU decode forward for batches of at least two requests; disable it with `--asr.factory.enable_async_decode false` or tune the threshold with `--async-lookahead-min-batch-size`.

To overlap verification with host work, add `--asr.factory.enable_async_decode true`; this delays streamed first text. The draft turns torch.compile off for the stage: on SGLang 0.5.23 the compiled path makes each verify step several times slower, and a draft that accepted 6.8 tokens per round gained nothing at one request at a time. Results for the default are under [Prefill Coalescing](#prefill-coalescing), and the first-text comparison command is in [#4165](https://github.com/sgl-project/sglang-omni/pull/4165).

The draft reserves 13% of the KV pool. The draft checkpoint sets the default block size; `--asr.engine.speculative_num_draft_tokens` overrides it. The default context budget includes speculative KV reserve; an explicit `--context-length` must leave room for that reserve as well as the prompt and output.

### Prefill Coalescing

Without the draft, ARK-ASR holds newly built requests briefly so the scheduler can admit a larger prefill batch: two request-build workers, a 32 ms deadline and a threshold of 16 requests. Opt-in speculative overlap keeps these defaults. Synchronous DFlash instead uses four workers, starts each request's build when the request arrives, and does not hold prefills. These defaults are resolved after selecting the decoding mode; explicit `request_build_max_workers`, `prefill_coalesce_wait_ms` and `early_request_builds` settings take precedence, and an explicit `prefill_coalesce_wait_ms` brings the hold back under DFlash.

When coalescing is enabled, a partial prefill batch may wait while request builds, deferred admissions, or backlogged builds remain. Once that work drains, the batch is admitted immediately unless decode is active and the batch contains a request that hit the embedding cache before mel extraction. In that case, the batch can still wait for the request threshold or deadline. Requests without the pre-LM encoder service do not count as cache hits.

For the scheduling defaults introduced in [#4465](https://github.com/sgl-project/sglang-omni/pull/4465), the draft against no draft on two H100s run at the same time (SeedTTS, streamed, prefix cache off, EN c1–c16 and ZH c4–c16) gave 1.4–2.2x throughput, lower E2E p95 at every load, and first-text p95 at most 0.8 ms later. With the earlier 0.5 ms hold and builds started by the scheduler loop, the same runs put c8 first text 17–22 ms later.

For example, to use the 32 ms no-draft deadline with DFlash:

```bash
sgl-omni serve \
  --model-path AutoArk-AI/ARK-ASR-3B \
  --asr.factory.prefill_coalesce_requests 16 \
  --asr.factory.prefill_coalesce_wait_ms 32 \
  --port 8000
```

Set `--asr.factory.prefill_coalesce_requests 0` to disable coalescing. Set `--asr.factory.prefill_coalesce_after_builds_during_decode false` to also release cache-hit waves as soon as build work drains. Tune these values for the target request distribution and latency requirements.

### Pre-LM Audio Encoder

Audio encoding runs **before LM admission**, not inside the LM forward. The
audio encoder executes at request-build time on a dedicated worker thread and
CUDA stream, and a request is admitted only once its complete LM-ready
embedding is attached (`MultimodalDataItem.precomputed_embeddings`). Without
this, every admission stalls the running decode batch for the whole encoder
forward on the scheduler thread and the default stream.

Encoded embeddings are cached in a bounded CPU LRU keyed on the audio
fingerprint plus a namespace digest of the encoder pipeline (checkpoint path,
model config including `merge_factor`, mel front-end fields, dtype, attention
backend). Changing any of those re-keys the cache rather than serving a stale
embedding. Concurrent requests for identical audio are deduplicated
single-flight, so the clip is encoded once. Validated cache hits skip mel
feature extraction and audio encoding; audio loading, resampling, and content
fingerprinting still run before the lookup.

Request building submits encoder work without waiting for the GPU. The
scheduler holds the built LM request outside its waiting queue until that
request's encoder future completes, then performs normal admission on the
scheduler thread. A bounded encoder queue applies backpressure before mel
tensors can accumulate without limit.

| knob | default | meaning |
|---|---|---|
| `enable_pre_lm_encoder` | `true` | Off falls back to encoding inside the LM forward. |
| `pre_lm_cache_max_entries` | `4096` | Max cached embeddings. |
| `pre_lm_cache_size_bytes` | `2 GiB` | Byte budget; LRU evicts past it. |
| `pre_lm_max_batch_size` | `8` | Max queued requests drained into one `get_audio_feature` call. |
| `pre_lm_max_batch_wait_ms` | `0` | Batch-formation window. `0` is a greedy drain: items queued while the previous group encoded are taken instantly, so an idle-arrival request pays no batching latency. |
| `pre_lm_max_pending` | `32` | Max encoder items waiting behind the active batch. |

(how-this-relates-to-encoder-max-batch-size)=

**How `pre_lm_max_batch_size` relates to `encoder_max_batch_size`**

The two batch knobs act at different levels and both stay in force:

- `pre_lm_max_batch_size` decides **how many queued requests are handed to one
  `get_audio_feature` call**.
- `encoder_max_batch_size` decides **how that call is executed** — it pads and
  masks the group, then splits it into sequential microbatches to bound
  encoder activation memory.

Both default to `8`, so one drained group is exactly one encoder microbatch.
Raising `pre_lm_max_batch_size` above `encoder_max_batch_size` turns a group
into several bounded forwards; it never widens a single forward, so it does
not change peak encoder activation memory.

`request_build_max_workers` defaults to **4** for synchronous DFlash and **2** otherwise; `request_build_max_pending` defaults to **16**. These workers only perform CPU request construction; encoder concurrency and backpressure are owned by the separate pre-LM queue.

### Encoder CUDA Graph

The audio encoder CUDA Graph is enabled by default. At startup it captures
batch buckets derived from `encoder_max_batch_size` (powers of two, plus the
limit itself; the default of 8 yields `1/2/4/8`) and mel-frame buckets in
64-frame steps up to about 10 s (1024 frames). Longer clips, any uncaptured
bucket, and a failed capture or replay use the eager encoder; requests never
trigger capture.

The graphs are captured after SGLang's generation CUDA graphs and before the
pre-LM encoder service. To profile eager encoder execution:

```bash
sgl-omni serve --model-path AutoArk-AI/ARK-ASR-3B \
  --asr.factory.enable_encoder_cuda_graph false
```

Or in a pipeline config:

```yaml
stages:
  asr:
    factory:
      enable_encoder_cuda_graph: false
```

## Benchmarking

Use `python -m benchmarks run asr/seedtts-en` to sweep ASR concurrency on
SeedTTS reference audio through `/v1/audio/transcriptions`. Pass
`--model AutoArk-AI/ARK-ASR-3B`; the shared request and metric logic lives in
`benchmarks.tasks.asr`.

```bash
# Download the test set once:
python -m benchmarks.dataset.prepare --dataset seedtts

# Launch ARK-ASR:
sgl-omni serve --model-path AutoArk-AI/ARK-ASR-3B --port 8000

# Sweep the full SeedTTS EN set (1088 clips) at 1..64 concurrency, 3 repeats:
python -m benchmarks run asr/seedtts-en \
  --base-url http://127.0.0.1:8000 --model AutoArk-AI/ARK-ASR-3B \
  --concurrency 1,2,4,8,16,32,64 --repeats 3 --cache warm

# Quick smoke on a 20-sample subset:
python -m benchmarks run asr/seedtts-en \
  --base-url http://127.0.0.1:8000 --model AutoArk-AI/ARK-ASR-3B \
  --max-samples 20 --concurrency 2 --repeats 1

# Measure text TTFT and inter-chunk latency through the SSE endpoint:
python -m benchmarks run asr/seedtts-en \
  --base-url http://127.0.0.1:8000 --model AutoArk-AI/ARK-ASR-3B \
  --max-samples 20 --concurrency 2 --repeats 1 --stream
```

The command reports corpus WER, throughput, and latency per concurrency level.
Transcription accuracy tracks the official `transformers` checkpoint on the same
audio.

The report fields are described in
[ASR Model Usage](../basic_usage/asr.md#benchmarking), and the full flag set is
in the [ASR benchmark runbook](../developer_reference/asr_bench.md).

## Known Limitations

- The endpoint accepts one uploaded file per request.
- ARK-ASR supports transcription only; `/v1/audio/translations` returns
  HTTP 400. See [Audio Translations](../basic_usage/audio_translations.md#model-support).
- `prompt` is accepted by the HTTP endpoint for OpenAI compatibility, but
  ARK-ASR currently ignores it (the transcription instruction is fixed).
- Audio is resampled to 16 kHz and truncated at 30 s before transcription.
- The model produces no segment timestamps: `verbose_json` returns the whole
  transcript as one segment, and `srt` and `vtt` return HTTP 400.
