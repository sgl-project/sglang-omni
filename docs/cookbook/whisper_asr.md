# Whisper ASR

Whisper ASR checkpoints serve the OpenAI-compatible `/v1/audio/transcriptions`
endpoint, and multilingual checkpoints also translate source speech to English
through `/v1/audio/translations`. This path remains experimental in the current
SGLang-Omni tree; validate checkpoint-specific accuracy and operational behavior
before production deployment. Shared request formats, SSE streaming, and the
Python client are covered in [ASR Model Usage](../basic_usage/asr.md); this page
keeps Whisper's launch recipe, tuning knobs, and limits.

## Prerequisites

Install `sglang-omni` by following [Installation](../get_started/installation.md) or [Installation - Ascend NPU](../other_platforms/installation_npu.md), then download a Whisper checkpoint:

```bash
hf download openai/whisper-large-v3
```

Use a multilingual, non-turbo checkpoint when you need the translate task:
`*.en` checkpoints have no translate task, and `whisper-large-v3-turbo` was
distilled without it.

## Server Configuration

Each Whisper replica runs one ASR stage on a GPU or Ascend NPU.

```bash
sgl-omni serve \
  --model-path openai/whisper-large-v3 \
  --port 8000
```

When an automatic MPS profile applies, this command starts two replicas on one [NVIDIA H200](../basic_usage/mps_dp.md#default-replica-counts-on-an-h200) or six on one [NVIDIA B200](../basic_usage/mps_dp.md#default-replica-counts-on-a-b200). If the profile fails the launch's configuration or placement checks, the launch keeps the model's own configuration. Add `--mps off` to choose one replica explicitly.

On CUDA, the first startup can take several minutes while decode graphs are captured. Both standard and speculative serving disable `torch.compile` by default. To enable it, set `stages.asr.engine.enable_torch_compile: true` in the pipeline configuration.

Check readiness in another terminal:

```bash
curl -fS http://localhost:8000/health
```

Continue when this returns HTTP 200. For Intel XPU installation and launch, see
the [Whisper XPU recipe](../other_platforms/installation_xpu.md#whisper-asr-speech-to-text-single-xpu).

## Transcribe Audio

Send a first request to the running server:

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=openai/whisper-large-v3 \
  -F file=@tests/data/query_to_cars.wav \
  -F response_format=json
```

On a multilingual checkpoint, the request detects the source language. Pass a known language as a code, such as `-F language=en`, to skip detection.

See [ASR Model Usage](../basic_usage/asr.md) for the Python client and SSE events. Streaming accepts `json` and `text`. The transcript uses a single audio window, so `stream=true` is bounded by the 30-second mel window.

## Translate Audio

Multilingual, non-turbo Whisper checkpoints translate speech to English through `/v1/audio/translations`. Omit `language` to detect the source language.

```bash
curl -X POST http://localhost:8000/v1/audio/translations \
  -F model=openai/whisper-large-v3 \
  -F file=@tests/data/query_to_cars.wav \
  -F response_format=json
```

For this endpoint, `language` is an optional source-language hint and a
**SGLang-Omni extension**. OpenAI's official audio translations request schema
does not include `language`; the translation target is English in both APIs.
See the [audio translation support matrix](../basic_usage/audio_translations.md)
for response formats and other ASR models.

## Request Parameters

The table lists only Whisper-specific behavior. For the shared fields `file`, `model`, `response_format`, `temperature`, and `stream`, see [ASR Model Usage](../basic_usage/asr.md#request-parameters).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `language` | string | unset | Source-language code such as `fr`. Omit for detection on multilingual checkpoints. On translations this is an SGLang-Omni extension |
| `prompt` | string | unset | Optional text used as Whisper prev-context conditioning. Only the last 223 prompt tokens are kept (224 prev-context tokens including `<\|startofprev\|>`); the prompt must not contain Whisper special tokens |
| `response_format` | string | `json` | Use `srt` or `vtt` for a single, non-streamed clip with model-derived timestamps. Streaming accepts `json` and `text` |
| `repetition_penalty` | float | `1.0` | Transcription only. Values above 1 penalize previously seen tokens. Accepts values greater than 0 and at most 2. |
| `beam_width` | int | `1` | Beam search width, 1 to 16. Above 1, supported on transcriptions only. See [Beam Search](#beam-search) for N-best output and limits |
| `beam_search_diversity_rate` | float | `0.0` | Ranking-only diversity bonus for beam search |
| `beam_search_diversity_mode` | string | `parent` | Use `parent` for the parent beam index or `rank` for the candidate rank within its parent. See [Beam Search](#beam-search). |
| `beam_search_length_penalty` | float | `1.0` | Beam search length penalty, from -10 to 10; `0` ranks hypotheses by their raw log-probability |
| `beam_search_early_stopping` | string | `false` | When beam search stops: `false`, `true` or `never` |
| `return_word_timestamps` | bool | `false` | Opt in to per-hypothesis word times for a single, non-streamed beam transcription with `json` or `verbose_json`. See [Word Timestamps for Each Hypothesis](#word-timestamps-for-each-hypothesis) |
| `return_no_speech_prob` | bool | `false` | Request the no-speech probability. See [No-Speech and Language Probabilities](#no-speech-and-language-probabilities) for response fields |
| `return_language_probability` | bool | `false` | Request the source-language probability and language name. See [No-Speech and Language Probabilities](#no-speech-and-language-probabilities) for response fields |

The serving route selects the internal `task` from the endpoint (`transcribe`
or `translate`); it is not a public form field. The route uses the ASR stage
default unless the pipeline is configured another way. For smoke tests, keep
the request minimal and use `response_format=json`.

Whisper returns HTTP 400 for a `keyterms` array, including `[]`, on both audio endpoints. Its optional `prompt` provides previous-text conditioning.

A multilingual transcription with no `language` detects it in one greedy decoder step before decoding the transcript. This works with greedy and beam search and with streamed transcription. A split upload with speech detects the language on the first chunk with speech and uses it for every chunk. English-only (`*.en`) checkpoints transcribe in English. In `verbose_json`, Whisper reports the source language by name, such as `french` for `fr`.

Whisper removes timestamp markers from buffered `text` responses on both endpoints. For split transcriptions, it applies the same cleanup to the joined text.

Both endpoints return HTTP 400 for streaming subtitles. Transcription also returns HTTP 400 for `srt` or `vtt` when the server splits a long upload. Use `verbose_json` for segment times based on those chunk boundaries.

Prompt, task prefix, and output share Whisper's 448-token decoder context, so
the prompt keeps fewer prev-context tokens when `max_new_tokens` is large;
`max_new_tokens` is likewise clamped to that context.

## Beam Search

Set `beam_width` above 1 to decode with beam search. The response keeps the best hypothesis in `text` and returns up to `beam_width` hypotheses in descending score order in `sglext.n_best`, a SGLang-Omni extension.

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=openai/whisper-large-v3 \
  -F file=@tests/data/query_to_cars.wav \
  -F beam_width=5 \
  -F response_format=json
```

This response excerpt shows one hypothesis.

```json
{
  "text": "...",
  "sglext": {
    "n_best": [
      {
        "text": "...",
        "cum_logprob": -0.14,
        "score": -0.07,
        "finish_reason": "stop",
        "token_ids": [286, 50257],
        "token_logprobs": [-0.12, -0.02]
      }
    ]
  }
}
```

`token_ids` lists generated decoder tokens after the prompt, including the final stop token when `finish_reason` is `stop`. `token_logprobs` gives the corresponding unrenormalized log-probabilities after any repetition penalty. Their sum is `cum_logprob` up to float32 rounding. With the default length penalty, `score` is `cum_logprob` divided by the number of generated tokens.

Selection and stopping follow Hugging Face `generate` with `num_beams`, `length_penalty=1.0` and `early_stopping=False`. Whisper applies its suppress, begin-suppress and timestamp rules before candidate selection. The diversity bonus affects ranking only. By default, `beam_search_diversity_rate` adds `rate * parent_beam_index` to each candidate's selection score, where `parent_beam_index` is the previous-step rank (from 0) of the beam the candidate extends, as in TensorRT-LLM's beam search. Set `beam_search_diversity_mode=rank` to use `rate * (rank_within_parent % beam_width)`, the rule #4331 first specified. Which mode transcribes better at a given rate depends on the model.

Greedy and beam requests share one server and one decode step, and beam requests take the async-decode lookahead as greedy requests do. A beam step selects its candidates on the device when it launches and commits them after it resolves, so a group runs one more step after the step that finishes it, and that step is discarded. A decode step whose batch also holds a timestamped greedy request runs without the lookahead, as it does without beams.

Shared beam cross-attention is disabled by default. Pass `--asr.factory.enable_shared_beam_cross_attention true` or set `enable_shared_beam_cross_attention: true` under `stages.asr.factory` in YAML to opt in. A grouped Triton kernel reads each beam group's encoder K/V once per decoder layer across its active beams. The kernel also handles greedy rows as single-member groups and runs within the existing decode CUDA Graphs when enabled.

The optimized path requires NVIDIA CUDA, Triton, FlashInfer cross-attention, and a compatible NHD MHA KV cache whose float16 or bfloat16 dtype matches the model. It uses head dimensions from 16 through 128, KV reads without translation or dequantization, and zero attention logit caps. Startup falls back to standard cross-attention when any eligibility check fails, including when speculative decoding, `enable_torch_compile=true`, or `SGLANG_ENABLE_METADATA_GLUE_GRAPH=1` is enabled. A decode batch without valid group descriptors falls back to eager FlashInfer.

Floating-point reduction order can change individual hypotheses. The reported FP16 `openai/whisper-large-v3` comparison on one NVIDIA RTX PRO 5000 72 GB matched the top transcript on all twelve 24–27 s clips at beam width 5, with one five-best list differing. At concurrency 32, greedy throughput was 2.1% lower on the 50-clip pool and 0.7% higher on the full SeedTTS EN set. See the [shared cross-attention results](https://github.com/sgl-project/sglang-omni/pull/5399).

`beam_search_length_penalty` and `beam_search_early_stopping` replace the two Hugging Face defaults above and behave like `generate`'s `length_penalty` and `early_stopping`. `score` becomes `cum_logprob` divided by the number of generated tokens raised to the length penalty, so `0` ranks by the raw log-probability. `false` stops once the best running beam, scored at its current length, cannot beat the worst finished hypothesis; `true` stops as soon as `beam_width` hypotheses are finished; `never` scores the running beam at `max_new_tokens` instead when the length penalty is positive. TensorRT-LLM's defaults, `length_penalty=0` and `early_stopping=1`, are `beam_search_length_penalty=0` and `beam_search_early_stopping=true` here.

Beam search applies `repetition_penalty` after log-softmax. It multiplies the log-probability of each token already in the beam's sequence, including tokens from the decoder prompt. Other tokens keep their scores. Greedy transcription applies SGLang's penalty to logits before softmax and counts generated tokens only.

Beam search returns final transcripts only. These requests return HTTP 400 with `beam_width` above 1: `stream=true`, `temperature` above 0, audio long enough to be split into chunks, `/v1/audio/translations`, and servers running speculative decoding. A `beam_width` above 16 also returns 400. `json` and `verbose_json` carry `sglext.n_best`; `srt`, `vtt` and `text` are plain text and return the best hypothesis only.

### Word Timestamps for Each Hypothesis

Add `-F return_word_timestamps=true` to the beam request above to get a `words` list on each entry in `sglext.n_best`. The entries give the word as decoded, including leading spaces, and its start and end times in seconds from the beginning of the upload. An empty transcript has an empty list.

```json
[
  {"word": " Hello", "start": 0.0, "end": 0.42},
  {"word": " there.", "start": 0.42, "end": 0.98}
]
```

Use `beam_width` from 2 to 16 and `response_format=json` or `verbose_json` on `/v1/audio/transcriptions`. This option needs the `openai-whisper` package, the pre-LM encoder and a checkpoint with `alignment_heads`. The alignment head indices must refer to existing decoder layers and attention heads.

If your CPU installation omits `openai-whisper`, install it before requesting word timestamps. On Ascend, use the same install command as NPU CI. On x86-64 Linux, `--no-deps` prevents pip from installing CUDA Triton alongside `triton-ascend`.

```bash
python -m pip install --no-deps openai-whisper==20250625
```

Install any missing alignment dependencies such as `more-itertools`, `numba` and `tiktoken` separately. Run `python -c "import whisper.timing"` to check the installation.

After beam search finishes, Whisper reuses the encoded audio and runs an extra decoder pass over the final hypotheses. A separate worker aligns each hypothesis using dynamic time warping after the host copy completes. On CUDA, it waits for the asynchronous copy. This adds latency and memory use. A replica reserves up to 128 MiB for outstanding alignment cost matrices across at most `max_running_requests` requests. It estimates each matrix using the full encoder length and one FP32 row per generated token plus a final boundary. If either limit would be exceeded, the replica returns HTTP 503 before the extra decoder pass. Cancelling a queued request keeps its reservation until the copy completes. Ordinary transcriptions skip this work and omit `words`.

## No-Speech and Language Probabilities

Set `return_no_speech_prob=true` to request `sglext.no_speech_prob`. Set `return_language_probability=true` to request `sglext.language_probability` and the corresponding language name in `sglext.language`. Both flags work with greedy and beam decoding. This greedy example requests both probabilities.

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=openai/whisper-large-v3 \
  -F file=@tests/data/query_to_cars.wav \
  -F return_no_speech_prob=true \
  -F return_language_probability=true \
  -F response_format=json
```

```json
{
  "text": "...",
  "sglext": {
    "no_speech_prob": 0.0021,
    "language_probability": 0.9873,
    "language": "english"
  }
}
```

Whisper reads both probabilities from the raw decoder logits at `<|startoftranscript|>` during prefill. `no_speech_prob` uses the full vocabulary. `language_probability` scores the specified or detected source language over the language tokens. All hypotheses in `sglext.n_best` share these values. A `prompt` precedes `<|startoftranscript|>` and changes both.

For a single clip, both endpoints return available fields in `sglext` in buffered `json` and `verbose_json`. With `stream=true`, the terminal `transcript.text.done` event carries `sglext` for both `json` and `text` streams. Buffered `text`, `srt`, and `vtt` carry plain text.

When `/v1/audio/transcriptions` splits a long upload, `json` and `verbose_json` return the requested probabilities in `sglext.chunk_probabilities`. Each entry gives `start` and `end` in seconds from the start of the upload and the requested fields reported for that chunk. The server omits chunks skipped by RMS silence detection and includes scored chunks with empty text. If the server retries a chunk, the entry uses the retained decode. With `return_language_probability=true`, top-level `sglext.language` names the source language for the whole upload when known.

## Ascend NPU

Follow [NPU Installation](../other_platforms/installation_npu.md) and use the SGLang/CANN runtime specified in [pyproject_npu.toml](https://github.com/sgl-project/sglang-omni/blob/main/pyproject_npu.toml). Whisper runs on a single Ascend NPU in FP16. Select a device and start the service:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export SGLANG_OMNI_PLATFORM_SPEC=sglang_omni.platforms.npu.NPUOmniPlatform
sgl-omni serve --model-path openai/whisper-large-v3 --port 8000
```

The base pipeline uses `mem_fraction_static=0.50` on NPU and `0.85` elsewhere. To override it, set `stages.asr.engine.mem_fraction_static` in the pipeline YAML, for example to `0.85` on NPU. The automatic MPS profiles set `0.966` per ASR replica on H200 and `0.9733` on B200. Setting this field explicitly bypasses the automatic profile. Direct calls to `create_sglang_whisper_asr_executor` default to `0.85`. Pass `0.50` explicitly to match the NPU pipeline.

NPU decode graphs are disabled by default so Whisper can use the existing attention backend with ordinary decode. Prefill graph and compilation settings are preserved. Explicit graph overrides retain their precedence, but re-enabling NPU decode graphs is outside the validated scope. Ordinary decode can reduce throughput.

The encoder uses NPU SDPA; the encoder CUDA Graph and the dense prefill CUDA Graph described below apply to CUDA only.

## Encoder CUDA Graph

The encoder CUDA Graph is enabled by default. With pre-LM encoding (the default), capture buckets follow `pre_lm_max_batch_size`. The base pipeline sets it to 8, so batches **1/2/4/8** are captured. The [speculative configuration](#speculative-decoding) sets it to 2, giving buckets **1/2**. `request_build_max_workers` defaults to 8, matching Qwen3-ASR and Fun-ASR. When `enable_pre_lm_encoder` is false, buckets follow the atomic prefill budget (`6144 // 1500 = 4`). To use eager encoder execution, override the pipeline configuration:

```yaml
config_cls: WhisperASRPipelineConfig
name: whisper
model_path: openai/whisper-large-v3-turbo

stages:
  asr:
    factory:
      enable_encoder_cuda_graph: false
```

The graph is captured after SGLang's generation graphs. With pre-LM off, raise `max_prefill_tokens` before configuring larger LM-side buckets (12/16). Each request uses the smallest captured bucket that fits its batch. Requests larger than every captured bucket, with a different feature shape, or without a successful capture run eagerly. Startup and first-replay logs identify the captured and executed buckets.

## Breakable Prefill CUDA Graph

The decoder body uses SGLang's breakable prefill CUDA Graph backend by default,
with [dense prefill replay](#dense-prefill-cuda-graph) for eligible batches.
For breakable replay, Whisper encoder states and cross-attention K/V are
prepared outside the captured decoder body. The default capture ladder stops
at the largest aggregate decoder token count atomic admission can form. The cap
considers every reachable request count because a batch of more, shorter prompts can contain more decoder tokens
than a batch sized from the longest possible request. With the default 6,144
budget, 1,500 encoder placeholders, and at most 232 decoder tokens per request,
the cap is 696. Startup logs report the capture cost and confirm the active
buckets with `prefill CUDA graphs attested`.

The earlier breakable-prefill benchmark used
`cuda_graph_max_bs_prefill=256`. To reproduce that capture profile and limit
startup time and GPU memory, set the prefill graph cap explicitly:

```yaml
stages:
  asr:
    engine:
      cuda_graph_max_bs_prefill: 256
```

Whisper has three graph planes. Cross-attention K/V is prepared before breakable
prefill replay or written inside dense prefill replay. Decode reads that K/V.

| plane | bucket axis | config |
|---|---|---|
| encoder forward | batch size | `enable_encoder_cuda_graph`, encoder graph buckets |
| decoder prefill | aggregate prefill tokens (breakable) or batch size (dense) | `cuda_graph_backend_prefill`, `cuda_graph_bs_prefill`, `enable_dense_prefill_cuda_graph` |
| decoder decode | batch size | `cuda_graph_bs`, `cuda_graph_max_bs` |

Non-speculative decode CUDA Graphs using the stock FlashInfer cross-attention
planner automatically use host encoder lengths when
`SGLANG_ENABLE_METADATA_GLUE_GRAPH` is off. This applies independently of the
encoder and prefill graph settings. Graph eligibility and cross-attention
planning use host lengths to avoid repeated device readbacks in steady-state
decode. Whisper rebuilds the cross-attention indices on each replay because
beam members can move between KV rows under the same leader request ID. The
first four cross-attention plans after capture are checked against the device
replay buffer. Replays with missing, incomplete or out-of-iteration host
metadata use the original planner. Custom planners, including the
[shared-beam cross-attention path](#beam-search), retain their graph handling.

To disable only the prefill graph while keeping decode and encoder CUDA Graphs
enabled, override the ASR stage:

```yaml
config_cls: WhisperASRPipelineConfig
name: whisper
model_path: openai/whisper-large-v3

stages:
  asr:
    engine:
      cuda_graph_backend_prefill: disabled
```

## Dense Prefill CUDA Graph

With generation CUDA Graphs, pre-LM encoding and the prefill CUDA Graph enabled
(the defaults on CUDA), Whisper also captures its whole decoder prefill as one
CUDA Graph per batch size. Disabling the prefill graph disables this one too.
A prefill batch replays it when every request has the default four-token prompt,
no cached prefix and full encoder states, which is the shape of ordinary
transcription and translation once the language is known. Other batches,
including language-detection prefill, `srt` or `vtt` timestamps, longer prompts
and logprobs, use the regular prefill path with the breakable graph when eligible.
To turn off only the dense graph:

```yaml
stages:
  asr:
    factory:
      enable_dense_prefill_cuda_graph: false
```

The [H100 large-v3 comparison](https://github.com/sgl-project/sglang-omni/pull/5374)
reported essentially unchanged WER and CER, with repeatable punctuation
differences at concurrency 1.

## Prefill Coalescing

Whisper builds requests with eight worker threads by default, matching other pre-LM ASR pipelines. The coalescing gate targets two requests, while the default 6,144-token atomic budget lets the LM scheduler admit up to four 1,504-token Whisper requests together. A partial batch waits for at most 6 ms only while another request build is pending; a single request and a partial batch with no remaining build work are released immediately.

`request_build_max_pending` bounds submitted request-build futures, not the request backlog. When `max_queued_requests` is unset, requests beyond that pending-build limit remain queued for later construction. Setting `max_queued_requests` retains the configured finite-queue rejection behavior.

Use `prefill_coalesce_requests` and `prefill_coalesce_wait_ms` to tune the gate. Set `prefill_coalesce_requests: 0` to disable only coalescing, or also set `request_build_max_workers: 1` to restore the pre-optimization request-build path:

```yaml
stages:
  asr:
    factory:
      request_build_max_workers: 1
      prefill_coalesce_requests: 0
```

## Async Decode

Whisper enables the shared one-step-lookahead decode path at every batch size, including a single request. It overlaps the current decode step's GPU work with the previous step's host-side result processing. The single-replica default and the H200 profile allow up to 64 running requests per replica. The B200 profile allows 16 per replica. To compare with synchronous decode or diagnose a request lifecycle issue, disable async decode on the stage.

```bash
sgl-omni serve \
  --model-path openai/whisper-large-v3 \
  --asr.factory.enable_async_decode false \
  --port 8000
```

## Speculative Decoding

Whisper large-v3 can draft with [wilsonzheng0327/Whisper-large-v3-distil-draft](https://huggingface.co/wilsonzheng0327/Whisper-large-v3-distil-draft), distil-large-v3 fine-tuned on large-v3's own transcripts in English, Chinese, Japanese and Cantonese. The draft shares the target's encoder, so it reads the target's encoder states through its own two-layer decoder. Each round it proposes `speculative_num_steps` tokens (7 by default) and the target checks them in one forward:

```bash
sgl-omni serve \
  --config examples/configs/whisper_large_v3_speculative.yaml \
  --port 8000
```

The speculative decoding measurements in this section predate the dense prefill CUDA Graph default.

A request with a positive `temperature` samples under the draft: each draft token is accepted with probability min(1, p/q), the target's probability over the draft's, and the first rejected one is redrawn from the remainder, so the transcript follows the same distribution as without the draft. On the 1,000 English clips below at temperature 0.7, WER was 4.21% to 4.35% across three runs with the draft and 4.28% to 4.44% without it, the draft accepted 6.2 tokens per round, and throughput rose 13% at concurrency 1 and 12% at 8. Segment timestamps (`srt`, `vtt`) apply Whisper's timestamp rules to every draft and verify token, and 299 of 300 `srt` files matched the server without the draft byte for byte. The draft was trained without timestamps and accepts about 4.7 tokens per round on them, so `srt` is 14% slower than without the draft at concurrency 1 and 4% faster at 8. It runs synchronously, so async decode is off.

In the earlier single-replica H200 startup comparison with `torch.compile` enabled, the cold start took about 14 minutes with a draft and 9 minutes without one. With a warm compile cache, both took about 6 minutes.

The config also sets `pre_lm_max_batch_size: 2`. A draft scheduler pass is longer, so requests reach the encoder in bigger groups, and every clip in a group waits for the whole group. On one H100 with fresh SeedTTS Chinese clips at concurrency 16, over two runs each, the mean first streamed text was 142 to 146 ms with the default 8 and 124 ms with 2 (83 ms without a draft), and throughput rose from 67–69 to 72–73 req/s. On one H200 with the fresh English audio of the table below, over two runs each, draft throughput rose from 71–72 to 82–83 req/s at concurrency 32 and from 76–78 to 91–92 at 64 with 2, and p95 latency fell about 11%.

Whisper speculative decoding accepts the default `repetition_penalty` of `1.0`. A non-default value on a transcription request returns HTTP 400.

Send the form field `return_spec_tokens_details=true` to get `sglext.spec_tokens_details` (`spec_accept_length`, `spec_accept_rate`, the draft counts and the per-verify histogram) on `json` and `verbose_json` responses and on the streamed `transcript.text.done` event. Audio long enough to be transcribed in chunks returns its chunks' counts summed, with `spec_accept_length` as the upload's output tokens per verify.

The comparison used one replica on an H200 with a 64-request limit, `pre_lm_max_batch_size` 8, and `stages.asr.engine.enable_torch_compile: true`. Both modes used 1,000 English clips of 1 to 16 s (pipecat-ai/stt-benchmark-data), with one warmup and one measured pass per concurrency. Fresh audio misses the encoder cache on every request. Repeated audio uses the warmup's clips again, so every request reuses its cached encoder output.

| Audio | Concurrency | No draft req/s | Draft req/s | Throughput gain | No draft p95 latency (s) | Draft p95 latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 1 | 8.76 | 11.14 | 27% | 0.151 | 0.125 |
| | 8 | 35.66 | 40.21 | 13% | 0.322 | 0.299 |
| | 32 | 64.25 | 69.41 | 8% | 0.720 | 0.664 |
| | 64 | 73.19 | 77.19 | 6% | 1.331 | 1.214 |
| Repeated | 1 | 10.51 | 13.79 | 31% | 0.132 | 0.106 |
| | 8 | 43.90 | 53.34 | 22% | 0.270 | 0.234 |
| | 32 | 84.75 | 117.03 | 38% | 0.556 | 0.424 |
| | 64 | 114.63 | 139.59 | 22% | 0.843 | 0.712 |

Corpus WER was 0.0365 in every run and no request failed. The draft accepted 7.0 tokens per round. 994 to 996 of the 1,000 transcripts matched the no-draft run, which matched itself on 995 to 1,000 across the two audio conditions. Fresh audio gains less because the encoder, which the draft does not shorten, is a larger share of each request. The draft's other languages and long audio, repeated audio, measured on SGLang 0.5.22:

| Set | Concurrency | No draft req/s | Draft req/s | Throughput gain | Error rate, no draft / draft |
|---|---:|---:|---:|---:|---:|
| FLEURS ja test, 300 clips | 1 / 8 / 32 | 6.35 / 31.68 / 62.34 | 9.13 / 38.52 / 83.87 | 44% / 22% / 35% | CER 0.0496 / 0.0495 |
| FLEURS yue test, 300 clips | 1 / 8 / 32 | 6.86 / 32.55 / 63.34 | 8.44 / 36.31 / 78.36 | 23% / 12% / 24% | CER 0.1074 / 0.1069 |
| LongLibriHeavy 60 s, 200 clips | 1 / 4 | 3.35 / 9.53 | 4.54 / 12.63 | 36% / 33% | WER 0.1021 / 0.1022 |

Chinese transcripts are shorter, so the gain is smaller: on 500 SeedTTS ZH clips with 16 running requests, 14% to 18% at concurrency 1 and none at 16. The draft was trained on transcription in these four languages only and has not been measured on translation or on other languages.

## Long Audio

Whisper accepts up to 30 seconds of audio per engine request. For longer non-streaming uploads, `/v1/audio/transcriptions` splits the recording at quiet points, runs one engine request per chunk, and joins the transcripts in order. `/v1/audio/translations` processes one clip per request. See [ASR Model Usage](../basic_usage/asr.md#long-audio) for the shared splitting and admission rules. Whisper uses the following defaults.

| Name | Default | Meaning |
|---|---|---|
| `--audio_chunking.max_audio_clip_s` | `30` | Longest clip sent to the engine in one request, and therefore the chunk length. Unlike Qwen3-ASR you can only lower it: 30 s is the hard edge of the model's mel window |
| `--audio_chunking.max_concurrent_chunks` | `8` | Per-request concurrency cap while chunks are independent. With previous-text conditioning, one request's chunks decode in order while chunks from different requests can still batch together |
| `--audio_chunking.max_total_audio_s` | `3600` | Upper limit on one upload; you get HTTP 400 above it |
| `--audio_chunking.max_concurrent_long_audio_requests` | `max_running_requests // (2 × max_concurrent_chunks)`, at least 1; `4` with the stock defaults | How many long uploads the server admits at once. A long upload past the cap gets HTTP 503 instead of queueing; short uploads are never gated |

These model properties are ClassVars on the pipeline config and cannot be changed through configuration. `WhisperASRPipelineConfig` sets the first three and inherits `split_search_window_s` and `condition_on_previous_text` from `PipelineConfig`.

| Name | Value | Meaning |
|---|---|---|
| `allow_audio_chunking` | `true` | Whisper transcribes an isolated chunk correctly, so chunking is on |
| `max_native_clip_s` | `30` | The mel-window edge. Streaming cannot chunk, so `stream=true` takes audio up to 30 s and gets HTTP 400 above that |
| `min_tail_s` | `1` | When the chunk size allows it, the splitter moves the preceding cut earlier to leave at least one second for the final chunk |
| `split_search_window_s` | `2` (inherited default) | The splitter searches up to two seconds before the maximum chunk boundary for a quiet cut point |
| `condition_on_previous_text` | `false` (inherited default, not overridden by Whisper) | Whether one request's chunks decode sequentially, each conditioned on the preceding chunk's decoded text. While disabled, chunks stay independent and can use the per-request concurrency cap |

By default chunks decode independently and the caller's `prompt` is sent to
each chunk. Enabling `condition_on_previous_text` makes the caller prompt
condition the first chunk, then each chunk use the immediately preceding
chunk's decoded text as its prompt. This requires overriding the ClassVar in code
because there is no YAML or CLI switch. If an enabled chunk contains a sustained
repeated-character cycle, it is retried once without previous context; the
first result is discarded, and the retry result conditions the next chunk. The
detector checks periods of 8–128 normalized letter, number, or combining-mark
characters repeated at least three times, so it also covers languages without
reliable word boundaries, while a single Latin-script word repeated three times
stays literal. The three-copy threshold caught the observed pathological loops
with zero retries on the submitted TED-LIUM evaluation; it remains a
conservative recovery heuristic rather than a transcription guarantee.

This opt-in is not identical to OpenAI Whisper's
`condition_on_previous_text=True`: OpenAI Whisper carries decoded token history
across internal windows and can reset that history during fallback, while
SGLang-Omni currently passes the previous server chunk's decoded text. The
TED-LIUM evaluation did not show an accuracy or throughput advantage from
enabling this implementation, so it remains disabled by default. Changing the
default or implementing token-level parity should be evaluated in a separate
PR.

## Benchmarking

Use the shared SeedTTS benchmark for end-to-end concurrency, WER, latency, and throughput:

```bash
python -m benchmarks run asr/seedtts-en \
  --base-url http://127.0.0.1:8000 --model openai/whisper-base \
  --max-samples 128 --concurrency 1,2,4,8,16,32 \
  --repeats 5 --cache warm --output-dir whisper_concurrency
```

To compare synchronous and asynchronous decode with the current compile and prefill graph defaults, resolve the pinned checkpoint and start each mode separately on the same GPU. Use `--mps off` in both modes to run one replica. To compare with dense prefill disabled, pass `--asr.factory.enable_dense_prefill_cuda_graph false` to both server commands.

```bash
MODEL_REVISION=06f233fe06e710322aca913c1bc4249a0d71fce1
MODEL_PATH="$(
  hf download openai/whisper-large-v3 \
    --revision "$MODEL_REVISION" \
    --quiet
)"

CUDA_VISIBLE_DEVICES=0 sgl-omni serve \
  --model-path "$MODEL_PATH" \
  --mps off \
  --mem-fraction-static 0.30 \
  --port 8000

# Replace the command above with this one for the synchronous baseline.
CUDA_VISIBLE_DEVICES=0 sgl-omni serve \
  --model-path "$MODEL_PATH" \
  --mps off \
  --mem-fraction-static 0.30 \
  --asr.factory.enable_async_decode false \
  --port 8000
```

Run the same client command once per mode, changing only the output directory:

```bash
python -m benchmarks run asr/seedtts-en \
  --base-url http://127.0.0.1:8000 \
  --model openai/whisper-large-v3 \
  --model-revision 06f233fe06e710322aca913c1bc4249a0d71fce1 \
  --revision 27f4c1adee83b5b29b7c4b375f6b976324bda308 \
  --max-samples 128 \
  --concurrency 1,2,4,8,16,32,64 \
  --repeats 3 \
  --cache warm \
  --server-info dtype=float16 \
  --server-info cuda_graph=true \
  --server-info torch_compile=false \
  --server-info max_running_requests=64 \
  --server-info mem_fraction_static=0.30 \
  --fingerprint \
  --output-dir whisper_async
```

## Benchmark Results

The following historical results predate the dense prefill CUDA Graph support.

The following W-PR1 results used the 20-sample SeedTTS EN subset on a single H200 with `openai/whisper-base` in FP16. Each mode ran one discarded warmup and three measured repeats per concurrency.

| Concurrency | Eager req/s | CUDA Graph req/s | Throughput gain | Eager mean latency (s) | CUDA Graph mean latency (s) | Corpus WER |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19.57 | 20.29 | 3.7% | 0.051 | 0.049 | 0.0415 |
| 2 | 28.41 | 30.87 | 8.7% | 0.070 | 0.065 | 0.0415 |
| 4 | 37.90 | 41.70 | 10.0% | 0.104 | 0.094 | 0.0415 |
| 8 | 42.10 | 49.00 | 16.4% | 0.185 | 0.158 | 0.0415 |

All 480 W-PR1 measured requests completed successfully. Corpus WER was unchanged across eager and CUDA Graph modes at every concurrency.

The following W-PR2 results were measured separately on the same H200 and 20-sample subset with five measured repeats plus one discarded warmup per concurrency. The baseline used one request-build worker with coalescing disabled; the attribution run used two workers with coalescing disabled; the optimized run used two workers, a batch target of two, and a pending-build-aware 6 ms deadline.

| Concurrency | Baseline req/s | Two workers req/s | Coalesced req/s | Total gain | Gate gain | Baseline latency (s) | Coalesced latency (s) | Corpus WER |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 21.04 | 22.51 | 22.46 | 6.8% | -0.3% | 0.047 | 0.044 | 0.0415 |
| 2 | 30.45 | 36.68 | 41.96 | 37.8% | 14.4% | 0.066 | 0.047 | 0.0415 |
| 4 | 40.24 | 55.62 | 62.83 | 56.2% | 13.0% | 0.097 | 0.063 | 0.0415 |
| 8 | 48.03 | 75.93 | 82.15 | 71.0% | 8.2% | 0.161 | 0.092 | 0.0415 |

All 1,200 measured requests completed successfully. Corpus WER remained 0.0415 in all three modes and at every concurrency. Logs from the optimized run showed `Replaying Whisper encoder CUDA graph batch=2 request_batch=2` and prefill batches with two sequences and 3,008 new tokens.

The async-decode comparison used the 128-sample SeedTTS EN subset with one replica of `openai/whisper-large-v3` on the same H200, in FP16 with `torch.compile` enabled. Each mode ran one discarded warmup and three measured repeats per concurrency. The baseline disabled async decode. Both modes used the same serving settings, including the 6,144-token prefill budget.

| Concurrency | Sync req/s | Async req/s | Throughput change | Sync P95 (s) | Async P95 (s) | P95 change | Corpus WER |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11.26 | 11.44 | +1.6% | 0.117 | 0.115 | -1.7% | 0.0084 |
| 2 | 18.45 | 19.53 | +5.8% | 0.140 | 0.133 | -5.4% | 0.0084 |
| 4 | 27.40 | 29.35 | +7.1% | 0.197 | 0.185 | -6.2% | 0.0084 |
| 8 | 38.77 | 40.88 | +5.4% | 0.285 | 0.268 | -6.2% | 0.0084 |
| 16 | 55.59 | 57.90 | +4.2% | 0.396 | 0.366 | -7.6% | 0.0084 |
| 32 | 66.47 | 69.91 | +5.2% | 0.691 | 0.639 | -7.6% | 0.0084 |

All 4,608 measured requests across both modes completed successfully, and all 2,304 paired transcripts matched exactly. Batch size 1 uses the synchronous fast path, so its 1.6% difference is run-to-run noise rather than async work. At concurrency 32, request-stage profiling measured 614.3 ms synchronous versus 585.5 ms asynchronous P95 from prefill completion to request completion. A separate async-only `openai/whisper-base` budget comparison showed why 6,144 is the default: relative to 4,096, scheduler queue P95 fell from 92.2 ms to 52.2 ms and throughput rose from 134.83 to 166.69 req/s.

## Known Limitations

- Whisper ASR remains experimental. Validate checkpoint-specific accuracy and
  operational behavior before production deployment.
- For a single clip with text, `verbose_json` returns a segment spanning the clip. For a chunked transcription it returns one segment per non-empty chunk, timed to the chunk boundaries. For model-derived subtitles, use a single clip and request `srt` or `vtt` with streaming off.
- Word timestamps require a single, buffered beam transcription with `json` or `verbose_json`, the pre-LM encoder, alignment heads and the optional alignment dependencies. Incompatible requests return HTTP 400. See [Word Timestamps for Each Hypothesis](#word-timestamps-for-each-hypothesis) for the alignment resource limits.
- Encoder CUDA Graph is enabled by default and requires SGLang generation CUDA
  Graph. Validate the selected buckets before production use.
- In the base pipeline, audio encoding runs before LM admission
  (`pre_lm_max_batch_size=8`, `request_build_max_workers=8`). Set
  `enable_pre_lm_encoder: false` under `stages.asr.factory` to run the
  encoder inside prefill again.
- The pre-LM encoder cache (`pre_lm_cache_max_entries=1024`) keeps its
  entries in page-locked (pinned) host memory so device-to-host and
  host-to-device copies run asynchronously on the DMA path instead of
  blocking a worker thread through a pageable bounce buffer. The whole
  budget (`entries × 3.84 MB` for large-v3, `≈3.9 GB`) is locked at start-up
  and cannot be swapped; size container memory limits accordingly, or set
  `pre_lm_cache_pin_host_memory: false` to fall back to pageable memory.
- Prefill budget defaults to 6,144 tokens (`⌊6144/1500⌋=4`) under atomic
  admission (`chunked_prefill_size=0`). This caps LM-side prefill batching
  independently of the pre-LM encoder batch limit.
- Chunked prefill stays disabled because the Whisper encoder prefix must be
  admitted atomically. Requests that exceed the current prefill budget wait
  for the next batch instead of splitting the encoder prefix.
- Enabling `stages.asr.engine.enable_torch_compile` can add several minutes to a cold start.
