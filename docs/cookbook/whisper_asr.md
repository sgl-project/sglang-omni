# Whisper ASR

Whisper ASR checkpoints can be started through the OpenAI-compatible `/v1/audio/transcriptions` endpoint. This path remains experimental in the current SGLang-Omni tree; validate checkpoint-specific accuracy and operational behavior before production deployment.

## Prerequisites

Install `sglang-omni` by following [Installation](../get_started/installation.md) or [Installation - Ascend NPU](../other_platforms/installation_npu.md), then download a Whisper checkpoint:

```bash
hf download openai/whisper-large-v3
```

## Ascend NPU

Follow [NPU Installation](../other_platforms/installation_npu.md) and use the SGLang/CANN runtime specified in [pyproject_npu.toml](https://github.com/sgl-project/sglang-omni/blob/main/pyproject_npu.toml). Whisper runs on a single Ascend NPU in FP16. Select a device and start the service:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export SGLANG_OMNI_PLATFORM_SPEC=sglang_omni.platforms.npu.NPUOmniPlatform
sgl-omni serve --model-path openai/whisper-large-v3 --port 8000
```

Pipeline startup defaults to `mem_fraction_static=0.50` on NPU and `0.85` elsewhere. Set `stages.asr.engine.mem_fraction_static` in a pipeline YAML to override this budget; explicit values take precedence, including `0.85` on NPU. Direct Python calls to `create_sglang_whisper_asr_executor` bypass pipeline configuration and retain the original `mem_fraction_static: float = 0.85` default; pass `0.50` explicitly when needed.

NPU decode graphs are disabled by default so Whisper can use the existing attention backend with ordinary decode. Prefill graph and compilation settings are preserved. Explicit graph overrides retain their precedence, but re-enabling NPU decode graphs is outside the validated scope. Ordinary decode can reduce throughput.

The encoder uses NPU SDPA; the encoder CUDA Graph and the dense prefill CUDA Graph described below apply to CUDA only.

## Server Configuration

Whisper ASR runs a single ASR stage on one GPU/Ascend NPU.

```bash
sgl-omni serve \
  --model-path openai/whisper-large-v3 \
  --port 8000
```

For Intel XPU installation and launch, see the [Whisper XPU recipe](../other_platforms/installation_xpu.md#whisper-asr-speech-to-text-single-xpu).

## Encoder CUDA Graph

The encoder CUDA Graph is enabled by default. With pre-LM encoding (the default), capture buckets follow `pre_lm_max_batch_size` (8), so batches **1/2/4/8** are captured. `request_build_max_workers` defaults to 8, matching Qwen3-ASR and Fun-ASR. When `enable_pre_lm_encoder` is false, buckets follow the atomic prefill budget (`6144 // 1500 = 4`). To use eager encoder execution, override the pipeline configuration:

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

The decoder body uses SGLang's breakable prefill CUDA Graph backend by default.
Whisper encoder states and cross-attention K/V are prepared outside the captured
decoder body. The default capture ladder stops at the largest aggregate decoder
token count atomic admission can form. The cap considers every reachable request
count because a batch of more, shorter prompts can contain more decoder tokens
than a batch sized from the longest possible request. With the default 6,144
budget, 1,500 encoder placeholders, and at most 232 decoder tokens per request,
the cap is 696. Startup logs report the capture cost and confirm the active
buckets with `prefill CUDA graphs attested`.

The current benchmark results were collected with
`cuda_graph_max_bs_prefill=256`. To reproduce that capture profile and limit
startup time and GPU memory, set the prefill graph cap explicitly:

```yaml
stages:
  asr:
    engine:
      cuda_graph_max_bs_prefill: 256
```

Whisper runs three independently configured graph planes, each bucketed on its
own axis; cross-attention K/V is written once per request between the first
two and only read afterwards:

| plane | bucket axis | config |
|---|---|---|
| encoder forward | batch size | `enable_encoder_cuda_graph`, encoder graph buckets |
| decoder prefill body | aggregate prefill tokens | `cuda_graph_backend_prefill`, `cuda_graph_bs_prefill` |
| decoder decode | batch size | `cuda_graph_bs`, `cuda_graph_max_bs` |

Disabling one plane leaves the other two active.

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

When the pre-LM encoder and the prefill CUDA Graph above are on, as they are by default, Whisper on CUDA also captures
its whole decoder prefill as one CUDA Graph per batch size, so disabling the prefill graph disables this one too. A
prefill batch replays it when every request has the default four-token prompt, no cached prefix and full encoder
states, which is the shape of ordinary transcription and translation once the language is known. Any other batch, for
example the language detection prefill that a request without a language sends first, one for srt or vtt timestamps,
a longer prompt or logprobs, uses the breakable graph above. To turn off only the dense graph:

```yaml
stages:
  asr:
    factory:
      enable_dense_prefill_cuda_graph: false
```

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

Whisper enables the shared one-step-lookahead decode path at every batch size, including a single request. It overlaps the current decode step's GPU work with the previous step's host-side result processing. The default running-request limit is 64. Disable async decode on the stage to compare against synchronous decode or diagnose a request lifecycle issue:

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

A request with a positive `temperature` samples under the draft: each draft token is accepted with probability min(1, p/q), the target's probability over the draft's, and the first rejected one is redrawn from the remainder, so the transcript follows the same distribution as without the draft. On the 1,000 English clips below at temperature 0.7, WER was 4.21% to 4.35% across three runs with the draft and 4.28% to 4.44% without it, the draft accepted 6.2 tokens per round, and throughput rose 13% at concurrency 1 and 12% at 8. Segment timestamps (`srt`, `vtt`) apply Whisper's timestamp rules to every draft and verify token, and 299 of 300 `srt` files matched the server without the draft byte for byte. The draft was trained without timestamps and accepts about 4.7 tokens per round on them, so `srt` is 14% slower than without the draft at concurrency 1 and 4% faster at 8. It runs synchronously, so async decode is off. Like standard Whisper serving, speculative decoding leaves `torch.compile` disabled by default; when `stages.asr.engine.enable_torch_compile: true` was enabled previously, first startup compiled the verify graphs for every decode batch size (about 14 minutes on an H200 cold, or 6 minutes with a warm compile cache).

The config also sets `pre_lm_max_batch_size: 2`. A draft scheduler pass is longer, so requests reach the encoder in bigger groups, and every clip in a group waits for the whole group. On one H100 with fresh SeedTTS Chinese clips at concurrency 16, over two runs each, the mean first streamed text was 142 to 146 ms with the default 8 and 124 ms with 2 (83 ms without a draft), and throughput rose from 67–69 to 72–73 req/s. On one H200 with the fresh English audio of the table below, over two runs each, draft throughput rose from 71–72 to 82–83 req/s at concurrency 32 and from 76–78 to 91–92 at 64 with 2, and p95 latency fell about 11%.

Send the form field `return_spec_tokens_details=true` to get `sglext.spec_tokens_details` (`spec_accept_length`, `spec_accept_rate`, the draft counts and the per-verify histogram) on `json` and `verbose_json` responses and on the streamed `transcript.text.done` event. Audio long enough to be transcribed in chunks returns its chunks' counts summed, with `spec_accept_length` as the upload's output tokens per verify.

On one H200 with the default 64 running requests, `pre_lm_max_batch_size` 8, and `stages.asr.engine.enable_torch_compile: true`, 1,000 English clips of 1 to 16 s (pipecat-ai/stt-benchmark-data), one warmup and one measured pass per concurrency, against the same server without a draft. Fresh audio misses the encoder cache on every request; repeated audio is the warmup's clips again, so every request reuses its cached encoder output:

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

## Transcribe Audio

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=openai/whisper-large-v3 \
  -F file=@tests/data/query_to_cars.wav \
  -F response_format=json
```

```python
import requests

with open("tests/data/query_to_cars.wav", "rb") as f:
    resp = requests.post(
        "http://localhost:8000/v1/audio/transcriptions",
        data={
            "model": "openai/whisper-large-v3",
            "response_format": "json",
        },
        files={"file": ("query_to_cars.wav", f, "audio/wav")},
        timeout=300,
    )

resp.raise_for_status()
print(resp.json()["text"])
```

## Translate Audio

Whisper multilingual checkpoints can translate source speech to English via
`/v1/audio/translations`. Use a multilingual, non-turbo checkpoint: `*.en`
checkpoints have no translate task, and `whisper-large-v3-turbo` was distilled
without it.

```bash
curl -X POST http://localhost:8000/v1/audio/translations \
  -F model=openai/whisper-large-v3 \
  -F file=@tests/data/query_to_cars.wav \
  -F language=fr \
  -F response_format=json
```

For this endpoint, `language` is an optional source-language hint and a
**SGLang-Omni extension**. OpenAI's official audio translations request schema
does not include `language`; the translation target is English in both APIs.
See the [audio translation support matrix](../basic_usage/audio_translations.md)
for response formats and other ASR models.

## Request Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `file` | file | required | Audio file uploaded as multipart form data |
| `model` | string | server default | Model identifier |
| `language` | string | unset | Source language, such as `fr`; unset, it is detected from the audio. On translations this is a SGLang-Omni extension |
| `prompt` | string | unset | Optional text used as Whisper prev-context conditioning |
| `response_format` | string | `json` | `json`, `verbose_json`, raw `text`, `srt`, or `vtt` |
| `temperature` | float | `0.0` | Sampling temperature; defaults to greedy decoding. A negative value returns HTTP 422 |
| `repetition_penalty` | float | `1.0` | Above 1, makes tokens already in the transcript less likely; above 0, at most 2 |
| `beam_width` | int | `1` | Beam search width, 1 to 16; above 1 the response carries the N-best (see [Beam Search](#beam-search)) |
| `beam_search_diversity_rate` | float | `0.0` | Ranking-only diversity bonus for beam search |
| `beam_search_length_penalty` | float | `1.0` | Beam search length penalty, from -10 to 10; `0` ranks hypotheses by their raw log-probability |
| `beam_search_early_stopping` | string | `false` | When beam search stops: `false`, `true` or `never` |
| `return_no_speech_prob` | bool | `false` | Return `sglext.no_speech_prob` (see [No-Speech and Language Probabilities](#no-speech-and-language-probabilities)) |
| `return_language_probability` | bool | `false` | Return `sglext.language_probability` and `sglext.language` (see [No-Speech and Language Probabilities](#no-speech-and-language-probabilities)) |

The serving route selects the internal `task` from the endpoint (`transcribe`
or `translate`); it is not a public form field. The route uses the ASR stage
default unless the pipeline is configured another way. For smoke tests, keep
the request minimal and use `response_format=json`.

Without `language`, a transcription first detects it with one extra decoder step on the same audio, which picks the most likely language as openai-whisper's `detect_language` does, and then transcribes in that language. This holds for greedy, beam and streaming requests; `verbose_json` reports the detected language, and so does `sglext.language` with `return_language_probability=true`. Requests take a code such as `fr`; responses name the language, such as `french`, as OpenAI's `verbose_json` does. A long upload detects once, on the first chunk with speech, and every chunk uses that language. English-only (`*.en`) checkpoints transcribe in English. Naming `language` skips the extra step.

For both transcription and translation, `srt` and `vtt` request Whisper's
model-derived segment timestamps. Non-streaming subtitle requests are
supported; `stream=true` with either subtitle format returns HTTP 400.

## Beam Search

Set `beam_width` above 1 to decode with beam search. The response keeps the best hypothesis in `text` and returns all `beam_width` hypotheses, best first, in `sglext.n_best`, a SGLang-Omni extension:

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=openai/whisper-large-v3 \
  -F file=@tests/data/query_to_cars.wav \
  -F beam_width=5 \
  -F response_format=json
```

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

`token_ids` and `token_logprobs` list the generated decoder tokens after the prompt (including the ending stop token when `finish_reason` is `stop`) and each token's unrenormalized log-probability without the diversity bonus (with `repetition_penalty` other than 1, `token_logprobs` and `cum_logprob` are the penalized values, matching Hugging Face's beam scores); `cum_logprob` equals their sum up to float32 rounding, and `score` is `cum_logprob` divided by the number of generated tokens, which orders the list. Selection and stopping follow Hugging Face `generate` with `num_beams`, `length_penalty=1.0` and `early_stopping=False`, and every beam gets Whisper's suppress, begin-suppress and timestamp rules before selection. `beam_search_diversity_rate` adds `rate * parent_beam_index` to each candidate's ranking, where `parent_beam_index` is the previous-step rank (from 0) of the beam the candidate extends, as TensorRT-LLM's beam search kernel does; the returned log-probabilities exclude the diversity bonus. Set `beam_search_diversity_mode=rank` to add `rate * (rank_within_parent % beam_width)` instead, the rule #4331 first specified; which of the two transcribes better at a given rate depends on the model.

Greedy and beam requests share one server and one decode step, and beam requests take the async-decode lookahead as greedy requests do. A beam step selects its candidates on the device when it launches and commits them after it resolves, so a group runs one more step after the step that finishes it, and that step is discarded. A decode step whose batch also holds a timestamped greedy request runs without the lookahead, as it does without beams.

Pass `--asr.factory.enable_shared_beam_cross_attention true` (or set `enable_shared_beam_cross_attention: true` under `stages.asr.factory` in YAML; opt-in, off by default) on NVIDIA CUDA with FlashInfer in float16 or bfloat16 to read each beam group's shared encoder K/V once per decode step across all active beams via a grouped Triton cross-attention kernel captured inside the existing decode CUDA graphs; outputs are not bitwise identical to the default FlashInfer per-beam decode path due to floating-point reduction order, enabling the flag also routes greedy decode rows through the grouped kernel (leaving high-concurrency greedy throughput near baseline), and unsupported setups fall back to standard cross-attention on non-CUDA/ROCm, non-FlashInfer, non-NHD or translated KV caches, float32/FP8/FP4 or mismatched-dtype KV caches, speculative servers, `SGLANG_ENABLE_METADATA_GLUE_GRAPH=1`, or `enable_torch_compile=true`.

`beam_search_length_penalty` and `beam_search_early_stopping` replace the two Hugging Face defaults above and behave like `generate`'s `length_penalty` and `early_stopping`. `score` becomes `cum_logprob` divided by the number of generated tokens raised to the length penalty, so `0` ranks by the raw log-probability. `false` stops once the best running beam, scored at its current length, cannot beat the worst finished hypothesis; `true` stops as soon as `beam_width` hypotheses are finished; `never` scores the running beam at `max_new_tokens` instead when the length penalty is positive. TensorRT-LLM's defaults, `length_penalty=0` and `early_stopping=1`, are `beam_search_length_penalty=0` and `beam_search_early_stopping=true` here.

`repetition_penalty` reaches beam requests the way TensorRT-LLM's beam search and Hugging Face `generate` apply it: after the log-softmax, the log-probability of a token already in a beam's sequence, decoder prompt included, is multiplied by the penalty, and the other tokens' log-probabilities are left as they are. Greedy requests use SGLang's penalty, which scales the logits before the softmax and counts generated tokens only.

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

If your CPU installation omits Whisper, install `openai-whisper` before requesting word timestamps. On Ascend, use the same install command as NPU CI. On x86-64 Linux, `--no-deps` prevents pip from installing CUDA Triton alongside `triton-ascend`.

```bash
python -m pip install --no-deps openai-whisper==20250625
```

Install any missing alignment dependencies such as `more-itertools`, `numba` and `tiktoken` separately. Run `python -c "import whisper.timing"` to check the installation.

After beam search finishes, Whisper reuses the encoded audio and runs an extra decoder pass over the final hypotheses. A separate worker waits for the CUDA copy and aligns each hypothesis using dynamic time warping. This adds latency and memory use. A replica reserves up to 128 MiB for outstanding alignment cost matrices across at most `max_running_requests` requests. It estimates each matrix using the full encoder length and one FP32 row per generated token plus a final boundary. If either limit would be exceeded, the replica returns HTTP 503 before the extra decoder pass. Cancelling a queued request keeps its reservation until the copy completes. Ordinary transcriptions skip this work and omit `words`.

## No-Speech and Language Probabilities

Set `return_no_speech_prob=true` and `return_language_probability=true` to get `sglext.no_speech_prob` and `sglext.language_probability`, SGLang-Omni extensions, on greedy and beam requests:

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F model=openai/whisper-large-v3 \
  -F file=@tests/data/query_to_cars.wav \
  -F beam_width=5 \
  -F return_no_speech_prob=true \
  -F return_language_probability=true \
  -F response_format=json
```

```json
{
  "text": "...",
  "sglext": {
    "n_best": [...],
    "no_speech_prob": 0.0021,
    "language_probability": 0.9873,
    "language": "english"
  }
}
```

Both come from the decoder's distribution at `<|startoftranscript|>`, computed from the raw logits during prefill, as openai-whisper computes them. `no_speech_prob` is the probability of the no-speech token over the whole vocabulary. `language_probability` is the probability of the request's language over the language tokens alone: the `language` the request names, or the detected one when it names none or only detects the language. `return_language_probability=true` also returns that language in `sglext.language`. A request has one value of each, so all hypotheses in `sglext.n_best` share them. A `prompt` sits before `<|startoftranscript|>` and so changes both.

`json` and `verbose_json` carry them on both `/v1/audio/transcriptions` and `/v1/audio/translations`, and `stream=true` returns them on the terminal `transcript.text.done` event. When `/v1/audio/transcriptions` splits a long upload into chunks, `json` and `verbose_json` return per-chunk entries in `sglext.chunk_probabilities` (each with `start`, `end`, and the requested probability fields), omitting RMS-skipped silent chunks and leaving top-level `sglext.no_speech_prob` and `sglext.language_probability` unset; when `return_language_probability=true`, top-level `sglext.language` names the upload's language (either the requested one or the language detected on the first chunk with speech). Plain-text `text` responses carry no `sglext`.

## Long Audio

Whisper reads at most 30 seconds of audio in one request: the feature extractor works on a fixed 30-second mel window and drops everything past it.
In SGLang-Omni, we transcribe longer uploads in chunks by splitting the audio at the quietest point near each 30-second boundary,
running each chunk as its own engine request, and joining the transcripts back in order. By default, chunks decode independently and the caller's
`prompt` is sent to each chunk. Setting `condition_on_previous_text` to `true` makes chunks decode sequentially: the caller prompt conditions the
first chunk, then each chunk uses the immediately preceding chunk's decoded text as its prompt. If an enabled chunk contains a sustained repeated
character cycle, it is retried once without previous context; the first result is discarded, and the retry result conditions the next chunk.
The detector checks periods of 8–128 normalized letter, number, or combining-mark characters repeated at least three times. It does not
depend on whitespace-delimited words, so it also covers languages without reliable word boundaries. A single Latin-script word repeated three
times is excluded to preserve literal repetition. The three-copy threshold caught the observed pathological loops while producing zero retries
on the submitted TED-LIUM evaluation; it remains a conservative recovery heuristic rather than a transcription guarantee.

This opt-in is not identical to OpenAI Whisper's `condition_on_previous_text=True`: OpenAI Whisper carries decoded token history across internal
windows and can reset that history during fallback, while SGLang-Omni currently passes the previous server chunk's decoded text. The current
TED-LIUM evaluation did not show an accuracy or throughput advantage from enabling this implementation, so it remains disabled by default.
Changing the default or implementing token-level parity should be evaluated in a separate PR.

The behavior follows two kinds of values.

The scheduling policy is yours to tune, with dotted flags or the matching
YAML keys:

| Name | Default | Meaning |
|---|---|---|
| `--audio_chunking.max_audio_clip_s` | `30` | Longest clip we send to the engine in one request, and therefore the chunk length. Unlike Qwen3-ASR you can only lower it: 30s is the hard edge of the model's mel window. |
| `--audio_chunking.max_concurrent_chunks` | `8` | Per-request concurrency cap used while chunks are independent. When previous-text conditioning is enabled, one request's Whisper chunks decode in order while chunks from different requests can still batch together. |
| `--audio_chunking.max_total_audio_s` | `3600` | Upper limit on one upload; you get HTTP 400 above it. It bounds a single decoded waveform, not the total across uploads; that is the next knob's job. |
| `--audio_chunking.max_concurrent_long_audio_requests` | `max_running_requests // (2 × max_concurrent_chunks)`, at least 1; `4` with the stock defaults | How many long uploads the server admits at once. A long upload past the cap gets HTTP 503 instead of queueing; short uploads are never gated. The slot is taken before the upload is decoded and returned when its chunks are done. |

The last knob is the aggregate guard: decoded waveforms held at once are at
most `max_concurrent_long_audio_requests × max_total_audio_s × 16000 × 4`
bytes (decoding itself has transient peaks above that), and long audio holds
at most
`max_concurrent_long_audio_requests × max_concurrent_chunks` engine slots at
once. The default keeps that product at half of
`--asr.engine.max_running_requests`; an explicit value whose product reaches
`max_running_requests` logs a warning at startup, since short requests would
then queue behind long audio whenever it is saturated.

The model properties are ClassVars on `WhisperASRPipelineConfig`; no
configuration path reaches them:

| Name | Value | Meaning |
|---|---|---|
| `allow_audio_chunking` | `true` | Whisper transcribes an isolated chunk correctly, so chunking is on. |
| `max_native_clip_s` | `30` | The mel-window edge. Streaming cannot chunk, so `stream=true` takes audio up to 30s and gets HTTP 400 above that. |
| `min_tail_s` | `1` | Shortest final chunk worth transcribing; if the tail would be shorter, we move the previous cut earlier to absorb it, which keeps Whisper from hallucinating on very short clips. |
| `condition_on_previous_text` | `false` | Whether Whisper serializes chunks and conditions each chunk on the preceding decoded text. Disabled chunks remain independent and can use the per-request concurrency cap. |

## Benchmarking

Use the shared SeedTTS benchmark for end-to-end concurrency, WER, latency, and throughput:

```bash
python -m benchmarks run asr/seedtts-en \
  --base-url http://127.0.0.1:8000 --model openai/whisper-base \
  --max-samples 128 --concurrency 1,2,4,8,16,32 \
  --repeats 5 --cache warm --output-dir whisper_concurrency
```

To reproduce the async-decode comparison below, resolve the pinned checkpoint and start each mode separately on the same GPU:

```bash
MODEL_REVISION=06f233fe06e710322aca913c1bc4249a0d71fce1
MODEL_PATH="$(
  hf download openai/whisper-large-v3 \
    --revision "$MODEL_REVISION" \
    --quiet
)"

CUDA_VISIBLE_DEVICES=0 sgl-omni serve \
  --model-path "$MODEL_PATH" \
  --mem-fraction-static 0.30 \
  --port 8000

# Replace the command above with this one for the synchronous baseline.
CUDA_VISIBLE_DEVICES=0 sgl-omni serve \
  --model-path "$MODEL_PATH" \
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

The async-decode comparison used the 128-sample SeedTTS EN subset on the same H200 with `openai/whisper-large-v3` in FP16 (collected with `torch.compile` enabled), one discarded warmup, and three measured repeats per concurrency. The baseline disabled async decode; all other serving settings, including the 6,144-token prefill budget, were identical.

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
- `verbose_json` returns a single segment spanning the audio duration. `srt` and
  `vtt` are supported for non-streaming requests; `stream=true` returns HTTP 400.
- Encoder CUDA Graph is enabled by default and requires SGLang generation CUDA
  Graph. Validate the selected buckets before production use.
- Audio encoding runs before LM admission by default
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
- First startup captures CUDA graphs; enabling `stages.asr.engine.enable_torch_compile` can add several minutes to first startup.
- The endpoint accepts one uploaded file per request.
- Audio is resampled to 16 kHz before transcription.
- `prompt` conditions decoding via Whisper prev-context tokens. Only the last
  223 prompt tokens are kept (224 prev-context tokens including
  `<|startofprev|>`) — fewer when `max_new_tokens` is large, since prompt,
  task prefix, and output share Whisper's 448-token decoder context.
  `max_new_tokens` is likewise clamped to that context. The prompt must not
  contain Whisper special tokens.
