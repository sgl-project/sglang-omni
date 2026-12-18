# Zonos3

[ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) is Zyphra's text-to-speech model. Generate **44.1 kHz** speech with a default voice or clone a voice from reference audio through the OpenAI-compatible `/v1/audio/speech` API.

[ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) also supports sound generation, audio chat, transcription and translation. For its launch commands and sampling defaults, see [ZONOS3-Small](#zonos3-small).

## Quick start for ZONOS3-Mini

<a id="installation"></a>

### Installation requirements

Follow the [CUDA installation guide](../get_started/installation.md), using a checkout that includes Zonos3 support. No additional model-specific dependencies are required. Make sure the server can download the model and authenticate with Hugging Face if needed.

<a id="launch-the-server"></a>

### Start the server and check readiness

```bash
sgl-omni serve \
  --model-path Zyphra/ZONOS3-Mini \
  --port 8000
```

In another terminal, check readiness after the weights load:

```bash
curl -fS http://localhost:8000/health
```

Continue when this returns HTTP 200 with `"status": "healthy"`. During startup it may return HTTP 503 or refuse the connection; check the server logs and retry once initialization finishes.

<a id="synthesizing-speech"></a>

### Generate output.wav with the default voice

No reference audio is required. Send text to the running server:

```bash
curl -fS -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "SGLang-Omni is a great project!"
  }' \
  --output output.wav
```

The response is a complete WAV file containing 44.1 kHz mono speech. Open `output.wav` in an audio player.

## Voice cloning

Add `references` to the same request to use a reference voice. **No transcript is needed.** ZONOS3-Mini accepts at most one reference clip, at least **0.5 seconds** long. By default, clips longer than **60 seconds** are truncated to their first 60 seconds.

```json
{
  "input": "SGLang-Omni is a great project!",
  "references": [{
    "audio_path": "https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval-mini/resolve/main/en/prompt-wavs/common_voice_en_10119832.wav"
  }]
}
```

For reference formats and the `ref_audio` shorthand, see [Voice Cloning](../basic_usage/tts.md#voice-cloning); for server-visible local paths and remote URL access, see [media access rules](../basic_usage/tts.md#start-a-tts-server).

## Streaming

Add `"stream": true` and `"response_format": "pcm"` to either request above to receive audio while generation is still running.

Use the shared [streaming examples](../basic_usage/tts.md#raw-wav-and-pcm) or [Python streaming client](../basic_usage/tts.md#python-streaming-client) with the request fields above. Zonos3 outputs **44.1 kHz, signed 16-bit little-endian mono PCM**. The Python client reads the sample rate from the response headers and supports this format.

Streaming PCM can differ from non-streaming WAV even with the same seed. On Mini the first chunk targets 0.8 s of playback. Time to first audio depends on the server load.

<a id="generation-parameters"></a>

## ZONOS3-Mini options

Add these fields to the JSON request as needed:

| Parameter | Default | Usage |
|---|---|---|
| `max_new_tokens` | `2048` | Positive generation budget in **delay-pattern rows**, not text tokens or seconds. |
| `temperature` | `0.75` | Nonnegative; `0` selects greedy decoding. |
| `top_k` | `80` | Top-k sampling; integer from `1` to `4098`. |
| `top_p` | `0.69` | Applied after top-k; must be in `(0, 1]`. |
| `seed` | unset | Integer sampling seed; omitted requests draw a random seed. |
| `repetition_penalty` | `2.4` | Must be at least `1.0`; `1.0` disables the penalty. |

Text, reference audio, and the generation budget must fit the server's default 8192-row context window. The generation budget is an upper limit, not a requested audio duration. Shared fields are documented in [Request Parameters](../basic_usage/tts.md#request-parameters).

## ZONOS3-Small

The [ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) chat checkpoint supports speech and sound generation, transcription, translation and audio chat. Point the server at a prepared serving directory or a complete HF export with `serving/` metadata. The export uses the `Zyphra/ZONOS3-Mini` autoencoder, which must be available locally or accessible through Hugging Face.

```bash
sgl-omni serve --model-path Zyphra/ZONOS3-Small --port 8000
```

For the bf16 Small checkpoint, expose two H100 GPUs or one H200. On H100 the engine runs with tensor parallelism across both GPUs. Preprocessing runs on GPU 0 and the vocoder on GPU 1. On H200 all three stages share GPU 0. On the two-rank H100 layout, pass `--preprocessing.gpu 1 --vocoder.gpu 0` to swap the codec stages. If you override tensor parallelism, set the engine device list and process placement together. To run on a single GPU with sufficient memory, expose just that device before starting the server.

`/v1/audio/speech` synthesizes speech as above; `instructions` describes the voice or delivery. Other tasks and views go in `stage_params.preprocessing`:

| Option | Effect |
|---|---|
| `task` | `tts` (default), `generate` (sound from a description in `input`), `continue_audio` (continue `audio`, or generate unprompted), `asr`, `translate`, `chat`, `caption`, `continue_text` |
| `descriptions` | Voice or style descriptions; `"Create a voice: ..."` designs a voice |
| `chunks` | Text arriving in pieces, each voiced as its own span; a chunk object may carry `ahead`, a preview of the words that follow |
| `turns` | One exchange per speaker turn: `[{"speaker": 1, "text": "..."}, ...]`, with one reference per speaker |
| `history`, `speaker` | Earlier turns (`speaker`, `text`, and optionally the turn's audio) and the target's speaker number |
| `pauses` | Read `[pause:<seconds>]` in the text as a pause (synthesis), or mark pauses in the transcript (transcription) |
| `audio`, `audio_chunks`, `transcripts`, `is_final` | The clip to transcribe, translate or continue; or audio arriving in pieces with the transcripts already produced |
| `instructions`, `speaker_labels`, `target_language` | Transcription instructions used as written, `[speaker:k]` labels, and the translation target |
| `messages` | Chat turns: user text and audio, and the assistant's earlier answers. A user turn given as content parts keeps their order, so text and clips can alternate |
| `top_logprobs` | With `N` in `[1, 100]`, each sampled text token reports its log-probability and the `N` likeliest tokens at temperature 1, in `choices[0].logprobs.content` of a non-streamed `/v1/chat/completions` response; the last entry is the end token, with empty text |
| `min_seconds` | `continue_audio` and `generate`: the audio cannot end before this length. Raw audio was trained as whole segments, so without it a continuation of a finished sentence usually ends within a few frames |
| `reference_cfg`, `instruction_cfg`, `tag_cfg` | `tts`: classifier-free guidance scales, in `[1, 5]` (`1`, the default, is off), toward the voice references, the descriptions and instructions, and the expressive bracket tags of the text |

References that share a `speaker` number are clips of one voice: the server joins them into that speaker's one reference, as training joins a speaker's spans (each clip but the last loses its final frame, which reads as the audio ending; the transcripts go along only when every clip has one). A reference without `speaker` is speaker `k` for the `k`-th reference. Each clip counts up to `max_reference_seconds` (60 s), and all references together up to 240 s, the longest reference budget of training.

Each guidance scale above 1 whose condition the request has adds a twin: the same prompt without the references (`reference_cfg`), without the descriptions and instructions (`instruction_cfg`), or with the text's expressive tags removed (`tag_cfg`; `[speaker:k]`, backchannel and `[pause:s]` tags stay, and later streamed chunks or turns reach the twin as the request's own rows, tags included). The twins enter the queue behind the request and decode in step with it; each audio row is drawn from `full + Σ (scale − 1) · (full − twin)` of the soft-capped logits (`twin + scale · (full − twin)` for one twin), and every twin is fed the row the request drew. Each twin takes one more engine slot. A twin that the scheduler admits in a different prefill is dropped and the request goes on without that guidance (the server logs it).

For `tts` without `max_new_tokens`, the server estimates a budget of 4 seconds plus 1 second per 5 characters (wide characters count as 3 and spaces as 0.5), 2 seconds per bracket tag and the duration of each pause up to 5 seconds. It also allows for audio codec overhead and scripted text, up to the server limit of 2048 rows. Set `max_new_tokens` explicitly for a longer budget.

ZONOS3-Small defaults to audio temperature `1.2`, `top_k` `240` and `top_p` `0.8`. Keep these defaults when starting out. Greedy audio decoding (`temperature=0`) or a lower `top_p` can keep selecting silence until the budget runs out, especially without a reference voice.

Text tasks return text through `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/chat/completions` and `/generate`. Multi-speaker text marks each turn with `[speaker:k]`; reference `k` is the voice of speaker `k`.

`/v1/chat/completions` serves every task. For a task other than `chat` or `caption`, the last message carries the input: its text, and its first `input_audio` part as the clip; voice references go in `stage_params.preprocessing.references` as `{"data": <base64>, "media_type": "audio/wav", "text": <optional transcript>}`. With `"stream": true` and `"modalities": ["text", "audio"]`, text arrives as `delta.content` as it is sampled and audio as `delta.audio.data` chunks in the requested `audio.format` (`pcm` is 16-bit 44.1 kHz mono):

```bash
curl -N http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "stream": true, "modalities": ["text", "audio"], "audio": {"format": "pcm"},
  "messages": [{"role": "user", "content": "The council will reconvene at dawn."}],
  "stage_params": {"preprocessing": {"task": "tts", "descriptions": ["Deep, slow and authoritative"]}}
}'
```

### Text-only serving with a DFlash draft

Use a compatible DFlash or DFlash2 draft to accelerate greedy text generation. The server downloads the pinned DFlash2 draft when you opt in.

```bash
sgl-omni serve --model-path Zyphra/ZONOS3-Small --port 8000 \
    --tts_engine.engine.speculative_algorithm DFLASH \
    --tts_engine.engine.speculative_draft_model_path wilsonzheng0327/Zonos3-Small-DFlash2-draft
```

Speculative decoding is **off by default**. A drafted server supports only greedy text output (`asr`, `translate`, `chat`, `caption` and `continue_text`). Text tasks default to temperature 0. Audio input is supported.

Use a separate server without a draft for speech, sound, scripted text, guidance (any of `reference_cfg`, `instruction_cfg` or `tag_cfg` above 1), `top_logprobs` above 0, or text sampling above temperature 0. There is no per-request fallback. Unsupported requests return HTTP 400. For a chat stream whose HTTP headers have already been sent, read the SSE error event with `error.code` 400 followed by `[DONE]`.

On **one H200** (TP=1) the bf16 target and draft share the GPU with the codec. The default engine memory fraction of 0.88 leaves room for four active requests. Higher client concurrency queues requests and can be slower than ordinary decoding. On a dedicated H200, append both flags below to the DFlash command to run up to 12 requests at once. This uses more GPU memory.

```bash
--tts_engine.gpu_memory_fraction 0.91 --tts_engine.engine.max_running_requests 12
```

On **two H100s** (TP=2) the default draft limit is 12 active requests. On **two H200s** with TP=2 it is 32. Greedy answers can differ across batch sizes and between ordinary and speculative decoding because of small differences in logits.

**Two-GPU measurements**

The following results use the DFlash2 draft [wilsonzheng0327/Zonos3-Small-DFlash2-draft](https://huggingface.co/wilsonzheng0327/Zonos3-Small-DFlash2-draft), TP=2, CUDA graphs, closed-loop clients after one warm pass, `max_tokens` 512. Chat answers 100 UltraChat prompts and ASR transcribes 200 LibriSpeech clips. Each cell is output tokens per second with the draft, and in parentheses its speedup over the same server without one:

| Workload | GPUs | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Chat | 2x H200 | 372 (2.36x) | 917 (2.11x) | 1356 (2.10x) | 1950 (2.06x) | 2389 (3.18x) |
| ASR | 2x H200 | 404 (2.89x) | 852 (2.34x) | 1163 (2.18x) | 1575 (2.10x) | 1934 (1.97x) |
| Chat | 2x H100 | 333 (2.22x) | 779 (1.96x) | 1081 (1.89x) | 1411 (1.77x) | 1300 (1.63x) |
| ASR | 2x H100 | 361 (2.64x) | 764 (2.22x) | 1076 (2.10x) | 1355 (1.92x) | 1349 (1.54x) |

Without the draft, chat at 32 requests runs slower than at 16 (752 and 947 tokens per second on H200), which inflates the H200 chat speedup at 32. LibriSpeech WER is 2.2-2.3% with and without the draft.

## Next steps

Use the shared [Python requests](../basic_usage/tts.md#python), [OpenAI Python SDK](../basic_usage/tts.md#openai-python-sdk), and [Python streaming client](../basic_usage/tts.md#python-streaming-client) examples with the ID of the model you launched. Remove the Qwen-specific `language` field; omit `voice` in HTTP requests or use `voice="default"` in the SDK.

## ZONOS3-Mini benchmark results

SeedTTS EN voice cloning (1088 samples), one H100 per server, concurrency 16, default server and sampling settings, no request seed, scored with Qwen3-ASR-1.7B. Values are means of 30 passes: six per warm server on five GPUs. SIM is WavLM-large speaker similarity to the reference, in percentage points.

| Mode | WER (corpus) | WER, samples ≤50% | Samples above 50% WER | SIM | RTF mean | Throughput (qps) | First audio (s) |
|---|---|---|---|---|---|---|---|
| Non-streaming | 3.03% | 1.26% | 21.1 | 50.8 | 0.060 | 55.67 | - |
| Streaming | 3.13% | 1.25% | 22.2 | 50.8 | 0.070 | 48.03 | 0.14 |

Corpus WER includes all scored samples. The filtered WER excludes individual samples above 50% WER and is diagnostic only; `21.1` and `22.2` are mean counts across passes. First audio measures the wait for the first audio payload, not its playback duration. See the [TTS benchmark guide](../developer_reference/tts_bench.md) for RTF, throughput, and other metric definitions.

Throughput by concurrency on the same H100 setup: one pass per level, except concurrency 16, which repeats the 30-pass means above.

| Concurrency | 1 | 4 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| Non-streaming (qps) | 9.05 | 25.61 | 55.67 | 70.32 | 74.35 |
| Streaming (qps) | 8.54 | 23.22 | 48.03 | 57.97 | 61.66 |
| Streaming first audio (s) | 0.057 | 0.078 | 0.140 | 0.221 | 0.264 |

The original runs did not record an immutable checkpoint revision. Treat these figures as historical measurements for Mini.
