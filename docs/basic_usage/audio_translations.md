# Audio Translations

This guide uses [Whisper ASR](../cookbook/whisper_asr.md) as an example model
with the OpenAI-compatible `POST /v1/audio/translations` endpoint, which
translates source speech to English with Whisper. The endpoint is served only by pipelines
that declare audio-translation capability; other ASR models return an explicit
HTTP 400 instead of silently transcribing.

## Prerequisites

Install `sglang-omni` by following [Installation](../get_started/installation.md),
then download a multilingual Whisper checkpoint:

```bash
hf download openai/whisper-large-v3
```

Translation requires a multilingual, non-turbo checkpoint: `*.en` checkpoints
have no translate task, and `whisper-large-v3-turbo` was distilled without it,
so serving those checkpoints returns transcriptions regardless of endpoint.

## Launch the Server

```bash
sgl-omni serve \
  --model-path openai/whisper-large-v3 \
  --port 8000
```

## Translate Audio

```bash
curl -X POST http://localhost:8000/v1/audio/translations \
  -F model=openai/whisper-large-v3 \
  -F file=@tests/data/query_to_cars.wav \
  -F response_format=json
```

Whisper detects the source language when `language` is omitted. This optional source-language hint is an SGLang-Omni extension to OpenAI's translations schema. Whisper translates speech to English in both SGLang-Omni and the OpenAI API. For Index-Translate Omni, use `language=en` to translate English to Chinese. Its default source language is Chinese.

The translation endpoint rejects a `keyterms` array, including `[]`, with HTTP 400. The hotword field is supported for [MOSS-Transcribe-Diarize transcriptions](../cookbook/moss_transcribe_diarize.md#request-parameters).

The translation endpoint also returns HTTP 400 for `return_word_timestamps=true`. Use [Whisper beam transcriptions](../cookbook/whisper_asr.md#word-timestamps-for-each-hypothesis) for per-hypothesis word times.

## Model Support

| Model | `/v1/audio/translations` |
|---|---|
| [Whisper ASR](../cookbook/whisper_asr.md) | Supported |
| [Hy-SimulMT](../cookbook/hy_simulmt.md) | Chinese to English |
| [Index-Translate Omni](../cookbook/index_translate.md) | Chinese to English and English to Chinese |
| [Index-Echo S2TT](../cookbook/index_translate.md#bilingual-subtitles) | Bilingual subtitles, Chinese to English by default |
| [ZONOS3-Small](../cookbook/zonos3.md#zonos3-small) | Source speech to English |
| [Qwen3-ASR](../cookbook/qwen3_asr.md) | HTTP 400 |
| [Fun-ASR](../cookbook/fun_asr.md) | HTTP 400 |
| [ARK-ASR](../cookbook/arkasr.md) | HTTP 400 |
| [Nemotron 3.5 ASR](../cookbook/nemotron3_5_asr.md) | HTTP 400 |
| [MOSS-Transcribe-Diarize](../cookbook/moss_transcribe_diarize.md) | HTTP 400 |

See each model's cookbook for its transcription workflow.

## Response Formats

| `response_format` | Behavior |
|---|---|
| `json` | JSON object containing `text` |
| `verbose_json` | JSON with `task="translate"`, text, duration, and segments |
| `text` | Translated text after model-specific cleanup, with `text/plain` content type |
| `srt`, `vtt` | Whisper or Index-Echo S2TT subtitles with model-derived segment timestamps |

For a Whisper clip with translated text, `verbose_json` returns a segment spanning the clip and reports the source language by name when available. See [No-Speech and Language Probabilities](../cookbook/whisper_asr.md#no-speech-and-language-probabilities) for the optional confidence fields. Subtitle formats require a model adapter with real segment timestamps. An unsupported model returns HTTP 400 before inference.

Streaming is available with `stream=true` for `json` and `text`, using the same
SSE lifecycle as transcriptions: `transcript.text.delta` events, one
`transcript.text.done` event, then `data: [DONE]`.

Set the form field `return_spec_tokens_details=true` to include speculative decoding statistics in `sglext.spec_tokens_details` when the backend reports them. Buffered `json` and `verbose_json` responses include the field in the response body. Streams include it in the `transcript.text.done` event.

For Whisper, `return_no_speech_prob=true` requests `sglext.no_speech_prob`. `return_language_probability=true` requests `sglext.language_probability` and `sglext.language`. Available fields appear in buffered `json` and `verbose_json` responses or in the terminal `transcript.text.done` event for `json` and `text` streams.
