# Index-Translate

The [Index-Translate](https://huggingface.co/collections/IndexTeam/index-translate) family from bilibili provides speech translation, multilingual text and image translation, and dubbing. The checkpoints in this family are component packages rather than single Hugging Face checkpoints. SGLang-Omni creates an SGLang-loadable view under the package directory on first use and leaves the original files untouched; the package directory must be writable.

| Checkpoint | Task | API | Pipeline |
|---|---|---|---|
| Index-Echo-S2TT-2B, Index-Echo-S2TT-9B-FP8 | Speech to text with sentence timestamps | `/v1/audio/translations`, `/v1/audio/transcriptions` | Single AR stage using the Qwen3-Omni audio tower, audio connector and Qwen3.5 decoder |
| Index-Translate-Omni 2B-FP8, 9B-FP8, 35B-A3B FP8 | Text, audio or image to text | `/v1/chat/completions` for text and image; audio endpoints for speech | Five-stage pipeline: preprocessing, image encoder, audio encoder, merge, language-only thinker |
| Index-Echo-S2ST-2B, Index-Echo-S2ST-9B | Speech to translated speech and text | `/generate` | Serialized stage wrapping the released PyTorch ST LM, Hidden2CV and CosyVoice3 pipeline |

All checkpoints are Apache-2.0. The model cards are linked from the [Index-Translate collection](https://huggingface.co/collections/IndexTeam/index-translate) and the [ModelScope collection](https://www.modelscope.cn/collections/IndexTeam/Index-Translate).

## Prerequisites

Install SGLang-Omni by following [Installation](../get_started/installation.md). Download the component package into a local directory; `--model-path` must point at that directory, not at a Hugging Face repository id.

Index-Echo S2ST also runs the released PyTorch package and needs its extra dependencies plus `ffmpeg` on `PATH`:

```bash
pip install -e ".[index-s2st]"
```

Index-Echo S2TT and Index-Translate-Omni need no packages beyond the base installation.

## Serve

Index-Echo S2TT uses a single AR stage. Start the 2B package with:

```bash
sgl-omni serve \
  --config examples/configs/index_echo_2b.yaml \
  --model-path /path/to/Index-Echo-S2TT-2B \
  --port 8000
```

The 9B FP8 package uses `examples/configs/index_echo_9b_fp8.yaml` and one running request. It needs a higher static memory fraction because the FP8 weights occupy most of a 16 GB card.

Index-Translate-Omni uses the five-stage split pipeline. Start the 2B, 9B or 35B FP8 package with the matching config:

```bash
sgl-omni serve \
  --config examples/configs/index_omni_2b_fp8.yaml \
  --model-path /path/to/Index-Translate-omni-2B-FP8 \
  --port 8002
```

The example configs set the measured vision, audio and thinker memory fractions. Use `examples/configs/index_omni_9b_fp8.yaml` or `examples/configs/index_omni_35b_fp8.yaml` for the larger packages.

Index-Echo S2ST uses one serialized GPU stage:

```bash
sgl-omni serve \
  --config examples/configs/index_s2st_2b.yaml \
  --model-path /path/to/Index-Echo-S2ST-2B \
  --port 8004
```

The 2B package fits a 16 GB card. The 9B package uses `examples/configs/index_s2st_9b.yaml` and needs at least 24 GB of VRAM per its model card.

## Speech Translation

Index-Echo S2TT writes bilingual subtitles: one timestamp line, the source transcript line, and the target translation line per sentence. The translation endpoint targets English:

```bash
curl -X POST http://localhost:8000/v1/audio/translations \
  -F file=@input.wav \
  -F language=zh \
  -F response_format=json
```

The returned `text` keeps the model's line breaks and timestamps. The `language` form field is a source-language hint used by the shared endpoint. The transcription route also accepts the model: on `/v1/audio/transcriptions`, the `language` field selects the model's target translation language. The released Index-Echo interface documents English, Japanese, and Spanish targets; other target codes are rejected with HTTP 400.

## Omni Requests

Text and image requests use the chat completions endpoint. A text translation request looks like:

```bash
curl -X POST http://localhost:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "index-translate-omni",
    "messages": [{"role": "user", "content": "将下面这句话翻译成英文：人工智能正在改变内容创作的方式。"}],
    "max_tokens": 64
  }'
```

Image translation takes an image content part and a text instruction:

```bash
curl -X POST http://localhost:8002/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "index-translate-omni",
    "messages": [{"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,<IMAGE_BASE64>"}},
      {"type": "text", "text": "将图片中的文字翻译成中文。"}
    ]}],
    "max_tokens": 64
  }'
```

Audio requests use the shared audio endpoints. Pass the instruction in `prompt` with an `<audio>` marker, and set the target language in the instruction text:

```bash
curl -X POST http://localhost:8002/v1/audio/translations \
  -F file=@question.wav \
  -F language=en \
  --form-string $'prompt=<audio>\nTranscribe the speech and translate it into Chinese.' \
  -F response_format=json \
  -F max_new_tokens=128
```

One request carries either image or audio, not both. The model card treats them as separate tasks, and a mixed request is rejected before encoding. Audio is accepted up to 120 seconds.

## Speech to Speech

Index-Echo S2ST takes one recording through `/generate` and returns the target text plus a base64 WAV. Set `stage_params.s2st.target_language`; the source language is inferred from the recording. The supported directions cover Chinese, Japanese and English sources with English, Spanish, Japanese, Korean and Chinese targets, excluding same-language pairs.

```bash
curl -X POST http://localhost:8004/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "/path/to/input_en.wav",
    "stage_params": {"s2st": {"target_language": "zh"}},
    "return_logprob": false
  }'
```

The request is serialized: one synthesis runs at a time, and other callers wait. The adapter does not provide streaming.

## Pipeline Notes

Index-Echo S2TT stays a single AR stage. Its warm audio encoding and preprocessing are a small part of decode time, and the split prototype did not justify another process hop.

Index-Translate-Omni runs the preprocessing and aggregation stages on CPU and the encoders and language-only thinker on one GPU by default. The thinker rejects radix-cache reuse because the Qwen3.5 hybrid linear-attention state is not part of the attention KV cache. The 9B package has little KV headroom on a 16 GB card; raise the context only with enough free memory.

Index-Echo S2ST wraps the released PyTorch pipeline rather than reimplementing Hidden2CV and CosyVoice3 on SGLang. It needs its optional dependencies and a writable temporary directory for audio inputs sent as data URIs or URLs.

Omni image references and S2ST audio inputs follow the server's `--allowed-local-media-path` and `--allowed-media-domain` policy; redirect targets are checked. Remote image downloads, S2ST remote audio and submitted audio data are capped at 64 MiB by default. Override the caps with `stages.preprocessing.factory.max_image_bytes` and `stages.s2st.factory.max_audio_bytes`.

All three pipelines are non-streaming and decode greedily by default. Index-Echo S2TT and Index-Translate-Omni build SGLang sampling parameters from temperature, top_p, top_k, min_p, repetition_penalty, presence_penalty, frequency_penalty, and seed when a request supplies them; unsupported sampling options such as stop, stop_token_ids, and stage_sampling are rejected with HTTP 400. Index-Echo S2TT and Index-Translate-Omni do not implement realtime sessions.

## Validation

Smoke validation ran on 2026-12-15 on one NVIDIA RTX 6000D (85,651 MiB, compute capability 12.0 / SM120), driver 615.78.08, Python 3.12.11, PyTorch 2.14.1+cu130, SGLang 1.0.0, and Transformers 5.19.0. The checkpoints were the published IndexTeam packages downloaded from ModelScope. The Index-Echo-S2ST-9B package reports version `1.0.0-ml-s2full12-v4rft-9b59`. These are smoke checks, not dataset accuracy or throughput benchmarks.

Each check required HTTP 200 and textual output consistent with the request. S2ST checks additionally required a nonempty WAV and the requested target language. The Omni 2B audio request hit the 256-token limit with repeated text; the table records that behavior rather than counting it as a quality pass.

The focused Omni comparison against the official Hugging Face reference matched prompt token IDs in 14/14 2B and 9/9 9B cases, encoder outputs in all 11 2B and 6 9B audio cases and both image cases per size, and generated text exactly in 10/14 2B and 4/9 9B cases; the remaining text outputs differed from the reference.

| Model | Launch | Input and observed output |
|---|---|---|
| Index-Echo-S2TT-2B | `sgl-omni serve --model-path <checkpoint>` | 6 s Chinese speech through `/v1/audio/translations` returned timestamped `嗯，如果说想去看美丽的风景啊，当然有啦。` and `Well, if you want to see beautiful scenery, of course there is.` |
| Index-Echo-S2TT-9B-FP8 | `examples/configs/index_echo_9b_fp8.yaml` | The same 6 s input returned timestamped `If you want to see beautiful scenery, of course there is!` without request errors |
| Index-Translate-Omni 2B-FP8 | `examples/configs/index_omni_2b_fp8.yaml` | Text returned `Artificial intelligence is changing the way content is created.`; the 512x512 text image returned `人工智能正在改变世界。`; the 6 s audio request returned HTTP 200 but hit the 256-token repetition budget, so it is not a quality pass |
| Index-Translate-Omni 9B-FP8 | `examples/configs/index_omni_9b_fp8.yaml` | Text and image returned the same expected translations; the 6 s audio request returned `嗯，如果说想去看美丽的风景啊，当然有啦。嗯，像之前电影当中的，` and `Well, if you want to see beautiful scenery, of course there is. Like in the movie,` |
| Index-Translate-Omni 35B-A3B FP8 | `examples/configs/index_omni_35b_fp8.yaml` | Text returned `Artificial intelligence is changing the way content is created.`; the image returned `人工智能正在改变世界。`; the audio returned `嗯，如果说想去看美丽的风景啊，当然有啦。嗯，像之前电影当中的，` and `Well, if you want to see beautiful scenery, of course there is. Like in the previous movie,` |
| Index-Echo-S2ST-9B | `sgl-omni serve --model-path <checkpoint>` | Loaded in 37.4 s with 23.7 GiB GPU memory; `/generate` on the package sample `samples/input_en.wav` with target `en` returned `I saw many brands in China that still haven't appeared in Russia.` plus a 247,724-byte WAV in 4.00 s; `samples/input_zh.wav` with target `zh` returned `而且注意看，它俩会因为磁力而啪的一声吸在一起。` plus a 182,444-byte WAV in 2.37 s |

Index-Echo-S2ST-2B was smoke-tested in the earlier integration on one 16 GB RTX 5080 with the released PyTorch package; this branch's shared S2ST runtime path was revalidated with 9B on the RTX 6000D. The same-language pair rejection was also exercised for S2ST and returned the expected explicit request error.
