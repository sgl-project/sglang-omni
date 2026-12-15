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

The returned `text` keeps the model's line breaks and timestamps. The `language` form field is a source-language hint used by the shared endpoint. The transcription route also accepts the model: on `/v1/audio/transcriptions`, the `language` field selects the model's target translation language (`en`, `zh`, `ja`, `es`, `ar`, `ko`, or `pt`).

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

All three pipelines are non-streaming and decode greedily by default. Index-Echo S2TT and Index-Translate-Omni do not implement realtime sessions.
