# Index-Translate Omni and Index-Echo

The [Index-Translate family](https://github.com/bilibili/Index-Translate) ships three native layouts. Serve one complete checkpoint on a single NVIDIA GPU. All sizes below use the Qwen3.5 decoder in SGLang.

| Checkpoint under `IndexTeam/` | Sizes | Task |
|---|---|---|
| `Index-Translate-omni-` | `2B`, `9B`, `35B` | Text and image translation, English and Chinese ASR, speech translation between the two languages |
| `Index-Echo-S2TT-` | `2B`, `9B` | Bilingual subtitles with model-generated timestamps |
| `Index-Echo-S2ST-` | `2B`, `9B` | Speech translation with source-speaker conditioning and 24 kHz output |

## Launch

Follow [Installation](../get_started/installation.md). Pass the package root, including its manifest, processor assets and weights. The nested language directory alone omits the audio connector and other modality-specific parameters.

```bash
sgl-omni serve \
  --model-path IndexTeam/Index-Translate-omni-2B \
  --host 127.0.0.1 --port 8000
```

The default configuration uses BF16 and one GPU. Each multimodal prompt runs in a single prefill. The same audio placeholder IDs can correspond to different recordings, so the translation engine disables prefix caching.

## Text, image and audio

Use `/v1/chat/completions` with a translation instruction and a text message or an `image_url` part. Send images and audio in separate requests. The example reads the model name from the server and works with a local checkpoint path as well.

```python
from pathlib import Path

import requests

base = "http://127.0.0.1:8000/v1"
model = requests.get(base + "/models", timeout=10).json()["data"][0]["id"]


def chat(content, **options):
    response = requests.post(
        base + "/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            **options,
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]


print(chat("Translate into Chinese. The last train leaves at 8 pm.")["content"])
```

Use `language` for the source language. On the Omni models, `en` selects English ASR or translation to Chinese and `zh` selects Chinese ASR or translation to English. The default source is Chinese. The default upload limit is 300 seconds.

For non-streaming transcription, the service splits recordings longer than 60 seconds at low-energy boundaries, runs up to two chunks per file at once and joins them in order. The output budget applies to each chunk. For compressed files such as M4A, make the [FFmpeg shared libraries required by TorchCodec](https://github.com/pytorch/torchcodec#installing-torchcodec) available to the server process. Streaming transcription and speech translation use a single 8192-token context. Check the output budget on long recordings, especially when requesting both the transcript and its translation.

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@Voxt/testdata/eval/en-4.wav -F language=en
curl --fail-with-body http://127.0.0.1:8000/v1/audio/translations \
  -F file=@Voxt/testdata/eval/zh-plain-1.wav -F language=zh
```

The default transcription instruction asks for a single language. During decoding the server suppresses the standalone newline token that can start a translation. English ASR on 35B keeps this token to separate sentences. A custom prompt bypasses the line-break and repetition guards.

With the default translation instruction, the model writes source and target lines and the server returns the target lines. To see the original model response to a custom instruction, send one user message with `input_audio` and `text` parts. Each audio part supplies one `<audio>` placeholder.

## Bilingual subtitles

Restart the server with `--model-path IndexTeam/Index-Echo-S2TT-2B`. The 2B package translates from Chinese into English, Spanish or Japanese. The 9B inference script also defines Korean, Portuguese and Arabic targets and English to Chinese.

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/audio/translations \
  -F file=@Voxt/testdata/eval/zh-plain-1.wav -F language=zh -F response_format=srt
```

The form endpoint defaults to English for Chinese speech. Use `vtt` for WebVTT or `verbose_json` for segment times in seconds. Silence can yield an empty subtitle file. The pipeline finds speech with Silero VAD, decodes successive windows of up to 60 seconds, uses the previous five windows as context and restores recording-relative times.

For another target, glossary terms or extra context, use the chat helper above with the new model name.

```python
import base64

model = requests.get(base + "/models", timeout=10).json()["data"][0]["id"]


def audio_part(path):
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}


subtitle = chat(
    [audio_part("Voxt/testdata/eval/zh-filler-2.wav")],
    stage_params={
        "translate": {
            "target_language": "es",
            "glossary": ["杭州 → Hangzhou"],
        }
    },
)
print(subtitle["content"])
```

## Dubbing

Follow the [Fun-CosyVoice3 prerequisites](fun_cosyvoice3.md#prerequisites) for the CosyVoice and Matcha-TTS checkouts and their `PYTHONPATH` entries. Install both extras with `uv pip install --prerelease=allow -e ".[fun-cosyvoice3,index-echo-s2st]"`. The Echo package includes its own synthesis checkpoint and Open JTalk dictionary.

Restart with `--model-path IndexTeam/Index-Echo-S2ST-2B`. Use a recording you have permission to dub, up to 30 seconds. The translator recognizes Chinese, English or Japanese speech. Choose a different target from `en`, `zh`, `es`, `ja` and `ko`. The example uses the two helpers above.

```python
model = requests.get(base + "/models", timeout=10).json()["data"][0]["id"]
message = chat(
    [audio_part("Voxt/testdata/eval/zh-plain-1.wav")],
    modalities=["text", "audio"],
    audio={"format": "wav"},
    seed=42,
    stage_params={"translate": {"target_language": "en"}},
)
print(message.get("content") or message["audio"].get("transcript"))
Path("dub.wav").write_bytes(base64.b64decode(message["audio"]["data"]))
```

With `stream=True`, each `delta.audio.data` contains a base64-encoded WAV chunk. Decode the chunks independently and play the samples in order. The last text delta carries the translation.

For streaming speech, the vocoder reuses previous Flow frames within each request. It caps the prefix cache at 12 GiB and reduces the allocation when there is less free memory. Capturing the CUDA graphs adds startup time. For a smaller working set, launch with `--vocoder.factory.flow_prefix_cache_gb 0 --vocoder.factory.enable_flow_prefix_cuda_graph false`.

The service generates a transcript and translation, reuses the audio embeddings to extract the target hidden states, and projects them into the bundled CosyVoice3 language model. A target that exceeds the bridge's 512 positions cannot be synthesized. The native 2B distributed checkpoint loader checks the published metadata digest before loading tensor shards.
