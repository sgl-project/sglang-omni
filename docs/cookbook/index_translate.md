# Index-Translate Omni and Index-Echo

The [Index-Translate family](https://github.com/bilibili/Index-Translate) ships three native layouts. Serve one complete checkpoint on a single NVIDIA GPU. All sizes below use the Qwen3.5 decoder in SGLang.

| Checkpoint under `IndexTeam/` | Sizes | Task |
|---|---|---|
| `Index-Translate-omni-` | `2B`, `9B`, `35B` | Text and image translation, English and Chinese ASR, speech translation between the two languages |
| `Index-Echo-S2TT-` | `2B`, `9B` | Bilingual subtitles with model-generated timestamps |
| `Index-Echo-S2ST-` | `2B`, `9B` | Speech translation with source-speaker conditioning and 24 kHz output |

Each package also has an `-FP8` release, such as `Index-Translate-omni-35B-FP8`. FP8 needs an Ada, Hopper or newer GPU. The `-FP4` (NVFP4) and `-GGUF` releases are not supported.

## Launch

Follow [Installation](../get_started/installation.md). Pass the package root, including its manifest, processor assets and weights. The nested language directory alone omits the audio connector and other modality-specific parameters.

```bash
sgl-omni serve \
  --model-path IndexTeam/Index-Translate-omni-2B \
  --host 127.0.0.1 --port 8000
```

The default configuration uses one GPU and keeps the weights in the format of the package. Each multimodal prompt runs in a single prefill. The same audio placeholder IDs can correspond to different recordings, so the translation engine disables prefix caching.

For the Omni and subtitle packages, the KV pool holds a full 8192-token context for each of 16 running requests. A request is admitted only when the pool has room for its whole output limit. On a small GPU, lower the pool with `--translate.engine.max_total_tokens`.

On startup the translation engine captures CUDA graphs for prefills of up to 2048 tokens. Longer prefills still work, without a graph. Add `--translate.engine.cuda_graph_backend_prefill disabled` to start faster and save up to about 1 GB of GPU memory.

### Text translation with the MTP layer

`Index-Translate-omni-9B` carries an MTP layer that can draft tokens. It speeds up text translation and slows down speech, so it is off by default. Turn it on for a server that mostly translates text:

```bash
sgl-omni serve \
  --model-path IndexTeam/Index-Translate-omni-9B \
  --translate.engine.revision 9815a970b71f961064a4605fe4a6f6dd927f7769 \
  --translate.engine.speculative_algorithm NEXTN \
  --translate.engine.speculative_num_steps 1
```

`Index-Echo-S2TT-2B` carries the layer as well, but its drafts are rejected too often to help subtitles. The other packages have no MTP layer, and the server refuses to start with this option.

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

For non-streaming transcription, the service splits recordings longer than 60 seconds at low-energy boundaries, runs up to two chunks per file at once and joins them in order. The output budget applies to each chunk. For compressed files such as M4A, make the [FFmpeg shared libraries required by TorchCodec](https://github.com/pytorch/torchcodec#installing-torchcodec) available to the server process. For streaming transcription and speech translation, the default recognizer processes long recordings in order, also using windows of up to 60 seconds. Each pass has an 8192-token context. For longer speech, check `finish_reason` with `response_format=verbose_json` and increase `max_new_tokens` if necessary.

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@Voxt/testdata/eval/en-4.wav -F language=en
curl --fail-with-body http://127.0.0.1:8000/v1/audio/translations \
  -F file=@Voxt/testdata/eval/zh-plain-1.wav -F language=zh
```

During default transcription the 2B and 9B models suppress a standalone newline that can start a translation. The 35B model uses newlines between sentences. Default transcription suppresses an initial `[` to discourage timestamps. Default Chinese speech recognition uses a repetition penalty of 1.02 on 9B and 1.01 on 35B. Setting `repetition_penalty` explicitly on a transcription overrides this value. The short repetition guard allows consecutive digits. Repeating patterns of 12 or more tokens can still trigger loop protection. Check long numbers against the recording. The processor shortens trailing silence of at least one second to 250 ms before encoding. It preserves the reported input duration and leaves entirely quiet recordings intact. The 2B recognizer keeps half a second of context on each side when the recording consists mostly of quiet margins of at least one second each. Before trimming these margins, Silero checks the parts that would be discarded. If either contains speech, both margins are retained. The 9B and 35B recognizers raise the peak to 0.1 for very quiet speech above the silence threshold and below 0.01.

Default speech translation joins the transcript and translates it in a single text pass on the same decoder. This helps retain multiple sentences. It also delays the first translated token and can carry recognition mistakes into the translation. Streaming returns only the translation. Chat token counts include both passes. The audio endpoint reports the source language and audio duration. The decoder reserves at least 256 tokens per source window if space permits, and a higher requested limit applies to both recognition and translation. By default the text pass allows up to 4096 tokens. An explicit `max_new_tokens` limits the translation. A length stop in either pass marks the result as truncated.

For direct audio generation, send a custom `prompt` or one chat message with `input_audio` and `text` parts. Each audio part supplies one `<audio>` placeholder. The server returns the original model output, bypassing the two passes, silence trimming and the default newline and repetition guards.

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

Restart with `--model-path IndexTeam/Index-Echo-S2ST-2B`. Use a recording you have permission to dub, up to 30 seconds. The translator recognizes Chinese, English or Japanese speech. Choose a different target from `en`, `zh`, `es`, `ja` and `ko`. The source-language check uses the generated transcript. For Japanese targets the bridge skips the same-language rejection because a mixed transcript can contain kana. The example uses the two helpers above.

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

On an NVIDIA GPU the speech model serves with the [Fun-CosyVoice3 draft](fun_cosyvoice3.md#speculative-decoding) by default, because the package contains the same speech language model. This holds when `--model-path` is the Hugging Face name or a cache snapshot of it. Add `--tts_engine.engine.disable_speculative_decoding true` to serve without it. For a local copy of the package, add `--tts_engine.engine.speculative_algorithm DSPARK --tts_engine.engine.speculative_draft_model_path wilsonzheng0327/Fun-CosyVoice3-0.5B-2512-dspark`.

For streaming speech, the vocoder reuses previous Flow frames within each request. It caps the prefix cache at 12 GiB and reduces the allocation when there is less free memory. Capturing the CUDA graphs adds startup time. For a smaller working set, launch with `--vocoder.factory.flow_prefix_cache_gb 0 --vocoder.factory.enable_flow_prefix_cuda_graph false`.

Very quiet inputs receive the same gain for recognition and synthesis. The translator and synthesizer use the same utterance. When a quiet margin lasts at least a second, the server keeps about 250 ms at the beginning. At the end it keeps 250 ms on 2B and 500 ms on 9B. It compares the RMS level of each 40 ms frame with the loudest frame, using a threshold 25 dB below that level. If Silero detects speech in either part that would be discarded, both stages keep the full utterance. Internal pauses are preserved.

For English dubbing, the 2B model can repeat the source transcript on the translation line. After the transcript line, the decoder suppresses tokens containing Chinese characters, Japanese kana or Korean syllables. Check names and quoted words in the translation.

The service generates a transcript and translation, reuses the audio embeddings to extract the target hidden states, and projects them into the bundled CosyVoice3 language model. A translation that hits the output limit is rejected before synthesis. Increase `max_tokens` or supply a shorter clip. A target that exceeds the bridge's 512 positions cannot be synthesized. The native 2B distributed checkpoint loader checks the published metadata digest before loading tensor shards.
