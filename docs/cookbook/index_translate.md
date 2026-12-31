# Index-Translate Omni and Index-Echo

The [Index-Translate family](https://github.com/bilibili/Index-Translate) ships three native layouts. Serve one complete checkpoint on a single NVIDIA GPU. All sizes below use the Qwen3.5 decoder in SGLang.

| Checkpoint under `IndexTeam/` | Sizes | Task |
|---|---|---|
| `Index-Translate-omni-` | `2B`, `9B`, `35B` | Text and image translation, English and Chinese ASR, speech translation between the two languages |
| `Index-Echo-S2TT-` | `2B`, `9B` | Bilingual subtitles with model-generated timestamps |
| `Index-Echo-S2ST-` | `2B`, `9B` | Speech translation with source-speaker conditioning and 24 kHz output |

Each package also has an `-FP8` release, such as `Index-Translate-omni-35B-FP8`. FP8 needs an Ada, Hopper or newer GPU. The `-FP4` (NVFP4) and `-GGUF` releases are not supported.

## Launch

Follow [Installation](../get_started/installation.md). The NVIDIA installation uses `silero-vad>=6.2.3,<6.3` to convert batched speech probabilities directly into timestamps. Pass the package root, including its manifest, processor assets and weights. The nested language directory alone omits the audio connector and other modality-specific parameters.

```bash
sgl-omni serve \
  --model-path IndexTeam/Index-Translate-omni-2B \
  --host 127.0.0.1 --port 8000
```

For Echo packages, use `--model-path IndexTeam/Index-Echo-S2ST-2B@<revision>` or `--translate.engine.revision <revision>` to select a snapshot. All stages share the same package revision. The optional speech draft has its own revision.

The default configuration uses one GPU and keeps the weights in the format of the package. Each multimodal prompt runs in a single prefill. The same audio placeholder IDs can correspond to different recordings, so the translation engine disables prefix caching.

For Omni and subtitles, the default KV pool holds a full 8192-token context for each of 16 running requests. The dubbing translator and speech engine each default to 16384 tokens. Admission reserves space for a request's full output limit.

Use `--translate.engine.max_total_tokens` to resize the translation pool. All three pipelines use a hybrid Qwen3.5 decoder, which cannot size its recurrent state from `kv_cache_bytes`. For the separate CosyVoice3 speech engine, set either `--tts_engine.engine.max_total_tokens` or `--tts_engine.engine.kv_cache_bytes 512MiB`. A byte budget replaces that engine's default token cap.

On startup the translation engine captures CUDA graphs for prefills of up to 2048 tokens. By default, Omni 2B and 9B start preparing inputs on arrival and group requests up to the largest captured prefill size. A longer prompt still runs as one prefill without a graph. Add `--translate.engine.cuda_graph_backend_prefill disabled` to start faster and save up to about 1 GB of GPU memory.

On NVIDIA GPUs, the BF16 Omni and Echo subtitle workers capture gated delta network (GDN) layers inside the prefill graphs when the attention backend supports it. Set `SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND=0` before starting the server to run these layers eagerly while keeping the rest of the prefill graphs.

The BF16 Omni audio encoder keeps each CUDA graph's padded shape through the output projections and removes the extra rows before inserting audio into the prompt. Padding occupies separate attention segments. The 2B and 9B schedulers wake when a pending input becomes ready.

For BF16 Omni 2B and Echo S2TT 2B on NVIDIA, the default decode graphs cover each batch size up to the configured limit when that limit is at most 16. The scheduler starts preparing incoming requests immediately and sleeps during CUDA completion waits. Explicit decode buckets take precedence. Sparse buckets or disabled decode graphs turn off these 2B completion waits and metadata replay. The prefill group size is capped at the smaller of 16 and `max_running_requests`. With FA3 for both phases, SGLang can replay the preparation of attention metadata for those exact batch sizes. Once captured, these graphs read the existing buffers directly. Set `SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW=0` to rebuild the metadata view each step or `SGLANG_ENABLE_METADATA_GLUE_GRAPH=0` to disable metadata replay.

For BF16 Omni on NVIDIA, the scheduler can group arriving requests during decode for up to 16 ms on 9B or 32 ms with the default 2B decode buckets. The latter also groups streamed translation text for 8 ms after each visible update. The first text and final flush go out immediately. When idle it only waits for companion inputs still being prepared. Speculative decoding keeps its existing admission policy.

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

By default, transcription and speech translation encode each recording as one sequence, including recordings longer than 60 seconds. Every audio token can attend to the full clip. Batching keeps the recordings separate. The encoder's convolution blocks do not set attention boundaries. For compressed files such as M4A, make the [FFmpeg shared libraries required by TorchCodec](https://github.com/pytorch/torchcodec#installing-torchcodec) available to the server process.

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@Voxt/testdata/eval/en-4.wav -F language=en
curl --fail-with-body http://127.0.0.1:8000/v1/audio/translations \
  -F file=@Voxt/testdata/eval/zh-plain-1.wav -F language=zh
```

During default transcription the 2B and 9B models suppress a standalone newline that can start a translation. The 35B model uses newlines between sentences. Default transcription suppresses an initial `[` to discourage timestamps. Default Chinese speech recognition uses a repetition penalty of 1.02 on 9B and 1.01 on 35B. Setting `repetition_penalty` explicitly on a transcription overrides this value. The short repetition guard allows consecutive digits. Repeating patterns of 12 or more tokens can still trigger loop protection. Check long numbers against the recording. The processor shortens trailing silence of at least one second to 250 ms before encoding. It preserves the reported input duration and leaves entirely quiet recordings intact. The 2B recognizer keeps half a second of context on each side when the recording consists mostly of quiet margins of at least one second each. Before trimming these margins, Silero checks the parts that would be discarded. If either contains speech, both margins are retained. The 9B and 35B recognizers raise the peak to 0.1 for very quiet speech above the silence threshold and below 0.01.

Default speech translation generates both the transcript and the translation in one autoregressive pass. The prompt requests one source and translation pair per sentence. A shorter instruction can cause the 2B model to return only a transcript. Both streaming and non-streaming responses expose only the translated lines. When the output starts with timestamps, each timestamp starts a new group of pairs. A missing translation in one group cannot shift the following pairs. Chat usage counts the whole generation, including the source lines. The audio endpoint reports the source language and audio duration.

For Omni and subtitle requests, `stage_sampling.translate` overrides the corresponding request-level sampling settings. With MTP enabled, set `return_spec_tokens_details=true` to get verification statistics for all decoded windows together.

Within the 8192-token context, the audio processor defaults to 256 new tokens. An explicit `max_new_tokens` covers the entire output. A short limit can stop generation before the first translation. For long recordings, use `response_format=verbose_json` to check `finish_reason` and raise the limit if needed. The model can also omit a sentence without hitting the limit.

To see the raw model output, send a custom `prompt` or one chat message with `input_audio` and `text` parts. Each audio part supplies one `<audio>` placeholder. An explicit instruction bypasses the default prompt, translation line selection, silence trimming and default newline and repetition guards.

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

On NVIDIA GPUs the unquantized BF16 dubbing translator uses SGLang deterministic inference with the default FA3 path. It encodes each recording separately and keeps the language model batched. This limits changes in speech conditioning when other requests enter or leave the batch. Set `--translate.engine.enable_deterministic_inference false` to batch audio encoding as well. The speech generator and vocoder can still vary with batch size and prefix reuse.

For streaming speech, the vocoder reuses previous Flow frames within each request. On NVIDIA GPUs, Echo captures additional Flow graphs for the first step, which includes each speaker's reference. When a batch containing continuation audio has already reached host memory, the vocoder sends it before queuing the next step. The default prefix cache budgets up to 20 GiB on supported NVIDIA GPUs. The pool leaves room for the largest admitted step and runtime allocations. The two classifier-free guidance rows for each speaker share that budget with other requests. When a row cannot grow, the vocoder recomputes its history for that step, which can delay the second audio packet. Set `--vocoder.factory.flow_prefix_cache_gb 12` to limit cache memory or `--vocoder.factory.flow_prefix_cache_gb 24` for many long references on an H200. Capturing the CUDA graphs adds startup time. For a smaller working set, launch with `--vocoder.factory.flow_prefix_cache_gb 0 --vocoder.factory.enable_flow_prefix_cuda_graph false`.

Both models raise the level of very quiet speaker references. The 2B translator uses that same gain. The 9B translator keeps the original level because raising it can cause a repeated transcript. The server compares the RMS level of each 40 ms frame with the loudest frame, using a threshold 25 dB below that level. When a quiet margin lasts at least a second, both stages keep about 250 ms at the beginning and 250 ms (2B) or 500 ms (9B) at the end. For a shorter quiet tail, only the speaker reference ends up to 250 ms after the last active frame. This reduces the chance that the speech decoder continues the silence before speaking. If Silero detects speech in either part that would be discarded, both stages keep the full utterance. Internal pauses and generated audio are preserved.

For English dubbing, the 2B model can repeat the source transcript on the translation line. After the transcript line, the decoder suppresses tokens containing Chinese characters, Japanese kana or Korean syllables. Check names and quoted words in the translation.

The service generates a transcript and translation, reuses the audio embeddings to extract the target hidden states, and projects them into the bundled CosyVoice3 language model. With the BF16 9B package the alignment pass can share a CUDA graph with translation requests. While the translator builds or decodes other requests, it can wait up to 20 ms to group prefills. To use the original scheduling and run alignment eagerly, add `--translate.engine.enable_return_hidden_states false`. A translation that hits the output limit is rejected before synthesis. Increase `max_tokens` or supply a shorter clip. A target that exceeds the bridge's 512 positions cannot be synthesized. The native 2B distributed checkpoint loader checks the published metadata digest before loading tensor shards.

## Ascend NPU

Follow the [Ascend NPU installation guide](../other_platforms/installation_npu.md), then start an Omni checkpoint with the BF16 example configuration:

```bash
sgl-omni serve \
  --model-path IndexTeam/Index-Translate-omni-2B \
  --config examples/configs/index_translate_npu.yaml \
  --port 8000
```

The example keeps decode and breakable prefill graphs enabled with `attention_backend: ascend`. With `stages.translate.tp_size > 1` it exports `TASK_QUEUE_ENABLE=0`, because CANN 9.1 corrupts the host heap when per-stream task queues and HCCL graph capture run together. Startup rejects TP>1 graph runs without it or with `ASCEND_LAUNCH_BLOCKING=1`.

On NPU the pipeline requests `mamba_ssm_dtype: bfloat16` (the checkpoint declares float32; CUDA keeps it), because the Ascend chunk GDN operator only accepts a BF16 SSM state. Pass `--translate.engine.mamba_ssm_dtype` to override it. GDN extend layers inside the prefill graph run eagerly because SGLang's GDN prefill-graph extend path requires CUDA; the other layers stay in the graph.

The 2B and 9B checkpoints have been run on one Ascend 910_9362; 35B runs with `tp_size: 2` on two chips (see `examples/configs/index_translate_35b_npu.yaml`). The FP8 and Echo packages have not been run on NPU.
