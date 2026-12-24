# Ming-3.0-asr-tiny

[Ming-3.0-asr-tiny](https://huggingface.co/inclusionAI/Ming-3.0-asr-tiny) transcribes Chinese and English speech through `POST /v1/audio/transcriptions`. It uses a Whisper audio encoder and a Ling V3 mixture-of-experts language model.

## Installation and Startup

Install SGLang-Omni by following [Installation](../get_started/installation.md).
For Intel GPUs, follow the [Ming-3.0-ASR-Tiny XPU recipe](../other_platforms/installation_xpu.md#ming-30-asr-tiny-speech-to-text-single-xpu).

Startup uses one GPU. Preprocessing runs on the CPU. The audio encoder and the language model share that GPU. The pipeline is preprocessing, then thinker.

```bash
sgl-omni serve --model-path inclusionAI/Ming-3.0-asr-tiny
```

In a second terminal, check `http://127.0.0.1:8000/health`. Wait for HTTP 200 before sending a request. The server returns HTTP 503 during startup.

## Transcription

From the repository root, upload the sample recording.

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@tests/data/query_to_cars.wav \
  -F response_format=json
```

The JSON response contains `how many cars are there in the picture` in its `text` field. For the [Python example](../basic_usage/asr.md#basic-transcription), replace `Qwen/Qwen3-ASR-1.7B` with `inclusionAI/Ming-3.0-asr-tiny` in the `model` field.

Ming uses the checkpoint's transcription instruction followed by the audio embeddings and skips the chat template. The endpoint strips the language label and tab from the transcript. Decoding is greedy unless you set a positive `temperature`. By default, generation stops at the end-of-text token or after 256 new tokens.

### Stream transcription

Use the [curl request and SSE event sequence](../basic_usage/asr.md#stream-transcription) or the [Python streaming client](../basic_usage/asr.md#consume-the-delta-stream) with `model` set to `inclusionAI/Ming-3.0-asr-tiny`. For streaming, set `response_format` to `json` or `text`.

Ming emits the first stable text immediately and batches later updates at 50 ms intervals by default (`--thinker.factory.stream_emit_interval_seconds`). At completion, it flushes pending text. Concatenating the deltas gives the final transcript without the language label. If generation reaches `max_new_tokens`, `transcript.text.done` contains the partial transcript and `"finish_reason":"length"`.

## Request parameters

See [ASR Model Usage](../basic_usage/asr.md#request-parameters) for the shared request fields.

### Language

`language` accepts `en` or `zh` and prefills that language label. Without `language`, the model identifies the language itself. On the sample recording, omitting `language` and setting `language=en` both return the transcript above. A Chinese recording of `明天早上八点在会议室见。` returns `明天早上八点在会议室见` with `language=zh` and also with the hint omitted. Setting `language=en` on that Chinese recording returns `<other>`. Any other language is HTTP 400.

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@tests/data/query_to_cars.wav \
  -F language=en \
  -F response_format=json
```

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@tests/data/query_to_cars.wav \
  -F language=fr
```

The second command returns HTTP 400 and `language must be one of ['en', 'zh']`.

### Prompt

`prompt` adds one line of topic or hotword context after the instruction. A prompt that contains a newline is HTTP 400.

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@tests/data/query_to_cars.wav \
  -F prompt=cars \
  -F response_format=json
```

```bash
curl -sS -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@tests/data/query_to_cars.wav \
  --form-string $'prompt=first line\nsecond line'
```

### Response formats

For non-streaming requests, `response_format` accepts `json`, `text`, and `verbose_json`. `json` is the default. `text` returns the transcript alone. `verbose_json` adds the duration and one segment covering the whole file. `srt` and `vtt` are HTTP 400 because this model does not emit word timestamps.

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@tests/data/query_to_cars.wav \
  -F language=en \
  -F response_format=text
```

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@tests/data/query_to_cars.wav \
  -F language=en \
  -F response_format=verbose_json
```

An upload longer than 30 seconds is split into 30-second clips, and the clip transcripts are joined.

## Decoding options

### DSpark decoding

On one CUDA GPU, Ming enables the [DSpark draft](https://huggingface.co/wirybeaver/Ming-3.0-asr-tiny-dspark) by default for these model paths, whether supplied through `--model-path` or a config file.

- The model ID `inclusionAI/Ming-3.0-asr-tiny`.
- A local path with a `models--inclusionAI--Ming-3.0-asr-tiny` directory component, including Hugging Face cache snapshots.

Other local copies and other platforms default to plain decoding. The draft revision is pinned in `sglang_omni/speculative/draft_registry.py`. DSpark supports greedy decoding, sampling and `repetition_penalty`. Selecting another `speculative_algorithm`, such as `NEXTN` for [MTP](#mtp-decoding), overrides DSpark.

On one Intel Arc Pro B60 the draft is opt-in through `examples/configs/ming3_asr_dspark_xpu_b60.yaml`, which serves it with ReplaySSM verify, 32 running requests and 4096-token prefills, the settings a 24 GB card needs beside the model. It is about 1.3x plain decoding at one concurrent request and slower from 32, so plain decoding stays the default there. See the [XPU recipe](../other_platforms/installation_xpu.md#ming-30-asr-tiny-speech-to-text-single-xpu).

Ming's stages load `--model-path` as a repo ID or a directory, so `inclusionAI/Ming-3.0-asr-tiny@<revision>` does not start. To pin the target, download that revision and serve its snapshot directory, which keeps the draft on:

```bash
MODEL_PATH="$(
  hf download inclusionAI/Ming-3.0-asr-tiny \
    --revision ac95e7b1678c08ea6f4a2581a051e432ed63e9b7 \
    --quiet
)"
sgl-omni serve --model-path "${MODEL_PATH}" \
  --model-name inclusionAI/Ming-3.0-asr-tiny
```

To serve without the draft, add `--thinker.engine.disable_speculative_decoding true`:

```bash
sgl-omni serve --model-path inclusionAI/Ming-3.0-asr-tiny \
  --thinker.engine.disable_speculative_decoding true
```

### MTP decoding

Enable MTP with the [fine-tuned prediction weights](https://huggingface.co/wirybeaver/Ming-3.0-asr-tiny-mtp):

```bash
sgl-omni serve --model-path inclusionAI/Ming-3.0-asr-tiny \
  --thinker.engine.speculative_algorithm NEXTN \
  --thinker.engine.speculative_draft_model_path wirybeaver/Ming-3.0-asr-tiny-mtp
```

Omit `--thinker.engine.speculative_draft_model_path` to use the official MTP bundled with the target checkpoint. Ming ASR MTP requires `speculative_eagle_topk=1` and `repetition_penalty=1.0`. You can omit both settings: NEXTN sets the former at startup, and transcription requests use the latter by default.
