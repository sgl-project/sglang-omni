# Ming-3.0-asr-tiny

[Ming-3.0-asr-tiny](https://huggingface.co/inclusionAI/Ming-3.0-asr-tiny) transcribes Chinese and English speech. A Whisper audio encoder and a Ling V3 mixture-of-experts language model share the work. The encoder's embeddings fill the audio placeholder tokens of the transcription prompt.

## Installation and Startup

Install SGLang-Omni by following [Installation](../get_started/installation.md).
For Intel GPUs, follow the [Ming-3.0-ASR-Tiny XPU recipe](../other_platforms/installation_xpu.md#ming-30-asr-tiny-speech-to-text-single-xpu).

Startup uses one GPU. Preprocessing runs on the CPU. The audio encoder and the language model share that GPU. The pipeline is preprocessing, then thinker.

```bash
sgl-omni serve --model-path inclusionAI/Ming-3.0-asr-tiny
```

### Ascend NPU

Start the server with the NPU pipeline configuration, selecting the checkpoint with `--model-path`:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 sgl-omni serve \
  --model-path inclusionAI/Ming-3.0-asr-tiny \
  --config examples/configs/ming3_asr_npu.yaml \
  --port 8000
```

- Preprocessing stays on the CPU; the Whisper encoder and the language model share one NPU device.
- The language model uses SGLang's `ascend` attention backend and PyTorch sampling. Decode graphs stay enabled; prefill graph capture is disabled because a multi-request prefill replay reuses one request's batch metadata on Ascend. `torch.compile` stays off.
- The DSpark draft is CUDA-only, so the NPU stage runs without speculative decoding.
- `routed_scaling_factor` is folded into the top-k weights by the Ascend top-k op. The Ascend fused MoE runner does not apply the factor and the model layer applies it only on A2A paths, so without this the non-A2A NPU path drops it and ASR WER goes from 1.39% to 2.54%. `enable_ascend_moe_routing_scale` sets `apply_routed_scaling_factor_on_output` on the top-k config, which makes `npu_moe_gating_top_k` scale the routed weights.
- The audio encoder uses `torch_npu.npu_gelu` in fp32, which implements the erf definition. Ascend maps `GELU(approximate="none")` to the tanh variant, which drifts from the CUDA reference.
- The KDA gate fix is in [sgl-project/sglang#54559](https://github.com/sgl-project/sglang/pull/54559), which must be in the installed SGLang build; `sglang==0.5.23` and `1.0.0` on PyPI predate it, and without it long utterances lose segments.
- Validated on Ascend 910.

The NPU installer accepts the `0.5.23` release line only, and no release contains
this fix yet. Until one does, backport it into the installed package. Both call
sites in `ascend_kda_backend.py` pass a non-contiguous view to
`fused_kda_gate_npu`; the change is two `.contiguous()` calls, so no rebuild or
reinstall is needed:

```bash
python - <<'PY'
from pathlib import Path

import sglang

path = Path(sglang.__file__).parent / "srt/hardware_backend/npu/attention/ascend_kda_backend.py"
source = path.read_text()
for old, new in (
    ("g.flatten(-2),", "g.flatten(-2).contiguous(),"),
    ("dense_a.flatten(-2),", "dense_a.flatten(-2).contiguous(),"),
):
    if source.count(old):
        source = source.replace(old, new)
path.write_text(source)
PY
```

Restart the server afterwards, and re-run this after reinstalling SGLang or
recreating the container.

Send one audio file to `POST /v1/audio/transcriptions`. The examples below use `tests/data/query_to_cars.wav` and return `how many cars are there in the picture`.

## DSpark decoding

On one CUDA GPU, Ming-3.0-asr-tiny serves with its [DSpark](https://huggingface.co/wirybeaver/Ming-3.0-asr-tiny-dspark) draft by default, at the revision `sglang_omni/speculative/draft_registry.py` pins. Greedy and sampled requests (`temperature` above 0) and `repetition_penalty` all run under the draft. The model path that launches, from `--model-path` or a config file, decides it: the draft is on for `inclusionAI/Ming-3.0-asr-tiny` and for a local directory whose path has `models--inclusionAI--Ming-3.0-asr-tiny` as one of its components, as every Hugging Face cache snapshot of it does, such as `/models/models--inclusionAI--Ming-3.0-asr-tiny/`. A local copy whose path has no such component serves without the draft, and so do Intel GPUs and other platforms. A `speculative_algorithm` other than `DSPARK`, such as `NEXTN` for [MTP](#mtp-decoding), replaces the DSpark draft.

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

## Transcription

The prompt is the checkpoint's transcription instruction followed by the audio. The chat template is not used. The model answers with a language label, a tab, and the transcript, and this endpoint returns only the transcript. Decoding is greedy unless `temperature` is set. Generation stops at the end-of-text token or after 256 new tokens.

1. Use curl

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@tests/data/query_to_cars.wav \
  -F response_format=json
```

2. Use Python

```python
import requests

with open("tests/data/query_to_cars.wav", "rb") as audio_file:
    response = requests.post(
        "http://127.0.0.1:8000/v1/audio/transcriptions",
        data={
            "model": "inclusionAI/Ming-3.0-asr-tiny",
            "response_format": "json",
        },
        files={"file": ("query_to_cars.wav", audio_file, "audio/wav")},
        timeout=180,
    )

response.raise_for_status()
print(response.json()["text"])
```

## Language

`language` accepts `en` or `zh` and prefills that language label. Without `language`, the model identifies the language itself. On this English recording, omitting `language` and setting `language=en` both return the transcript above. A Chinese recording of `明天早上八点在会议室见。` returns `明天早上八点在会议室见` with `language=zh` and also with the hint omitted. Setting `language=en` on that Chinese recording returns `<other>`. Any other language is HTTP 400.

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

## Prompt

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

## Response formats

`response_format` accepts `json`, `text`, and `verbose_json`. `json` is the default. `text` returns the transcript alone. `verbose_json` adds the duration and one segment covering the whole file. `srt` and `vtt` are HTTP 400 because this model does not emit word timestamps.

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

## Stream transcription

Set `stream=true` to receive incremental transcript text as server-sent events. Use `curl -N` so curl does not buffer the response. Append the text from each `transcript.text.delta` event. The final `transcript.text.done` event repeats the complete transcript, followed by the `[DONE]` sentinel.

```bash
curl -N -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-asr-tiny \
  -F file=@tests/data/query_to_cars.wav \
  -F language=en \
  -F response_format=json \
  -F stream=true
```

An illustrative response is:

```text
data: {"type":"transcript.text.delta","delta":"..."}

data: {"type":"transcript.text.done","text":"...","usage":{"type":"duration","seconds":5}}

data: [DONE]
```

The first stable text is emitted immediately; later updates use a 50 ms interval (`--thinker.factory.stream_emit_interval_seconds`). Completion flushes pending text, the language header is removed, and concatenated deltas equal the done event's `text`. When `max_new_tokens` is reached, `transcript.text.done` includes `"finish_reason":"length"` and the partial transcript.

## MTP decoding

Enable MTP with the [fine-tuned prediction weights](https://huggingface.co/wirybeaver/Ming-3.0-asr-tiny-mtp):

```bash
sgl-omni serve --model-path inclusionAI/Ming-3.0-asr-tiny \
  --thinker.engine.speculative_algorithm NEXTN \
  --thinker.engine.speculative_draft_model_path wirybeaver/Ming-3.0-asr-tiny-mtp
```

Omit `--thinker.engine.speculative_draft_model_path` to use the official MTP bundled with the target checkpoint. Ming ASR MTP requires `speculative_eagle_topk=1` and `repetition_penalty=1.0`. You can omit both settings: NEXTN sets the former at startup, and transcription requests use the latter by default.
