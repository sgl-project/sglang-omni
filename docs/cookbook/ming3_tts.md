# Ming-3.0-TTS

[Ming-3.0-tts-tiny](https://huggingface.co/inclusionAI/Ming-3.0-tts-tiny) and [Ming-3.0-tts-0.5B](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B) synthesize speech from text and can clone one reference voice. A flow-matching head predicts one continuous 64-dimensional latent per step, a CAM++ speaker embedding conditions the prompt, and an AudioVAE decoder turns the latents into a 44.1 kHz waveform.

Tiny uses a Ling V3 mixture-of-experts backbone. Leaving out `ref_audio` writes a zero speaker embedding. `ref_text` is accepted and does not change that embedding. The checkpoint temperature is 1.5. Speech can stop when the stop head exceeds 0.5, and not before 13 steps. `max_new_tokens` is clamped to 250.

The 0.5B checkpoint uses a dense Qwen2.5-0.5B backbone. Leaving out `ref_audio` inserts no speaker token. `ref_text` is the transcript of the reference recording, and the server encodes that recording into prompt latents only when `ref_text` is present. The checkpoint temperature is 0. Speech can stop when the stop head exceeds 0.5, and not before 5 steps. `max_new_tokens` is clamped to 1000.

## Installation and Startup

Install SGLang-Omni by following [Installation](../get_started/installation.md).

Startup uses one GPU. Both checkpoints run the backbone and AudioVAE decoder on that GPU. Tiny uses CPU preprocessing with one worker, while dense 0.5B uses GPU preprocessing with four workers. Select the checkpoint with the model path.

```bash
sgl-omni serve --model-path inclusionAI/Ming-3.0-tts-tiny
```

```bash
sgl-omni serve --model-path inclusionAI/Ming-3.0-tts-0.5B
```

### Ascend NPU

Start the server with the NPU pipeline configuration, selecting the checkpoint with `--model-path`:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 sgl-omni serve \
  --model-path inclusionAI/Ming-3.0-tts-tiny \
  --config examples/configs/ming3_tts_npu.yaml \
  --port 8000
```

The dense 0.5B checkpoint shares the same configuration:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 sgl-omni serve \
  --model-path inclusionAI/Ming-3.0-tts-0.5B \
  --config examples/configs/ming3_tts_npu.yaml \
  --port 8000
```

- Both checkpoints run the backbone and the AudioVAE decoder on one NPU device. Tiny keeps `preprocessing` on CPU; dense 0.5B runs it on the NPU device.
- `tts_engine` uses SGLang's `ascend` attention backend and PyTorch sampling. Decode graphs stay enabled; prefill graph capture is disabled because a multi-request prefill replay reuses one request's batch metadata on Ascend.
- The fused flow-matching head runs on NPU for both checkpoints (it is bit-exact against the module path); `torch.compile` stays off.
- The configuration uses `max_running_requests: 64`; lower it for the 0.5B checkpoint if the device runs out of memory.
- On the tiny (Ling V3 MoE) checkpoint, `routed_scaling_factor` is folded into the top-k routing weights when the model is built. The Ascend fused MoE runner does not apply the factor, and the model layer applies it only on A2A paths, so without the fold the MoE output is smaller by that factor.
- The NPU KDA gate needs the fix in [sgl-project/sglang#54559](https://github.com/sgl-project/sglang/pull/54559), so install an SGLang build that contains it. The PyPI releases `sglang==0.5.23` and `1.0.0` predate that fix; without it long utterances lose segments.
- Validated on Ascend 910.

The speech endpoint is `POST /v1/audio/speech`. With `stream=false`, the response is one complete waveform. With `stream=true` and `response_format="pcm"`, CUDA vocoders return incremental PCM for both Tiny and 0.5B; CPU vocoders retain complete-waveform decoding. The default decoder group is eight latents. Buffering and lookahead delay the first non-empty chunk until latent 17; shorter utterances flush when synthesis finishes. This is a decoder grouping rule, not an elapsed-time first-packet guarantee. The requests below are the same for both servers. Set `model` to the checkpoint id used at startup. The examples use `inclusionAI/Ming-3.0-tts-tiny`.

## Zero-shot speech

Leave out `ref_audio`. `seed` fixes the flow-matching noise. `response_format` accepts `wav`, `mp3`, `flac`, and `pcm`. The default is `wav`.

1. Use curl

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inclusionAI/Ming-3.0-tts-tiny",
    "input": "Get the trust fund to the bank early.",
    "response_format": "wav",
    "seed": 123
  }' \
  --output speech.wav
```

2. Use Python

```python
import requests

response = requests.post(
    "http://127.0.0.1:8000/v1/audio/speech",
    json={
        "model": "inclusionAI/Ming-3.0-tts-tiny",
        "input": "Get the trust fund to the bank early.",
        "response_format": "wav",
        "seed": 123,
    },
    timeout=180,
)
response.raise_for_status()
open("speech.wav", "wb").write(response.content)
```

The same request synthesizes Chinese. An empty `input` is HTTP 400.

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inclusionAI/Ming-3.0-tts-tiny",
    "input": "明天早上八点在会议室见。",
    "response_format": "wav",
    "seed": 123
  }' \
  --output speech-zh.wav
```

`temperature` overrides the checkpoint default. `max_new_tokens` limits the latent steps and is clamped to that checkpoint's maximum. Speech can stop earlier, when the stop head exceeds 0.5.

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inclusionAI/Ming-3.0-tts-tiny",
    "input": "Get the trust fund to the bank early.",
    "response_format": "mp3",
    "temperature": 0.8,
    "max_new_tokens": 40,
    "seed": 7
  }' \
  --output speech.mp3
```

## Voice cloning

`ref_audio` is one recording. A bare path is read by the server from its working directory, so start the server at the repository root when the path is `tests/data/query_to_cars.wav`. A `data:` URL is also accepted. A second reference is rejected.

1. Use curl

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "inclusionAI/Ming-3.0-tts-tiny",
    "input": "Get the trust fund to the bank early.",
    "ref_audio": "tests/data/query_to_cars.wav",
    "ref_text": "how many cars are there in the picture",
    "response_format": "wav",
    "seed": 123
  }' \
  --output cloned.wav
```

2. Use Python

```python
import requests

response = requests.post(
    "http://127.0.0.1:8000/v1/audio/speech",
    json={
        "model": "inclusionAI/Ming-3.0-tts-tiny",
        "input": "Get the trust fund to the bank early.",
        "ref_audio": "tests/data/query_to_cars.wav",
        "ref_text": "how many cars are there in the picture",
        "response_format": "wav",
        "seed": 123,
    },
    timeout=180,
)
response.raise_for_status()
open("cloned.wav", "wb").write(response.content)
```
