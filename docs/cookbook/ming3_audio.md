# Ming-3.0-audio-flash

[Ming-3.0-audio-flash](https://huggingface.co/inclusionAI/Ming-3.0-audio-flash) transcribes speech, answers questions about a recording, and synthesizes speech. Voice cloning uses one reference recording together with the transcript of that recording. The pipeline runs a Whisper audio encoder, a tensor-parallel Ling V3 thinker, and a continuous-latent speech decoder.

## Installation and Startup

Install SGLang-Omni by following [Installation](../get_started/installation.md).

The checkpoint contains the thinker shards and a complete `talker/` directory. Serving needs two GPUs. `--thinker.tp_size 2` places the thinker on both visible devices. The audio encoder uses GPU 0, and speech synthesis uses GPU 1.

Download the checkpoint once into a local directory. Run the commands below from the same working directory so every stage uses the same weights, tokenizer and audio configuration.

```bash
hf download inclusionAI/Ming-3.0-audio-flash \
  --revision db94e0de19f6d05adc0413c255a28eb480cd1fae \
  --local-dir inclusionAI/Ming-3.0-audio-flash
```

```bash
CUDA_VISIBLE_DEVICES=0,1 sgl-omni serve \
  --model-path inclusionAI/Ming-3.0-audio-flash \
  --thinker.tp_size 2
```

### Ascend NPU

Start the server with the NPU pipeline configuration, selecting the checkpoint with `--model-path`. The config sets `stages.thinker.tp_size: 8` for the flash checkpoint, so eight devices must be visible; the audio encoder and the speech decoder stay on the first device.

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 sgl-omni serve \
  --model-path inclusionAI/Ming-3.0-audio-flash \
  --config examples/configs/ming3_audio_npu.yaml \
  --port 8000
```

- The thinker uses SGLang's `ascend` attention backend and PyTorch sampling. Decode graphs stay enabled; prefill graph capture is disabled because a multi-request prefill replay reuses one request's batch metadata on Ascend. `torch.compile` stays off.
- Speculative decoding stays off: it is off by default for this checkpoint, and the MTP (NEXTN) and DFlash drafts are only validated on CUDA.
- `routed_scaling_factor` is folded into the top-k weights by the Ascend top-k op (`apply_routed_scaling_factor_on_output`); the Ascend fused MoE runner does not apply the factor and the model layer applies it only on A2A paths, so a non-A2A NPU path would drop it. The Ascend KDA backend needs a contiguous gate input, so use an SGLang build that includes [sgl-project/sglang#54559](https://github.com/sgl-project/sglang/pull/54559).
- Validated on Ascend 910.

## MTP decoding

Multi-token prediction (MTP) accelerates transcription and audio-chat text generation with the prediction layer included in the checkpoint. The thinker decodes with MTP by default. To serve without it:

```bash
CUDA_VISIBLE_DEVICES=0,1 sgl-omni serve \
  --model-path inclusionAI/Ming-3.0-audio-flash \
  --thinker.tp_size 2 \
  --thinker.engine.disable_speculative_decoding true
```

MTP is on by default on CUDA for a thinker `tp_size` of up to 4 and `max_running_requests` of up to 32 (the default is 8). A larger thinker, or a larger `max_running_requests`, serves without it unless `--thinker.engine.speculative_algorithm NEXTN` is set.

MTP uses additional GPU memory: the Kimi delta attention layers keep state for each proposed token of every running request. On two GPUs, MTP starts with `--thinker.engine.max_running_requests 32` but not with 64. Speedup depends on the workload and output length. Standalone speech synthesis is unaffected.

Usage notes:

- MTP decodes synchronously by default. Add `--thinker.factory.enable_async_decode true` to overlap each verify round with the host work of the previous one. `--thinker.factory.async_decode_min_batch_size N` keeps batches of fewer than N requests synchronous. On 4×H20 at TP4, overlap raised MTP transcription throughput by 5–6% at 16 and 32 running requests and made no measurable difference at 8 or fewer, so leave it off at low load.
- Keep `speculative_eagle_topk=1`. On CUDA, MTP applies `repetition_penalty` and `presence_penalty` exactly as decoding without it does. Prefix caching and chunked prefill are unavailable for this model.

For MTP acceptance statistics, set `return_spec_tokens_details=true` on chat or transcription requests and read `sglext.spec_tokens_details` in the JSON response.

## DFlash decoding

The thinker can also verify tokens proposed by the DFlash draft [`wilsonzheng0327/Ming-3.0-audio-flash-dflash`](https://huggingface.co/wilsonzheng0327/Ming-3.0-audio-flash-dflash), which was trained on English and Chinese transcription and proposes 15 tokens per step. Use it for a server that mainly transcribes; for audio chat, use MTP. The draft is off by default. Enable it with:

```bash
CUDA_VISIBLE_DEVICES=0,1 sgl-omni serve \
  --model-path inclusionAI/Ming-3.0-audio-flash \
  --thinker.tp_size 2 \
  --thinker.engine.speculative_algorithm DFLASH \
  --thinker.engine.speculative_draft_model_path wilsonzheng0327/Ming-3.0-audio-flash-dflash \
  --thinker.engine.speculative_num_draft_tokens 16
```

Speed against the same server without a draft, on two H200s with SGLang 0.5.23, greedy decoding, the thinker's CUDA graphs on and the default 8 running requests. Transcription uses held-out English and Chinese FLEURS, LibriSpeech, VoxPopuli and YODAS2 clips that the draft never saw. Audio questions are MMSU questions with a 512-token budget, which the model answers with an explanation. Audio chat asks what other held-out clips are about:

| Workload, 1 at a time / 8 at a time | No draft | MTP | DFlash |
|---|---:|---:|---:|
| Transcription | 2.62 / 8.46 clips/s | 1.33x / 1.21x | 1.64x / 1.46x |
| Audio questions, about 130-token answers | 136 / 529 tokens/s | 1.58x / 1.25x | 0.67x / 0.63x |
| Audio chat in English, about 34-token answers | 98 / 284 tokens/s | 1.30x / 1.20x | 0.98x / 0.98x |
| Audio chat in Chinese, about 29-token answers | 89 / 253 tokens/s | 1.26x / 1.16x | 0.96x / 0.90x |

The draft accepts about 6.8 tokens per step on transcripts but only 1.3-2.5 on chat answers, so it slows chat down; MTP accepts 2.4-2.8 on every workload. Each server takes one algorithm, so pick the one that matches most of its traffic.

More running requests on two GPUs, transcribing SeedTTS English and Chinese (3,106 clips) with the load equal to `max_running_requests`:

| Running requests | No draft | MTP | DFlash |
|---|---:|---:|---:|
| 16 | 15.95 clips/s | 20.82 (1.31x) | 22.84 (1.43x) |
| 32 | 21.92 clips/s | 1.31x, see below | 34.20 (1.56x) |
| 64 | 29.46 clips/s | Does not start | 38.71 (1.31x) |

At 32 running requests, a later measurement gave MTP 32.40 clips/s against 24.67 without a draft, with SeedTTS English WER 1.218% against 1.233%.

Usage notes:

- Verifying on the Kimi delta attention layers records each proposed token's inputs in a ring buffer and folds the accepted prefix into the state (`--thinker.engine.enable_linear_replayssm_spec`, on by default with the draft).
- SeedTTS English WER is 1.227% and Chinese CER 0.747% with the draft, against 1.219% and 0.741% without it. One at a time at TP 2, MTP output is identical to the server without a draft; at TP 4, greedy chat answers with MTP diverge from it after about 90 characters, with the same transcription WER and MMSU accuracy. The draft's is identical on 81 of 84 held-out transcripts and differs more on long answers. At 8 at a time, both agree with the server without a draft on 263-264 of 280 transcripts, because greedy decoding on this thinker depends on the batch.
- The draft decodes synchronously. On CUDA, verify applies `repetition_penalty` and `presence_penalty` to each verified position over the output so far and the proposals before it. Off CUDA the draft owns neither, so a non-zero value gets 400. On CUDA, DFlash honors a request `seed` when sampling with an argmax draft. The same seed can produce different text when the batch changes. For example, adding a greedy request can change how the first token is sampled during prefill. Selector drafts and confidence-based verification budgets do not support seeded sampling. Greedy and one-token requests still accept a seed. Standalone speech synthesis is unaffected.

## Transcription

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=inclusionAI/Ming-3.0-audio-flash \
  -F file=@input.wav \
  -F temperature=0
```

The model answers with a language label, a tab, and the transcript. This endpoint returns only the transcript. `temperature` 0 selects greedy decoding.

## Speech synthesis

```python
import base64
from pathlib import Path

import requests

reference = base64.b64encode(Path("reference.wav").read_bytes()).decode()
response = requests.post(
    "http://127.0.0.1:8000/v1/audio/speech",
    json={
        "model": "inclusionAI/Ming-3.0-audio-flash",
        "input": "Get the trust fund to the bank early.",
        "ref_audio": f"data:audio/wav;base64,{reference}",
        "ref_text": "The exact transcript of the reference recording.",
        "response_format": "wav",
        "seed": 123,
    },
    timeout=180,
)
response.raise_for_status()
Path("speech.wav").write_bytes(response.content)
```

The response body is one complete 44.1 kHz waveform. The speech stage handles one request at a time. `ref_text` should be the words spoken in `reference.wav`. `seed` fixes the flow-matching noise.

## Audio chat

`audios` entries are file paths or URLs that the server reads.

```python
import requests

response = requests.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "model": "inclusionAI/Ming-3.0-audio-flash",
        "messages": [
            {"role": "user", "content": "What does the speaker say?"},
        ],
        "audios": ["input.wav"],
        "modalities": ["text"],
    },
    timeout=180,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

The chat response keeps the generated answer. Set `modalities` to `["text", "audio"]` to synthesize that answer as well. The same recording can be sent inside a message as `input_audio` or `audio_url` instead of `audios`.

## Apple Silicon: native MLX

The standalone `ming3_audio_server` serves `/v1/chat/completions` on an Apple Silicon Mac using [Ming-3.0-audio-tiny](https://huggingface.co/inclusionAI/Ming-3.0-audio-tiny). Inference runs in C++ with the native runtime's pinned MLX toolchain, without Python, PyTorch or CUDA.

```bash
python sglang_omni_mlx/native/ci/provision_models.py "$MING3_AUDIO_DATA" \
  --model inclusionAI/Ming-3.0-audio-tiny
sglang_omni_mlx/native/scripts/build_runtime.sh "$MING3_AUDIO_RUNTIME" "$MING3_AUDIO_BUILD"
"$MING3_AUDIO_RUNTIME/bin/ming3_audio_server" \
  --model-path "$MING3_AUDIO_DATA/models/inclusionAI_Ming-3.0-audio-tiny" \
  --model-name inclusionAI/Ming-3.0-audio-tiny --port 8000
```

Set `MING3_AUDIO_DATA`, `MING3_AUDIO_RUNTIME` and `MING3_AUDIO_BUILD` to separate local directories. Model provisioning uses the existing CI Python requirements and verifies the revision and hashes in `ci/model_pins.json`. The BF16 weights occupy about 17.7 GB; on an M4 Pro with 48 GiB of memory, the server's peak memory footprint was 18.8 GB. Quantized checkpoints are not supported.

Send the recording as base64 in an `input_audio` content part:

```python
import base64
from pathlib import Path

import requests

audio_base64 = base64.b64encode(Path("input.wav").read_bytes()).decode()
response = requests.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    json={
        "model": "inclusionAI/Ming-3.0-audio-tiny",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {"format": "wav", "data": audio_base64},
                    },
                    {"type": "text", "text": "What does the speaker say?"},
                ],
            }
        ],
        "temperature": 0,
        "max_completion_tokens": 64,
        "stream": False,
    },
    timeout=180,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

The native server supports audio questions with text responses, with these limits:

- One user message containing exactly one audio clip, with an optional leading system message. Text may appear before or after the audio part.
- Input is nonempty 16 kHz mono PCM16 or float32 WAV. Audio is encoded in 30-second chunks. Top-level `audios`, file paths and `audio_url` are not supported.
- Generation is greedy (`temperature=0`), with a positive output token budget. Both `ming3_audio_server` and `ming3_audio_chat` accept `--context-length N` (default: 8,192); the effective limit is the smaller of this value and the checkpoint's `max_position_embeddings`. The prompt, including audio tokens, and the requested output budget must fit within that limit. `max_completion_tokens` takes precedence over `max_tokens`.
- Both binaries accept `--speculative-algorithm NEXTN` to decode with the checkpoint's multi-token prediction layer as a one-token draft. On an M4 Pro, long answers took about 30% less time per token, and the speech clips of the CI corpus took about 8% less time end to end. Transcripts can differ from plain decoding at near-tie tokens, and the server uses about 0.85 GB more memory. With NEXTN, `ming3_audio_chat` also reports how many drafts were checked (`draft_tokens`) and accepted (`accepted_draft_tokens`).
- Streaming, speech output and multi-turn conversations are not supported. The transcription and speech endpoints above are not available on this server.
- Request bodies are limited to 4 MiB. One generation runs at a time; concurrent requests receive 429. `/health` and `/v1/models` are supported.

To convert another recording to the accepted WAV format:

```bash
ffmpeg -i recording.mp3 -ar 16000 -ac 1 -c:a pcm_s16le input.wav
```

For offline inference, `ming3_audio_chat` accepts the same checkpoint and WAV input and prints JSON containing the answer, finish reason and token counts. `--prompt` is the text after the audio, and `--system` adds a system message:

```bash
"$MING3_AUDIO_RUNTIME/bin/ming3_audio_chat" \
  --model-path "$MING3_AUDIO_DATA/models/inclusionAI_Ming-3.0-audio-tiny" \
  --audio input.wav --prompt 'What does the speaker say?' --max-new-tokens 64
```
