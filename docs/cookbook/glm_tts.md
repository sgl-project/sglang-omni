# GLM-TTS

Serve [GLM-TTS](https://huggingface.co/zai-org/GLM-TTS) on one CUDA GPU. Send a short reference recording, its transcript and a new Chinese or English sentence to `/v1/audio/speech`. The server returns one complete 24 kHz mono waveform. Use only voices you have permission to synthesize.

## Prepare the checkpoint

Install SGLang-Omni [from source](../get_started/installation.md#from-source) using a checkout that includes GLM-TTS. From the repository root, download the Llama, WhisperVQ, text tokenizer, flow and HiFT weights. If the local CAM++ file is missing, the server downloads the matching speaker encoder from a pinned FunAudioLLM/CosyVoice2-0.5B revision and verifies its SHA-256. For offline use, the CAM++ speaker encoder ships separately in the [GLM-TTS source release](https://github.com/zai-org/GLM-TTS/tree/4b944f4be7b6c55454751715081f4dc83992897a/frontend). Install it alongside the snapshot and verify its checksum before starting the server.

```bash
hf download zai-org/GLM-TTS \
  --revision b3feb691fa4cf590eec4418f6275f95220e58844 \
  --local-dir ./GLM-TTS \
  --include 'llm/*' --include 'speech_tokenizer/*' --include 'vq32k-phoneme-tokenizer/tokenizer*' --include 'flow/flow.pt' --include 'hift/hift.pt'
mkdir -p ./GLM-TTS/frontend
curl -fL https://raw.githubusercontent.com/zai-org/GLM-TTS/4b944f4be7b6c55454751715081f4dc83992897a/frontend/campplus.onnx \
  -o ./GLM-TTS/frontend/campplus.onnx
echo 'a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73  ./GLM-TTS/frontend/campplus.onnx' | sha256sum -c -
```

## Start the server

The reference encoder, Llama engine and acoustic decoder run in separate processes on GPU 0, with 20%, 60% and 20% of the memory budget respectively. The engine uses a 2 GiB KV cache. The separate workers allow audio decoding to overlap with generation and add CUDA context overhead.

```bash
sgl-omni serve \
  --model-path ./GLM-TTS \
  --config examples/configs/glm_tts.yaml \
  --model-name zai-org/GLM-TTS \
  --port 8000
```

If you run outside the checkout, omit `--config` to detect the pipeline from the local checkpoint layout. Use the top-level directory containing `llm/` and `frontend/`. Passing `llm/` alone selects a text model.

## Synthesize speech

Record the sentence in `ref_text` as `reference.wav` or replace both with your own clip and its exact transcript. A clean, single-speaker recording of three to ten seconds works best. The client sends the audio inline so the server does not need access to your file system.

```python
import base64
from pathlib import Path

import requests

encoded = base64.b64encode(Path("reference.wav").read_bytes()).decode()
response = requests.post(
    "http://localhost:8000/v1/audio/speech",
    json={
        "model": "zai-org/GLM-TTS",
        "input": "The train leaves early tomorrow morning.",
        "ref_audio": "data:audio/wav;base64," + encoded,
        "ref_text": "I took a walk by the river before dinner.",
        "response_format": "wav",
        "stream": False,
    },
    timeout=120,
)
response.raise_for_status()
Path("speech.wav").write_bytes(response.content)
```

## Request limits

- Repeated references use a process-local cache of audio features (up to 256 entries or 64 MiB). The transcript and target are encoded separately for every request.
- Provide one transcribed clip using `ref_audio` and `ref_text`, or one `references` entry with `audio` and `text`. The pipeline needs the original audio for both the speaker embedding and the acoustic prompt.
- Reference audio must last between 45 milliseconds and 30 seconds. For stereo audio the speech tokenizer uses the first channel, while the speaker encoder and acoustic model use the channel mean.
- Write the transcript and target as spoken sentences. Spell out numbers and abbreviations. The server splits longer targets into segments of at most 64 normalized text tokens, reuses the same reference for each segment and concatenates the audio in order. Targets above 512 tokens (excluding the reference transcript) return HTTP 400. For best prosody, provide sentence punctuation. The frontend handles punctuation and whitespace, without phoneme hints or a text normalization service.
- The Llama stage batches requests and uses repetition-aware sampling. Leave `temperature` and `seed` unset. The acoustic stage batches up to four variable-length segments and evaluates both guidance branches in one DiT call per step. HiFT renders each cropped segment separately. Streaming and tensor parallelism are unavailable.
- The model emits about 25 speech tokens per second. Use `max_new_tokens` only to bound the output length across all segments, since a low cap can cut off the sentence.
