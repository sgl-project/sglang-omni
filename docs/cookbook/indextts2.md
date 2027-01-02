# IndexTTS-2

Serve [IndexTeam/IndexTTS-2](https://huggingface.co/IndexTeam/IndexTTS-2)
on one CUDA GPU. For each Chinese or English request, provide one recording
of a voice you have permission to synthesize. The model derives the speaker
and emotion from that clip. Review the upstream licenses before use.

## Install

Install [SGLang-Omni](../get_started/installation.md) in a Linux environment.
Install the `fishaudio` extra for the shared audio dependencies. The reference
encoder and vocoder run here. The autoregressive decoder uses the upstream
generation API pinned to Transformers 4.52.1. Give it a separate Python
environment so the server can retain its own Transformers version.

```bash
uv pip install -e '.[fishaudio]' munch tensorboardX
git clone https://github.com/index-tts/index-tts.git
git -C index-tts checkout d9e41aac89fd00b3d71497fddb287b7f24613712
(cd index-tts && uv sync --python 3.12)
export INDEXTTS_PYTHON="$PWD/index-tts/.venv/bin/python"
export PYTHONPATH="$PWD/index-tts:${PYTHONPATH:-}"
hf download IndexTeam/IndexTTS-2 --local-dir ./IndexTTS-2
"$INDEXTTS_PYTHON" -I -c 'from indextts.utils.model_download import ensure_models_available; ensure_models_available("./IndexTTS-2")'
```

The local checkpoint directory must contain `config.yaml`, `gpt.pth`,
`s2mel.pth`, `bpe.model` and `wav2vec2bert_stats.pt`. The last command populates
`hf_cache/` with W2V-BERT, CAMPPlus, the semantic codec and BigVGAN.

## Serve

```bash
sgl-omni serve --model-path ./IndexTTS-2 --config examples/configs/indextts2.yaml \
  --host 127.0.0.1 --port 8000
```

## Synthesize speech

Send at least 100 ms of audio. Only the first 15 seconds are used. Omit the
transcript. The endpoint returns a complete mono waveform at 22,050 Hz by
default. Streaming, separate emotion prompts and batched decoding are not
supported. The decoder handles one utterance at a time. A timeout fails that
request and the next request starts a fresh decoder.

```python
import base64
from pathlib import Path

import requests

reference = base64.b64encode(Path("reference.wav").read_bytes()).decode()
response = requests.post(
    "http://127.0.0.1:8000/v1/audio/speech",
    json={
        "input": "Hello, this is a test.",
        "ref_audio": "data:audio/wav;base64," + reference,
        "response_format": "wav",
        "seed": 1742,
    },
    timeout=300,
)
response.raise_for_status()
Path("speech.wav").write_bytes(response.content)
```
