# Step-Audio-2-mini

[Step-Audio-2-mini](https://huggingface.co/stepfun-ai/Step-Audio-2-mini) transcribes recordings and answers spoken questions. Use one BF16-capable GPU. The pipeline runs one request at a time through a PyTorch audio encoder and a Transformers Qwen2 decoder. It does not use SRT continuous batching.

## Transcribe an upload

```bash
sgl-omni serve --model-path stepfun-ai/Step-Audio-2-mini --port 8092
```

```bash
curl http://localhost:8092/v1/audio/transcriptions \
  -F model=stepfun-ai/Step-Audio-2-mini \
  -F file=@recording.wav \
  -F temperature=0
```

The transcription API detects the language automatically. A single model pass accepts up to 60 seconds of audio. The encoder processes successive 25-second windows, with separate audio boundaries for each window in the decoder prompt. Use greedy decoding without word timestamps, language or prompt overrides.

## Answer a spoken question

To generate speech, install the compatible flow implementation and start the server with a local reference voice. Use a recording you have permission to use, between 1 and 30 seconds long. All spoken answers use the server-selected voice.

```bash
pip install step-audio2==1.0.0
sgl-omni serve --model-path stepfun-ai/Step-Audio-2-mini --port 8092 \
  --thinker.factory.voice_reference /path/to/reference.wav
```

Send a question as an audio content part. For a text-only answer, set `modalities` to `["text"]` and omit the file write. Text-only answers work on the transcription server without the extra package or reference clip.

```python
import base64
from pathlib import Path

import requests

question = base64.b64encode(Path("question.wav").read_bytes()).decode()
response = requests.post(
    "http://localhost:8092/v1/chat/completions",
    json={
        "model": "stepfun-ai/Step-Audio-2-mini",
        "messages": [
            {"role": "system", "content": "Answer the question briefly."},
            {"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": question, "format": "wav"}}
            ]},
        ],
        "temperature": 0,
        "modalities": ["text", "audio"],
        "audio": {"format": "wav"},
    },
    timeout=120,
)
response.raise_for_status()
message = response.json()["choices"][0]["message"]
print(message["content"])
Path("answer.wav").write_bytes(base64.b64decode(message["audio"]["data"]))
```

Speech output is a complete 24 kHz waveform. This pipeline targets the regular mini checkpoint, without Base or Think variants, streaming speech, or a separate text-to-speech endpoint.
