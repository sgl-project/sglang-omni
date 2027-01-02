# SherryOmni 1.0: native speech pipeline

This experimental adapter takes a local fused BF16 snapshot and returns text
or a single function call. FastConformer projects audio directly into Qwen4.
There is no intermediate transcript. The scheduler sees the original audio
token IDs for per-layer embeddings, even when a prefill chunk splits a clip.

## Audio in and streamed audio out

The native pipeline runs the Thinker in one process and the Talker and
Code2Wav in another on the same GPU. The Talker waits for a complete
decision, then projects the visible answer with the separate speech
embedding table. Tool calls and empty turns skip synthesis. Audio arrives
in five-frame blocks with 25 frames of left context and a final partial
block. This is turn-based synthesis, not simultaneous text and speech decode.
If the Talker stops before emitting a codec frame, the text result remains
available without an empty audio attachment.

Run this as a Python file with `SHERRY_MODEL` pointing to a local fused
BF16 snapshot and `SHERRY_WAV` to a 16 kHz mono WAV. The example counts
samples without playing or saving them.

```python
import asyncio
import base64
import os
from pathlib import Path

from sglang_omni.models.sherry_omni.config import SherryOmniPipelineConfig
from sglang_omni.models.sherry_omni.speech import pcm16
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.proto.request import OmniRequest


async def main():
    config = SherryOmniPipelineConfig(model_path=os.environ["SHERRY_MODEL"])
    runner = MultiProcessPipelineRunner(config)
    wav = base64.b64encode(Path(os.environ["SHERRY_WAV"]).read_bytes()).decode()
    part = {"type": "input_audio", "input_audio": {"format": "wav", "data": wav}}
    request = OmniRequest(
        [{"role": "user", "content": [part]}],
        params={
            "voice": "dave",
            "stream": True,
            "temperature": 0.0,
            "max_new_tokens": 832,
        },
        metadata={"output_modalities": ["text", "audio"]},
    )
    try:
        await runner.start(timeout=390)
        async for event in runner.coordinator.stream("example", request):
            if event.from_stage == "decode" and hasattr(event, "result"):
                print(event.result["text"])
            elif event.from_stage == "code2wav" and hasattr(event, "chunk"):
                print(len(pcm16(event.chunk)) // 2, "samples at 24 kHz")
    finally:
        await runner.stop()


if __name__ == "__main__":
    asyncio.run(main())
```

The default voice is Dave. Other profiles are Alba, Bruno, Clara, Mateo
and Piper. Use `params["tools"]` for function schemas. The `decode` result
keeps `text`, `reasoning_content` and `tool_calls` separate. Validate the
call in the application and return a matching tool result on a new turn.
Very short labels can generate excessive audio. The default generation
limit is 24 codec frames plus eight per speech token, capped at 2,048.
One speech token therefore gets at most 32 frames (2.56 seconds at
12.5 frames/s). This is a guard against runaway generation, not a duration
prediction. It can cut off speech before the model emits its stop token.
Set `talker_max_new_tokens` to an explicit frame count from 1 to 2,048
to override it. Speech quality has not been evaluated by listeners.
One- and two-token answers use a codec repetition penalty of 1.15 instead
of 1.05. Set `talker_repetition_penalty` to override it. Isolated letters
and digits can still be pronounced inconsistently.

## Chat Completions

Start the OpenAI-compatible server with the local snapshot:

```shell
sgl-omni serve --model-path "$SHERRY_MODEL" --host 127.0.0.1 --port 8000
```

Send the same inline WAV part to `/v1/chat/completions`:

```python
import base64
import json
import os
from pathlib import Path

import httpx

wav = base64.b64encode(Path(os.environ["SHERRY_WAV"]).read_bytes()).decode()
request = {
    "model": "SherryOmni 1.0",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": wav, "format": "wav"}}
            ],
        }
    ],
    "modalities": ["text", "audio"],
    "audio": {"voice": "dave", "format": "pcm16"},
    "reasoning_effort": "low",
    "temperature": 0.0,
    "max_tokens": 832,
    "stream": True,
}
with httpx.stream(
    "POST", os.environ["CHAT_URL"], json=request, timeout=180
) as response:
    response.raise_for_status()
    for line in response.iter_lines():
        if line == "data: [DONE]":
            break
        if line.startswith("data: "):
            delta = json.loads(line[6:])["choices"][0]["delta"]
            if delta.get("content"):
                print(delta["content"])
            if delta.get("audio"):
                print(len(base64.b64decode(delta["audio"]["data"])) // 2, "samples")
```

Set `CHAT_URL` to the full endpoint URL. The text arrives as a completed
decision, followed by audio blocks. With `stream: false`, read
`choices[0].message` instead. For tools, send a `tools` array with
`tool_choice: "auto"`. A completed call has `finish_reason: "tool_calls"`
and no audio. Return the assistant call and a `role: "tool"` message with
the matching `tool_call_id`, then use `tool_choice: "none"` for the reply.
Only one call per turn is supported.

The Thinker applies the supplied sampling controls and stop strings in
the native scheduler. A matched stop string is excluded from both the
visible reply and the Talker input.

### Read standalone integers aloud

Opt in with `audio.verbalize_numbers` and an explicit `audio.language`.
For example:

```json
{
  "voice": "dave",
  "format": "pcm16",
  "language": "es-ES",
  "verbalize_numbers": true
}
```

For a standalone integer from 0 to 999, this keeps the text reply `17`
and sends `El número es diecisiete.` to the Talker. English (`en` or a tag
such as `en-GB`) uses `The number is seventeen.`. With the option off, an
unsupported or absent language, leading zeros, or a reply that contains
other text, the Talker receives the original answer.

## Thinker only

Run the following example in a dedicated process with SGLang 1.0.0,
Transformers 5.19.0, librosa and soundfile. Set `SHERRY_MODEL` to the snapshot
directory and `SHERRY_WAV` to a 16 kHz mono recording. Use one CUDA device
with room for the BF16 experts and enough host memory for the pinned n-gram
table. Build the scheduler outside `torch.inference_mode()` because its
worker thread updates the request pool.

```python
import json
import os
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer, CohereAsrFeatureExtractor

from sglang_omni.models.sherry_omni.audio import SherryAudioEncoder
from sglang_omni.models.sherry_omni.decision import finish_turn, render_turn
from sglang_omni.models.sherry_omni.engine import SherryEngine
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage

root = Path(os.environ["SHERRY_MODEL"])
wave, rate = sf.read(os.environ["SHERRY_WAV"], dtype="float32")
if rate != 16000 or wave.ndim != 1 or not 320 <= len(wave) <= 480000:
    raise ValueError("Expected 20 ms to 30 s of mono 16 kHz audio")
if not np.isfinite(wave).all():
    raise ValueError("Non-finite audio samples")
tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
processor = json.loads((root / "processor_config.json").read_text())
extract = CohereAsrFeatureExtractor(**processor["feature_extractor"])
batch = extract([wave], sampling_rate=rate, return_tensors="pt")
encoder = SherryAudioEncoder.from_snapshot(root, torch.device("cuda:0"))
with torch.no_grad():
    clips = encoder(batch.input_features, batch.attention_mask.sum(-1))

tools = []
messages = [{"role": "user", "content": [{"type": "audio"}]}]
prompt = render_turn(tokenizer, messages, tools)
payload = StagePayload(
    "example",
    OmniRequest(inputs={}, params={"temperature": 0.0, "max_new_tokens": 832}),
    {"input_ids": tokenizer.encode(prompt, add_special_tokens=False), "clips": clips},
)
engine = SherryEngine()
scheduler = engine.build(
    str(root),
    device="cuda",
    gpu_id=0,
    total_gpu_memory_fraction=0.82,
    server_args_overrides={
        "attention_backend": "triton",
        "moe_runner_backend": "triton",
        "ple_offload_embedding": True,
        "max_total_tokens": 32768,
    },
)
worker = threading.Thread(target=scheduler.start, daemon=True)
worker.start()
try:
    scheduler.inbox.put(IncomingMessage("example", "new_request", payload))
    while True:
        event = scheduler.outbox.get(timeout=300)
        if event.type == "error":
            raise RuntimeError(event.data)
        if event.type == "result":
            raw = tokenizer.decode(
                event.data.data["output_ids"], skip_special_tokens=False
            )
            decision = finish_turn(raw, tools)
            print(decision.tool_calls or decision.content)
            break
finally:
    scheduler.stop()
    worker.join(timeout=15)
```

For tool use, pass OpenAI function definitions to both helpers. Validate
arguments in the application, then append the assistant call and a tool
message with the matching `tool_call_id`. Render the next turn with
`tool_choice="none"` and parse it with an empty tool list. Only pass
`decision.speech_ids` an encoder from `speech_tokenizer/` with special
tokens disabled. The method returns no IDs for a call or unfinished reasoning.

This lower-level example runs the Thinker without the speech stages.
Prefix reuse is disabled because a hit must restore recurrent state as well
as attention keys and values. The builder temporarily substitutes the Qwen4
registry entry during initialization. Do not initialize other models in
parallel in the same process.

Run the focused tests without weights:

```sh
python -m unittest discover -s tests/unit_test/sherry_omni -v
```
