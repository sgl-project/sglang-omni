# SherryOmni 1.0: offline speech input

This experimental adapter takes a local fused BF16 snapshot and returns text
or a single function call. FastConformer projects audio directly into Qwen4.
There is no intermediate transcript. The scheduler sees the original audio
token IDs for per-layer embeddings, even when a prefill chunk splits a clip.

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
    str(root), device="cuda", gpu_id=0, total_gpu_memory_fraction=0.82,
    server_args_overrides={
        "attention_backend": "triton", "moe_runner_backend": "triton",
        "ple_offload_embedding": True, "max_total_tokens": 32768,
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
            raw = tokenizer.decode(event.data.data["output_ids"], skip_special_tokens=False)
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

This example does not register a serving pipeline or synthesize audio.
Prefix reuse is disabled because a hit must restore recurrent state as well
as attention keys and values. The builder temporarily substitutes the Qwen4
registry entry during initialization. Do not initialize other models in
parallel in the same process.

Run the focused tests without weights:

```sh
python -m unittest discover -s tests/unit_test/sherry_omni -v
```
