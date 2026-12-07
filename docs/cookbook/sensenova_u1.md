# SenseNova-U1.5

[SenseNova-U1.5-8B-MoT](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT) generates images from text and edits images using one or more reference images. The same server handles both tasks.

## Ascend NPU

Follow the [NPU installation guide](../other_platforms/installation_npu.md) and use a source checkout of SGLang-Omni. Download the checkpoint and start the server on one Ascend NPU.

```bash
hf download sensenova/SenseNova-U1.5-8B-MoT --local-dir ./SenseNova-U1.5-8B-MoT
export ASCEND_RT_VISIBLE_DEVICES=0
export SGLANG_EXTERNAL_MODEL_PACKAGE=sglang_omni.models.sensenova_u1.native
sgl-omni serve \
  --model-path ./SenseNova-U1.5-8B-MoT \
  --host 127.0.0.1 \
  --port 30000 \
  --skip-server-warmup
```

If you already have the checkpoint, set `--model-path` to the directory containing its `config.json`.

## Generate and edit an image

Run this example in a second terminal. It saves the first response as `apple.png` and uploads that image to the editing endpoint to change the background.

```python
import base64
from pathlib import Path

import requests

url = "http://127.0.0.1:30000/v1/images"
options = {"size": "1024x1024", "response_format": "b64_json", "seed": 42}

generated = requests.post(
    f"{url}/generations",
    json={**options, "prompt": "A red apple on a wooden table."},
)
generated.raise_for_status()
image = base64.b64decode(generated.json()["data"][0]["b64_json"])
Path("apple.png").write_bytes(image)

edited = requests.post(
    f"{url}/edits",
    files={"image": ("apple.png", image, "image/png")},
    data={**options, "prompt": "Change the background to a snowy forest."},
)
edited.raise_for_status()
Path("edited.png").write_bytes(base64.b64decode(edited.json()["data"][0]["b64_json"]))
```

For multiple references, send one `image` field per file in the order the prompt refers to them.
