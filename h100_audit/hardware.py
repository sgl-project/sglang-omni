import json
import os
from pathlib import Path

import torch

if torch.cuda.device_count() != 2:
    raise RuntimeError("Expected exactly two visible GPUs")
cards = [torch.cuda.get_device_properties(i) for i in range(2)]
ids = [str(card.uuid) for card in cards]
if len(set(ids)) != 2 or not all("H100" in card.name for card in cards):
    raise RuntimeError("Expected two distinct H100s")
for card in cards:
    print(card.name, card.uuid)
root = Path(os.environ["RUNNER_TEMP"]) / "audit"
root.mkdir()
(root / "hardware.json").write_text(json.dumps(dict(
    runner=os.environ["RUNNER_NAME"], uuids=ids, torch=str(torch.__version__),
    names=[card.name for card in cards], cuda=torch.version.cuda,
)))
