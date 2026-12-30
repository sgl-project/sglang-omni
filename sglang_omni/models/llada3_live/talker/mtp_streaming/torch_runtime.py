"""PyTorch runtime shared by eager and SGLang speech synthesis."""

import torch

from sglang_omni.models.llada3_live.talker.mtp_streaming.checkpoint import (
    STAGES,
    Checkpoint,
    signature,
)
from sglang_omni.models.llada3_live.talker.mtp_streaming.talker_runtime import (
    StreamingRuntime,
)


class TorchStage:
    def __init__(self, name, module):
        self.inputs, self.outputs = signature(name)
        self.module = module

    @torch.inference_mode()
    def run(self, values, pin=False):
        result = self.module(*(values[key] for key in self.inputs))
        if isinstance(result, torch.Tensor):
            result = (result,)
        else:
            pass
        return dict(zip(self.outputs, result, strict=True))


class TorchRuntime(StreamingRuntime):
    def __init__(self, root, device="cpu", *, classes=None):
        raw = Checkpoint(root)
        self.root = raw.root
        self.manifest = raw.manifest()
        self.precision = "fp32"
        self.device = torch.device(device)
        self.stages = {}
        shared = {}
        for name in STAGES:
            module = raw.graph(name, shared, classes=classes)
            if name == "text_embedding":
                conditioning, self.segment = raw.conditioning(module)
                self.conditioning = {
                    k: v.to(self.device) for k, v in conditioning.items()
                }
            else:
                pass
            self.stages[name] = TorchStage(name, module.to(self.device))
        self._initialize(raw.tokenizer)
