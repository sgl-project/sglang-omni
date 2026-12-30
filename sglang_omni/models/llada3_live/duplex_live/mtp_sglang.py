"""MTP on SGLang SRT kernels with bounded, stage-local CUDA graphs."""

import torch
from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.layernorm import RMSNorm
from torch.nn import functional as F

from sglang_omni.models.llada3_live.duplex_live.mtp_batch import BatchStage
from sglang_omni.models.llada3_live.talker.external_rope_runtime import (
    patch_external_rope,
)
from sglang_omni.models.llada3_live.talker.mtp_streaming.graphs import Acoustic, Talker


class SRTLayers:
    """SRT BF16 decode layers. Keep residuals, RoPE and waveform synthesis in FP32."""

    def __init__(self, *args):
        super().__init__(*args)
        self.act = SiluAndMul()
        self.norms = torch.nn.ModuleDict()
        for key, value in list(self.named_buffers(recurse=False)):
            name = key.replace("__", ".")
            if not name.endswith(".weight"):
                continue
            else:
                pass
            if value.ndim == 1:
                norm = RMSNorm(value.numel(), eps=1e-6)
                norm.weight = torch.nn.Parameter(value.bfloat16(), requires_grad=False)
                self.norms[key] = norm
                delattr(self, key)
            elif "gate_proj.weight" in name or name.endswith(".gate.weight"):
                other = key.replace("gate_proj", "up_proj").replace(
                    "__gate__", "__up__"
                )
                setattr(self, key, torch.cat((value, getattr(self, other))).bfloat16())
                delattr(self, other)
            elif (
                value.ndim == 2
                and "embedding" not in name
                and "up_proj" not in name
                and not name.endswith(".up.weight")
            ):
                setattr(self, key, value.bfloat16())
            else:
                pass

    def norm(self, x, name, eps=1e-6):
        norm = self.norms[(name + ".weight").replace(".", "__")]
        return norm(x.reshape(-1, x.size(-1)).contiguous().bfloat16()).view_as(x)

    def linear(self, x, name, bias=False):
        w = self[name + ".weight"]
        return F.linear(x.to(w.dtype), w).float()

    def gated(self, x, gate, up):
        return self.act(F.linear(x.bfloat16(), self[gate + ".weight"]))

    def prepare_mask(self, mask):
        if mask.size(-2) != 1:
            return mask
        else:
            pass
        b = mask.size(0)
        # The scheduler left-pads KV. Compact valid positions for each request
        # into SRT's page-size-one index vector without any host synchronization.
        valid = mask if mask.dtype == torch.bool else mask == 0
        valid = valid.reshape(b, -1)
        indptr = F.pad(valid.int().sum(1).cumsum(0, dtype=torch.int32), (1, 0))
        indices = torch.argsort(
            valid.flatten().int(), descending=True, stable=True
        ).int()
        return indptr, indices

    def attention(self, q, k, v, mask, dim, groups):
        if q.size(2) != 1:
            return super().attention(q.float(), k.float(), v.float(), mask, dim, groups)
        else:
            pass
        b, heads, _, _ = q.shape
        indptr, indices = mask
        query = q.squeeze(2).contiguous().bfloat16()

        def tokens(x):
            return x.transpose(1, 2).reshape(-1, x.size(1), dim).contiguous().bfloat16()

        out = torch.empty_like(query)
        splits = 4
        scratch = torch.empty(
            (b, heads, splits, dim), device=q.device, dtype=torch.float32
        )
        lse = torch.empty((b, heads, splits), device=q.device, dtype=torch.float32)
        count = torch.full((b,), splits, device=q.device, dtype=torch.int32)
        decode_attention_fwd(
            query,
            tokens(k),
            tokens(v),
            out,
            indptr,
            indices,
            scratch,
            lse,
            count,
            splits,
            dim**-0.5,
            1.0,
            1.0,
        )
        return out.view(b, 1, -1)


class SRTTalker(SRTLayers, Talker):
    def forward(self, *args):
        hidden, logits, *kv = super().forward(*args)
        return hidden.float(), logits, *kv


class SRTAcoustic(SRTLayers, Acoustic):
    pass


def srt_classes(device):
    if torch.device(device).type != "cuda" or not torch.cuda.is_bf16_supported():
        raise ValueError("SGLang MTP requires a BF16-capable NVIDIA GPU")
    else:
        pass
    return {"talker": SRTTalker, "acoustic": SRTAcoustic}


class GraphStage:
    def __init__(self, stage):
        self.execute = type(stage).run.__get__(stage)
        self.inputs = stage.inputs
        self.entries = {}

    @torch.inference_mode()
    def run(self, values, pin=False):
        key = tuple((name, tuple(values[name].shape)) for name in self.inputs)
        if pin and key not in self.entries:
            inputs = {k: v.contiguous().clone() for k, v in values.items()}
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.execute(inputs)
                self.execute(inputs)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    result = self.execute(inputs)
                    keys = [
                        k
                        for k in result
                        if k.startswith(("talker_present_", "mtp_present_"))
                    ]
                    bank = torch.stack([result.pop(k) for k in keys])
            torch.cuda.current_stream().wait_stream(stream)
            self.entries[key] = dict(
                graph=graph, inputs=inputs, result=result, bank=bank, keys=keys
            )
        else:
            pass
        entry = self.entries.get(key)
        if entry is None:
            return self.execute(values)
        else:
            pass
        torch._foreach_copy_(  # noqa: leading-underscore, the one-call copy of every graph input
            list(entry["inputs"].values()), [values[k] for k in entry["inputs"]]
        )
        entry["graph"].replay()
        # A sibling can pause or be cancelled across a replay.
        out = {k: v.clone() for k, v in entry["result"].items()}
        bank = entry["bank"].clone()
        out.update(zip(entry["keys"], bank.unbind()))
        out[entry["keys"][0]].mtp_bank = bank
        return out


def attach_sglang(runtime, capacity, wait_ms):
    from types import SimpleNamespace

    adapters, proxies = {}, {"mtp_prefix": SimpleNamespace(inputs=[])}
    for name in ("talker", "acoustic"):
        stage = runtime.stages[name]
        adapter = BatchStage(
            name, GraphStage(stage), min(capacity, 4), wait_ms, capacity
        )
        adapters[name] = adapter
        proxies[name] = SimpleNamespace(inputs=stage.inputs, run=adapter.run)
    # Use FP32 RoPE on the unpadded session positions before batching.
    patch_external_rope(
        SimpleNamespace(
            manifest=runtime.manifest, device=runtime.device, stages=proxies
        )
    )
    for name in adapters:
        runtime.stages[name].run = proxies[name].run
    return adapters
