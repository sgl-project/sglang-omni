# SPDX-License-Identifier: Apache-2.0
"""PyTorch inference for the two reference encoders shipped as ONNX graphs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Literal

import torch
from sglang.srt.utils import async_d2h
from torch.nn import functional as F
from torchaudio.compliance.kaldi import get_mel_banks
from transformers import WhisperFeatureExtractor

from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph, batch_capture

try:
    import onnx
except ImportError:
    onnx = None


SEGMENT_FRAMES = 100
# The speaker TDNN halves time before pooling groups of 100 frames.
REFERENCE_FRAMES = (400, 600, 800, 1600, 3000)
ATTENTION_HEADS = 20
HEAD_DIM = 64
SPEECH_LAYERS = 12
WINDOW = 400
HOP = 160


def load_reference_weights(path: str, device: torch.device) -> dict[str, torch.Tensor]:
    """Resolve exported module paths without depending on numbered initializer names."""
    if onnx is None:
        raise RuntimeError("Install the fun-cosyvoice3 extra to read ONNX weights")
    else:
        graph = onnx.load(path).graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    weights = {}
    for node in graph.node:
        module = node.name.rsplit("/", 1)[0]
        if module == "/blocks.0/attn/rotary_emb" and node.op_type == "Constant":
            table = node.attribute[0].t
            if len(table.dims) == 2 and table.dims[1] == HEAD_DIM:
                values = onnx.numpy_helper.to_array(table)
                # note (XXXXRT): independent ONNX constants can be reordered. At position zero every rotary angle is zero.
                if (values[0] == 1).all():
                    name = "cos"
                elif (values[0] == 0).all():
                    name = "sin"
                else:
                    raise ValueError(f"Invalid rotary table in {path}")
                if name in weights:
                    raise ValueError(f"Duplicate rotary {name} table in {path}")
                else:
                    weights[name] = torch.from_numpy(values.copy()).to(device)
            else:
                pass
        else:
            pass
        for index, name in enumerate(node.input):
            if name not in initializers:
                continue
            else:
                value = torch.from_numpy(
                    onnx.numpy_helper.to_array(initializers.pop(name)).copy()
                )
            if node.op_type == "BatchNormalization":
                field = ("weight", "bias", "running_mean", "running_var")[index - 1]
            elif node.op_type == "MatMul":
                value = value.t().contiguous()
                field = "weight"
            elif node.op_type == "Add" or (node.op_type == "Conv" and index == 2):
                field = "bias"
            else:
                field = "weight"
            weights[f"{module}/{field}"] = value.to(device)
    if initializers:
        raise ValueError(f"Unmapped reference weights in {path}: {list(initializers)}")
    else:
        return weights


def campplus(
    features: torch.Tensor, frames: torch.Tensor, weights: dict[str, torch.Tensor]
) -> torch.Tensor:
    """CAM++ with export-folded convolutions and masked segment and statistics pooling."""

    def conv2(x: torch.Tensor, layer: str, stride: int = 1) -> torch.Tensor:
        kernel = weights[f"{layer}/weight"]
        return F.conv2d(
            x, kernel, weights[f"{layer}/bias"], (stride, 1), kernel.size(-1) // 2
        )

    def conv1(x: torch.Tensor, layer: str, dilation: int = 1) -> torch.Tensor:
        kernel = weights[f"{layer}/weight"]
        return F.conv1d(
            x,
            kernel,
            weights.get(f"{layer}/bias"),
            padding=dilation * (kernel.size(-1) // 2),
            dilation=dilation,
        )

    def normalize(x: torch.Tensor, layer: str) -> torch.Tensor:
        return F.batch_norm(
            x,
            weights[f"{layer}/running_mean"],
            weights[f"{layer}/running_var"],
            weights.get(f"{layer}/weight"),
            weights.get(f"{layer}/bias"),
        )

    valid = torch.arange(features.size(-1), device=features.device) < frames
    x = F.relu(conv2(features.unsqueeze(1), "/head/conv1")) * valid
    for group in (1, 2):
        for i in range(2):
            layer = f"/head/layer{group}/layer{group}.{i}"
            shortcut = conv2(x, f"{layer}/shortcut/shortcut.0", 2) if i == 0 else x
            x = F.relu(conv2(x, f"{layer}/conv1", 2 if i == 0 else 1)) * valid
            x = F.relu(conv2(x, f"{layer}/conv2") + shortcut) * valid
    x = F.relu(conv2(x, "/head/conv2", 2)).flatten(1, 2) * valid
    x = F.relu(
        F.conv1d(
            x,
            weights["/xvector/tdnn/linear/weight"],
            weights["/xvector/tdnn/linear/bias"],
            stride=2,
            padding=2,
        )
    )
    valid = valid[::2]
    count = valid.sum().float()
    # note (XXXXRT): a partial last segment averages its own frames. ONNX Runtime before 1.29.0 divides it by the full window.
    segment_counts = valid.view(-1, SEGMENT_FRAMES).sum(-1).clamp_min(1).float()
    for group, layers in enumerate((12, 24, 16), 1):
        for i in range(1, layers + 1):
            layer = f"/xvector/block{group}/tdnnd{i}"
            hidden = F.relu(normalize(x, f"{layer}/nonlinear1/batchnorm"))
            hidden = F.relu(conv1(hidden, f"{layer}/linear1")) * valid
            local = conv1(
                hidden, f"{layer}/cam_layer/linear_local", 1 if group == 1 else 2
            )
            # Both gate projections are pointwise, so the gate is constant within a segment.
            sums = hidden.unflatten(-1, (-1, SEGMENT_FRAMES)).sum(-1)
            context = sums / segment_counts + hidden.sum(-1, keepdim=True) / count
            gate = F.relu(conv1(context, f"{layer}/cam_layer/linear1"))
            gate = conv1(gate, f"{layer}/cam_layer/linear2").sigmoid()
            gated = local.unflatten(-1, (-1, SEGMENT_FRAMES)) * gate.unsqueeze(-1)
            x = torch.cat((x, gated.flatten(-2)), dim=1)
        layer = f"/xvector/transit{group}"
        x = conv1(
            F.relu(normalize(x, f"{layer}/nonlinear/batchnorm")), f"{layer}/linear"
        )
    x = F.relu(x)
    mean = (x * valid).sum(-1, keepdim=True) / count
    deviation = (
        ((x - mean).square() * valid).sum(-1, keepdim=True) / (count - 1)
    ).sqrt()
    embedding = conv1(torch.cat((mean, deviation), dim=1), "/xvector/dense/linear")
    return normalize(embedding.squeeze(-1), "/xvector/dense/nonlinear/batchnorm")


def speech_tokens(
    features: torch.Tensor, frames: torch.Tensor, weights: dict[str, torch.Tensor]
) -> torch.Tensor:
    """S3 v3 encoder and eight-digit ternary quantizer."""

    def linear(x: torch.Tensor, layer: str) -> torch.Tensor:
        return F.linear(x, weights[f"{layer}/weight"], weights.get(f"{layer}/bias"))

    def normalize(x: torch.Tensor, layer: str) -> torch.Tensor:
        return F.layer_norm(
            x, (x.size(-1),), weights[f"{layer}/weight"], weights[f"{layer}/bias"]
        )

    valid = torch.arange(features.size(-1), device=features.device) < frames
    x = features
    for layer in ("/conv1", "/conv2"):
        valid = valid[::2]
        x = (
            F.gelu(
                F.conv1d(
                    x,
                    weights[f"{layer}/weight"],
                    weights[f"{layer}/bias"],
                    stride=2,
                    padding=1,
                )
            )
            * valid
        )
    x = x.transpose(1, 2)
    cos = weights["cos"][: x.size(1)]
    sin = weights["sin"][: x.size(1)]

    def rotate(projection: torch.Tensor) -> torch.Tensor:
        heads = projection.unflatten(-1, (ATTENTION_HEADS, HEAD_DIM)).transpose(1, 2)
        left, right = heads.chunk(2, dim=-1)
        return (heads * cos + torch.cat((-right, left), -1) * sin) * (HEAD_DIM**-0.25)

    for i in range(SPEECH_LAYERS):
        layer = f"/blocks.{i}"
        hidden = normalize(x, f"{layer}/attn_ln")
        q = rotate(linear(hidden, f"{layer}/attn/query"))
        k = rotate(linear(hidden, f"{layer}/attn/key"))
        values = linear(hidden, f"{layer}/attn/value") * valid[:, None]
        memory = F.conv1d(
            values.transpose(1, 2),
            weights[f"{layer}/attn/fsmn_block/weight"],
            padding=15,
            groups=x.size(-1),
        )
        scores = (q @ k.transpose(-1, -2)).masked_fill(~valid, -torch.inf)
        heads = values.unflatten(-1, (ATTENTION_HEADS, HEAD_DIM)).transpose(1, 2)
        attended = (scores.softmax(-1) @ heads).transpose(1, 2).flatten(2)
        x = x + (
            linear(attended, f"{layer}/attn/out") + (memory.transpose(1, 2) + values)
        )
        hidden = normalize(x, f"{layer}/mlp_ln")
        x = x + linear(
            F.gelu(linear(hidden, f"{layer}/mlp/mlp.0")), f"{layer}/mlp/mlp.2"
        )
    levels = (linear(x, "/quantizer/project_in").tanh() * 0.999).round() + 1
    return (levels * (3 ** torch.arange(8, device=x.device))).sum(-1).int()


@contextmanager
def tf32_products() -> Iterator[None]:
    """Matrix products and convolutions in TF32 for the encoder captured inside."""
    # note (XXXXRT): twice as fast on H200. Over 256 SeedTTS references 22 of 29719 speech tokens changed, and every speaker embedding kept a cosine above 0.99999.
    entry = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=True):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = entry


@dataclass
class ReferenceGraph:
    graph: ReplayableGraph
    waveform: torch.Tensor
    frames: torch.Tensor
    output: torch.Tensor


@dataclass
class ReferenceResult:
    """CPU output and the optional copy event protecting its first read."""

    output: torch.Tensor
    copied: torch.cuda.Event | None = None

    def wait(self) -> torch.Tensor:
        if self.copied is not None:
            self.copied.synchronize()
        else:
            pass
        return self.output


class TorchReferenceEncoder:
    """One reference at a time on a private stream shared by preprocessing workers."""

    @torch.inference_mode()
    def __init__(
        self, path: str, device: torch.device, kind: Literal["speaker", "speech"]
    ) -> None:
        self.weights = load_reference_weights(path, device)
        self.kind = kind
        self.lock = Lock()
        self.stream = torch.cuda.Stream(device=device)
        backend = current_platform.get_device_graph_backend(device)
        assert backend is not None
        if kind == "speaker":
            banks, _ = get_mel_banks(80, 512, 16000, 20.0, 0.0, 100.0, -500.0, 1.0)
            self.filters = F.pad(banks, (0, 1)).to(device)
            self.window = torch.hann_window(WINDOW, periodic=False).pow(0.85).to(device)
        else:
            filters = WhisperFeatureExtractor(feature_size=128).mel_filters.T
            self.filters = torch.from_numpy(filters).float().to(device)
            self.window = torch.hann_window(WINDOW).to(device)
        self.graphs: dict[int, ReferenceGraph] = {}
        with batch_capture(
            backend, device=device, stream=self.stream, thread_local_errors=True
        ) as capture:
            for size in REFERENCE_FRAMES:
                waveform = torch.zeros(1, (size - 1) * HOP + WINDOW, device=device)
                frames = torch.full((), size, device=device, dtype=torch.int32)
                self.encode(waveform, frames)
                with capture.capture() as graph:
                    output = self.encode(waveform, frames)
                self.graphs[size] = ReferenceGraph(graph, waveform, frames, output)
        self.stream.synchronize()

    def encode(self, waveform: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        windows = waveform.unfold(-1, WINDOW, HOP)
        valid = torch.arange(windows.size(1), device=waveform.device) < frames
        if self.kind == "speaker":
            # Kaldi fbank uses DC removal, pre-emphasis and a Povey window.
            x = windows - windows.mean(-1, keepdim=True)
            x = x - 0.97 * F.pad(x, (1, 0), mode="replicate")[..., :-1]
            power = torch.fft.rfft(x * self.window, n=512).abs().square()
            mel = (power @ self.filters.T).clamp_min(torch.finfo(power.dtype).eps).log()
            mel = mel.transpose(1, 2).masked_fill(~valid, 0)
            mel = (mel - mel.sum(-1, keepdim=True) / frames).masked_fill(~valid, 0)
            with tf32_products():
                return campplus(mel, frames, self.weights)
        else:
            # Whisper's dynamic range is relative to the real utterance's peak.
            power = torch.fft.rfft(windows * self.window).abs().square()
            mel = (self.filters @ power.transpose(1, 2)).clamp_min(1e-10).log10()
            mel = mel.masked_fill(~valid, -torch.inf)
            mel = (torch.maximum(mel, mel.amax() - 8) + 4) / 4
            with tf32_products():
                return speech_tokens(mel.masked_fill(~valid, 0), frames, self.weights)

    @torch.inference_mode()
    def __call__(self, waveform: torch.Tensor) -> ReferenceResult:
        samples = waveform.size(-1)
        if self.kind == "speech":
            frames = samples // HOP
            # Reflect at the true boundary before padding to a graph size.
            waveform = F.pad(waveform, (WINDOW // 2, WINDOW // 2), mode="reflect")
        else:
            frames = (samples - WINDOW) // HOP + 1
            assert frames >= 3
        if frames > REFERENCE_FRAMES[-1]:
            raise ValueError("CosyVoice3 reference audio exceeds 30 seconds")
        else:
            captured = next(
                graph for size, graph in self.graphs.items() if frames <= size
            )
        with self.lock, torch.cuda.stream(self.stream):
            used = (frames - 1) * HOP + WINDOW
            captured.waveform[..., :used].copy_(waveform[..., :used], non_blocking=True)
            captured.frames.fill_(frames)
            captured.graph.replay()
            if self.kind == "speech":
                result = async_d2h(captured.output[:, : (frames + 3) // 4])
            else:
                result = async_d2h(captured.output)
            copied = self.stream.record_event()
        return ReferenceResult(result, copied)
