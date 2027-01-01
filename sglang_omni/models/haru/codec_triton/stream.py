# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/codec_triton/stream.py in haru-speech 0.1.1.
# The codec implements the VibeVoice acoustic tokenizer architecture (Copyright (c) 2025 Microsoft, MIT License).
"""The codec's one-frame step on Triton kernels, replayed from CUDA graphs over static buffers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from weakref import WeakKeyDictionary

import torch

from sglang_omni.models.haru.codec import (
    Block,
    CausalConv1d,
    CausalConvTranspose1d,
    Stack,
    VibeVoiceCodec,
)
from sglang_omni.models.haru.codec_triton.block_kernels import block, block_params
from sglang_omni.models.haru.codec_triton.conv_kernels import (
    conv,
    conv_params,
    conv_transpose,
    conv_transpose_params,
)
from sglang_omni.models.haru.codec_triton.kernel_helpers import Params


class ConvKernel(Protocol):
    def __call__(
        self,
        p: Params,
        x: torch.Tensor,
        state: torch.Tensor,
        new_state: torch.Tensor,
        next_norm: torch.Tensor | None,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        pass


@dataclass(kw_only=True)
class KernelLayer:
    """One codec layer; conv_kernel is None for a block."""

    conv_kernel: ConvKernel | None
    params: Params
    context_frames: int
    in_channels: int


def kernel_layers(stack: Stack) -> list[KernelLayer]:
    layers = []
    for module in stack.stateful_layers:
        if isinstance(module, Block):
            layer = KernelLayer(
                conv_kernel=None,
                params=block_params(module),
                context_frames=module.conv.context,
                in_channels=module.conv.in_channels,
            )
        elif isinstance(module, CausalConv1d):
            layer = KernelLayer(
                conv_kernel=conv,
                params=conv_params(module),
                context_frames=module.context,
                in_channels=module.in_channels,
            )
        else:
            assert isinstance(module, CausalConvTranspose1d)
            layer = KernelLayer(
                conv_kernel=conv_transpose,
                params=conv_transpose_params(module),
                context_frames=1,
                in_channels=module.weight.shape[0],
            )
        layers.append(layer)
    return layers


def run_layers(
    layers: list[KernelLayer],
    activations: torch.Tensor,
    state: list[torch.Tensor],
    new_state: list[torch.Tensor],
) -> torch.Tensor:
    """Run activations [B, T, C] through the layers, reading state and writing every tensor of new_state."""
    # The first RMSNorm of a block, when the kernel before it already produced it.
    normed = None
    for i, layer in enumerate(layers):
        if i + 1 < len(layers) and layers[i + 1].conv_kernel is None:
            next_norm = layers[i + 1].params["norm_w"]
            next_eps = layers[i + 1].params["eps"]
        else:
            next_norm = None
            next_eps = 0.0
        if layer.conv_kernel is None:
            activations, normed = block(
                layer.params, activations, state[i], new_state[i], normed, next_norm
            )
        else:
            activations, normed = layer.conv_kernel(
                layer.params, activations, state[i], new_state[i], next_norm, next_eps
            )
    return activations


class FrameGraph:
    """One codec direction: a step reads one set of state buffers and writes the other, with one CUDA graph per direction of that swap."""

    def __init__(
        self,
        layers: list[KernelLayer],
        *,
        input_shape: tuple[int, int, int],
        output_shape: tuple[int, ...],
        device: torch.device,
        memory_pool: tuple[int, int],
    ) -> None:
        self.layers = layers
        self.output_shape = output_shape
        self.memory_pool = memory_pool
        self.input = torch.zeros(input_shape, device=device, dtype=torch.bfloat16)
        self.states = [
            [
                torch.zeros(
                    (input_shape[0], layer.context_frames, layer.in_channels),
                    device=device,
                    dtype=torch.bfloat16,
                )
                for layer in layers
            ]
            for _ in range(2)
        ]
        self.live_state_index = 0
        self.graphs: list[torch.cuda.CUDAGraph] = []
        self.outputs: list[torch.Tensor] = []

    @torch.no_grad()
    def capture(self) -> None:
        live_index = self.live_state_index
        # This eager step compiles the kernels and overwrites only the spare buffers.
        run_layers(
            self.layers,
            self.input,
            self.states[live_index],
            self.states[1 - live_index],
        )
        for source_index in (0, 1):
            graph = torch.cuda.CUDAGraph()
            # Other threads of the process may use CUDA during the capture.
            with torch.cuda.graph(
                graph, pool=self.memory_pool, capture_error_mode="thread_local"
            ):
                self.outputs.append(
                    run_layers(
                        self.layers,
                        self.input,
                        self.states[source_index],
                        self.states[1 - source_index],
                    )
                )
            self.graphs.append(graph)

    def step(self, frame: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Advance every row by one frame and return a fresh tensor of output_shape."""
        if not self.graphs:
            self.capture()
        else:
            pass
        self.input.copy_(frame.reshape(self.input.shape))
        self.graphs[self.live_state_index].replay()
        output = self.outputs[self.live_state_index]
        self.live_state_index = 1 - self.live_state_index
        return output.view(self.output_shape).to(dtype, copy=True)

    def reset(self) -> None:
        for layer_state in self.states[self.live_state_index]:
            layer_state.zero_()


# Every stream of a codec shares one copy of the kernel parameters.
CODEC_KERNEL_LAYERS: WeakKeyDictionary[
    VibeVoiceCodec, tuple[list[KernelLayer], list[KernelLayer]]
] = WeakKeyDictionary()


class TritonCodecStream:
    """TorchCodecStream on Triton kernels, equal up to bfloat16 rounding; the first frame of each direction captures its CUDA graphs."""

    def __init__(self, codec: VibeVoiceCodec, batch_size: int) -> None:
        if codec not in CODEC_KERNEL_LAYERS:
            CODEC_KERNEL_LAYERS[codec] = (
                kernel_layers(codec.encoder),
                kernel_layers(codec.decoder),
            )
        else:
            pass
        encoder_layers, decoder_layers = CODEC_KERNEL_LAYERS[codec]
        frame_samples = codec.config.frame_samples
        latent_dim = codec.config.latent_dim
        memory_pool = torch.cuda.graph_pool_handle()
        self.codec = codec
        self.encoder_graph = FrameGraph(
            encoder_layers,
            input_shape=(batch_size, frame_samples, 1),
            output_shape=(batch_size, 1, latent_dim),
            device=codec.device,
            memory_pool=memory_pool,
        )
        self.decoder_graph = FrameGraph(
            decoder_layers,
            input_shape=(batch_size, 1, latent_dim),
            output_shape=(batch_size, frame_samples),
            device=codec.device,
            memory_pool=memory_pool,
        )

    def reset(self) -> None:
        self.encoder_graph.reset()
        self.decoder_graph.reset()

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Latent means [B, 1, latent_dim] of the next frame [B, frame_samples]."""
        return self.encoder_graph.step(waveform, self.codec.dtype)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Audio [B, frame_samples] of the next latents [B, 1, latent_dim]."""
        return self.decoder_graph.step(latents, self.codec.dtype)
