# SPDX-License-Identifier: Apache-2.0
"""Causal NCL AudioVAE decode from the stable boundary of a stream."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from dots_tts.modules.vocoder.vocoder_inference import VocoderInference
else:
    pass


def left_history(value: torch.Tensor, ends: torch.Tensor, width: int) -> torch.Tensor:
    positions = ends[:, None] + torch.arange(-width, 0, device=value.device)
    samples = value.gather(
        2, positions.clamp_min(0)[:, None].expand(-1, value.size(1), -1)
    )
    return samples.masked_fill(positions[:, None] < 0, 0)


class DotsIncrementalDecoder:
    """Only the centered input convolution needs future frames. All later stages are causal."""

    def __init__(self, inference: VocoderInference) -> None:
        decoder = getattr(inference.vocoder, "decoder", None)
        if decoder is None:
            raise ValueError("Incremental AudioVAE requires a vocoder decoder module")
        else:
            self.decoder = decoder
        from sglang_omni.models.dots_tts.compat import import_dots_tts

        import_dots_tts()
        from dots_tts.modules.vocoder.bigvgan import AMPBlock1

        self.hop_size = int(inference.vocoder.hop_size)
        self.lookahead = int(
            inference._decoder_stream_lookahead()
        )  # noqa: leading-underscore  # AudioVAE API
        self.channels = int(decoder.conv_pre.in_channels)
        pre = decoder.conv_pre
        if (
            self.lookahead < 1
            or pre.causal
            or pre.kernel_size != (2 * self.lookahead + 1,)
            or pre.padding != (self.lookahead,)
            or pre.padding_mode != "zeros"
            or pre.stride != (1,)
            or pre.dilation != (1,)
            or pre.groups != 1
        ):
            raise ValueError(
                "Incremental AudioVAE requires a centered input convolution"
            )
        elif (
            not decoder.ups
            or decoder.num_upsamples != len(decoder.ups)
            or decoder.num_kernels < 1
            or len(decoder.resblocks) != len(decoder.ups) * decoder.num_kernels
            or not all(isinstance(block, AMPBlock1) for block in decoder.resblocks)
        ):
            raise ValueError(
                "Incremental AudioVAE requires one AMPBlock1 group per stage"
            )
        else:
            pass
        self.shapes = [(self.channels, 2 * self.lookahead)]
        self.strides: list[int] = []
        self.groups: list[tuple[nn.Module, ...]] = []
        factor = 1
        channels = pre.out_channels
        stable_frames = self.lookahead
        for index, stage in enumerate(decoder.ups):
            if len(stage) != 1:
                raise ValueError(
                    "Incremental AudioVAE requires one upsampler per stage"
                )
            else:
                upsample = stage[0]
            stride = upsample.stride
            if (
                not isinstance(stride, int)
                or stride < 1
                or not upsample.causal
                or upsample.kernel_size != (2 * stride,)
                or upsample.padding != (0,)
                or upsample.dilation != (1,)
                or upsample.output_padding != (0,)
                or upsample.in_channels != channels
            ):
                raise ValueError(f"Unsupported causal upsampler at stage {index}")
            else:
                self.strides.append(stride)
            self.shapes.append((channels, 1))
            channels = upsample.out_channels
            factor *= stride
            start = index * decoder.num_kernels
            blocks = tuple(decoder.resblocks[start : start + decoder.num_kernels])
            self.groups.append(blocks)
            convolutions = [
                conv for block in blocks for conv in (*block.convs1, *block.convs2)
            ]
            if index == len(decoder.ups) - 1:
                convolutions.append(decoder.conv_post)
            else:
                pass
            if any(
                not conv.causal
                or conv.stride != (1,)
                or conv.padding != (0,)
                or conv.in_channels != channels
                or conv.left_padding != conv.dilation[0] * (conv.kernel_size[0] - 1)
                for conv in convolutions
            ):
                raise ValueError(f"Unsupported residual convolution at stage {index}")
            else:
                pass
            context = max(
                inference._ampblock_left_context(block) for block in blocks
            )  # noqa: leading-underscore  # AudioVAE API
            if index == len(decoder.ups) - 1:
                context += inference._activation_left_context(
                    decoder.activation_post
                )  # noqa: leading-underscore  # AudioVAE API
                context += decoder.conv_post.left_padding
            else:
                pass
            self.shapes.append((channels, context))
            stable_frames = max(stable_frames, math.ceil(context / factor))
        if factor != self.hop_size or decoder.conv_post.out_channels != 1:
            raise ValueError(
                "AudioVAE upsampling does not produce one mono hop per frame"
            )
        else:
            self.warm_frames = stable_frames + self.lookahead
        self.widths = [channels * width for channels, width in self.shapes]
        self.history_size = sum(self.widths)

    def run_stage(self, index: int, value: torch.Tensor) -> torch.Tensor:
        blocks = self.groups[index]
        output = blocks[0](value)
        for block in blocks[1:]:
            output = output + block(value)
        output = output / len(blocks)
        if index + 1 < len(self.strides):
            return output
        else:
            output = self.decoder.conv_post(self.decoder.activation_post(output))
            if self.decoder.h.get("use_tanh_at_final", True):
                return output.tanh()
            else:
                return output.clamp(-1, 1)

    def cold(
        self, window: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Save pre-convolution history at the input end and downstream history at the stable end."""
        history = [left_history(window, valid, 2 * self.lookahead)]
        value = self.decoder.conv_pre(window)
        ends = (valid - self.lookahead).clamp_min(0)
        for index, stride in enumerate(self.strides):
            history.append(left_history(value, ends, 1))
            value = self.decoder.ups[index][0](value)
            ends = ends * stride
            history.append(left_history(value, ends, self.shapes[2 * index + 2][1]))
            value = self.run_stage(index, value)
        return value, torch.cat([part.flatten(1) for part in history], dim=1)

    def warm(
        self, frames: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Propose a new state without mutating the live slot or replay inputs."""
        parts = history.split(self.widths, dim=1)
        previous = [
            part.view(-1, *shape)
            for part, shape in zip(parts, self.shapes, strict=True)
        ]
        joined = torch.cat((previous[0], frames), dim=-1)
        updated = [joined[..., -2 * self.lookahead :]]
        pre = self.decoder.conv_pre
        value = F.conv1d(joined, pre.weight, pre.bias)
        for index, stride in enumerate(self.strides):
            carry, context = previous[2 * index + 1 : 2 * index + 3]
            updated.append(value[..., -1:])
            value = self.decoder.ups[index][0](torch.cat((carry, value), dim=-1))[
                ..., stride:
            ]
            joined = torch.cat((context, value), dim=-1)
            updated.append(joined[..., -context.size(2) :])
            value = self.run_stage(index, joined)[..., context.size(2) :]
        return value, torch.cat([part.flatten(1) for part in updated], dim=1)
