# SPDX-License-Identifier: Apache-2.0
"""The fast decoder of Irodori-TTS: an inverse-STFT decoder of the DACVAE latents, writing 24 kHz audio.

It ships as Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder, whose weights file holds the DACVAE encoder and this decoder. The layout follows the decoder of Liquid Codec: latents repeat up to the STFT frame rate, gated short convolutions and windowed attention run at that rate, and a linear head predicts log-magnitude and phase for an inverse STFT. Unlike Liquid Codec, the convolutions are centred and the attention window is symmetric.

Module names follow the weights file. The decoder runs in float32: the original reports clear quality loss in bfloat16.

Clips decode packed into one sequence: zeros between clips stand in for the convolutions' padding, attention stays inside each clip's window, and the gap keeps the STFT frames of neighbouring clips out of each other's samples, so every clip decodes as it would alone, in one pass for a batch of clips. The pass is launch-bound, so on CUDA it replays a graph captured at the next packed length up, padding with more zeros.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

FAST_DECODER_FORMAT = "semantic-dacvae-fast-decoder"
FAST_DECODER_VERSION = 1
FAST_DECODER_TYPE = "lfm"
RMS_NORM_EPSILON = 1e-5
# note (XXXXRT666): queries per attention block; each block reads its own positions and window positions on either side, so attention costs length x (block + 2 window) instead of length squared
ATTENTION_BLOCK = 64
# note (XXXXRT666): the token id of positions outside the packed sequence, which no token shares
OUTSIDE_TOKEN_ID = -(1 << 40)
# note (XXXXRT666): packed lengths in STFT frames with a CUDA graph, multiples of ATTENTION_BLOCK; the decoder stage packs at most 1500 latent frames by default, 4500 STFT frames and the gaps, which the last covers; a longer batch runs eagerly
GRAPH_LENGTHS = (256, 512, 1024, 2048, 4608)


@dataclass(frozen=True, kw_only=True)
class PackedClips:
    """Where each clip sits in the packed sequence at the STFT frame rate, built on the host.

    indices (2, length) holds each position's token id, the clip index or a negative id of its own for the zeros around clips, which therefore attend only to themselves, and its position from the clip's start for the rotary angles; gather lists the clip positions in order.
    """

    starts: list[int]
    lengths: list[int]
    indices: torch.Tensor
    gather: torch.Tensor


@dataclass(frozen=True, kw_only=True)
class DecoderGraph:
    """A CUDA graph of FastDecoder.forward_packed at one packed length, with its static inputs and output."""

    graph: torch.cuda.CUDAGraph
    latents: torch.Tensor
    indices: torch.Tensor
    audio: torch.Tensor


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        # note (XXXXRT666): one fused kernel where the written-out form launches six; a pass has 39 norms, half its kernels before
        return F.rms_norm(states, self.weight.shape, self.weight, RMS_NORM_EPSILON)


class GatedMLP(nn.Module):
    """SwiGLU feed-forward."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(states)) * self.w3(states))


class ShortConv(nn.Module):
    """Gated short convolution with a centred depthwise kernel."""

    def __init__(self, dim: int, kernel_size: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.conv = nn.Conv1d(
            dim, dim, kernel_size, padding=kernel_size // 2, groups=dim, bias=False
        )
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, states: torch.Tensor, inside: torch.Tensor) -> torch.Tensor:
        """states (length, dim) packed; the convolution reads zeros outside the clips, as at the edges of a clip decoded alone."""
        gate_in, gate_out, values = self.in_proj(states).chunk(3, dim=-1)
        mixed = torch.where(inside[:, None], gate_in * values, 0.0)
        convolved = self.conv(mixed.T[None])[0].T
        return self.out_proj(gate_out * convolved)


def apply_rotary(
    states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    half = states.shape[-1] // 2
    rotated = torch.cat((-states[..., half:], states[..., :half]), dim=-1)
    return states * cos + rotated * sin


def block_attention_mask(token_ids: torch.Tensor, window: int) -> torch.Tensor:
    """The mask block_window_attention takes: each position attends to the positions of its own token id within window positions.

    token_ids (length,) is the clip index of each position, or a negative id of its own for the zeros between clips, which therefore attend only to themselves.
    """
    length = token_ids.shape[0]
    blocks = -(-length // ATTENTION_BLOCK)
    tail = blocks * ATTENTION_BLOCK - length
    span = ATTENTION_BLOCK + 2 * window
    query_ids = F.pad(token_ids, (0, tail), value=OUTSIDE_TOKEN_ID).view(
        blocks, ATTENTION_BLOCK
    )
    key_ids = F.pad(token_ids, (window, window + tail), value=OUTSIDE_TOKEN_ID).unfold(
        0, span, ATTENTION_BLOCK
    )
    offsets = (
        torch.arange(span, device=token_ids.device)[None]
        - torch.arange(ATTENTION_BLOCK, device=token_ids.device)[:, None]
    )
    in_window = (offsets >= 0) & (offsets <= 2 * window)
    return (in_window[None] & (query_ids[:, :, None] == key_ids[:, None, :]))[:, None]


def block_window_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """(heads, length, head_dim) each, under a mask from block_attention_mask.

    The sequence is cut into blocks of ATTENTION_BLOCK queries; a block reads its positions and window positions on either side.
    """
    heads, length, head_dim = queries.shape
    blocks = mask.shape[0]
    tail = blocks * ATTENTION_BLOCK - length
    span = ATTENTION_BLOCK + 2 * window
    blocked_queries = (
        F.pad(queries, (0, 0, 0, tail))
        .view(heads, blocks, ATTENTION_BLOCK, head_dim)
        .transpose(0, 1)
    )

    def windows(states: torch.Tensor) -> torch.Tensor:
        padded = F.pad(states, (0, 0, window, window + tail))
        windowed = padded.unfold(1, span, ATTENTION_BLOCK).permute(1, 0, 3, 2)
        # note (siju-samuel): XPU SDPA cannot build a oneDNN memory descriptor for the overlapping strides of unfolded windows
        if windowed.device.type == "xpu":
            return windowed.contiguous()
        else:
            return windowed

    attended = F.scaled_dot_product_attention(
        blocked_queries, windows(keys), windows(values), attn_mask=mask
    )
    return attended.transpose(0, 1).reshape(heads, -1, head_dim)[:, :length]


class WindowAttention(nn.Module):
    """Grouped-query attention over a symmetric local window, with rotary positions, RMS-normalized queries and keys and a sigmoid gate per head."""

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, dim, bias=False)
        self.g_proj = nn.Linear(dim, num_heads, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        window: int,
    ) -> torch.Tensor:
        length = states.shape[0]
        queries = self.q_norm(
            self.q_proj(states).view(length, self.num_heads, self.head_dim)
        ).transpose(0, 1)
        keys = self.k_norm(
            self.k_proj(states).view(length, self.num_kv_heads, self.head_dim)
        ).transpose(0, 1)
        values = (
            self.v_proj(states)
            .view(length, self.num_kv_heads, self.head_dim)
            .transpose(0, 1)
        )
        groups = self.num_heads // self.num_kv_heads
        # note (XXXXRT666): FlashAttention has no float32 kernel and the decoder must stay in float32, so the window is a mask for SDPA over blocks
        attended = block_window_attention(
            apply_rotary(queries, cos, sin),
            apply_rotary(keys, cos, sin).repeat_interleave(groups, dim=0),
            values.repeat_interleave(groups, dim=0),
            mask,
            window,
        )
        gate = torch.sigmoid(self.g_proj(states)).unsqueeze(-1)
        return self.o_proj((attended.transpose(0, 1) * gate).reshape(length, -1))


class FastDecoderLayer(nn.Module):
    """A short convolution or attention, then a feed-forward, each between a pre-norm and a post-norm."""

    def __init__(
        self,
        *,
        dim: int,
        ffn_dim: int,
        is_attention: bool,
        num_heads: int,
        num_kv_heads: int,
        kernel_size: int,
    ) -> None:
        super().__init__()
        self.self_attn = (
            WindowAttention(dim, num_heads, num_kv_heads) if is_attention else None
        )
        self.conv = None if is_attention else ShortConv(dim, kernel_size)
        self.feed_forward = GatedMLP(dim, ffn_dim)
        self.operator_norm = RMSNorm(dim)
        self.post_operator_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)
        self.post_ffn_norm = RMSNorm(dim)

    def forward(
        self,
        states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        inside: torch.Tensor,
        mask: torch.Tensor,
        window: int,
    ) -> torch.Tensor:
        normed = self.operator_norm(states)
        if self.self_attn is not None:
            mixed = self.self_attn(normed, cos, sin, mask, window)
        else:
            assert self.conv is not None
            mixed = self.conv(normed, inside)
        states = states + self.post_operator_norm(mixed)
        return states + self.post_ffn_norm(self.feed_forward(self.ffn_norm(states)))


class FastDecoder(nn.Module):
    """Latents (frames, latent_dim) to float32 audio at sample_rate, hop_length samples per latent frame."""

    def __init__(
        self,
        *,
        latent_dim: int,
        dim: int,
        ffn_dim: int,
        num_layers: int,
        attention_layers: list[int],
        num_heads: int,
        num_kv_heads: int,
        window: int,
        kernel_size: int,
        upsample: int,
        n_fft: int,
        stft_hop_length: int,
        sample_rate: int,
        rope_theta: float,
        max_log_magnitude: float,
        output_gain: float,
    ) -> None:
        super().__init__()
        if (
            dim % num_heads
            or num_heads % num_kv_heads
            or (dim // num_heads) % 2
            or kernel_size % 2 == 0
            or (n_fft - stft_hop_length) % 2
        ):
            raise ValueError(
                "fast decoder: the head width must be even and divide the model width, and the kernel and STFT sizes must be centred"
            )
        else:
            pass
        self.latent_dim = latent_dim
        self.window = window
        self.upsample = upsample
        self.n_fft = n_fft
        self.stft_hop_length = stft_hop_length
        self.sample_rate = sample_rate
        self.hop_length = upsample * stft_hop_length
        self.max_log_magnitude = max_log_magnitude
        self.output_gain = output_gain
        # note (XXXXRT666): zeros between packed clips, as many as the convolution reads on either side and enough that no STFT frame of one clip reaches the kept samples of the next
        self.gap = max(
            kernel_size // 2, -(-(n_fft - stft_hop_length) // (2 * stft_hop_length))
        )
        self.in_proj = nn.Linear(latent_dim, dim)
        self.layers = nn.ModuleList(
            FastDecoderLayer(
                dim=dim,
                ffn_dim=ffn_dim,
                is_attention=index in attention_layers,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                kernel_size=kernel_size,
            )
            for index in range(num_layers)
        )
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, n_fft + 2)
        head_dim = dim // num_heads
        inverse_frequencies = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        self.register_buffer("inv_freq", inverse_frequencies, persistent=False)
        self.register_buffer("stft_window", torch.hann_window(n_fft), persistent=False)
        self.graphs: dict[int, DecoderGraph] = {}
        self.warm_lengths: tuple[int, ...] = ()

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> FastDecoder:
        """The decoder of a fast-decoder weights file, in float32."""
        decoder = payload.get("decoder")
        if (
            payload.get("format") != FAST_DECODER_FORMAT
            or payload.get("version") != FAST_DECODER_VERSION
            or not isinstance(decoder, Mapping)
            or decoder.get("type") != FAST_DECODER_TYPE
        ):
            raise ValueError(
                f"not a version {FAST_DECODER_VERSION} fast-decoder weights file with an {FAST_DECODER_TYPE} decoder"
            )
        else:
            config = decoder["config"]
            state = decoder["state_dict"]
        assert isinstance(config, Mapping) and isinstance(state, Mapping)
        dim = int(config["dim"])
        ffn_dim = config.get("ffn_dim")
        fast_decoder = cls(
            latent_dim=int(config["latent_dim"]),
            dim=dim,
            ffn_dim=int(ffn_dim) if ffn_dim else int(dim * 4.5),
            num_layers=int(config["num_layers"]),
            attention_layers=[int(index) for index in config["attention_layers"]],
            num_heads=int(config["num_heads"]),
            num_kv_heads=int(config["num_kv_heads"]),
            window=int(config["window"]),
            kernel_size=int(config["kernel_size"]),
            upsample=int(config["upsample"]),
            n_fft=int(config["n_fft"]),
            stft_hop_length=int(config["hop_length"]),
            sample_rate=int(config["sample_rate"]),
            rope_theta=float(config["rope_theta"]),
            max_log_magnitude=float(config["max_log_magnitude"]),
            output_gain=float(config.get("output_gain", 1.0)),
        )
        fast_decoder.load_state_dict(
            {name: tensor.float() for name, tensor in state.items()}
        )
        return fast_decoder.eval()

    def pack(self, frame_counts: list[int]) -> PackedClips:
        """The packed layout of clips with these latent frame counts, padded to the next length with a graph."""
        lengths = [count * self.upsample for count in frame_counts]
        starts = []
        position = 0
        for length in lengths:
            starts.append(position)
            position += length + self.gap
        total = position - self.gap
        padded = min(
            (
                length
                for length in (*self.graphs, *self.warm_lengths)
                if length >= total
            ),
            default=total,
        )
        token_ids = -1 - np.arange(padded, dtype=np.int64)
        positions = np.zeros(padded, dtype=np.int64)
        for index, (start, length) in enumerate(zip(starts, lengths, strict=True)):
            token_ids[start : start + length] = index
            positions[start : start + length] = np.arange(length)
        return PackedClips(
            starts=starts,
            lengths=lengths,
            indices=torch.from_numpy(np.stack((token_ids, positions))),
            gather=torch.from_numpy(np.flatnonzero(token_ids >= 0)),
        )

    def forward_packed(
        self, latents: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        """The audio of packed latents (length, latent_dim) at the STFT frame rate under indices from pack; each clip's samples are where decode_clips cuts them."""
        token_ids, positions = indices
        inside = token_ids >= 0
        mask = block_attention_mask(token_ids, self.window)
        states = self.in_proj(latents)
        angles = positions[:, None].float() * self.inv_freq
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos(), angles.sin()
        for layer in self.layers:
            states = layer(states, cos, sin, inside, mask, self.window)
        log_magnitude, phase = self.head(self.norm(states)).float().T.chunk(2, dim=0)
        magnitude = log_magnitude.clamp(max=self.max_log_magnitude).exp()
        return self.inverse_stft(torch.polar(magnitude * inside, phase), inside)

    def decode_clips(self, clips: list[torch.Tensor]) -> list[torch.Tensor]:
        """The float32 waveforms (frames * hop_length,) of clips (frames, latent_dim), decoded packed in one pass; they are views of one buffer."""
        packed = self.pack([clip.shape[0] for clip in clips])
        length = packed.indices.shape[1]
        on_device = torch.cat((packed.indices.flatten(), packed.gather)).to(
            self.in_proj.weight.device, non_blocking=True
        )
        indices = on_device[: 2 * length].view(2, length)
        gather = on_device[2 * length :]
        upsampled = torch.cat(clips).float().repeat_interleave(self.upsample, dim=0)
        graph = self.graphs.get(length)
        if graph is not None:
            graph.latents.zero_()
            graph.latents[gather] = upsampled
            graph.indices.copy_(indices)
            graph.graph.replay()
            audio = graph.audio.clone()
        else:
            latents = upsampled.new_zeros(length, self.latent_dim)
            latents[gather] = upsampled
            audio = self.forward_packed(latents, indices)
        trim = (self.n_fft - self.stft_hop_length) // 2
        return [
            audio[
                start * self.stft_hop_length
                + trim : (start + length) * self.stft_hop_length
                + trim
            ]
            for start, length in zip(packed.starts, packed.lengths, strict=True)
        ]

    def warm_up_lengths(self, lengths: tuple[int, ...] = GRAPH_LENGTHS) -> None:
        """Decode once eagerly at these packed lengths and pad to them from then on, for a device that builds its kernels for every new length."""
        device = self.in_proj.weight.device
        for length in lengths:
            latents = torch.zeros(length, self.latent_dim, device=device)
            indices = torch.stack(
                (
                    -1 - torch.arange(length, device=device),
                    torch.zeros(length, dtype=torch.long, device=device),
                )
            )
            self.forward_packed(latents, indices)
        self.warm_lengths = tuple(sorted(lengths))
        self.decode_clips([torch.zeros(1, self.latent_dim, device=device)])

    def capture_graphs(self, lengths: tuple[int, ...] = GRAPH_LENGTHS) -> None:
        """CUDA graphs of forward_packed at these packed lengths, the longest first so the others reuse its memory pool."""
        device = self.in_proj.weight.device
        pool = torch.cuda.graph_pool_handle()
        side_stream = torch.cuda.Stream(device)
        for length in sorted(lengths, reverse=True):
            if length % ATTENTION_BLOCK:
                raise ValueError(
                    f"fast decoder graph length {length} is not a multiple of {ATTENTION_BLOCK}"
                )
            else:
                pass
            latents = torch.zeros(length, self.latent_dim, device=device)
            indices = torch.stack(
                (
                    -1 - torch.arange(length, device=device),
                    torch.zeros(length, dtype=torch.long, device=device),
                )
            )
            # note (XXXXRT666): one eager pass first builds the cuFFT plan and the cuBLAS workspace outside the capture
            side_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side_stream):
                self.forward_packed(latents, indices)
            torch.cuda.current_stream(device).wait_stream(side_stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                audio = self.forward_packed(latents, indices)
            self.graphs[length] = DecoderGraph(
                graph=graph, latents=latents, indices=indices, audio=audio
            )

    def decode_clip(self, latents: torch.Tensor) -> torch.Tensor:
        """The float32 waveform (frames * hop_length,) of one clip's (frames, latent_dim) latents."""
        return self.decode_clips([latents])[0]

    def inverse_stft(
        self, spectrum: torch.Tensor, inside: torch.Tensor
    ) -> torch.Tensor:
        """Overlap-add of the (n_fft // 2 + 1, frames) spectrum's windowed frames, divided by the window envelope of the frames inside clips, times output_gain.

        Frame i covers output samples [i * hop, i * hop + n_fft); with "same" framing a clip starting at frame s keeps samples from s * hop + (n_fft - hop) // 2 on, one hop per frame. Frames between clips are zero and add nothing to the envelope.
        """
        length = spectrum.shape[-1]
        window = self.stft_window.float()
        frames = torch.fft.irfft(spectrum[None], self.n_fft, dim=1) * window[:, None]
        output_size = (1, (length - 1) * self.stft_hop_length + self.n_fft)
        kernel_size = (1, self.n_fft)
        stride = (1, self.stft_hop_length)
        audio = F.fold(frames, output_size, kernel_size, stride=stride)[0, 0, 0]
        envelope = F.fold(
            (window.square()[:, None] * inside)[None],
            output_size,
            kernel_size,
            stride=stride,
        )[0, 0, 0]
        return audio * self.output_gain / envelope
