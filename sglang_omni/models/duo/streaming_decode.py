# SPDX-License-Identifier: Apache-2.0
"""Decodes the Duo video latents one at a time on the MiniMax H3 video VAE, without waiting for later latents.

Rewritten from SolarX-Team/H3-Streaming-VAE-Decoder (https://github.com/SolarX-Team/H3-Streaming-VAE-Decoder) at commit a7c61a6e02bef8539178a17b6e150a775b3a0ebb, file h3_vae/stream_decoder.py, Apache-2.0. solarx/LICENSE is the upstream license; solarx/first_window.pt and solarx/steady.pt are the upstream h3_vae/tables files, unchanged. Changes from upstream: only the configuration the Duo release serves is kept (first refresh and compensation on, no torch.compile, one latent size), the spatial tiles are split across the Codec tile ranks, and each step's layer pass is replayed as a CUDA graph.

The VAE decoder is a bidirectional ViT over windows of 7 latents with stride 5, so a latent's frames would wait for the 2 latents after it. This decoder keeps the weights and the window geometry and decodes each latent when it arrives:

- A window holds slots 0-6 and starts on a multiple of 5; every slot keeps the RoPE position it has in a full window.
- The new latent runs alone at its slot and attends to the cached K/V of the slots before it. Its frames go out at once: 1 frame for latents 0, 5, 10, ..., 4 frames for the others.
- When the window moves, the 2 latents it shares with the previous window run again at slots 0 and 1 together with the window's third latent, only to refill the cache.
- Slot 0 runs again together with latent 1, once per stream.
- a + b * x is taken off every emitted pixel x, and c * x * x off the stream's first frame, with per-channel constants fitted offline: per frame for latents 0-5 (first_window.pt), per slot and frame position after that (steady.pt).
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3VideoVAE
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.vit_utils import (
    create_token_ids,
)

from sglang_omni.models.duo.block_spec import VIDEO_HEIGHT, VIDEO_WIDTH

SOLARX_DIRECTORY = Path(__file__).resolve().parent / "solarx"


def rotate(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The VAE decoder's RoPE, which rotates only the leading cos.shape[-1] channels of each head."""
    rotated, passed = tensor[..., : cos.shape[-1]], tensor[..., cos.shape[-1] :]
    first_half, second_half = torch.chunk(rotated, 2, dim=-1)
    return torch.cat(
        (
            (rotated * cos) + (torch.cat((-second_half, first_half), dim=-1) * sin),
            passed,
        ),
        dim=-1,
    )


class StreamingVideoDecoder:
    """One stream's K/V cache and CUDA graphs on one Codec tile rank; reset() starts the next stream on the same buffers."""

    def __init__(self, vae: MiniMaxH3VideoVAE, group) -> None:
        self.vae = vae
        self.decoder = vae.decoder
        self.group = group
        for module in (vae.decoder, vae.post_quant_conv):
            module.to(dtype=torch.bfloat16)
        self.window_stride = vae.tokens_chunk_size
        self.window = vae.tokens_chunk_size + vae.token_overlap
        self.frames_per_latent = vae.vae_ratio_t
        self.key_frames = vae.vae_ratio_t - vae.frame_pre_padding
        weight = self.decoder.x_embedder.weight
        self.first_table, self.steady_table = (
            {
                name: value.float().to(weight.device)
                for name, value in torch.load(
                    SOLARX_DIRECTORY / file_name, map_location="cpu"
                ).items()
                if torch.is_tensor(value)
            }
            for file_name in ("first_window.pt", "steady.pt")
        )
        y_starts, y_lengths, self.y_overlaps = vae.split_tiles(VIDEO_HEIGHT, True)
        x_starts, x_lengths, self.x_overlaps = vae.split_tiles(VIDEO_WIDTH, True)
        self.columns = len(x_starts)
        ratio = vae.vae_ratio
        self.tiles = [
            (top // ratio, height // ratio, left // ratio, width // ratio)
            for top, height in zip(y_starts, y_lengths)
            for left, width in zip(x_starts, x_lengths)
        ]
        self.owned_tiles = (
            self.tiles
            if group is None
            else self.tiles[group.rank_in_group :: group.world_size]
        )
        _, self.tile_height, _, self.tile_width = self.tiles[0]
        self.tokens_per_slot = self.tile_height * self.tile_width
        self.suffix = 1 + self.decoder.register_tokens.shape[1]
        token_ids = create_token_ids(
            (self.window, self.tile_height, self.tile_width),
            weight.device,
            weight.dtype,
        )
        suffix_ids = torch.zeros(
            (1, self.suffix, 3), device=weight.device, dtype=weight.dtype
        )
        self.cos, self.sin = self.decoder.pos_embed(
            torch.cat([token_ids, suffix_ids], dim=1)
        )
        attention = self.decoder.transformer_blocks[0].attn
        shape = (
            len(self.owned_tiles),
            self.suffix + self.window * self.tokens_per_slot,
            attention.heads,
            attention.dim_head,
        )
        self.keys = [
            torch.empty(shape, dtype=weight.dtype, device=weight.device)
            for _ in self.decoder.transformer_blocks
        ]
        self.values = [
            torch.empty(shape, dtype=weight.dtype, device=weight.device)
            for _ in self.decoder.transformer_blocks
        ]
        self.graphs: dict[tuple[int, int], tuple] = {}
        self.reset()

    def reset(self) -> None:
        self.received = 0
        self.window_start: int | None = None
        self.cached_slots = 0
        self.window_latents: dict[int, torch.Tensor] = {}

    @torch.inference_mode()
    def push(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode the next latent, [1, C, 1, h, w] in the VAE's latent space, into its frames, [1, 3, frames, H, W] in the VAE's normalized pixel space."""
        index = self.received
        self.received += 1
        weight = self.decoder.x_embedder.weight
        latent = self.vae.post_quant_conv(
            latent.to(device=weight.device, dtype=weight.dtype)
        )
        lowest = max(0, index - self.window + 1)
        start = (
            (lowest + self.window_stride - 1) // self.window_stride
        ) * self.window_stride
        if start != self.window_start:
            self.window_start = start
            self.cached_slots = 0
            self.window_latents = {
                kept: tiles
                for kept, tiles in self.window_latents.items()
                if kept >= start
            }
        else:
            pass
        self.window_latents[index] = torch.cat(
            [
                latent[..., top : top + height, left : left + width]
                for top, height, left, width in self.owned_tiles
            ],
            dim=0,
        ).to(weight.dtype)
        slot = index - start
        # Note (Junnan Li): The cached slots are always a prefix of the window, so the slots that run are one range ending at the new latent's slot.
        first_slot = 0 if start == 0 and slot == 1 else self.cached_slots
        tiles = torch.cat(
            [self.window_latents[start + s] for s in range(first_slot, slot + 1)],
            dim=2,
        )

        if (first_slot, slot) not in self.graphs:
            # Note (Junnan Li): The graph reads its slots' RoPE tables at every replay, so they live as long as the graph.
            rope = tuple(
                torch.cat(
                    [
                        table[
                            :,
                            first_slot
                            * self.tokens_per_slot : (slot + 1)
                            * self.tokens_per_slot,
                        ],
                        table[:, self.window * self.tokens_per_slot :],
                    ],
                    dim=1,
                )
                for table in (self.cos, self.sin)
            )
            device = tiles.device
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                static_tiles = tiles.clone()
                for _ in range(2):
                    decoded = self.run_layers(static_tiles, first_slot, slot, rope)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    decoded = self.run_layers(static_tiles, first_slot, slot, rope)
            torch.cuda.current_stream(device).wait_stream(stream)
            self.graphs[(first_slot, slot)] = static_tiles, decoded, graph, rope
        else:
            pass
        static_tiles, decoded, graph, _ = self.graphs[(first_slot, slot)]
        static_tiles.copy_(tiles)
        graph.replay()
        self.cached_slots = slot + 1

        if self.group is None:
            decoded = list(decoded.split(1))
        else:
            decoded = self.vae._all_gather_tiled_results(  # noqa: leading-underscore - upstream VAE API
                list(decoded.split(1)), len(self.tiles)
            )
        frames = (
            self.vae._assemble_tiles(  # noqa: leading-underscore - upstream VAE API
                [
                    decoded[row : row + self.columns]
                    for row in range(0, len(decoded), self.columns)
                ],
                self.y_overlaps,
                self.x_overlaps,
            )
        )
        count = (
            self.key_frames
            if index % self.window_stride == 0
            else self.frames_per_latent
        )
        frames = frames[:, :, self.frames_per_latent - count :]

        if index <= self.window_stride:
            first_frame = (
                0
                if index == 0
                else self.key_frames + self.frames_per_latent * (index - 1)
            )
            offset, slope, curvature = (
                self.first_table[name][:, first_frame : first_frame + count].reshape(
                    1, 3, count, 1, 1
                )
                for name in ("a", "b", "c")
            )
        else:
            offset, slope = (
                self.steady_table[name][
                    slot, :, self.frames_per_latent - count :
                ].reshape(1, 3, count, 1, 1)
                for name in ("a", "b")
            )
        pixels = frames.float()
        # Note (Junnan Li): The first-window table's c is nonzero only for the stream's first frame.
        if index == 0:
            shift = offset + slope * pixels + curvature * pixels * pixels
        else:
            shift = offset + slope * pixels
        return (pixels - shift).to(frames.dtype)

    def run_layers(
        self,
        tiles: torch.Tensor,
        first_slot: int,
        slot: int,
        rope: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """The decoder's layers over slots first_slot..slot of every owned tile; the output pixels of the latent at `slot`."""
        decoder = self.decoder
        tokens_per_slot = self.tokens_per_slot
        suffix = self.suffix
        tile_count = tiles.shape[0]
        fresh_tokens = (slot + 1 - first_slot) * tokens_per_slot
        hidden = decoder.x_embedder(
            tiles.permute(0, 2, 3, 4, 1).reshape(
                tile_count, fresh_tokens, tiles.shape[1]
            )
        )
        tokens = torch.cat(
            [
                hidden,
                decoder.register_tokens.expand(tile_count, -1, -1).to(hidden.dtype),
                hidden.new_zeros(tile_count, 1, hidden.shape[-1]),
            ],
            dim=1,
        )
        fresh_rows = slice(
            suffix + first_slot * tokens_per_slot, suffix + (slot + 1) * tokens_per_slot
        )
        visible = suffix + (slot + 1) * tokens_per_slot
        cos, sin = rope

        for layer, block in enumerate(decoder.transformer_blocks):
            attention = block.attn
            normed = block.norm1(tokens.float()).to(tokens.dtype)
            query, key, value = torch.chunk(
                attention.to_qkv(normed).view(
                    tile_count, tokens.shape[1], -1, 3 * attention.dim_head
                ),
                3,
                dim=-1,
            )
            query = rotate(attention.norm_q(query.float()).to(query.dtype), cos, sin)
            key = rotate(attention.norm_k(key.float()).to(key.dtype), cos, sin)
            keys = self.keys[layer]
            values = self.values[layer]
            # Note (Junnan Li): The register and cls tokens sit at the front of the cache, ahead of the 7 slots.
            keys[:, :suffix] = key[:, fresh_tokens:]
            values[:, :suffix] = value[:, fresh_tokens:]
            keys[:, fresh_rows] = key[:, :fresh_tokens]
            values[:, fresh_rows] = value[:, :fresh_tokens]
            attended = F.scaled_dot_product_attention(
                query.transpose(1, 2),
                keys[:, :visible].transpose(1, 2),
                values[:, :visible].transpose(1, 2),
                dropout_p=0.0,
            ).transpose(1, 2)
            attended = attention.to_out(
                attended.reshape(tile_count, tokens.shape[1], -1)
            )
            tokens = tokens + attended * block.scale1
            normed = block.norm2(tokens.float()).to(tokens.dtype)
            tokens = tokens + block.ff(normed) * block.scale2

        output = decoder.proj_out(
            decoder.norm_out(
                tokens[:, fresh_tokens - tokens_per_slot : fresh_tokens].contiguous()
            )
        )
        patch = decoder.config.patch_size
        patch_t = decoder.config.patch_size_t
        channels = output.shape[2] // (patch_t * patch * patch)
        return (
            output.view(
                tile_count,
                1,
                self.tile_height,
                self.tile_width,
                channels,
                patch_t,
                patch,
                patch,
            )
            .permute(0, 4, 1, 5, 2, 6, 3, 7)
            .contiguous()
            .reshape(
                tile_count,
                channels,
                patch_t,
                self.tile_height * patch,
                self.tile_width * patch,
            )
        )
