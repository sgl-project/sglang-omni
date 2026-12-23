# SPDX-License-Identifier: Apache-2.0
"""Request-keyed incremental decoder for causal VoxCPM AudioVAEs."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Literal

import torch
from torch import nn


class BatchedStreamingVAEDecoder:
    """Patch causal layers so dynamically batched streams keep separate state."""

    def __init__(
        self,
        vae: nn.Module,
        causal_conv_type: type[nn.Conv1d],
        causal_transpose_conv_type: type[nn.ConvTranspose1d],
    ) -> None:
        self.vae = vae
        self.causal_conv_type = causal_conv_type
        self.causal_transpose_conv_type = causal_transpose_conv_type
        self.layer_states: dict[int, dict[Hashable, torch.Tensor]] = {}
        self.active_stream_ids: Sequence[Hashable] | None = None
        self.initialized_stream_ids: set[Hashable] = set()
        self.decode_policy: Literal["stateful", "window", "zero_context"] = "stateful"
        self.window_history: dict[Hashable, torch.Tensor] = {}
        self.install()

    @torch.inference_mode()
    def decode_chunks(
        self,
        chunks: torch.Tensor,
        stream_ids: Sequence[Hashable],
        initial_contexts: Sequence[torch.Tensor | None] | None = None,
        *,
        patch_size: int | None = None,
        prefix_lengths: Sequence[int] | None = None,
        audio_samples_per_latent: int | None = None,
    ) -> torch.Tensor:
        if chunks.ndim != 3:
            raise ValueError("VAE chunks must have shape [batch, latent_dim, time]")
        else:
            pass
        if len(stream_ids) != chunks.shape[0] or len(set(stream_ids)) != len(
            stream_ids
        ):
            raise ValueError("stream_ids must be unique and match the VAE batch")
        else:
            pass
        contexts = (
            initial_contexts
            if initial_contexts is not None
            else [None] * len(stream_ids)
        )
        if len(contexts) != len(stream_ids):
            raise ValueError("initial_contexts must match stream_ids")
        else:
            pass

        if patch_size is not None and (
            patch_size < 1
            or chunks.size(-1) < patch_size
            or chunks.size(-1) % patch_size
        ):
            raise ValueError("VAE input must contain whole patches")
        elif self.decode_policy == "window":
            if (
                patch_size is None
                or audio_samples_per_latent is None
                or audio_samples_per_latent < 1
                or prefix_lengths is None
                or len(prefix_lengths) != len(stream_ids)
                or any(length < 1 for length in prefix_lengths)
            ):
                raise ValueError(
                    "window decoding requires valid patch and per-request prefix lengths"
                )
            else:
                pass
        else:
            pass
        missing = object()
        window_snapshot = {
            stream_id: self.window_history.get(stream_id) for stream_id in stream_ids
        }
        snapshot = {
            key: {rid: states.get(rid, missing) for rid in stream_ids}
            for key, states in self.layer_states.items()
        }
        initialized = self.initialized_stream_ids.intersection(stream_ids)
        try:
            for rid, context in zip(stream_ids, contexts):
                if rid in self.initialized_stream_ids:
                    continue
                else:
                    pass
                if context is not None and context.numel():
                    if context.ndim != 3 or context.shape[0] != 1:
                        raise ValueError(
                            "initial VAE context must have shape [1, D, T]"
                        )
                    else:
                        pass
                    if self.decode_policy == "window":
                        self.window_history[rid] = context
                    elif self.decode_policy == "zero_context":
                        pass
                    else:
                        self.decode_active_streams(context, [rid])
                else:
                    pass
                self.initialized_stream_ids.add(rid)
            if self.decode_policy == "window":
                assert patch_size is not None and prefix_lengths is not None
                assert audio_samples_per_latent is not None
                assert self.active_stream_ids is None
                audio_patches: list[torch.Tensor] = []
                for patches in chunks.split(patch_size, dim=-1):
                    # note (abinzzz): Padding all windows to one length would let one long prefix slow down every other stream.
                    windows_by_frame_count: dict[int, dict[Hashable, torch.Tensor]] = {}
                    for stream_id, patch, prefix_length in zip(
                        stream_ids, patches.split(1), prefix_lengths
                    ):
                        retained_frames = (prefix_length - 1) * patch_size
                        history = self.window_history.get(stream_id, patch[:, :, :0])
                        start_frame = max(0, history.size(-1) - retained_frames)
                        window = torch.cat((history[:, :, start_frame:], patch), dim=-1)
                        start_frame = max(0, window.size(-1) - retained_frames)
                        self.window_history[stream_id] = window[:, :, start_frame:]
                        windows = windows_by_frame_count.setdefault(window.size(-1), {})
                        windows[stream_id] = window
                    audio_by_stream_id: dict[Hashable, torch.Tensor] = {}
                    for windows in windows_by_frame_count.values():
                        decoded = self.vae.decode(torch.cat(list(windows.values())))
                        audio = decoded[:, :, -patch_size * audio_samples_per_latent :]
                        audio_by_stream_id.update(zip(windows, audio.split(1)))
                    audio_patches.append(
                        torch.cat(
                            [audio_by_stream_id[stream_id] for stream_id in stream_ids]
                        )
                    )
                return torch.cat(audio_patches, dim=-1)
            else:
                return self.decode_active_streams(chunks, stream_ids)
        except Exception:
            for key, states in self.layer_states.items():
                for rid, old in snapshot[key].items():
                    if old is missing:
                        states.pop(rid, None)
                    else:
                        states[rid] = old
            for stream_id, previous in window_snapshot.items():
                if previous is None:
                    self.window_history.pop(stream_id, None)
                else:
                    self.window_history[stream_id] = previous
            self.initialized_stream_ids.difference_update(stream_ids)
            self.initialized_stream_ids.update(initialized)
            raise

    def release(self, stream_id: Hashable) -> None:
        self.initialized_stream_ids.discard(stream_id)
        self.window_history.pop(stream_id, None)
        for states in self.layer_states.values():
            states.pop(stream_id, None)

    def clear(self) -> None:
        self.initialized_stream_ids.clear()
        self.window_history.clear()
        for states in self.layer_states.values():
            states.clear()

    def decode_active_streams(
        self, chunks: torch.Tensor, stream_ids: Sequence[Hashable]
    ) -> torch.Tensor:
        if self.active_stream_ids is not None:
            raise RuntimeError("streaming VAE decode is not reentrant")
        else:
            pass
        self.active_stream_ids = stream_ids
        try:
            return self.vae.decode(chunks)
        finally:
            self.active_stream_ids = None

    def stream_ids_for_batch(self, batch: int) -> Sequence[Hashable]:
        if self.active_stream_ids is None or len(self.active_stream_ids) != batch:
            raise RuntimeError("causal VAE layer ran outside decode_chunks")
        else:
            pass
        return self.active_stream_ids

    def install(self) -> None:
        for module in self.vae.decoder.modules():
            if isinstance(module, self.causal_conv_type):
                padding = (
                    module.causal_padding_samples * 2
                    - module.causal_output_padding_samples
                )
                self.patch_conv(module, padding)
            elif isinstance(module, self.causal_transpose_conv_type):
                trim = (
                    module.causal_padding_samples * 2
                    - module.causal_output_padding_samples
                )
                context = (
                    (module.kernel_size[0] - 1) * module.dilation[0] // module.stride[0]
                )
                if context > 0:
                    self.patch_transpose(module, context, trim)
                else:
                    pass
            else:
                pass

    def patch_conv(self, module: nn.Conv1d, padding: int) -> None:
        states = self.layer_states.setdefault(id(module), {})

        def forward(
            x: torch.Tensor,
            *,
            _module: nn.Conv1d = module,
            _padding: int = padding,
            layer_states: dict[Hashable, torch.Tensor] = states,
        ) -> torch.Tensor:
            if self.active_stream_ids is None or not _padding:
                return type(_module).forward(_module, x)
            else:
                pass
            stream_ids = self.stream_ids_for_batch(x.shape[0])
            contexts = []
            for rid in stream_ids:
                state = layer_states.get(rid)
                if state is None:
                    state = x.new_zeros((x.shape[1], _padding))
                else:
                    pass
                contexts.append(state)
            combined = torch.cat((torch.stack(contexts), x), -1)
            next_states = combined[..., -_padding:].detach()
            for index, rid in enumerate(stream_ids):
                layer_states[rid] = next_states[index].clone()
            return nn.Conv1d.forward(_module, combined)

        module.forward = forward  # type: ignore[method-assign]

    def patch_transpose(
        self, module: nn.ConvTranspose1d, context: int, trim: int
    ) -> None:
        states = self.layer_states.setdefault(id(module), {})

        def forward(
            x: torch.Tensor,
            *,
            _module: nn.ConvTranspose1d = module,
            _context: int = context,
            _trim: int = trim,
            layer_states: dict[Hashable, torch.Tensor] = states,
        ) -> torch.Tensor:
            if self.active_stream_ids is None:
                return type(_module).forward(_module, x)
            else:
                pass
            stream_ids = self.stream_ids_for_batch(x.shape[0])
            contexts = []
            for rid in stream_ids:
                state = layer_states.get(rid)
                if state is None:
                    state = x.new_zeros((x.shape[1], _context))
                else:
                    pass
                contexts.append(state)
            combined = torch.cat((torch.stack(contexts), x), -1)
            next_states = combined[..., -_context:].detach()
            for index, rid in enumerate(stream_ids):
                layer_states[rid] = next_states[index].clone()
            output = nn.ConvTranspose1d.forward(_module, combined)
            left = _context * _module.stride[0]
            return output[..., left:-_trim] if _trim else output[..., left:]

        module.forward = forward  # type: ignore[method-assign]


__all__ = ["BatchedStreamingVAEDecoder"]
