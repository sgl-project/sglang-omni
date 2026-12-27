# SPDX-License-Identifier: Apache-2.0
"""DiT and stereo audio decoding for ACE Music."""

from pathlib import Path
from typing import Literal, Protocol

import torch
from torch import Tensor

from sglang_omni.models.ace_music_flash.audio_decoder import AceMusicFlashAudioDecoder
from sglang_omni.models.ace_music_flash.condition import Condition
from sglang_omni.models.ace_music_flash.dit import AceMusicFlashDiT
from sglang_omni.models.ace_music_flash.timeline import (
    CODEC_TAIL,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    Timeline,
)


class CancellationCheck(Protocol):
    def __call__(self) -> bool: ...


class AceMusicFlashRuntime:
    def __init__(
        self,
        model_path: str,
        device: torch.device,
        *,
        dit_steps: int,
        dit_sampler: Literal["euler", "ab3"],
        use_cudagraph: bool,
    ) -> None:
        assets = Path(model_path)
        self.device = device
        self.dit_steps = dit_steps
        self.dit_sampler = dit_sampler
        self.dit = AceMusicFlashDiT(
            assets / "dit",
            device,
            use_cudagraph=use_cudagraph,
        )
        self.decoder = AceMusicFlashAudioDecoder(assets / "decoder", device)

    @torch.inference_mode()
    def render(
        self,
        music_tokens: list[int],
        condition: Condition,
        seed: int | None,
        cancelled: CancellationCheck,
    ) -> Tensor:
        if len(music_tokens) < 2:
            raise ValueError("ACE Music needs at least two generated music tokens")
        else:
            pass
        timeline = Timeline(device=self.device)
        pieces: list[Tensor] = []
        available = len(music_tokens)
        while window := timeline.next_window(available, closed=True):
            if cancelled():
                raise InterruptedError("ACE Music generation cancelled")
            else:
                pass
            reference = timeline.reference(window)
            latent, _ = self.dit.generate(
                music_tokens[window.start : window.end],
                condition,
                reference,
                seed=seed,
                redo=window.redo,
                steps=self.dit_steps,
                sampler=self.dit_sampler,
            )
            pcm_start = timeline.pcm_start_for(window)
            decoded = self.decoder.decode(latent, start_sample=pcm_start)
            valid_samples = max(0, int(decoded.shape[0]) - CODEC_TAIL)
            _, delta = timeline.accept(
                window,
                latent,
                decoded[:valid_samples],
                pcm_start=pcm_start,
                codec_tail=CODEC_TAIL,
            )
            if delta.numel() > 0:
                pieces.append(delta)
            else:
                pass
        _, tail = timeline.finish()
        if tail.numel() > 0:
            pieces.append(tail)
        else:
            pass
        if not pieces:
            raise RuntimeError("ACE Music audio decoder produced no samples")
        else:
            pass
        audio = torch.cat(pieces, dim=0) if len(pieces) > 1 else pieces[0]
        if not torch.isfinite(audio).all():
            raise FloatingPointError(
                "ACE Music audio decoder produced non-finite samples"
            )
        else:
            pass
        if cancelled():
            raise InterruptedError("ACE Music generation cancelled")
        else:
            return audio.clamp(-1.0, 1.0).transpose(0, 1).contiguous()


__all__ = ["AceMusicFlashRuntime", "SAMPLE_RATE", "SAMPLES_PER_FRAME"]
