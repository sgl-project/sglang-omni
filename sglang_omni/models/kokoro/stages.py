# SPDX-License-Identifier: Apache-2.0
"""Kokoro synthesis with one streamed audio block per text segment."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from sglang_omni.models.kokoro.config import checkpoint_voices
from sglang_omni.models.kokoro.scheduler import KokoroScheduler, split_phonemes
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.utils.device import resolve_concrete_device

try:
    from kokoro import KModel, KPipeline
    from spacy.util import is_package
except ModuleNotFoundError as error:
    if error.name not in {"kokoro", "misaki", "spacy"}:
        raise
    else:
        KModel = KPipeline = is_package = None

REPOSITORY = "hexgrad/Kokoro-82M"
VOICE_SHAPE = (510, 1, 256)


def create_synthesis_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
) -> KokoroScheduler:
    if KModel is None or KPipeline is None or is_package is None:
        raise RuntimeError(
            "Install kokoro==0.9.4 and misaki[en,zh]==0.9.4 as described in docs/cookbook/kokoro.md"
        )
    elif not is_package("en_core_web_sm"):
        raise RuntimeError(
            "Install en_core_web_sm before starting Kokoro with python -m spacy download en_core_web_sm"
        )
    else:
        pass
    root = resolve_model_path(model_path)
    target = resolve_concrete_device(device, gpu_id)
    voices: dict[str, torch.Tensor] = {}
    for name in checkpoint_voices(root):
        voice = torch.load(
            root / "voices" / f"{name}.pt", weights_only=True, map_location="cpu"
        )
        if (
            not isinstance(voice, torch.Tensor)
            or voice.shape != VOICE_SHAPE
            or voice.dtype != torch.float32
            or not torch.isfinite(voice).all()
        ):
            raise ValueError(f"Invalid Kokoro voice tensor for {name}")
        else:
            voices[name] = voice.to(target)
    model = (
        KModel(
            repo_id=REPOSITORY,
            config=str(root / "config.json"),
            model=str(root / "kokoro-v1_0.pth"),
        )
        .to(target)
        .eval()
    )
    pipelines = {
        accent: KPipeline(lang_code=accent, model=False, repo_id=REPOSITORY)
        for accent in sorted({name[0] for name in voices})
    }

    def synthesize_segments(
        text: str, voice: str, speed: float
    ) -> Iterator[torch.Tensor]:
        if voice not in voices:
            raise ValueError(f"Unknown Kokoro voice: {voice}")
        else:
            pack = voices[voice]
        pipeline = pipelines[voice[0]]
        for line in text.strip().splitlines():
            if not line.strip():
                continue
            else:
                phonemes, tokens = pipeline.g2p(line)
            if pipeline.lang_code == "z":
                groups = (phonemes,)
            else:
                groups = (group for _, group, _ in pipeline.en_tokenize(tokens))
            for group in groups:
                for segment in split_phonemes(group, pack.shape[0]):
                    yield KPipeline.infer(model, segment, pack, speed).audio

    return KokoroScheduler(synthesize_segments)
