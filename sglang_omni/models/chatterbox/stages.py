# SPDX-License-Identifier: Apache-2.0
"""Stage factories for Chatterbox: the text/reference frontend and the S3Gen vocoder."""

from __future__ import annotations

from pathlib import Path

import torch

from sglang_omni.models.chatterbox.engine_builder import (
    create_tts_engine_executor as create_tts_engine_executor,
)
from sglang_omni.models.chatterbox.hf_config import S3GEN_SAMPLE_RATE
from sglang_omni.models.chatterbox.payload_types import ChatterboxState
from sglang_omni.models.chatterbox.request_builders import ChatterboxPreprocessor
from sglang_omni.models.weight_loader import resolve_dtype
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.pipeline_state import load_state
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

S3_TOKEN_RATE = 25
AUDIO_SAMPLES_PER_TOKEN = S3GEN_SAMPLE_RATE // S3_TOKEN_RATE
REQUEST_ERROR_PREFIX = "Chatterbox request:"
CANGJIE_TABLE = "Cangjie5_TC.json"


def create_preprocessing_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    total_gpu_memory_fraction: float | None = None,
    dtype: str = "float32",
    max_concurrency: int = 1,
) -> SimpleScheduler[StagePayload, StagePayload]:
    """Text normalization, tokenization, VoiceEncoder, S3Tokenizer and the S3Gen reference embedding."""
    del total_gpu_memory_fraction
    resolved_device = resolve_concrete_device(device, gpu_id)
    checkpoint_directory = Path(resolve_checkpoint(model_path))
    tokenizer, voice_encoder, s3gen, conds = load_chatterbox_frontends(
        checkpoint_directory,
        device=resolved_device,
        dtype=resolve_dtype(dtype),
    )
    preprocessor = ChatterboxPreprocessor(
        tokenizer=tokenizer,
        voice_encoder=voice_encoder,
        s3gen=s3gen,
        device=resolved_device,
        conds=conds,
    )
    return SimpleScheduler(preprocessor, max_concurrency=max_concurrency)


def load_chatterbox_frontends(
    directory: Path,
    *,
    device: torch.device,
    dtype: torch.dtype,
):
    """The chatterbox frontends on the stage's device; conds is the packaged default voice."""
    try:
        from chatterbox.models.s3gen import S3Gen
        from chatterbox.models.tokenizers.tokenizer import MTLTokenizer
        from chatterbox.models.voice_encoder.voice_encoder import VoiceEncoder
    except ImportError as exc:
        from sglang_omni.models.chatterbox import CHATTERBOX_INSTALL_HINT

        raise RuntimeError(CHATTERBOX_INSTALL_HINT) from exc
    else:
        pass
    tokenizer = MTLTokenizer(str(directory / "mtl_tokenizer.json"))
    ensure_cangjie_mapping(tokenizer, directory)
    voice_encoder = VoiceEncoder()
    voice_encoder.load_state_dict(
        torch.load(directory / "ve.pt", map_location="cpu", weights_only=True)
    )
    s3gen = S3Gen()
    s3gen.load_state_dict(
        torch.load(directory / "s3gen.pt", map_location="cpu", weights_only=True)
    )
    conds = load_default_conditions(directory)
    return (
        tokenizer,
        voice_encoder.to(device=device, dtype=dtype).eval(),
        s3gen.to(device=device, dtype=dtype).eval(),
        conds,
    )


def load_default_conditions(
    directory: Path,
) -> tuple[dict[str, object], dict[str, object]] | None:
    """The packaged conds.pt voice: ({speaker_emb, cond_prompt_speech_tokens}, S3Gen ref_dict)."""
    conds_path = directory / "conds.pt"
    if not conds_path.exists():
        return None
    else:
        pass
    payload = torch.load(conds_path, map_location="cpu", weights_only=True)
    t3_cond = payload["t3"]
    return (
        {
            "speaker_emb": t3_cond["speaker_emb"].float(),
            "cond_prompt_speech_tokens": t3_cond["cond_prompt_speech_tokens"].long(),
        },
        payload["gen"],
    )


def ensure_cangjie_mapping(tokenizer: object, directory: Path) -> None:
    """Backfill the Chinese glyph table from the checkpoint when hub download is unavailable.

    The upstream MTLTokenizer fetches Cangjie5_TC.json through hf_hub_download;
    a serving checkpoint carries the file, so the mapping loads locally instead.
    """
    import json

    converter = tokenizer.cangjie_converter
    if converter.word2cj:
        return
    else:
        pass
    table = directory / CANGJIE_TABLE
    if not table.exists():
        return
    else:
        pass
    with open(table, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    for entry in data:
        word, code = entry.split("\t")[:2]
        converter.word2cj[word] = code
        converter.cj2word.setdefault(code, []).append(word)


def drop_invalid_tokens(speech_tokens: list[int]) -> list[int]:
    """Strip special speech tokens before handing them to S3Gen, like upstream."""
    bos = 6561
    eos = 6562
    start = 0
    if bos in speech_tokens:
        start = speech_tokens.index(bos) + 1
    else:
        pass
    end = len(speech_tokens)
    if eos in speech_tokens:
        end = speech_tokens.index(eos)
    else:
        pass
    return [token for token in speech_tokens[start:end] if 0 <= token < bos]


class ChatterboxVocoder:
    """ChatterboxState speech tokens to a 24 kHz waveform through S3Gen."""

    def __init__(
        self,
        *,
        s3gen: object,
        device: torch.device,
    ) -> None:
        self.s3gen = s3gen
        self.device = device
        self.cached_watermarker: object | None = None

    def ref_dict(self, state: ChatterboxState) -> dict[str, object]:
        tensors = (
            state.ref_prompt_token,
            state.ref_prompt_token_len,
            state.ref_prompt_feat,
            state.ref_embedding,
        )
        if any(tensor is None for tensor in tensors):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} the state carries no S3Gen reference; "
                "the checkpoint is missing conds.pt"
            )
        else:
            pass
        return {
            "prompt_token": state.ref_prompt_token.to(self.device),
            "prompt_token_len": state.ref_prompt_token_len.to(self.device),
            "prompt_feat": state.ref_prompt_feat.to(self.device),
            "prompt_feat_len": None,
            "embedding": state.ref_embedding.to(self.device),
        }

    def __call__(self, payload: StagePayload) -> StagePayload:
        state = load_state(payload, ChatterboxState)
        speech_tokens = drop_invalid_tokens(state.speech_tokens)
        if not speech_tokens:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} the engine produced no speech tokens"
            )
        else:
            pass
        tokens = torch.tensor([speech_tokens], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            wav, _ = self.s3gen.inference(tokens, ref_dict=self.ref_dict(state))
        # note: the token that emits alongside EOS degrades attention, so its audio is dropped.
        wav = wav[0, : (len(speech_tokens) - 1) * AUDIO_SAMPLES_PER_TOKEN]
        wav = wav.float().cpu()
        if state.watermark:
            wav = torch.from_numpy(
                self.watermarker().apply_watermark(
                    wav.numpy(), sample_rate=S3GEN_SAMPLE_RATE
                )
            )
        else:
            pass
        audio = audio_waveform_payload(
            wav, sample_rate=S3GEN_SAMPLE_RATE, modality="audio"
        )
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data={
                **audio,
                "usage": {
                    "prompt_tokens": state.prompt_tokens,
                    "completion_tokens": state.completion_tokens,
                    "total_tokens": state.prompt_tokens + state.completion_tokens,
                },
                "finish_reason": state.finish_reason,
            },
        )

    def watermarker(self) -> object:
        if self.cached_watermarker is not None:
            return self.cached_watermarker
        else:
            pass
        from sglang_omni.models.chatterbox import CHATTERBOX_INSTALL_HINT

        try:
            import perth
        except ImportError as exc:
            raise RuntimeError(
                f"{CHATTERBOX_INSTALL_HINT} The watermarker additionally needs "
                "`resemble-perth`; pass stage_params.vocoder.watermark=false to "
                "skip it."
            ) from exc
        else:
            pass
        self.cached_watermarker = perth.PerthImplicitWatermarker()
        return self.cached_watermarker


def create_vocoder_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    total_gpu_memory_fraction: float | None = None,
    dtype: str = "float32",
    max_concurrency: int = 1,
) -> SimpleScheduler[StagePayload, StagePayload]:
    """S3Gen flow-matching and HiFT-GAN, plus the optional Perth watermark."""
    del total_gpu_memory_fraction
    resolved_device = resolve_concrete_device(device, gpu_id)
    checkpoint_directory = Path(resolve_checkpoint(model_path))
    try:
        from chatterbox.models.s3gen import S3Gen
    except ImportError as exc:
        from sglang_omni.models.chatterbox import CHATTERBOX_INSTALL_HINT

        raise RuntimeError(CHATTERBOX_INSTALL_HINT) from exc
    else:
        pass
    s3gen = S3Gen()
    s3gen.load_state_dict(
        torch.load(
            checkpoint_directory / "s3gen.pt", map_location="cpu", weights_only=True
        )
    )
    vocoder = ChatterboxVocoder(
        s3gen=s3gen.to(device=resolved_device, dtype=resolve_dtype(dtype)).eval(),
        device=resolved_device,
    )
    return SimpleScheduler(vocoder, max_concurrency=max_concurrency)
