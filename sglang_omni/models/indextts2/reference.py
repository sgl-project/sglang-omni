# SPDX-License-Identifier: Apache-2.0
"""Build speaker conditioning from one reference clip."""

from dataclasses import dataclass
from pathlib import Path

import librosa
import torch
import torchaudio
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel

from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.pipeline_state import (
    DeclarativeStateBase,
    store_state,
    wire,
)
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio import decode_audio
from sglang_omni.utils.audio_payload import audio_data_uri_from_reference
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

SAMPLE_RATE = 22050
ENCODER_SAMPLE_RATE = 16000
MAX_REFERENCE_SECONDS = 15
SEMANTIC_LAYER = 17


@dataclass(kw_only=True)
class IndexSpeech(DeclarativeStateBase):
    text: str = ""
    reference: torch.Tensor | None = wire(None, codec="typed_tensor")
    semantic: torch.Tensor | None = wire(None, codec="typed_tensor")
    emotion: torch.Tensor | None = wire(None, codec="typed_tensor")
    rng: torch.Tensor | None = wire(None, codec="typed_tensor")
    codes: torch.Tensor | None = wire(None, codec="typed_tensor")
    hidden_states: torch.Tensor | None = wire(None, codec="typed_tensor")
    segment_lengths: list[int] | None = None
    seed: int | None = None


def speech_inputs(payload: StagePayload) -> tuple[str, torch.Tensor, int]:
    inputs = payload.request.inputs
    if not isinstance(inputs, dict):
        raise ValueError("IndexTTS-2 request: expected text and a reference")
    else:
        text = inputs.get("text")
        references = inputs.get("references")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("IndexTTS-2 request: text is empty")
    elif not isinstance(references, list) or len(references) != 1:
        raise ValueError("IndexTTS-2 request: expected one reference")
    elif not isinstance(references[0], dict):
        raise ValueError("IndexTTS-2 request: invalid reference")
    else:
        reference = references[0]
    audio = audio_data_uri_from_reference(reference) or reference.get("audio_path")
    if not isinstance(audio, str) or not audio:
        raise ValueError("IndexTTS-2 request: expected reference audio")
    else:
        waveform, sample_rate = decode_audio(audio, source_name="ref_audio")
    if not waveform.numel() or not torch.isfinite(waveform).all():
        raise ValueError("IndexTTS-2 request: empty or non-finite reference")
    else:
        return text, waveform, sample_rate


def create_reference_encoder(
    model_path: str, *, device: str | None = None, gpu_id: int | None = None
) -> SimpleScheduler[StagePayload, StagePayload]:
    checkpoint = Path(resolve_checkpoint(model_path))
    encoder_path = checkpoint / "hf_cache/w2v-bert-2.0"
    target = resolve_concrete_device(device, gpu_id)
    processor = SeamlessM4TFeatureExtractor.from_pretrained(encoder_path)
    encoder = Wav2Vec2BertModel.from_pretrained(encoder_path).eval().to(target)
    statistics = torch.load(
        checkpoint / "wav2vec2bert_stats.pt", map_location=target, weights_only=True
    )
    mean = statistics["mean"]
    deviation = statistics["var"].sqrt()
    resample = torchaudio.transforms.Resample(SAMPLE_RATE, ENCODER_SAMPLE_RATE)

    def embedding(samples: torch.Tensor) -> torch.Tensor:
        features = processor(
            samples.numpy(), sampling_rate=ENCODER_SAMPLE_RATE, return_tensors="pt"
        ).to(target)
        output = encoder(**features, output_hidden_states=True)
        return (output.hidden_states[SEMANTIC_LAYER] - mean) / deviation

    @torch.inference_mode()
    def encode(payload: StagePayload) -> StagePayload:
        text, waveform, sample_rate = speech_inputs(payload)
        samples = waveform[: MAX_REFERENCE_SECONDS * sample_rate].numpy()
        reference = torch.from_numpy(
            librosa.resample(samples, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
        )
        if reference.numel() < SAMPLE_RATE // 10:
            raise ValueError("IndexTTS-2 request: reference must be at least 100 ms")
        else:
            # The checkpoint uses a direct 16 kHz path for emotion and a
            # 22.05 kHz intermediate for speaker conditioning.
            emotion_audio = librosa.resample(
                samples, orig_sr=sample_rate, target_sr=ENCODER_SAMPLE_RATE
            )
        semantic = embedding(resample(reference))
        emotion = embedding(torch.from_numpy(emotion_audio))
        seed = payload.request.params.get("seed")
        return store_state(
            payload,
            IndexSpeech(
                text=text,
                reference=reference,
                semantic=semantic,
                emotion=emotion,
                speech_input_tokens=semantic.shape[1],
                seed=seed if isinstance(seed, int) else None,
            ),
        )

    return SimpleScheduler(encode)
