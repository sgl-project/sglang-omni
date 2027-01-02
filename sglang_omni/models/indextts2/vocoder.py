# SPDX-License-Identifier: Apache-2.0
"""Render speech codes and aligned GPT states with S2Mel and BigVGAN."""

from pathlib import Path

import torch
import torchaudio
from indextts.codec.maskgct_codec import build_semantic_codec
from indextts.s2mel.modules.audio import mel_spectrogram
from indextts.s2mel.modules.bigvgan.bigvgan import BigVGAN, load_hparams_from_json
from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
from indextts.s2mel.modules.commons import MyModel, load_checkpoint2
from indextts.utils.common import fade_out_tail
from omegaconf import OmegaConf
from safetensors.torch import load_model

from sglang_omni.models.indextts2.reference import (
    ENCODER_SAMPLE_RATE,
    SAMPLE_RATE,
    IndexSpeech,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.pipeline_state import build_usage, load_state
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

MEL_FRAMES_PER_CODE = 1.72
FLOW_STEPS = 25
GUIDANCE = 0.7
PAUSE_SAMPLES = SAMPLE_RATE // 5


class IndexVocoder:
    def __init__(self, checkpoint: Path, device: torch.device) -> None:
        self.device = device
        config = OmegaConf.load(checkpoint / "config.yaml")
        auxiliary = checkpoint / "hf_cache"
        self.spectrum = config.s2mel.preprocess_params.spect_params
        self.codec = build_semantic_codec(config.semantic_codec)
        load_model(self.codec, str(auxiliary / "semantic_codec_model.safetensors"))
        self.codec.to(device).eval()
        self.speaker = CAMPPlus(
            feat_dim=80, embedding_size=config.s2mel.style_encoder.dim
        )
        self.speaker.load_state_dict(
            torch.load(
                auxiliary / "campplus_cn_common.bin",
                map_location="cpu",
                weights_only=True,
            )
        )
        self.speaker.to(device).eval()
        flow, _, _, _ = load_checkpoint2(
            MyModel(config.s2mel, use_gpt_latent=True),
            None,
            str(checkpoint / config.s2mel_checkpoint),
            load_only_params=True,
            ignore_modules=[],
            is_distributed=False,
        )
        self.flow = flow.to(device).eval().models
        self.flow["cfm"].estimator.setup_caches(
            max_batch_size=1, max_seq_length=config.s2mel.DiT.block_size
        )
        directory = auxiliary / "bigvgan"
        self.wave_decoder = BigVGAN(load_hparams_from_json(directory / "config.json"))
        weights = torch.load(
            directory / "bigvgan_generator.pt", map_location="cpu", weights_only=True
        )
        self.wave_decoder.load_state_dict(weights["generator"])
        self.wave_decoder.remove_weight_norm()
        self.wave_decoder.to(device).eval()
        self.resample = torchaudio.transforms.Resample(SAMPLE_RATE, ENCODER_SAMPLE_RATE)

    @torch.inference_mode()
    def __call__(self, payload: StagePayload) -> StagePayload:
        state = load_state(payload, IndexSpeech)
        assert state.reference is not None and state.semantic is not None
        assert state.codes is not None and state.hidden_states is not None
        assert state.segment_lengths
        assert state.rng is not None
        torch.cuda.set_rng_state(state.rng.byte(), self.device)
        waveform = state.reference.view(1, -1)
        features = torchaudio.compliance.kaldi.fbank(
            self.resample(waveform).to(self.device),
            num_mel_bins=self.spectrum.n_mels,
            dither=0,
            sample_frequency=ENCODER_SAMPLE_RATE,
        )
        style = self.speaker((features - features.mean(0)).unsqueeze(0))
        reference_mel = mel_spectrogram(
            waveform.to(self.device),
            n_fft=self.spectrum.n_fft,
            win_size=self.spectrum.win_length,
            hop_size=self.spectrum.hop_length,
            num_mels=self.spectrum.n_mels,
            sampling_rate=SAMPLE_RATE,
            fmin=self.spectrum.fmin,
            fmax=None,
            center=False,
        )
        _, reference_codes = self.codec.quantize(state.semantic.to(self.device))
        codes = state.codes.to(self.device)
        regulator = self.flow["length_regulator"]
        prompt = regulator(
            reference_codes,
            ylens=codes.new_tensor([reference_mel.size(-1)]),
            n_quantizers=3,
            f0=None,
        )[0]
        hidden = state.hidden_states.to(self.device)
        segments = []
        for segment_codes, segment_hidden in zip(
            codes.split(state.segment_lengths, dim=1),
            hidden.split(state.segment_lengths, dim=1),
            strict=True,
        ):
            content = self.codec.quantizer.vq2emb(segment_codes.unsqueeze(1))
            combined = content.transpose(1, 2) + self.flow["gpt_layer"](segment_hidden)
            duration = int(segment_codes.size(1) * MEL_FRAMES_PER_CODE)
            target = regulator(
                combined, ylens=codes.new_tensor([duration]), n_quantizers=3, f0=None
            )[0]
            conditioning = torch.cat([prompt, target], dim=1)
            predicted = self.flow["cfm"].inference(
                conditioning,
                codes.new_tensor([conditioning.size(1)]),
                reference_mel,
                style,
                None,
                FLOW_STEPS,
                inference_cfg_rate=GUIDANCE,
            )
            speech = self.wave_decoder(
                predicted[:, :, reference_mel.size(-1) :].float()
            )
            segments.extend([speech.reshape(-1), speech.new_zeros(PAUSE_SAMPLES)])
        output = torch.cat(segments[:-1]).clamp(-1, 1)
        samples = fade_out_tail(output.unsqueeze(0), SAMPLE_RATE)
        payload.data = {
            **audio_waveform_payload(
                samples, sample_rate=SAMPLE_RATE, modality="audio"
            ),
            "usage": build_usage(state),
            "finish_reason": "stop",
        }
        return payload


def create_vocoder(
    model_path: str, *, device: str | None = None, gpu_id: int | None = None
) -> SimpleScheduler[StagePayload, StagePayload]:
    return SimpleScheduler(
        IndexVocoder(
            Path(resolve_checkpoint(model_path)),
            resolve_concrete_device(device, gpu_id),
        )
    )
