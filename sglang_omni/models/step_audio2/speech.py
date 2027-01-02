# SPDX-License-Identifier: Apache-2.0
"""Whole-utterance Token2Wav for a server-selected reference voice."""

from pathlib import Path

import librosa
import onnxruntime
import torch
import torch.nn.functional as F
import torchaudio
from torch import Tensor

from sglang_omni.models.step_audio2.encoder import MelFrontend
from sglang_omni.models.step_audio2.stages import StepAudio2Executor
from sglang_omni.modules.hift.generator import ConvRNNF0Predictor, HiFTGenerator
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio import load_audio
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

try:
    from cosyvoice2.flow.decoder_dit import DiT
    from cosyvoice2.flow.flow import CausalMaskedDiffWithXvec
    from cosyvoice2.flow.flow_matching import CausalConditionalCFM
    from cosyvoice2.transformer.upsample_encoder_v2 import UpsampleConformerEncoderV2
except ModuleNotFoundError as error:
    if error.name != "cosyvoice2":
        raise
    else:
        pass
    CausalMaskedDiffWithXvec = None

SAMPLE_RATE = 24000
SPEECH_TOKEN_OFFSET = 151696
SPEECH_VOCAB_SIZE = 6561


def reference_conditioning(
    directory: Path, reference: Path, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    waveform = torch.from_numpy(load_audio(str(reference)))
    if not 16000 <= waveform.numel() <= 30 * 16000 or not waveform.isfinite().all():
        raise ValueError("Use one to thirty seconds of finite reference audio")
    else:
        pass
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    tokenizer = onnxruntime.InferenceSession(
        str(directory / "speech_tokenizer_v2_25hz.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    features = MelFrontend(128)(waveform, padding=0)
    lengths = torch.tensor([features.shape[-1]], dtype=torch.int32)
    codes = tokenizer.run(
        None, {"feats": features.numpy(), "feats_length": lengths.numpy()}
    )[0]
    speaker = onnxruntime.InferenceSession(
        str(directory / "campplus.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    filterbank = torchaudio.compliance.kaldi.fbank(
        waveform[None], num_mel_bins=80, dither=0, sample_frequency=16000
    )
    filterbank -= filterbank.mean(dim=0, keepdim=True)
    embedding = speaker.run(None, {"input": filterbank[None].numpy()})[0]
    samples = torch.from_numpy(
        load_audio(str(reference), target_sample_rate=SAMPLE_RATE)
    )
    spectrum = torch.stft(
        F.pad(samples[None], (720, 720), mode="reflect"),
        n_fft=1920,
        hop_length=480,
        window=torch.hann_window(1920),
        center=False,
        return_complex=True,
    )
    filters = torch.from_numpy(
        librosa.filters.mel(sr=SAMPLE_RATE, n_fft=1920, n_mels=80, fmax=8000)
    )
    power = (spectrum.abs().square() + 1e-9).sqrt()
    mel = (filters @ power).clamp_min(1e-5).log()
    mel = F.pad(mel, (0, codes.shape[1] * 2 - mel.shape[-1]), mode="replicate")
    return (
        torch.from_numpy(codes).to(device),
        mel.transpose(1, 2).to(device),
        torch.from_numpy(embedding).to(device),
    )


class SpeechDecoder:
    sample_rate = SAMPLE_RATE

    def __init__(self, directory: Path, reference: Path, device: torch.device) -> None:
        if CausalMaskedDiffWithXvec is None:
            raise ImportError("Step-Audio-2 speech output requires step-audio2==1.0.0")
        else:
            pass
        self.device = device
        self.codes, self.mel, self.speaker = reference_conditioning(
            directory, reference, device
        )
        encoder = UpsampleConformerEncoderV2(
            input_size=512,
            output_size=512,
            input_layer="linear",
            pre_lookahead_len=3,
            num_blocks=6,
            num_up_blocks=4,
            up_stride=2,
            up_scale_factor=2,
            attention_heads=8,
            pos_enc_layer_type="rel_pos_espnet",
            selfattention_layer_type="rel_selfattn",
            key_bias=True,
            linear_units=2048,
            dropout_rate=0.1,
            positional_dropout_rate=0.1,
            attention_dropout_rate=0.1,
            normalize_before=True,
        )
        estimator = DiT(
            in_channels=320,
            out_channels=80,
            mlp_ratio=4.0,
            depth=16,
            num_heads=8,
            head_dim=64,
            hidden_size=512,
        )
        self.flow = CausalMaskedDiffWithXvec(
            input_size=512,
            output_size=80,
            spk_embed_dim=192,
            output_type="mel",
            vocab_size=SPEECH_VOCAB_SIZE,
            encoder=encoder,
            decoder=CausalConditionalCFM(estimator=estimator, inference_cfg_rate=0.7),
        )
        self.flow.load_state_dict(
            torch.load(directory / "flow.pt", weights_only=True, map_location="cpu")
        )
        self.flow.to(device).eval()
        self.vocoder = HiFTGenerator(f0_predictor=ConvRNNF0Predictor())
        weights = torch.load(
            directory / "hift.pt", weights_only=True, map_location="cpu"
        )
        self.vocoder.load_state_dict(
            {
                name.removeprefix("generator."): tensor
                for name, tensor in weights.items()
            }
        )
        self.vocoder.to(device).eval()

    def __call__(self, token_ids: list[int]) -> Tensor:
        codes = [
            token - SPEECH_TOKEN_OFFSET
            for token in token_ids
            if SPEECH_TOKEN_OFFSET <= token < SPEECH_TOKEN_OFFSET + SPEECH_VOCAB_SIZE
        ]
        if not codes:
            raise ValueError("Step-Audio-2-mini produced no speech tokens")
        else:
            pass
        tokens = torch.tensor([codes], device=self.device, dtype=torch.long)
        mel = self.flow.inference(
            token=tokens,
            token_len=torch.tensor([len(codes)], device=self.device),
            prompt_token=self.codes,
            prompt_token_len=torch.tensor([self.codes.shape[1]], device=self.device),
            prompt_feat=self.mel,
            prompt_feat_len=torch.tensor([self.mel.shape[1]], device=self.device),
            embedding=self.speaker,
        )
        waveform, _ = self.vocoder(mel)
        if not waveform.isfinite().all():
            raise RuntimeError("Step-Audio-2-mini produced non-finite speech")
        else:
            pass
        return waveform[0]


def create_speech_executor(
    model_path: str,
    *,
    voice_reference: str,
    device: str | None = None,
    gpu_id: int | None = None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    directory = Path(resolve_checkpoint(model_path))
    target = resolve_concrete_device(device, gpu_id)
    speech = SpeechDecoder(directory / "token2wav", Path(voice_reference), target)
    return SimpleScheduler(StepAudio2Executor(directory, target, speech))
