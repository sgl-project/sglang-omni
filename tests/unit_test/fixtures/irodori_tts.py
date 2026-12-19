# SPDX-License-Identifier: Apache-2.0
"""Small offline checkpoints and codec for exercising the real stage factories."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import Unigram
from torch import nn
from transformers import ModernBertConfig, PreTrainedTokenizerFast

from sglang_omni.models.irodori_tts import codec
from sglang_omni.models.irodori_tts.checkpoint import (
    HOP_LENGTH_SAMPLES,
    SAMPLE_RATE_HZ,
    FlowParameterization,
    ModelConfig,
)
from sglang_omni.models.irodori_tts.model import IrodoriModel


def build_snapshot(
    directory: Path, flow_parameterization: FlowParameterization
) -> Path:
    model_config = ModelConfig(
        latent_dim=4,
        model_dim=16,
        num_layers=2,
        num_heads=4,
        mlp_ratio=2.0,
        text_dim=8,
        caption_dim=8,
        speaker_dim=8,
        speaker_layers=1,
        speaker_heads=2,
        speaker_patch_size=4,
        speaker_mlp_ratio=2.0,
        timestep_embed_dim=8,
        adaln_rank=4,
        norm_eps=1e-5,
        duration_hidden_dim=8,
        duration_layers=2,
        pretrained_projector_hidden_ratio=2.0,
        max_text_len=8,
        max_caption_len=5,
        ref_max_seconds=0.6,
        flow_parameterization=flow_parameterization,
    )
    rare_tokens = {"浦和レッズ", "心筋梗塞", "ありがとう", "日本語", "日本語学"}
    vocab = (
        "<unk> <s> </s> <pad> 日 本 語 😊 声 浦和レッズ 浦和 レッ ズ "
        "セブンイレブン セブン イレブン 心筋梗塞 心筋 梗塞 ありがとう あり がとう "
        "日本語 日本語学 学 楽天市場 楽天 市 場"
    ).split()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            Unigram(
                [(token, -13.0 if token in rare_tokens else -8.0) for token in vocab],
                unk_id=0,
            )
        ),
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        model_max_length=4,
    )
    tokenizer.save_pretrained(directory / "tokenizer")
    encoder_config = ModernBertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        local_attention=8,
        max_position_embeddings=64,
        pad_token_id=3,
        bos_token_id=1,
        eos_token_id=2,
    ).to_dict()
    raw_config = dict(
        asdict(model_config),
        duration_architecture="token_sum_dual_adarn_zero_no_aux",
        text_encoder_type="pretrained",
        pretrained_projector_type="residual_mlp",
        latent_patch_size=1,
        use_duration_predictor=True,
        use_speaker_condition=True,
        use_caption_condition=True,
        text_add_bos=True,
        caption_add_bos=True,
        text_tokenizer_repo="sbintuitions/modernbert-ja-310m",
        duration_caption_pooling="masked_mean",
    )
    if flow_parameterization == "rf_velocity":
        raw_config.pop("flow_parameterization")
    else:
        pass
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(121)
        model = IrodoriModel(model_config, encoder_config)
    save_file(
        model.state_dict(),
        directory / "model.safetensors",
        metadata={
            "config_json": json.dumps(raw_config),
            "text_encoder_config_json": json.dumps(encoder_config),
        },
    )
    return directory


@pytest.fixture(scope="session")
def snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_snapshot(tmp_path_factory.mktemp("rf"), "rf_velocity")


@pytest.fixture(scope="session")
def meanflow_snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_snapshot(tmp_path_factory.mktemp("mf"), "meanflow")


class TinyCodec(nn.Module):
    sample_rate: int = SAMPLE_RATE_HZ
    hop_length: int = HOP_LENGTH_SAMPLES

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.AvgPool1d(HOP_LENGTH_SAMPLES)
        self.quantizer = nn.Module()
        self.quantizer.in_proj = nn.Conv1d(1, 8, 1, bias=False)
        nn.init.ones_(self.quantizer.in_proj.weight[:4])
        nn.init.zeros_(self.quantizer.in_proj.weight[4:])
        self.quantizer.out_proj = nn.Conv1d(4, 1, 1)
        self.decoder = nn.Module()
        self.decoder.model = nn.ModuleList(
            [nn.Upsample(scale_factor=HOP_LENGTH_SAMPLES)]
        )
        self.decoder.wm_model = nn.Module()
        self.decoder.wm_model.encoder_block = nn.Module()
        self.decoder.wm_model.encoder_block.forward_no_conv = nn.Identity()


class FakeAudioSignal:
    def __init__(self, audio: torch.Tensor, sample_rate: int) -> None:
        self.audio_data = audio
        assert sample_rate == 48000

    def normalize(self, target_loudness_db: float) -> None:
        assert target_loudness_db == -16.0
        self.audio_data = self.audio_data * 0.5

    def ensure_max_of_audio(self) -> None:
        self.audio_data.clamp_(-1.0, 1.0)


@pytest.fixture
def codec_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(codec, "DACVAE", TinyCodec)
    monkeypatch.setattr(codec, "AudioSignal", FakeAudioSignal)


@pytest.fixture
def codec_directory(tmp_path: Path, codec_dependencies: None) -> Path:
    folder = tmp_path / "codec"
    folder.mkdir()
    torch.save(
        {"metadata": {"kwargs": {}}, "state_dict": TinyCodec().state_dict()},
        folder / "weights.pth",
    )
    return folder
