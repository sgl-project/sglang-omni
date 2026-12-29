# SPDX-License-Identifier: Apache-2.0
"""A tiny random Irodori-TTS v5 model, header, codec and fast decoder, and the request helpers the tests share."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang_omni.models.irodori_tts.checkpoint import IrodoriConfig, parse_config
from sglang_omni.models.irodori_tts.codec import DACVAECodec
from sglang_omni.models.irodori_tts.fast_decoder import (
    FAST_DECODER_FORMAT,
    FAST_DECODER_TYPE,
    FAST_DECODER_VERSION,
    FastDecoder,
)
from sglang_omni.models.irodori_tts.model import IrodoriModel
from sglang_omni.models.irodori_tts.request import GenerationParameters, IrodoriRequest
from sglang_omni.models.irodori_tts.sampler import FlowBatcher, FlowRequest
from sglang_omni.utils.hf import (
    IRODORI_CONFIG_METADATA_KEY,
    IRODORI_MODEL_FILE,
    IRODORI_TEXT_ENCODER_METADATA_KEY,
)

SPECIAL_TOKENS = ["<whisper>", "</whisper>"]
VOCAB_SIZE = 60


def tiny_config_fields(flow_parameterization: str = "rf_velocity") -> dict[str, object]:
    return {
        "flow_parameterization": flow_parameterization,
        "latent_dim": 4,
        "model_dim": 32,
        "num_layers": 2,
        "num_heads": 4,
        "mlp_ratio": 2.0,
        "text_dim": 16,
        "caption_dim": 16,
        "speaker_dim": 16,
        "speaker_layers": 1,
        "speaker_heads": 2,
        "speaker_mlp_ratio": 2.0,
        "speaker_patch_size": 2,
        "prefix_dim": 16,
        "prefix_layers": 1,
        "prefix_heads": 2,
        "prefix_mlp_ratio": 2.0,
        "prefix_patch_size": 2,
        "timestep_embed_dim": 16,
        "adaln_rank": 4,
        "norm_eps": 1e-6,
        "text_vocab_size": VOCAB_SIZE,
        "text_special_tokens": SPECIAL_TOKENS,
        "pretrained_projector_hidden_ratio": 1.0,
        "use_duration_predictor": True,
        "duration_hidden_dim": 16,
        "duration_layers": 1,
        "sampling": {"max_clip_frames": 64},
    }


def tiny_text_encoder_config() -> dict[str, object]:
    return {
        "model_type": "modernbert",
        "vocab_size": VOCAB_SIZE + len(SPECIAL_TOKENS),
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "max_position_embeddings": 128,
        "global_attn_every_n_layers": 1,
        "local_attention": 16,
        "pad_token_id": 3,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "cls_token_id": 1,
        "sep_token_id": 2,
    }


def tiny_model(
    flow_parameterization: str = "rf_velocity", seed: int = 0
) -> IrodoriModel:
    torch.manual_seed(seed)
    config = parse_config(tiny_config_fields(flow_parameterization))
    model = IrodoriModel(config, tiny_text_encoder_config()).eval()
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    model.fuse()
    return model


def tiny_parsed_config() -> IrodoriConfig:
    return parse_config(tiny_config_fields())


def write_header_only_checkpoint(directory: Path, fields: dict[str, object]) -> Path:
    """A model.safetensors holding one tensor and the given config in its header."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / IRODORI_MODEL_FILE
    save_file(
        {"in_proj.weight": torch.zeros(1)},
        str(path),
        metadata={
            IRODORI_CONFIG_METADATA_KEY: json.dumps(fields),
            IRODORI_TEXT_ENCODER_METADATA_KEY: json.dumps(tiny_text_encoder_config()),
        },
    )
    return path


def tiny_codec() -> DACVAECodec:
    torch.manual_seed(0)
    codec = DACVAECodec(
        encoder_dim=4,
        encoder_rates=[2, 3],
        latent_dim=16,
        decoder_dim=24,
        decoder_rates=[3, 2],
        codebook_dim=8,
        sample_rate=600,
    ).eval()
    with torch.no_grad():
        for parameter in codec.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.3)
        for name, parameter in codec.named_parameters():
            if name.endswith("alpha"):
                parameter.uniform_(0.5, 1.5)
            else:
                pass
    return codec


TINY_DECODER_CONFIG: dict[str, object] = {
    "latent_dim": 8,
    "dim": 16,
    "ffn_dim": 24,
    "num_layers": 3,
    "attention_layers": [1],
    "num_heads": 4,
    "num_kv_heads": 2,
    "window": 4,
    "kernel_size": 3,
    "upsample": 3,
    "n_fft": 16,
    "hop_length": 4,
    "sample_rate": 300,
    "rope_theta": 10000.0,
    "max_log_magnitude": 8.0,
    "output_gain": 0.92,
}
TINY_ENCODER_ARGUMENTS: dict[str, object] = {
    "encoder_dim": 4,
    "encoder_rates": [2, 3],
    "latent_dim": 16,
    "decoder_dim": 24,
    "decoder_rates": [3, 2],
    "codebook_dim": 8,
    "sample_rate": 600,
}


def tiny_payload() -> dict[str, object]:
    torch.manual_seed(0)
    decoder = FastDecoder(
        latent_dim=8,
        dim=16,
        ffn_dim=24,
        num_layers=3,
        attention_layers=[1],
        num_heads=4,
        num_kv_heads=2,
        window=4,
        kernel_size=3,
        upsample=3,
        n_fft=16,
        stft_hop_length=4,
        sample_rate=300,
        rope_theta=10000.0,
        max_log_magnitude=8.0,
        output_gain=0.92,
    )
    with torch.no_grad():
        for parameter in decoder.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.3)
    encoder_state = {
        name: tensor
        for name, tensor in tiny_codec().state_dict().items()
        if name.startswith(("encoder.", "quantizer.in_proj."))
    }
    return {
        "format": FAST_DECODER_FORMAT,
        "version": FAST_DECODER_VERSION,
        "encoder": {"kwargs": TINY_ENCODER_ARGUMENTS, "state_dict": encoder_state},
        "decoder": {
            "type": FAST_DECODER_TYPE,
            "config": TINY_DECODER_CONFIG,
            "state_dict": decoder.state_dict(),
        },
    }


def request(
    text_ids: list[int],
    *,
    seconds: float,
    seed: int,
    untagged_ids: list[int] | None = None,
    voice_ids: list[int] | None = None,
    style_ids: list[int] | None = None,
    num_steps: int = 12,
) -> IrodoriRequest:
    return IrodoriRequest(
        text_ids=text_ids,
        untagged_ids=untagged_ids,
        voice_ids=voice_ids,
        style_ids=style_ids,
        reference_waveforms=[],
        reference_fingerprints=[],
        parameters=GenerationParameters(seconds=seconds),
        num_steps=num_steps,
        seed=seed,
    )


def run(
    batcher: FlowBatcher, admissions: dict[int, list[FlowRequest]]
) -> dict[str, torch.Tensor]:
    """Step until every request finishes, admitting admissions[step] before that step."""
    finished = {}
    step = 0
    while step in admissions or batcher.active or any(key > step for key in admissions):
        batcher.admit(admissions.get(step, []))
        if batcher.active:
            for item in batcher.step():
                finished[item.request.request_id] = item.latents
        else:
            pass
        step += 1
    return finished
