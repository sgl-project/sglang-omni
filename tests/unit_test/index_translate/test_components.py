# SPDX-License-Identifier: Apache-2.0
"""CPU-only component loading and forward checks with tiny models."""

from __future__ import annotations

import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
)

from sglang_omni.models.index_translate.audio import (
    GatedAudioConnector,
    LinearAudioConnector,
    build_connector_from_state_dict,
)
from sglang_omni.models.index_translate.omni.components.audio_encoder import (
    IndexOmniAudioEncoder,
)
from sglang_omni.models.index_translate.omni.components.image_encoder import (
    IndexOmniImageEncoder,
)


def test_connector_builder_handles_linear_and_gated_layouts():
    linear_state = {"proj.weight": torch.randn(16, 8)}
    linear = build_connector_from_state_dict(linear_state)
    assert isinstance(linear, LinearAudioConnector)
    assert linear(torch.randn(3, 8)).shape == (3, 16)

    gated_state = {
        "w1.weight": torch.randn(8, 8),
        "w2.weight": torch.randn(8, 8),
        "beta": torch.tensor(0.1),
        "log_alpha": torch.tensor(0.0),
    }
    gated = build_connector_from_state_dict(gated_state)
    assert isinstance(gated, GatedAudioConnector)
    assert gated(torch.randn(3, 8)).shape == (3, 8)


def test_image_encoder_loads_only_visual_view_and_matches_tiny_model(
    tmp_path,
    make_omni_package,
):
    vision_config = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=8,
        intermediate_size=16,
        num_heads=2,
        out_hidden_size=8,
        num_position_embeddings=4,
        patch_size=2,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )
    reference = Qwen3_5VisionModel(vision_config).eval()
    model_tensors = {
        "lm_head.weight": torch.zeros(4, 4),
        "model.language_model.embed_tokens.weight": torch.zeros(4, 4),
    }
    for name, tensor in reference.state_dict().items():
        model_tensors[f"model.visual.{name}"] = tensor.detach().clone()
    package = make_omni_package(
        tmp_path / "image-package",
        vision_config=vision_config.to_dict(),
        model_tensors=model_tensors,
    )
    encoder = IndexOmniImageEncoder(str(package), device="cpu")
    assert next(encoder.visual.parameters()).dtype == torch.float32
    pixel_values = torch.randn(4, 24)
    image_grid_thw = torch.tensor([[1, 2, 2]])
    outputs = encoder(
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
    )
    expected = reference(
        pixel_values,
        grid_thw=image_grid_thw,
    ).pooler_output
    assert torch.allclose(outputs["image_embeds"], expected, atol=1e-5)


def test_audio_encoder_loads_audio_view_and_matches_tiny_model(
    tmp_path,
    make_omni_package,
):
    audio_config = Qwen3OmniMoeAudioEncoderConfig(
        num_mel_bins=8,
        d_model=16,
        encoder_layers=1,
        encoder_attention_heads=2,
        encoder_ffn_dim=32,
        downsample_hidden_size=8,
        output_dim=8,
        max_source_positions=128,
        n_window=50,
        n_window_infer=800,
        conv_chunksize=16,
        activation_function="gelu",
    )
    reference = Qwen3OmniMoeAudioEncoder(audio_config).eval()
    audio_tensors = {
        f"audio_model.{name}": tensor.detach().clone()
        for name, tensor in reference.state_dict().items()
    }
    connector_weight = torch.randn(16, 8)
    audio_tensors["connector.proj.weight"] = connector_weight
    package = make_omni_package(
        tmp_path / "audio-package",
        audio_config=audio_config.to_dict(),
        audio_tensors=audio_tensors,
    )
    encoder = IndexOmniAudioEncoder(str(package), device="cpu", dtype=torch.float32)
    assert (
        encoder.audio_tower.config._attn_implementation == "sdpa"
    )  # noqa: leading-underscore
    input_features = torch.randn(8, 100)
    audio_feature_lengths = torch.tensor([100])
    outputs = encoder(
        input_features=input_features,
        audio_feature_lengths=audio_feature_lengths,
    )
    expected = (
        reference(
            input_features,
            feature_lens=audio_feature_lengths,
        ).last_hidden_state
        @ connector_weight.t()
    )
    assert torch.allclose(outputs["audio_embeds"], expected, atol=1e-5)


def test_thinker_registration_package_exposes_entry_classes():
    from sglang_omni.models.index_translate.omni.components.thinker import EntryClass

    names = {model_class.__name__ for model_class in EntryClass}
    assert names == {"IndexOmniThinkerForCausalLM", "IndexOmniMoeThinkerForCausalLM"}
