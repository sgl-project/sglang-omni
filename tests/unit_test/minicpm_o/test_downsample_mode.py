# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the checkpoint's 16x/4x visual downsample modes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.minicpm_o.components.canvas_vision import (
    CanvasPatchMerger,
    DownsampleMLP,
)
from sglang_omni.models.minicpm_o.components.image_encoder import (
    MiniCPMOImageEncoder,
    canvas_merge_grid,
    canvas_merge_kernel,
)
from sglang_omni.models.minicpm_o.components.image_processing import token_divisor_for
from sglang_omni.models.minicpm_o.config import (
    MiniCPMOPipelineConfig,
    MiniCPMOSpeechPipelineConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PATCH = 14
IMAGE_SIDE = 448
GRID = IMAGE_SIDE // PATCH  # 32x32 patches


def test_token_divisor_matches_the_encoder_merge_factor() -> None:
    """The prompt placeholders and the encoder tokens agree in both modes."""
    for mode, divisor in (("4x", 4), ("16x", 16)):
        placeholders = GRID * GRID // divisor
        merge_grid = canvas_merge_grid(
            mode, torch.tensor([[GRID, GRID]], dtype=torch.int32)
        )
        tokens = int(merge_grid[0, 0] // 2) * int(merge_grid[0, 1] // 2)
        assert token_divisor_for(mode) == divisor
        assert tokens == placeholders
    assert token_divisor_for("4x") == 4 and token_divisor_for("16x") == 16
    assert token_divisor_for(None) == 16, "the checkpoint default stays 16x"


def test_canvas_merge_grid_selects_the_tower_output() -> None:
    sizes = torch.tensor([[32, 32], [16, 24]], dtype=torch.int32)
    torch.testing.assert_close(canvas_merge_grid("4x", sizes), sizes)
    torch.testing.assert_close(canvas_merge_grid("16x", sizes), sizes // 2)
    with pytest.raises(ValueError, match="downsample_mode"):
        canvas_merge_grid("8x", sizes)


def test_window_merge_factors_follow_the_configured_kernel() -> None:
    sizes = torch.tensor([[36, 24]], dtype=torch.int32)
    torch.testing.assert_close(
        canvas_merge_grid("16x", sizes, (3, 3)),
        torch.tensor([[12, 8]], dtype=torch.int32),
    )
    assert DownsampleMLP(4, 2, (3, 3)).linear_1.in_features == 36
    assert CanvasPatchMerger(4, 2, (4, 2)).mlp[0].linear_1.in_features == 32


def test_canvas_path_rejects_a_non_two_by_two_window_kernel() -> None:
    from types import SimpleNamespace

    assert canvas_merge_kernel(SimpleNamespace(window_kernel_size=[2, 2])) == (2, 2)
    assert canvas_merge_kernel(SimpleNamespace()) == (2, 2)
    with pytest.raises(ValueError, match="2x2 window merge only"):
        canvas_merge_kernel(SimpleNamespace(window_kernel_size=[3, 3]))
    with pytest.raises(ValueError, match="pair of positive integers"):
        canvas_merge_kernel(SimpleNamespace(window_kernel_size=[2]))


def test_unknown_mode_is_rejected_by_the_divisor() -> None:
    with pytest.raises(ValueError, match="downsample_mode"):
        token_divisor_for("8x")


@pytest.mark.parametrize(
    ("config_name", "expected_config_cls", "thinker_tp_size"),
    [
        ("minicpm_o5_5_chat.yaml", MiniCPMOPipelineConfig, 1),
        ("minicpm_o5_5_chat_tp2.yaml", MiniCPMOPipelineConfig, 2),
        ("minicpm_o5_5_speech.yaml", MiniCPMOSpeechPipelineConfig, 1),
        ("minicpm_o5_5_speech_tp2.yaml", MiniCPMOSpeechPipelineConfig, 2),
    ],
)
def test_o5_5_simplex_example_configs_select_4x_and_tp2(
    config_name: str,
    expected_config_cls: type,
    thinker_tp_size: int,
) -> None:
    """The shipped chat and speech examples carry the 4x vision mode and their TP setting to the stages."""
    config = ConfigManager.from_file(
        str(REPO_ROOT / "examples" / "configs" / config_name)
    ).config
    assert type(config) is expected_config_cls
    assert config.downsample_mode == "4x"
    assert config.stage_named("thinker").tp_size == thinker_tp_size
    assert config.stage_factory_kwargs("preprocessing")["downsample_mode"] == "4x"
    assert config.stage_factory_kwargs("image_encoder")["downsample_mode"] == "4x"


def test_pipeline_config_defaults_to_16x_and_reaches_both_stages() -> None:
    text = MiniCPMOPipelineConfig(model_path="checkpoint")
    assert text.downsample_mode == "16x"
    assert text.stage_factory_kwargs("preprocessing") == {"downsample_mode": "16x"}
    assert text.stage_factory_kwargs("image_encoder") == {"downsample_mode": "16x"}
    assert text.stage_factory_kwargs("thinker") == {}

    four = MiniCPMOPipelineConfig(model_path="checkpoint", downsample_mode="4x")
    assert four.stage_factory_kwargs("preprocessing")["downsample_mode"] == "4x"
    assert four.stage_factory_kwargs("image_encoder")["downsample_mode"] == "4x"

    speech = MiniCPMOSpeechPipelineConfig(model_path="checkpoint")
    assert speech.stage_factory_kwargs("preprocessing")["downsample_mode"] == "16x"
    assert speech.stage_factory_kwargs("image_encoder")["downsample_mode"] == "16x"

    with pytest.raises(ValueError):
        MiniCPMOPipelineConfig(model_path="checkpoint", downsample_mode="8x")


def encoder_for_branch_test(mode: str) -> tuple[MiniCPMOImageEncoder, torch.Tensor]:
    encoder = object.__new__(MiniCPMOImageEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.device = torch.device("cpu")
    encoder.dtype = torch.float32
    encoder.downsample_mode = mode
    encoder.emits_canvas_grid = True
    encoder.vision_batch_size = 1
    # 4x builds no in-tower merger; 16x builds and runs it.
    encoder.canvas_block = None if mode == "4x" else torch.nn.Identity()
    encoder.insert_layer_id = 0 if mode == "4x" else 6
    encoder.canvas_merger = lambda rows: torch.cat([flat for flat, _ in rows], 0)

    class _VPM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = torch.nn.Module()
            self.encoder.layers = torch.nn.ModuleList([])

        def embeddings(self, *, pixel_values, patch_attention_mask, tgt_sizes):
            del pixel_values, patch_attention_mask, tgt_sizes
            return torch.zeros(1, GRID * GRID, 8)

        def post_layernorm(self, value):
            return value

    encoder.vpm = _VPM()
    tgt_sizes = torch.tensor([[GRID, GRID]], dtype=torch.int32)
    return encoder, tgt_sizes


def test_encoder_skips_the_tower_merge_only_for_4x(monkeypatch) -> None:
    from sglang_omni.models.minicpm_o.components import image_encoder

    calls: list[tuple[object, int]] = []

    def fake_run_tower(layers, packed, tgt_sizes, offsets, block, insert_layer_id):
        del layers, tgt_sizes, offsets
        calls.append((block, insert_layer_id))
        if block is None:
            return packed
        # The 16x tower merges patches / 4 before the final merge.
        assert packed.shape[1] == GRID * GRID
        return packed[:, : GRID * GRID // 4, :]

    monkeypatch.setattr(image_encoder, "run_tower_with_insert", fake_run_tower)

    tokens = {}
    for mode in ("4x", "16x"):
        encoder, tgt_sizes = encoder_for_branch_test(mode)
        embeds = encoder.run_canvas_vpm(
            torch.zeros(1, GRID * GRID, 3),
            torch.ones(1, 1, GRID * GRID, dtype=torch.bool),
            tgt_sizes,
            torch.tensor([GRID * GRID], dtype=torch.int32),
        )
        tokens[mode] = embeds.shape[0]

    assert calls[0] == (None, 0), "4x runs no in-tower merge"
    assert calls[1][0] is not None, "16x runs the in-tower merge"
    assert tokens == {"4x": GRID * GRID // 4, "16x": GRID * GRID // 16}


def checkpoint_dir() -> Path | None:
    value = os.environ.get("MINICPMO_CHECKPOINT")
    if value and (Path(value) / "config.json").is_file():
        return Path(value)
    return None


@pytest.mark.accelerator
def test_real_checkpoint_placeholders_match_encoder_tokens() -> None:
    """Checkpoint-gated: the processor and encoder agree on both modes."""
    checkpoint = checkpoint_dir()
    if checkpoint is None or not torch.cuda.is_available():
        pytest.skip("requires MINICPMO_CHECKPOINT and CUDA")

    from PIL import Image
    from transformers import AutoProcessor

    from sglang_omni.models.minicpm_o.components.image_processing import (
        CUDAImageProcessor,
    )
    from sglang_omni.models.minicpm_o.prompt_frontend import (
        IMAGE_PLACEHOLDER,
        first_batch_item,
    )

    processor = AutoProcessor.from_pretrained(str(checkpoint), trust_remote_code=True)
    processor.process_image = CUDAImageProcessor(
        processor.image_processor, torch.device("cuda:0")
    )
    text = processor.tokenizer.apply_chat_template(
        [{"role": "user", "content": IMAGE_PLACEHOLDER + "\ndescribe"}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    image = Image.new("RGB", (IMAGE_SIDE, IMAGE_SIDE), (128, 128, 128))
    for mode, expected in (("4x", 256), ("16x", 64)):
        encoded = processor(
            text,
            images=[[image]],
            return_tensors="pt",
            max_slice_nums=1,
            use_image_id=False,
            downsample_mode=mode,
        )
        placeholders = int(
            (encoded["input_ids"] == processor.tokenizer.unk_token_id).sum()
        )
        assert placeholders == expected, (mode, placeholders)
        pixel_values = [
            slice_tensor
            for per_image in encoded["pixel_values"][0]
            for slice_tensor in (
                per_image if isinstance(per_image, list) else [per_image]
            )
        ]
        encoder = MiniCPMOImageEncoder(
            str(checkpoint), device="cuda:0", dtype="bfloat16", downsample_mode=mode
        )
        outputs = encoder(
            pixel_values=pixel_values,
            tgt_sizes=first_batch_item(encoded["tgt_sizes"]),
        )
        assert outputs["image_embeds"].shape[0] == expected, mode
        del encoder
        torch.cuda.empty_cache()
