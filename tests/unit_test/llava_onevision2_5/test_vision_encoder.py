# SPDX-License-Identifier: Apache-2.0
"""The vision encoder of LLaVA-OneVision-2.5: its formula and its weights."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional

from sglang_omni.models.llava_onevision2_5.hf_config import LlavaOnevision25Config
from sglang_omni.models.llava_onevision2_5.vision_encoder import (
    encode_visuals,
    load_vision_encoder,
)
from sglang_omni.models.llava_onevision2_5.visual_inputs import FrameGrid, VisualInput
from tests.unit_test.fixtures.llava_onevision_model import (
    SMALL_ENCODER_CONFIG,
    small_encoder,
)

CPU = {"device": torch.device("cpu"), "dtype": torch.float32}


def noise_video(*frame_shapes: tuple[int, int]) -> VisualInput:
    """Frames of these patch rows and columns, 41 seconds apart."""
    grids = [
        FrameGrid(frame_number=41000 * index, patch_rows=rows, patch_columns=columns)
        for index, (rows, columns) in enumerate(frame_shapes)
    ]
    positions = [
        torch.cartesian_prod(
            torch.tensor([grid.frame_number]),
            torch.arange(grid.patch_rows),
            torch.arange(grid.patch_columns),
        )
        for grid in grids
    ]
    return VisualInput(
        kind="video",
        pixel_values=torch.randn(sum(map(len, positions)), 768),
        patch_positions=torch.cat(positions),
        frame_grids=grids,
        frame_seconds=[grid.frame_number / 1000 for grid in grids],
    )


def recorded_formula(
    weights: dict[str, torch.Tensor], pixels: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """The features of one frame alone, written out as the model was trained."""

    def linear(name: str, inputs: torch.Tensor) -> torch.Tensor:
        weight, bias = weights[f"{name}.weight"], weights[f"{name}.bias"]
        return functional.linear(inputs, weight, bias)

    def norm(name: str, inputs: torch.Tensor) -> torch.Tensor:
        weight, bias = weights[f"{name}.weight"], weights[f"{name}.bias"]
        return functional.layer_norm(inputs, (64,), weight, bias, eps=1e-3)

    # note (Yanchuan): a head of 32 splits its 16 angles into 4 for the time, 6 for the row and 6 for the column.
    angles = [
        positions[:, axis, None] / 10000 ** (torch.arange(size) / size)
        for axis, size in enumerate((4, 6, 6))
    ]
    angles = torch.cat(angles * 2, dim=-1)

    def rotate(heads: torch.Tensor) -> torch.Tensor:
        # note (Yanchuan): neighbours are turned as a pair although each of them has its own angle.
        turned = torch.stack((-heads[..., 1::2], heads[..., ::2]), dim=-1).flatten(-2)
        return heads * angles.cos() + turned * angles.sin()

    patches = weights["embeddings.patch_embedding.weight"].flatten(1)
    hidden = norm("layernorm_pre", functional.linear(pixels, patches))
    layer = "encoder.layers.0"
    joined = linear(f"{layer}.self_attn.qkv", norm(f"{layer}.layer_norm1", hidden))
    queries, keys, values = joined.view(-1, 3, 2, 32).permute(1, 2, 0, 3)
    scores = (rotate(queries) @ rotate(keys).mT / 32**0.5).softmax(dim=-1)
    attended = (scores @ values).transpose(0, 1).flatten(1)
    hidden = hidden + linear(f"{layer}.self_attn.proj", attended)
    expanded = linear(f"{layer}.mlp.fc1", norm(f"{layer}.layer_norm2", hidden))
    hidden = hidden + linear(f"{layer}.mlp.fc2", functional.gelu(expanded))
    merged = linear("merger.mlp.0", norm("merger.ln_q", hidden).view(-1, 576))
    return linear("merger.mlp.2", functional.gelu(merged))


@pytest.mark.parametrize(
    ("max_patches", "pass_sizes"), [(20, [18, 18, 36, 36]), (32768, [36, 72])]
)
def test_every_frame_gets_its_own_features(
    max_patches: int, pass_sizes: list[int]
) -> None:
    """Frames of two sizes from two requests, in passes of one size each; a frame larger than the limit still runs, alone."""
    encoder = small_encoder(max_patches_per_forward=max_patches)
    requests = [
        [noise_video((6, 6), (3, 6)), noise_video((6, 6))],
        [noise_video((3, 6))],
    ]
    seen_sizes: list[int] = []
    encoder.embeddings["patch_embedding"].register_forward_pre_hook(
        lambda module, inputs: seen_sizes.append(len(inputs[0]))
    )

    features_by_request = encode_visuals(encoder, requests, **CPU)

    assert sorted(seen_sizes) == pass_sizes
    for videos, features in zip(requests, features_by_request, strict=True):
        pixels = torch.cat([video.pixel_values for video in videos])
        positions = torch.cat([video.patch_positions for video in videos])
        sizes = [9 * grid.pad_count for video in videos for grid in video.frame_grids]
        for frame, *inputs in zip(
            features, pixels.split(sizes), positions.split(sizes), strict=True
        ):
            expected = recorded_formula(encoder.state_dict(), *inputs)
            torch.testing.assert_close(frame, expected, rtol=0, atol=1e-5)
        # note (Yanchuan): a request that still runs must not keep the features of those that were encoded with it.
        kept_byte_count = features[0].untyped_storage().nbytes()
        assert kept_byte_count == sum(frame.nbytes for frame in features)


@pytest.mark.parametrize("fault", [None, "missing", "unexpected"])
def test_the_vision_weights_load_whole_or_not_at_all(
    fault: str | None, tmp_path: Path
) -> None:
    LlavaOnevision25Config(vision_config=SMALL_ENCODER_CONFIG).save_pretrained(tmp_path)
    weights = small_encoder().state_dict()
    if fault == "missing":
        weights.pop("encoder.layers.0.mlp.fc2.weight")
    elif fault == "unexpected":
        weights["encoder.layers.9.mlp.fc2.weight"] = torch.zeros(1)
    else:
        pass
    named_weights = {f"model.visual.{name}": weights[name].clone() for name in weights}
    save_file(named_weights, tmp_path / "model.safetensors")

    with nullcontext() if fault is None else pytest.raises(RuntimeError, match="fc2"):
        loaded = load_vision_encoder(tmp_path, **CPU)
        for name, weight in loaded.state_dict().items():
            assert torch.equal(weight, weights[name])
