# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from safetensors.torch import save_file

from sglang_omni.models.miburi.components.gesture_model import GestureModel
from sglang_omni.models.miburi.components.motion_codec import MotionCodec
from sglang_omni.models.miburi.loading import (
    gesture_lm_state,
    load_gesture_runtime,
    motion_codec_state,
    read_checkpoint,
    store_linear_weights_transposed,
)
from tests.unit_test.fixtures.miburi import (
    CODEC_SPEC,
    LM_SPEC,
    release_codec_key,
    release_lm_checkpoint,
)


def save_release(tmp_path, tensors: dict[str, torch.Tensor]):
    path = tmp_path / "last.safetensors"
    save_file(
        {f"module.{key}": tensor.contiguous() for key, tensor in tensors.items()},
        str(path),
    )
    return path


def test_the_temporal_path_reads_the_depth_tables_and_conditions_stay_bfloat16(
    tmp_path,
):
    torch.manual_seed(0)
    checkpoint = release_lm_checkpoint(GestureModel(LM_SPEC))
    model = GestureModel(LM_SPEC)

    model.load_state_dict(
        gesture_lm_state(read_checkpoint(save_release(tmp_path, checkpoint)), LM_SPEC)
    )

    for codebook in range(LM_SPEC.depth_steps):
        table = model.depth_code_embeddings[codebook].weight
        assert model.temporal_code_embeddings[codebook].weight is table
        assert torch.equal(
            table, checkpoint[f"depformer_gemb.{codebook}.weight"].float()
        )
    last = LM_SPEC.depth_steps
    assert torch.equal(
        model.temporal_code_embeddings[last].weight,
        checkpoint[f"temporal_gemb.{last}.weight"].float(),
    )
    conditions = [
        model.text_embedding.weight,
        *(table.weight for table in model.audio_embeddings),
    ]
    assert {table.dtype for table in conditions} == {torch.bfloat16}
    assert {
        tensor.dtype
        for tensor in model.parameters()
        if all(tensor is not table for table in conditions)
    } == {torch.float32}


def test_a_tensor_the_loader_does_not_know_is_refused(tmp_path):
    checkpoint = release_lm_checkpoint(GestureModel(LM_SPEC))
    checkpoint["vad_head.weight"] = torch.zeros(1)

    with pytest.raises(RuntimeError, match="vad_head.weight"):
        GestureModel(LM_SPEC).load_state_dict(
            gesture_lm_state(
                read_checkpoint(save_release(tmp_path, checkpoint)), LM_SPEC
            )
        )


def test_only_bias_free_linear_weights_that_do_not_widen_are_stored_transposed():
    torch.manual_seed(0)
    network = torch.nn.Sequential(
        torch.nn.Linear(8, 4, bias=False),
        torch.nn.Linear(4, 8, bias=False),
        torch.nn.Linear(8, 8),
        torch.nn.Linear(8, 8, bias=False),
    )
    rows = torch.randn(9, 1, 8)
    expected = network(rows)

    store_linear_weights_transposed(network)

    assert [layer.weight.t().is_contiguous() for layer in network] == [
        True,
        False,
        False,
        True,
    ]
    torch.testing.assert_close(network(rows), expected)


def test_an_experiment_at_another_frame_rate_than_the_ports_is_refused(tmp_path):
    experiment_dir = tmp_path / "experiments" / "faster"
    experiment_dir.mkdir(parents=True)
    (experiment_dir / "config.yaml").write_text("motion_fps: 30\n")

    with pytest.raises(ValueError, match="30 fps.*25 fps"):
        load_gesture_runtime(
            checkpoint=str(tmp_path),
            experiment="faster",
            speaker_id=0,
            cfg_coef=1.0,
            temporal_temperature=0.0,
            temporal_top_p=1.0,
            depth_temperature=0.0,
            depth_top_p=1.0,
            device=torch.device("cpu"),
        )


def test_codec_weight_norms_fold_over_all_but_the_first_axis_and_the_encoder_is_dropped(
    tmp_path,
):
    torch.manual_seed(0)
    source = MotionCodec(CODEC_SPEC)
    checkpoint = {
        "seanet_encoder.model.0.conv.conv.weight_v": torch.randn(4, 6, 7),
        "transformer_encoder.transformer.layers.0.linear1.weight": torch.randn(2, 2),
        "quantizer.input_proj.weight": torch.randn(4, 8, 1),
    }
    folded = {}
    for key, tensor in source.state_dict().items():
        release = release_codec_key(key)
        if release.startswith("seanet_decoder.") and key.endswith(".weight"):
            stem = release.removesuffix(".weight")
            direction = torch.randn_like(tensor)
            magnitude = torch.rand(tensor.shape[0], *[1] * (tensor.dim() - 1)) + 0.5
            checkpoint[f"{stem}.weight_v"] = direction
            checkpoint[f"{stem}.weight_g"] = magnitude
            folded[key] = (
                magnitude
                * direction
                / direction.norm(dim=tuple(range(1, tensor.dim())), keepdim=True)
            )
        else:
            checkpoint[release] = torch.randn_like(tensor)
    codec = MotionCodec(CODEC_SPEC)

    codec.load_state_dict(
        motion_codec_state(read_checkpoint(save_release(tmp_path, checkpoint)))
    )

    state = codec.state_dict()
    assert sorted(folded) == [
        "decoder.0.conv.weight",
        "decoder.2.convtr.weight",
        "decoder.3.block.1.conv.weight",
        "decoder.3.block.3.conv.weight",
        "decoder.5.conv.weight",
    ]
    for key, expected in folded.items():
        torch.testing.assert_close(state[key], expected)
    for key, tensor in state.items():
        if key not in folded:
            assert torch.equal(tensor, checkpoint[release_codec_key(key)])
        else:
            pass
