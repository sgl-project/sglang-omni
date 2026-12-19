# SPDX-License-Identifier: Apache-2.0
"""Duration boundaries, real guided forwards and request-local context reuse."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from pydantic import ValidationError

from sglang_omni.models.irodori_tts.config import GenerationFactoryArgs, SamplingOptions
from sglang_omni.models.irodori_tts.model import IrodoriModel
from sglang_omni.models.irodori_tts.sampling import sample, target_length


@pytest.mark.parametrize(
    ("seconds", "frames", "samples"),
    [(0.01, 13, 24000), (1.16, 29, 55680), (2.137, 54, 102576), (31, 750, 1440000)],
)
def test_manual_duration(seconds: float, frames: int, samples: int) -> None:
    """An exact 1.16 seconds used to lose one sample to binary rounding."""
    options = SamplingOptions(seconds=seconds)
    assert target_length(options, None, {}, 0.5, 30) == (frames, samples)


@pytest.mark.parametrize(
    "minimum,maximum,prediction,scale,expected",
    [
        (0.5, 30, 2, 1, (13, 24960)),
        (0.5, 30, 100, 2, (200, 384000)),
        (0.5, 2.137, 100, 1, (53, 101760)),
        (0.28, 0.28, 0, 1, (7, 13440)),
        (1.16, 1.16, 100, 1, (29, 55680)),
    ],
)
def test_predicted_duration_uses_whole_frames(
    minimum: float,
    maximum: float,
    prediction: int,
    scale: float,
    expected: tuple[int, int],
) -> None:
    factory = GenerationFactoryArgs(min_seconds=minimum, max_seconds=maximum)
    model = SimpleNamespace(
        duration_predictor=lambda _: torch.tensor(float(prediction)).log1p()
    )
    options = SamplingOptions(duration_scale=scale)
    actual = target_length(options, model, {}, factory.min_seconds, factory.max_seconds)
    assert actual == expected


def test_invalid_duration_windows() -> None:
    with pytest.raises(ValidationError, match="40 ms codec frame"):
        GenerationFactoryArgs(min_seconds=0.05, max_seconds=0.07)
    with pytest.raises(ValidationError, match="at least min_seconds"):
        GenerationFactoryArgs(min_seconds=1, max_seconds=0.5)


@pytest.mark.parametrize("prediction", [torch.nan, -torch.inf, 100.0])
def test_non_finite_duration_prediction(prediction: float) -> None:
    model = SimpleNamespace(duration_predictor=lambda _: torch.tensor(prediction))
    with pytest.raises(RuntimeError, match="non-finite duration"):
        target_length(SamplingOptions(), model, {}, 0.5, 30.0)


@torch.inference_mode()
def test_speaker_patches_and_duration_pooling(snapshot: Path) -> None:
    """An incomplete patch is ignored and only the speaker summary affects duration."""
    model = IrodoriModel.load(snapshot, torch.device("cpu"))
    reference = torch.arange(36, dtype=torch.float32).reshape(1, 9, 4)
    states = model.encode([1, 4], [1, 8, 7], reference)
    speaker = states["speaker"]
    assert speaker.shape == (1, 3, 8)
    torch.testing.assert_close(speaker[:, 0], speaker[:, 1:].mean(dim=1))
    torch.testing.assert_close(
        speaker, model.encode([1, 4], [], reference[:, :8])["speaker"]
    )
    predict = model.duration_predictor
    duration = predict(states)
    assert torch.isfinite(duration).all() and duration.item() > 0
    changed = speaker.clone()
    changed[:, 1:] += 5
    torch.testing.assert_close(duration, predict(dict(states, speaker=changed)))
    changed[:, 0] += 5
    assert not torch.allclose(duration, predict(dict(states, speaker=changed)))
    pooled = states["caption"].mean(dim=1, keepdim=True)
    torch.testing.assert_close(duration, predict(dict(states, caption=pooled)))
    assert not torch.allclose(duration, predict(dict(states, caption=pooled + 5)))
    assert not torch.allclose(duration, predict({"text": states["text"]}))


@torch.inference_mode()
def test_guidance_matches_independent_condition_removal(snapshot: Path) -> None:
    """A masked branch must give the same velocity as physically omitting its tokens."""
    model = IrodoriModel.load(snapshot, torch.device("cpu"))
    states = model.encode([1, 4], [1, 8, 7, 5], torch.ones(1, 8, 4))
    options = SamplingOptions(cfg_scale_text=1, cfg_scale_speaker=2)
    record = Mock(return_value=None)
    with model.register_forward_hook(record):
        guided = sample(model, states, 3, options, 0, max_num_steps=1)
    (forward,) = record.call_args_list
    noise = torch.randn((1, 3, 4), generator=torch.Generator().manual_seed(0))
    full, no_text, no_speaker, no_caption = forward.args[2].split(1)
    unguided = SamplingOptions(
        cfg_scale_text=0, cfg_scale_speaker=-1, cfg_scale_caption=0
    )
    baseline = sample(model, states, 3, unguided, 0, max_num_steps=1)
    torch.testing.assert_close(baseline, noise - 0.999 * full)
    for name, velocity in zip(
        ("text", "speaker", "caption"), (no_text, no_speaker, no_caption), strict=True
    ):
        reduced = dict(states)
        reduced[name] = reduced[name][:, :0]
        result = sample(model, reduced, 3, unguided, 0, max_num_steps=1)
        torch.testing.assert_close(result, noise - 0.999 * velocity)
        assert not torch.allclose(velocity, full)
    expected = 7 * full - no_text - 2 * no_speaker - 3 * no_caption
    torch.testing.assert_close(guided, noise - 0.999 * expected, rtol=1e-5, atol=1e-5)


@torch.inference_mode()
def test_rectified_flow_reuses_context_across_guidance_cutoff(snapshot: Path) -> None:
    model = IrodoriModel.load(snapshot, torch.device("cpu"))
    states = model.encode([1, 4], [1, 8], None)
    attention = model.blocks[0].attention
    with (
        patch.object(
            attention, "project_context", wraps=attention.project_context
        ) as project,
        patch.object(model, "forward", wraps=model.forward) as forward,
    ):
        with pytest.raises(ValueError, match="num_steps must be at most 2"):
            sample(model, states, 2, SamplingOptions(num_steps=3), 0, max_num_steps=2)
        project.assert_not_called()
        options = SamplingOptions(cfg_scale_text=0)
        result = sample(model, states, 2, options, 0, max_num_steps=2)
        project.assert_called_once()
        assert [call.args[0].shape[0] for call in forward.call_args_list] == [2, 1]
    assert result.shape == (1, 2, 4) and torch.isfinite(result).all()


@torch.inference_mode()
def test_meanflow_uses_distilled_guidance(meanflow_snapshot: Path) -> None:
    """Changing the step count changes the first modulation at the same start time."""
    model = IrodoriModel.load(meanflow_snapshot, torch.device("cpu"))
    states = model.encode([1, 4], [1, 8], None)
    with patch.object(model, "forward", wraps=model.forward) as forward:
        default = sample(model, states, 2, SamplingOptions(), 7, max_num_steps=200)
        assert [call.args[0].shape[0] for call in forward.call_args_list] == [1] * 4
        options = SamplingOptions(cfg_scale_text=0, cfg_scale_caption=0)
        capped = sample(model, states, 2, options, 7, max_num_steps=2)
        assert forward.call_count == 6
        assert not torch.allclose(
            forward.call_args_list[0].args[1], forward.call_args_list[4].args[1]
        )
    assert not torch.allclose(capped, default)
    explicit = sample(
        model, states, 2, SamplingOptions(num_steps=2), 7, max_num_steps=4
    )
    torch.testing.assert_close(capped, explicit)
