# SPDX-License-Identifier: Apache-2.0
"""Checkpoint, guidance and frame alignment tests for the GLM-TTS decoder."""

from collections.abc import Iterator
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.glm_tts import dit
from sglang_omni.models.glm_tts.constants import SPEECH_TOKEN_COUNT
from sglang_omni.models.glm_tts.flow import GlmTtsFlow
from sglang_omni.models.glm_tts.vocoder import HiFTVocoder


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> Iterator[GlmTtsFlow]:
    model_dir = tmp_path_factory.mktemp("glm_tts")
    (model_dir / "flow").mkdir()
    (model_dir / "hift").mkdir()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with patch.multiple(dit, HIDDEN_SIZE=16, HEAD_SIZE=4, TOKEN_SIZE=4):
            with torch.device("meta"):
                estimator = dit.DiffusionTransformer()
                vocoder = HiFTVocoder()
            # note (Haoyang Ping): A single nonzero speaker projection makes the conditional velocity exactly SiLU(speaker[0]).
            zero = torch.tensor(0.0)
            one = torch.tensor(1.0)
            weights = {
                f"estimator.{name}": zero.expand(weight.shape)
                for name, weight in estimator.state_dict().items()
            }
            shift = torch.zeros(32, 16 + 192)
            shift[16:, 16] = 1
            weights["estimator.norm_out.linear.weight"] = shift
            weights["estimator.proj_out.weight"] = torch.eye(16)[:1].expand(80, 16)
            torch.save({"model": weights}, model_dir / "flow" / "flow.pt")
            # note (Haoyang Ping): Zero gain and nonzero direction give a finite normalized convolution without storing a full checkpoint.
            torch.save(
                {
                    name: (one if name.endswith("original1") else zero).expand(
                        weight.shape
                    )
                    for name, weight in vocoder.state_dict().items()
                },
                model_dir / "hift" / "hift.pt",
            )
            yield GlmTtsFlow(str(model_dir), torch.device("cpu"))
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize(
    ("prompt_frames", "output_frames"), [(56, 1), (55, 2), (54, 3)]
)
def test_guidance_and_prompt_crop(
    flow: GlmTtsFlow, prompt_frames: int, output_frames: int
) -> None:
    speaker = torch.zeros(192)
    speaker[:2] = torch.tensor([3, 4])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        mel = flow.predict_mel(
            torch.tensor([SPEECH_TOKEN_COUNT - 1]),
            torch.arange(28),
            torch.ones(prompt_frames, 80),
            speaker,
        )
        torch.random.default_generator.manual_seed(12)
        noise = torch.randn(1, 57, 80)
    assert mel.shape == (1, 80, output_frames)
    expected = noise[:, prompt_frames:] + 1.7 * F.silu(torch.tensor(0.6))
    torch.testing.assert_close(mel, expected.transpose(1, 2))


def test_one_mel_frame_produces_480_samples(flow: GlmTtsFlow) -> None:
    with torch.random.fork_rng(devices=[]):
        waveform = flow.synthesize(
            torch.tensor([0]), torch.arange(28), torch.ones(56, 80), torch.ones(192)
        )
    assert waveform.shape == (480,)
    assert waveform.dtype == torch.float32
    assert torch.isfinite(waveform).all()


@pytest.mark.parametrize("token", [-1, SPEECH_TOKEN_COUNT])
def test_reject_out_of_range_speech_tokens(flow: GlmTtsFlow, token: int) -> None:
    with pytest.raises(ValueError, match="relative speech"):
        flow.predict_mel(
            torch.tensor([token]), torch.tensor([1]), torch.ones(2, 80), torch.ones(192)
        )


@pytest.mark.parametrize("prompt_frames", [3, 7])
def test_reject_misaligned_reference(flow: GlmTtsFlow, prompt_frames: int) -> None:
    with pytest.raises(ValueError, match="Prompt mel length"):
        flow.predict_mel(
            torch.tensor([1]),
            torch.arange(3),
            torch.ones(prompt_frames, 80),
            torch.ones(192),
        )


def test_rotary_embedding_only_rotates_first_head() -> None:
    projection = torch.arange(2 * dit.HEAD_SIZE).reshape(1, 1, -1).float()
    sine = torch.ones(1, dit.HEAD_SIZE)
    rotated = dit.rotate_projection(projection, torch.zeros_like(sine), sine)
    torch.testing.assert_close(
        rotated[..., dit.HEAD_SIZE :], projection[..., dit.HEAD_SIZE :]
    )
    torch.testing.assert_close(
        rotated[..., :4], torch.tensor([[[-1.0, 0.0, -3.0, 2.0]]])
    )
