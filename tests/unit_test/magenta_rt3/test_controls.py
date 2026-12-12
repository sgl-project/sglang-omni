# SPDX-License-Identifier: Apache-2.0
from typing import get_args, get_type_hints

import pytest
import torch

from sglang_omni.models.magenta_rt3.architecture import (
    MASKED_TOKEN,
    MRT3_BASE,
    ROLE_NAMES,
)
from sglang_omni.models.magenta_rt3.controls import (
    MagentaRT3Controls,
    StyleResolver,
    parse_controls,
)
from sglang_omni.serve.realtime.schema import MagentaRT3SamplingConfig
from tests.unit_test.magenta_rt3.conftest import FakeMusicCoCa

STYLE = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]


def resolve(
    sampling=None, model_controls=None, style_text=None, musiccoca=None
) -> MagentaRT3Controls:
    return parse_controls(
        sampling or {}, model_controls or {}, style_text=style_text
    ).resolve(StyleResolver(musiccoca or FakeMusicCoCa()))


def test_defaults_are_the_model_card_values():
    controls = resolve()
    assert (controls.temperature, controls.top_k, controls.seed) == (1.0, 30, 42)
    assert (
        controls.style_guidance_scale,
        controls.audio_guidance_scale,
        controls.role_guidance_scale,
    ) == (1.4, 0.6, 3.6)
    assert controls.distance_alpha == 0.9
    assert controls.style_tokens == (MASKED_TOKEN,) * 12
    assert controls.role == MASKED_TOKEN
    assert controls == MagentaRT3Controls()


def test_style_keeps_six_levels_unless_told_otherwise():
    assert (
        resolve(model_controls={"style_tokens": STYLE}).style_tokens
        == tuple(STYLE[:6]) + (MASKED_TOKEN,) * 6
    )
    assert resolve(
        model_controls={"style_tokens": STYLE, "style_rvq_levels": 12}
    ).style_tokens == tuple(STYLE)
    assert (
        resolve(
            model_controls={"style_tokens": STYLE, "style_rvq_levels": 0}
        ).style_tokens
        == (MASKED_TOKEN,) * 12
    )


def test_roles_and_forced_silence_resolve_to_model_inputs():
    controls = resolve(model_controls={"role": "bass+drums", "forced_silence_s": 10.0})
    assert controls.role == 3
    assert controls.forced_silence_frames == 250
    assert resolve(model_controls={"role": None}).role == MASKED_TOKEN


def test_top_k_minus_one_takes_the_whole_codebook():
    assert resolve({"top_k": -1}).top_k == MRT3_BASE.codebook_size


@pytest.mark.parametrize(
    ("sampling", "model_controls"),
    [
        ({"top_k": 0}, {}),
        ({"top_k": 1025}, {}),
        ({"temperature": -0.1}, {}),
        ({"seed": -1}, {}),
        ({}, {"style_tokens": STYLE[:11]}),
        ({}, {"style_tokens": [1024] * 12}),
        ({}, {"style_rvq_levels": 13}),
        ({}, {"role": "vocals"}),
        ({}, {"distance_alpha": 0.0}),
        ({}, {"style_guidance_scale": float("nan")}),
        ({}, {"unknown": 1}),
        ({}, {"style_guidance_scale": 4.2}),
        ({}, {"style_guidance_scale": -1.2}),
        ({}, {"audio_guidance_scale": -0.1}),
        ({}, {"audio_guidance_scale": 2.1}),
        ({}, {"role_guidance_scale": 4.1}),
        ({}, {"style_prompts": []}),
        ({}, {"style_prompts": [{"text": ""}]}),
        ({}, {"style_prompts": [{"text": "a", "weight": 0}]}),
        ({}, {"style_prompts": [{"text": "a"}] * 7}),
    ],
)
def test_out_of_range_controls_are_refused(sampling, model_controls):
    with pytest.raises(ValueError):
        resolve(sampling, model_controls)


def test_weighted_prompts_mix_their_embeddings_before_tokenizing():
    musiccoca = FakeMusicCoCa()
    controls = resolve(
        model_controls={
            "style_prompts": [{"text": "warm jazz", "weight": 3.0}, {"text": "techno"}]
        },
        style_text="ambient pads",
        musiccoca=musiccoca,
    )
    (mixed,) = musiccoca.tokenized
    expected = (
        3 * musiccoca.text_vector("warm jazz")
        + musiccoca.text_vector("techno")
        + musiccoca.text_vector("ambient pads")
    ) / 5
    assert torch.allclose(mixed, expected)
    assert controls.style_tokens[6:] == (MASKED_TOKEN,) * 6
    assert controls.style_tokens[:6] == tuple(musiccoca.tokenize(expected).tolist()[:6])


def test_prompt_tokens_keep_six_levels_unless_told_otherwise():
    musiccoca = FakeMusicCoCa()
    prompt = {"style_prompts": [{"text": "x" * 12}]}
    all_levels = resolve(
        model_controls={**prompt, "style_rvq_levels": 12}, musiccoca=musiccoca
    )
    default = resolve(model_controls=prompt, musiccoca=musiccoca)
    assert default.style_tokens == all_levels.style_tokens[:6] + (MASKED_TOKEN,) * 6


def test_text_embeddings_are_cached_by_prompt():
    musiccoca = FakeMusicCoCa()
    resolver = StyleResolver(musiccoca)
    for _ in range(3):
        parse_controls({}, {}, style_text="warm jazz").resolve(resolver)
    assert musiccoca.embedded_texts == ["warm jazz"]


def test_an_audio_prompt_joins_the_text_prompts():
    musiccoca = FakeMusicCoCa()
    resolver = StyleResolver(musiccoca)
    request = parse_controls({}, {}, style_text="techno").with_audio_prompt(
        resolver.embed_audio(torch.zeros(16_000))
    )
    request.resolve(resolver)
    assert torch.allclose(
        musiccoca.tokenized[0],
        (musiccoca.text_vector("techno") + musiccoca.embed_audio(torch.zeros(1))) / 2,
    )


def test_raw_tokens_and_prompts_are_exclusive():
    with pytest.raises(ValueError, match="not both"):
        parse_controls({}, {"style_tokens": STYLE}, style_text="techno")
    with pytest.raises(ValueError, match="not both"):
        parse_controls({}, {"style_tokens": STYLE}, style_text=None).with_audio_prompt(
            torch.zeros(768)
        )


def test_schema_roles_and_token_range_match_the_model():
    role_annotation = get_type_hints(MagentaRT3SamplingConfig)["role"]
    literal = next(arg for arg in get_args(role_annotation) if get_args(arg))
    assert get_args(literal) == ROLE_NAMES
    with pytest.raises(ValueError):
        resolve(model_controls={"style_tokens": [MRT3_BASE.codebook_size] * 12})
    assert (
        resolve(
            model_controls={
                "style_tokens": [MRT3_BASE.codebook_size - 1] * 12,
                "style_rvq_levels": 12,
            }
        ).style_tokens
        == (MRT3_BASE.codebook_size - 1,) * 12
    )


def test_controls_round_trip_through_a_payload():
    controls = resolve({"seed": 7}, {"style_tokens": STYLE, "role": "drums"})
    assert MagentaRT3Controls.from_dict(controls.to_dict()) == controls


def test_guidance_bounds_are_the_binned_ranges():
    for name, guidance in zip(
        ("style_guidance_scale", "audio_guidance_scale", "role_guidance_scale"),
        MRT3_BASE.guidance_ranges,
        strict=True,
    ):
        edges = resolve(model_controls={name: guidance.minimum_scale}), resolve(
            model_controls={name: guidance.maximum_scale}
        )
        assert [getattr(controls, name) for controls in edges] == [
            guidance.minimum_scale,
            guidance.maximum_scale,
        ]
