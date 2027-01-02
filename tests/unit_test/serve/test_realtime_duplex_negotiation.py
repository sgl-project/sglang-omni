# SPDX-License-Identifier: Apache-2.0
"""Contract tests for duplex realtime session negotiation."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.schema import (
    CLIENT_EVENT,
    JsonObject,
    JsonValue,
    SessionConfiguration,
)
from sglang_omni.serve.realtime.types import Capabilities, ProtocolError, RuntimeLimits
from tests.unit_test.serve.test_realtime_reference_audio import wav_reference

MODEL_NAME = "duplex-test"
FRAMES_BY_SLICES = (4, 3, 2, 2, 1, 1, 1, 1, 1)
IMAGE_CAPABILITIES = Capabilities(
    input_modalities=("audio", "image"), image_frames_per_unit=FRAMES_BY_SLICES
)
RECOVERY_CAPABILITIES = Capabilities(
    interaction="turn_based",
    turn_control=("server_vad", None),
    output_modalities=("text", "audio"),
    max_granted_modalities=2,
    supports_priority_output_control=True,
    supports_tentative_barge_in=True,
)
REFERENCE = {"media_type": "audio/wav", "data": wav_reference()}
DELEGATE_TOOL: JsonObject = {
    "type": "function",
    "name": "delegate",
    "description": "Hand a task to the client.",
    "parameters": {
        "type": "object",
        "properties": {"task": {"type": "string"}},
        "required": ["task"],
    },
}


def build_negotiation(
    capabilities: Capabilities | None = None,
    limits: RuntimeLimits | None = None,
) -> SessionNegotiation:
    return SessionNegotiation(
        model=MODEL_NAME,
        capabilities=capabilities or Capabilities(),
        limits=limits or RuntimeLimits(),
    )


def open_session(negotiation: SessionNegotiation) -> SessionConfiguration:
    config, _ = negotiation.negotiate({}, "CREATED", {"instructions": "be brief"})
    return config


def test_empty_update_grants_deployment_defaults() -> None:
    limits = RuntimeLimits()
    config, granted = build_negotiation(limits=limits).negotiate({}, "CREATED", {})

    assert config == {
        "model": MODEL_NAME,
        "type": "realtime",
        "output_modalities": ["text"],
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": 16000}},
            "output": {"format": {"type": "audio/pcm", "rate": 16000}},
        },
    }
    assert granted["native_full_duplex"] is True
    assert granted["client_commit"] is False
    assert granted["supports_priority_output_control"] is False
    assert granted["supports_tentative_barge_in"] is False
    assert "tentative_barge_in" not in granted
    assert granted["native_unit_ms"] == 20
    assert granted["microturn_ms"] is None
    assert granted["limits"] == asdict(limits)
    assert granted["rejections"] == []


def test_native_g711_input_requires_eight_khz_and_is_frozen_after_open() -> None:
    negotiation = build_negotiation()
    alaw = {"type": "audio/pcma", "rate": 8000}
    ulaw = {"type": "audio/pcmu", "rate": 8000}
    session_config, granted = negotiation.negotiate(
        {}, "CREATED", {"audio": {"input": {"format": alaw}}}
    )
    assert granted["input_audio_formats"] == [
        {"type": "audio/pcm", "rate": 16000},
        alaw,
        ulaw,
    ]
    assert granted["input_audio_format"] == alaw
    with pytest.raises(ProtocolError) as wrong_rate:
        negotiation.negotiate(
            {}, "CREATED", {"audio": {"input": {"format": {**alaw, "rate": 16000}}}}
        )
    assert wrong_rate.value.param == "session.audio.input.format"
    with pytest.raises(ProtocolError) as format_change:
        negotiation.negotiate(
            session_config, "OPEN", {"audio": {"input": {"format": ulaw}}}
        )
    assert format_change.value.code == "invalid_state"


def test_g711_input_stays_mono_when_stereo_pcm_is_available() -> None:
    negotiation = build_negotiation(Capabilities(input_channels=(1, 2)))
    with pytest.raises(ProtocolError) as stereo_g711:
        negotiation.negotiate(
            {},
            "CREATED",
            {
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcmu", "rate": 8000, "channels": 2}
                    }
                }
            },
        )
    assert stereo_g711.value.code == "not_applicable"
    assert stereo_g711.value.param == "session.audio.input.format.channels"


def test_natural_finish_is_granted_with_a_bounded_default() -> None:
    """A native session that opts into natural finish gets an echoed mode and a bounded reply tail."""
    negotiation = build_negotiation(Capabilities(supports_natural_finish=True))

    config, granted = negotiation.negotiate(
        {}, "CREATED", {"sglang": {"finish_mode": "natural"}}
    )

    assert config["sglang"] == {"finish_mode": "natural", "max_tail_units": 60}
    assert granted["supports_natural_finish"] is True


@pytest.mark.parametrize(
    ("extension", "code"),
    [
        ({"finish_mode": "natural"}, "not_applicable"),
        ({"finish_mode": "input_end", "max_tail_units": 2}, "invalid_request"),
        ({"finish_mode": "natural", "max_tail_units": 0}, "invalid_request"),
        ({"finish_mode": "natural", "max_tail_units": 121}, "invalid_request"),
    ],
)
def test_natural_finish_requires_support_and_a_valid_cap(
    extension: JsonObject, code: str
) -> None:
    """Unsupported natural finish and an unbounded or unused reply tail are rejected before opening a session."""
    capabilities = Capabilities(supports_natural_finish="max_tail_units" in extension)
    with pytest.raises(ProtocolError) as exc_info:
        build_negotiation(capabilities).negotiate({}, "CREATED", {"sglang": extension})
    assert exc_info.value.code == code


def test_unsupported_modality_combination_is_narrowed_and_reported() -> None:
    negotiation = build_negotiation(Capabilities(output_modalities=("text", "audio")))

    config, granted = negotiation.negotiate(
        {}, "CREATED", {"output_modalities": ["audio", "text"]}
    )

    assert config["output_modalities"] == ["audio"]
    assert granted["output_modalities"] == ["audio"]
    assert granted["rejections"] == [
        {
            "field": "output_modalities",
            "requested": ["audio", "text"],
            "reason": "deployment modalities",
            "granted": ["audio"],
        }
    ]


def test_requested_microturn_is_rejected_without_failing_the_update() -> None:
    _, granted = build_negotiation().negotiate(
        {}, "CREATED", {"sglang": {"timebase": {"microturn_ms": 80.0}}}
    )

    assert granted["microturn_ms"] is None
    assert [rejection["field"] for rejection in granted["rejections"]] == [
        "sglang.timebase.microturn_ms"
    ]


def test_priority_output_control_is_explicit_and_admission_only() -> None:
    negotiation = build_negotiation(
        Capabilities(
            output_modalities=("text", "audio"),
            max_granted_modalities=2,
            supports_priority_output_control=True,
        )
    )
    config, granted = negotiation.negotiate(
        {}, "CREATED", {"sglang": {"priority_output_control": True}}
    )

    assert config["sglang"]["priority_output_control"] is True
    assert granted["supports_priority_output_control"] is True
    with pytest.raises(ProtocolError) as exc_info:
        negotiation.negotiate(
            config,
            "OPEN",
            {"sglang": {"priority_output_control": False}},
        )
    assert exc_info.value.code == "invalid_state"


def test_tentative_barge_in_is_opt_in_and_requires_admission_support() -> None:
    negotiation = build_negotiation(RECOVERY_CAPABILITIES)
    config, granted = negotiation.negotiate(
        {},
        "CREATED",
        {
            "output_modalities": ["audio"],
            "sglang": {
                "priority_output_control": True,
                "tentative_barge_in": True,
            },
        },
    )

    assert config["sglang"]["tentative_barge_in"] is True
    assert granted["supports_tentative_barge_in"] is True
    assert "tentative_barge_in" not in granted

    with pytest.raises(ProtocolError) as exc_info:
        build_negotiation().negotiate(
            {}, "CREATED", {"sglang": {"tentative_barge_in": True}}
        )
    assert (exc_info.value.code, exc_info.value.param) == (
        "not_applicable",
        "session.sglang.tentative_barge_in",
    )

    for patch, message in (
        (
            {
                "output_modalities": ["audio"],
                "sglang": {"tentative_barge_in": True},
            },
            "tentative barge-in requires priority output control",
        ),
        (
            {
                "output_modalities": ["text"],
                "sglang": {
                    "priority_output_control": True,
                    "tentative_barge_in": True,
                },
            },
            "tentative barge-in requires granted audio output",
        ),
    ):
        with pytest.raises(ProtocolError, match=message) as exc_info:
            negotiation.negotiate({}, "CREATED", patch)
        assert (exc_info.value.code, exc_info.value.param) == (
            "invalid_request",
            "session.sglang.tentative_barge_in",
        )


def test_tentative_barge_in_freezes_turn_detection_after_admission() -> None:
    negotiation = build_negotiation(RECOVERY_CAPABILITIES)
    config, _ = negotiation.negotiate(
        {},
        "CREATED",
        {
            "output_modalities": ["audio"],
            "audio": {"input": {"turn_detection": {"type": "server_vad"}}},
            "sglang": {
                "priority_output_control": True,
                "tentative_barge_in": True,
            },
        },
    )

    with pytest.raises(ProtocolError) as exc_info:
        negotiation.negotiate(
            config,
            "OPEN",
            {"audio": {"input": {"turn_detection": None}}},
        )
    assert exc_info.value.code == "invalid_state"


@pytest.mark.parametrize(
    ("patch", "code", "param"),
    [
        ({"model": "other-model"}, "invalid_request", None),
        ({"type": "transcription"}, "invalid_request", None),
        ({"unknown": True}, "invalid_request", "session.unknown"),
        ({"instructions": "x" * 9}, "invalid_request", None),
        (
            {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}}}},
            "invalid_request",
            "session.audio.input.format",
        ),
        (
            {"audio": {"input": {"turn_detection": {"type": "server_vad"}}}},
            "not_applicable",
            None,
        ),
        ({"sglang": {"tail_policy": "pad"}}, "invalid_request", None),
        ({"sglang": {"timebase": {"native_unit_ms": 40}}}, "invalid_request", None),
        ({"output_modalities": ["audio"]}, "invalid_request", None),
        (
            {"sglang": {"sampling": {"greedy": False}}},
            "not_applicable",
            "session.sglang.sampling",
        ),
        (
            {"sglang": {"reference_audio": REFERENCE}},
            "not_applicable",
            "session.sglang.reference_audio",
        ),
        (
            {"sglang": {"priority_output_control": True}},
            "not_applicable",
            "session.sglang.priority_output_control",
        ),
        (
            {"sglang": {"max_slice_nums": 1}},
            "not_applicable",
            "session.sglang.max_slice_nums",
        ),
        (
            {"sglang": {"max_slice_nums": 0}},
            "invalid_request",
            "session.sglang.max_slice_nums",
        ),
        (
            {"sglang": {"stack_frames": 1}},
            "not_applicable",
            "session.sglang.stack_frames",
        ),
        (
            {"sglang": {"stack_frames": 0}},
            "invalid_request",
            "session.sglang.stack_frames",
        ),
        ({"tool_choice": "required"}, "not_applicable", "session.tool_choice"),
    ],
)
def test_unsupported_configuration_is_rejected(
    patch: JsonObject, code: str, param: str | None
) -> None:
    negotiation = build_negotiation(limits=RuntimeLimits(max_history_chars=8))

    with pytest.raises(ProtocolError) as exc_info:
        negotiation.negotiate({}, "CREATED", patch)

    assert (exc_info.value.code, exc_info.value.param) == (code, param)


def test_a_port_may_declare_talker_sampling_beyond_the_duplex_defaults() -> None:
    sampling = {"talker_top_p": 0.8, "talker_top_k": 20, "talker_max_new_tokens": 100}
    event = CLIENT_EVENT.validate_python(
        {
            "type": "session.update",
            "event_id": "evt_1",
            "session": {"sglang": {"sampling": sampling}},
        }
    )
    assert event.session["sglang"]["sampling"] == sampling
    capabilities = Capabilities(
        sampling_parameters=("talker_top_p", "talker_top_k", "talker_max_new_tokens")
    )
    config, _ = build_negotiation(capabilities).negotiate(
        {}, "CREATED", {"sglang": {"sampling": sampling}}
    )
    assert config["sglang"]["sampling"] == sampling
    with pytest.raises(ProtocolError) as exc_info:
        build_negotiation().negotiate({}, "CREATED", {"sglang": {"sampling": sampling}})
    assert exc_info.value.code == "not_applicable"


def test_a_session_picks_only_a_voice_the_deployment_lists() -> None:
    capabilities = Capabilities(voices=("NATF2", "NATM1"))
    config, granted = build_negotiation(capabilities).negotiate(
        {}, "CREATED", {"sglang": {"voice": "NATM1"}}
    )
    assert config["sglang"]["voice"] == "NATM1"
    assert granted["voices"] == ["NATF2", "NATM1"]
    for negotiation in (build_negotiation(capabilities), build_negotiation()):
        with pytest.raises(ProtocolError) as exc_info:
            negotiation.negotiate({}, "CREATED", {"sglang": {"voice": "/etc/hosts"}})
        assert (exc_info.value.code, exc_info.value.param) == (
            "not_applicable",
            "session.sglang.voice",
        )


def test_a_session_takes_tools_that_name_only_the_functions_it_calls() -> None:
    """The session refused every update that declared tools, as OpenAI Realtime clients send them with the rest of their settings, so such a client could not configure it."""
    negotiation = build_negotiation(Capabilities(function_names=("delegate",)))
    current, _ = negotiation.negotiate(
        {}, "CREATED", {"tools": [DELEGATE_TOOL], "tool_choice": "auto"}
    )
    described_again = {**DELEGATE_TOOL, "description": "Run a task."}

    config, _ = negotiation.negotiate(current, "OPEN", {"tools": [described_again]})
    with pytest.raises(ProtocolError) as exc_info:
        negotiation.negotiate(
            current,
            "OPEN",
            {"tools": [DELEGATE_TOOL, {"type": "function", "name": "get_weather"}]},
        )

    assert current["tools"] == [DELEGATE_TOOL]
    assert config["tools"] == [described_again]
    assert (exc_info.value.code, exc_info.value.param) == (
        "not_applicable",
        "session.tools",
    )


def test_open_session_merges_patch_into_current_configuration() -> None:
    negotiation = build_negotiation(Capabilities(output_modalities=("text", "audio")))
    current = open_session(negotiation)

    config, _ = negotiation.negotiate(current, "OPEN", {"output_modalities": ["audio"]})

    assert config["instructions"] == "be brief"
    assert config["output_modalities"] == ["audio"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", float("nan")),
        ("temperature", "0.7"),
        ("top_k", True),
        ("top_p", 1.1),
        ("force_listen_count", 1.5),
        ("max_new_tokens_per_unit", 0),
        ("talker_temperature", -1.0),
        ("talker_top_k", 0),
        ("length_penalty", 0.0),
    ],
)
def test_invalid_sampling_is_rejected(field: str, value: JsonValue) -> None:
    with pytest.raises(ProtocolError) as exc_info:
        build_negotiation().negotiate(
            {}, "CREATED", {"sglang": {"sampling": {field: value}}}
        )

    assert (exc_info.value.code, exc_info.value.param) == (
        "invalid_request",
        f"session.sglang.sampling.{field}",
    )


def test_length_penalty_above_zero_is_accepted_when_declared() -> None:
    capabilities = Capabilities(sampling_parameters=("length_penalty",))

    config, granted = build_negotiation(capabilities).negotiate(
        {}, "CREATED", {"sglang": {"sampling": {"length_penalty": 1.1}}}
    )

    assert config["sglang"]["sampling"] == {"length_penalty": 1.1}
    assert granted["sampling_parameters"] == ["length_penalty"]


@pytest.mark.parametrize(
    "patch",
    [
        {"instructions": "be verbose"},
        {"sglang": {"sampling": {"temperature": 0.2}}},
        {
            "sglang": {
                "reference_audio": {
                    "media_type": "audio/wav",
                    "data": wav_reference(frames=80),
                }
            }
        },
        {"sglang": {"max_slice_nums": 2}},
        {"sglang": {"stack_frames": 2}},
    ],
)
def test_open_session_freezes_admission_fields(patch: JsonObject) -> None:
    negotiation = build_negotiation(
        replace(
            IMAGE_CAPABILITIES,
            sampling_parameters=("temperature",),
            supports_reference_audio=True,
        )
    )
    current, granted = negotiation.negotiate(
        {},
        "CREATED",
        {
            "instructions": "be brief",
            "sglang": {
                "sampling": {"temperature": 0.7},
                "reference_audio": REFERENCE,
                "max_slice_nums": 4,
            },
        },
    )
    assert current["sglang"]["sampling"] == {"temperature": 0.7}
    assert current["sglang"]["max_slice_nums"] == 4
    assert granted["sampling_parameters"] == ["temperature"]
    assert granted["supports_reference_audio"] is True
    assert granted["supports_instruction_updates"] is False
    assert granted["supports_sampling_updates"] is False

    with pytest.raises(ProtocolError) as exc_info:
        negotiation.negotiate(current, "OPEN", patch)

    assert exc_info.value.code == "invalid_state"


@pytest.mark.parametrize("supports_cancel", [True, False])
def test_the_grant_says_whether_the_deployment_stops_a_reply_on_cancel(
    supports_cancel: bool,
) -> None:
    """A client reads supports_cancel from session.updated to decide whether its stop control sends response.cancel or only mutes playback."""
    _, granted = build_negotiation(
        Capabilities(supports_cancel=supports_cancel)
    ).negotiate({}, "CREATED", {})
    assert granted["supports_cancel"] is supports_cancel


@pytest.mark.parametrize(("slices", "frames"), [(1, 4), (9, 1), (10, None)])
def test_image_frame_grant_follows_slice_setting(
    slices: int, frames: int | None
) -> None:
    negotiation = build_negotiation(IMAGE_CAPABILITIES)
    patch = {"sglang": {"max_slice_nums": slices}}
    if frames is None:
        with pytest.raises(ProtocolError) as exc_info:
            negotiation.negotiate({}, "CREATED", patch)
        assert exc_info.value.code == "invalid_request"
    else:
        _, granted = negotiation.negotiate({}, "CREATED", patch)
        assert granted["input_image_format"]["max_frames_per_unit"] == frames


@pytest.mark.parametrize(
    ("stack_limit", "stack_frames", "slices", "frames"),
    [(1, 2, 1, None), (5, 1, 1, 4), (5, 5, 1, 5), (5, 5, 4, 5), (5, 5, 5, None)],
)
def test_stacked_frames_grant_one_frame_per_slot(
    stack_limit: int, stack_frames: int, slices: int, frames: int | None
) -> None:
    """Stacking is granted up to the deployment's stacking slice count, which a client can read from the grant, with stack_frames frames per unit."""
    negotiation = build_negotiation(
        replace(
            IMAGE_CAPABILITIES, max_stack_frames=stack_limit, max_stack_slice_nums=4
        )
    )
    patch = {"sglang": {"stack_frames": stack_frames, "max_slice_nums": slices}}
    if frames is None:
        with pytest.raises(ProtocolError) as exc_info:
            negotiation.negotiate({}, "CREATED", patch)
        assert (exc_info.value.code, exc_info.value.param) == (
            "invalid_request",
            "session.sglang.stack_frames",
        )
    else:
        _, granted = negotiation.negotiate({}, "CREATED", patch)
        assert granted["input_image_format"]["max_frames_per_unit"] == frames
        assert granted["input_image_format"]["max_stack_frames"] == stack_limit
        assert granted["input_image_format"]["max_stack_slice_nums"] == 4


def test_stacking_checks_a_default_slice_count_the_grant_advertises() -> None:
    """A stacking session that leaves max_slice_nums unset is checked against the deployment default, which the grant advertises so a client can pick a lower slice count."""
    negotiation = build_negotiation(
        replace(
            IMAGE_CAPABILITIES,
            default_max_slice_nums=5,
            max_stack_frames=5,
            max_stack_slice_nums=4,
        )
    )
    with pytest.raises(ProtocolError) as exc_info:
        negotiation.negotiate({}, "CREATED", {"sglang": {"stack_frames": 5}})
    assert exc_info.value.param == "session.sglang.stack_frames"
    _, granted = negotiation.negotiate(
        {}, "CREATED", {"sglang": {"stack_frames": 5, "max_slice_nums": 4}}
    )
    assert granted["input_image_format"]["default_max_slice_nums"] == 5
