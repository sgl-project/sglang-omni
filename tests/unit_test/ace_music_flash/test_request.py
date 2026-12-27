from sglang_omni.models.ace_music_flash.request import build_request
from sglang_omni.proto.request import OmniRequest, StagePayload


def test_speech_request_reads_ace_generation_options_from_stage_params():
    payload = StagePayload(
        request_id="ace-request",
        request=OmniRequest(
            inputs="Verse one",
            params={
                "temperature": 0.8,
                "top_k": 48,
                "stage_params": {
                    "ace_music_ar": {
                        "use_abc": True,
                        "duration_seconds": 12.0,
                        "temperature": 0.7,
                    }
                },
            },
            metadata={"tts_params": {"instructions": "Bright folk song"}},
        ),
        data=None,
    )

    request = build_request(payload)

    assert request.caption == "Bright folk song"
    assert request.use_abc
    assert request.duration_seconds == 12.0
    assert request.temperature == 0.7
    assert request.top_k == 48


def test_speech_request_requires_a_caption():
    payload = StagePayload(
        request_id="ace-request",
        request=OmniRequest(
            inputs="Verse one",
            metadata={"tts_params": {"instructions": None}},
        ),
        data=None,
    )

    try:
        build_request(payload)
    except ValueError as error:
        assert "requires caption text" in str(error)
    else:
        raise AssertionError("request without an ACE caption was accepted")
