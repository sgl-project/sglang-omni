# SPDX-License-Identifier: Apache-2.0
"""GPT-SoVITS's /v1/audio/speech fields, which stub_server reads as gpt_sovits_server does, under the CUDA server's rules: stub_gpt_sovits as a v2ProPlus checkpoint, stub_gpt_sovits_v5 as v5turbo."""

from __future__ import annotations

import base64
import io
import json
import wave
from pathlib import Path

import pytest
from native_server import HttpResponse, SupervisedServer, silent_wav

REFERENCE_WAV = silent_wav(16000)
REFERENCE_BASE64 = base64.b64encode(REFERENCE_WAV).decode()
REFERENCE_URL = f"data:audio/wav;base64,{REFERENCE_BASE64}"
REFERENCE_TEXT = "参考音频的文字。"
REFERENCE = {"ref_audio": REFERENCE_URL, "ref_text": REFERENCE_TEXT}
MAX_INPUT_CHARACTERS = 10000
MAX_SEMANTIC_TOKENS = 90000
SEED_LIMIT = 2**63


def speak(
    server: SupervisedServer,
    changes: dict[str, object],
    reference: dict[str, object] = REFERENCE,
) -> HttpResponse:
    return server.post_speech({"input": "你好。", **reference, **changes})


def synthesis(response: HttpResponse) -> dict[str, object]:
    """The synthesis a stub was asked for, one character in each sample of its answer."""
    assert response.status == 200, response.body
    if response.headers["Content-Type"] == "audio/wav":
        with wave.open(io.BytesIO(response.body)) as reader:
            pcm = reader.readframes(reader.getnframes())
    else:
        pcm = response.body
    return json.loads(pcm[::2])


def test_every_field_reaches_the_synthesis(
    gpt_sovits_server: SupervisedServer,
) -> None:
    response = speak(
        gpt_sovits_server,
        {
            "language": " english ",
            "response_format": "pcm",
            "speed": 1.25,
            "top_k": 7,
            "top_p": 0.5,
            "temperature": 0.25,
            "repetition_penalty": 1.5,
            "seed": SEED_LIMIT - 1,
            "max_new_tokens": MAX_SEMANTIC_TOKENS,
            "stage_params": {
                "preprocessing": {"split_sentences": False},
                "vocoder": {"noise_scale": 0.75},
            },
        },
    )
    assert synthesis(response) == {
        "text": "你好。",
        "is_english": True,
        "split_sentences": False,
        "reference_bytes": len(REFERENCE_WAV),
        "reference_text": REFERENCE_TEXT,
        "top_k": 7,
        "top_p": 0.5,
        "temperature": 0.25,
        "repetition_penalty": 1.5,
        "seed": SEED_LIMIT - 1,
        "max_new_tokens": MAX_SEMANTIC_TOKENS,
        "speed": 1.25,
        "noise_scale": 0.75,
        "flow_steps": 0,
        "guidance_rate": 0.0,
        "stream": False,
    }


def test_v5_takes_its_own_decode_settings(
    gpt_sovits_v5_server: SupervisedServer,
) -> None:
    response = speak(
        gpt_sovits_v5_server,
        {"stage_params": {"vocoder": {"sample_steps": 128, "cfg_rate": 0.5}}},
    )
    assert response.headers["Content-Type"] == "audio/wav"
    fields = synthesis(response)
    assert (fields["flow_steps"], fields["guidance_rate"]) == (128, 0.5)


def test_a_field_left_out_or_null_takes_the_cuda_default(
    gpt_sovits_server: SupervisedServer,
) -> None:
    left_out = synthesis(speak(gpt_sovits_server, {"seed": 1}))
    nulls = {
        "model": None,
        "language": None,
        "top_k": None,
        "top_p": None,
        "temperature": None,
        "repetition_penalty": None,
        "max_new_tokens": None,
        "sample_rate": None,
        "instructions": "",
        "references": [],
        "stage_params": {"preprocessing": {}, "vocoder": {"noise_scale": None, "sample_steps": None}},
    }  # fmt: skip
    assert synthesis(speak(gpt_sovits_server, {"seed": 1, **nulls})) == left_out
    assert (
        left_out["top_k"],
        left_out["top_p"],
        left_out["temperature"],
        left_out["repetition_penalty"],
        left_out["max_new_tokens"],
        left_out["noise_scale"],
        left_out["split_sentences"],
    ) == (15, 1.0, 1.0, pytest.approx(1.35), MAX_SEMANTIC_TOKENS, 0.5, True)


def test_a_request_without_a_seed_gets_a_random_one(
    gpt_sovits_server: SupervisedServer,
) -> None:
    seeds = {synthesis(speak(gpt_sovits_server, {}))["seed"] for _ in range(4)}
    assert len(seeds) == 4
    assert all(0 <= seed < SEED_LIMIT for seed in seeds)


@pytest.mark.parametrize("language", ["Chinese", "Auto"])
def test_auto_is_the_chinese_mode(
    gpt_sovits_server: SupervisedServer, language: str
) -> None:
    fields = synthesis(speak(gpt_sovits_server, {"language": language}))
    assert fields["is_english"] is False


def test_a_stream_is_pcm_unless_it_names_a_format(
    gpt_sovits_server: SupervisedServer,
) -> None:
    response = speak(gpt_sovits_server, {"stream": True})
    assert response.headers["Content-Type"] == "audio/pcm"
    assert response.headers["X-Sample-Rate"] == "32000"
    assert synthesis(response)["stream"] is True


@pytest.mark.parametrize(
    "reference",
    [
        {"ref_audio": REFERENCE_URL},
        {"ref_audio": "{media}/a reference.wav"},
        {"ref_audio": "file://localhost{media}/a%20reference.wav"},
        {"references": [{"audio_path": "{media}/a reference.wav"}]},
        {"references": [{"ref_audio": "file://{media}/a%20reference.wav"}]},
        {"references": [{"audio_path": "", "audio": REFERENCE_URL}]},
        {"references": [{"data": REFERENCE_BASE64, "media_type": "audio/x-wav"}]},
    ],
    ids=["data_url", "path", "file_url", "item_path", "item_file_url", "item_data_url", "item_base64"],
)  # fmt: skip
def test_every_reference_form_is_read(
    gpt_sovits_server: SupervisedServer,
    media_directory: Path,
    reference: dict[str, object],
) -> None:
    (media_directory / "a reference.wav").write_bytes(REFERENCE_WAV)
    named = json.loads(json.dumps(reference).replace("{media}", str(media_directory)))
    fields = synthesis(
        speak(gpt_sovits_server, {"ref_text": f" {REFERENCE_TEXT}\n"}, named)
    )
    assert fields["reference_bytes"] == len(REFERENCE_WAV)
    assert fields["reference_text"] == REFERENCE_TEXT


def test_a_references_items_own_text_wins(gpt_sovits_server: SupervisedServer) -> None:
    item = {"data": REFERENCE_BASE64, "text": REFERENCE_TEXT}
    fields = synthesis(
        speak(gpt_sovits_server, {"ref_text": "别的文字。"}, {"references": [item]})
    )
    assert fields["reference_text"] == REFERENCE_TEXT


OUTSIDE = "reference audio path is outside --allowed-local-media-path"


@pytest.mark.parametrize(
    ("name", "detail"),
    [
        ("missing.wav", "reference audio file not found"),
        ("", "reference audio file not found"),
        ("../outside.wav", OUTSIDE),
        ("link.wav", OUTSIDE),
    ],
)
def test_a_file_the_server_may_not_read_gets_400(
    gpt_sovits_server: SupervisedServer, media_directory: Path, name: str, detail: str
) -> None:
    outside = media_directory.parent / "outside.wav"
    outside.write_bytes(REFERENCE_WAV)
    link = media_directory / "link.wav"
    link.unlink(missing_ok=True)
    link.symlink_to(outside)
    response = speak(gpt_sovits_server, {"ref_audio": f"{media_directory}/{name}"})
    assert (response.status, response.json()) == (400, {"detail": detail})


def test_local_files_need_an_allowed_directory(
    gpt_sovits_v5_server: SupervisedServer,
) -> None:
    response = speak(gpt_sovits_v5_server, {"ref_audio": "/reference.wav"})
    assert response.status == 400
    assert "--allowed-local-media-path" in response.json()["detail"]


NO_AUDIO = "GPT-SoVITS needs a reference recording"
NO_TRANSCRIPT = "GPT-SoVITS needs the reference recording's transcript"
UNSUPPORTED = (
    "GPT-SoVITS on this server does not support these /v1/audio/speech fields: "
)
TOP_P = "top_p must be a number above 0 and at most 1"
SEED = f"seed must be an integer from 0 to {SEED_LIMIT - 1}"
MAX_NEW_TOKENS = f"max_new_tokens must be an integer from 1 to {MAX_SEMANTIC_TOKENS}"


@pytest.mark.parametrize(
    ("changes", "detail"),
    [
        ({"input": None}, "input must be a non-empty string"),
        ({"input": " 　\n"}, "input must be a non-empty string"),
        ({"input": "字" * (MAX_INPUT_CHARACTERS + 1)}, f"input must be at most {MAX_INPUT_CHARACTERS} characters"),
        ({"ref_audio": None}, NO_AUDIO),
        ({"ref_audio": ""}, NO_AUDIO),
        ({"ref_text": None}, NO_TRANSCRIPT),
        ({"ref_text": " \n"}, NO_TRANSCRIPT),
        ({"ref_audio": None, "ref_text": None, "references": [{"audio": REFERENCE_URL}]}, NO_TRANSCRIPT),
        ({"ref_audio": 5}, "ref_audio must be a string"),
        ({"ref_text": 5}, "ref_text must be a string"),
        ({"references": {}}, "references must be a list"),
        ({"references": [{"audio": REFERENCE_URL}]}, "give references or ref_audio, not both"),
        ({"ref_audio": None, "references": [{}, {}]}, "GPT-SoVITS accepts exactly one reference"),
        ({"ref_audio": None, "references": [5]}, "GPT-SoVITS references must be objects"),
        ({"ref_audio": None, "references": [{}]}, "references[0] has no audio"),
        ({"ref_audio": None, "references": [{"vq_codes": [1]}]}, "GPT-SoVITS does not take vq_codes"),
        ({"ref_audio": None, "references": [{"data": "aGk=", "media_type": "audio/mp3"}]}, "reference audio must be a WAV file"),
        ({"ref_audio": "https://example.com/a.wav"}, "reference audio URLs are not supported"),
        ({"ref_audio": "file://example.com/a.wav"}, "reference audio file URLs must be local"),
        ({"ref_audio": "data:audio/wav,abc"}, "reference audio data URL must include base64 media data"),
        ({"ref_audio": "data:audio/wav;base64,@@@"}, "reference audio is not valid base64"),
        ({"model": 5}, "model must be a string"),
        ({"voice": "nobody"}, "Unknown voice 'nobody'"),
        ({"speaker": None}, "voice must be a string"),
        ({"language": 5}, "language must be a string"),
        ({"language": "Japanese"}, "language must be one of: Auto, Chinese, English"),
        ({"response_format": "mp3"}, "response_format must be one of: pcm, wav"),
        ({"stream": None}, "stream must be a boolean"),
        ({"stream": True, "response_format": "wav"}, "stream=true requires response_format='pcm'"),
        ({"stream": True, "stream_format": "sse"}, "stream_format must be audio"),
        ({"speed": None}, "speed must be a number from 0.25 to 4"),
        ({"speed": 0}, "speed must be a number from 0.25 to 4"),
        ({"speed": 4.5}, "speed must be a number from 0.25 to 4"),
        ({"top_k": 0}, "top_k must be an integer"),
        ({"top_k": 2.0}, "top_k must be an integer"),
        ({"top_k": True}, "top_k must be an integer"),
        ({"top_p": 0}, TOP_P),
        ({"top_p": 1e-60}, TOP_P),
        ({"top_p": 1.01}, TOP_P),
        ({"temperature": -0.1}, "temperature must be a number of at least 0"),
        ({"temperature": 1e39}, "temperature must be a number of at least 0"),
        ({"repetition_penalty": 0}, "repetition_penalty must be a number above 0"),
        ({"seed": -1}, SEED),
        ({"seed": SEED_LIMIT}, SEED),
        ({"seed": "1"}, SEED),
        ({"max_new_tokens": 0}, MAX_NEW_TOKENS),
        ({"max_new_tokens": MAX_SEMANTIC_TOKENS + 1}, MAX_NEW_TOKENS),
        ({"sample_rate": 24000, "instructions": "Speak slowly."}, UNSUPPORTED + "instructions, sample_rate. "),
        ({"condition_values": {"speed": 1.0}}, UNSUPPORTED + "condition_values. "),
        ({"stage_params": []}, "stage_params must be an object"),
        ({"stage_params": {"vocoder": None}}, "stage_params.vocoder must be an object"),
        ({"stage_params": {"preprocessing": {"split_sentences": "no"}}}, "split_sentences must be a boolean"),
        ({"stage_params": {"vocoder": {"noise_scale": -0.5}}}, "noise_scale must be a number of at least 0"),
        ({"stage_params": {"vocoder": {"sample_steps": 8}}}, "GPT-SoVITS v2ProPlus does not take stage_params.vocoder.sample_steps"),
        ({"stage_params": {"vocoder": {"cfg_rate": 1}}}, "GPT-SoVITS v2ProPlus does not take stage_params.vocoder.cfg_rate"),
        ({"stage_params": {"vocoder": {"noise_scales": 1}}}, "GPT-SoVITS v2ProPlus does not take stage_params.vocoder.noise_scales"),
        ({"stage_params": {"tts_engine": {"top_k": 1}}}, "GPT-SoVITS v2ProPlus does not take stage_params.tts_engine.top_k"),
    ],
)  # fmt: skip
def test_an_invalid_request_gets_400(
    gpt_sovits_server: SupervisedServer, changes: dict[str, object], detail: str
) -> None:
    response = speak(gpt_sovits_server, changes)
    assert response.status == 400
    assert response.json()["detail"].startswith(detail)


@pytest.mark.parametrize(
    ("settings", "detail"),
    [
        ({"noise_scale": 0.5}, "GPT-SoVITS v5turbo does not take stage_params.vocoder.noise_scale"),
        ({"sample_steps": 0}, "sample_steps must be an integer from 1 to 128"),
        ({"sample_steps": 129}, "sample_steps must be an integer from 1 to 128"),
        ({"cfg_rate": -1}, "cfg_rate must be a number of at least 0"),
    ],
)  # fmt: skip
def test_an_invalid_v5_decode_setting_gets_400(
    gpt_sovits_v5_server: SupervisedServer, settings: dict[str, object], detail: str
) -> None:
    response = speak(gpt_sovits_v5_server, {"stage_params": {"vocoder": settings}})
    assert (response.status, response.json()) == (400, {"detail": detail})


def test_the_longest_input_is_counted_in_characters(
    gpt_sovits_server: SupervisedServer,
) -> None:
    text = "字" * MAX_INPUT_CHARACTERS
    assert synthesis(speak(gpt_sovits_server, {"input": text}))["text"] == text
