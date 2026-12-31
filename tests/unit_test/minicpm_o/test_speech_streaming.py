# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o streaming speech routing, code2wav fan-in, and reference validation."""

from __future__ import annotations

import asyncio
import base64
import io
import threading
import wave

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

import sglang_omni.models.minicpm_o.speech_validation as speech_validation
from sglang_omni.models.minicpm_o.config import MiniCPMOSpeechPipelineConfig
from sglang_omni.models.minicpm_o.payload_types import SpeechCommit
from sglang_omni.models.minicpm_o.routing import code2wav_reference_audio
from sglang_omni.models.minicpm_o.speech_validation import MiniCPMOSpeechValidator
from sglang_omni.pipeline.stage.input import AggregatedInput
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.speech_errors import SpeechAPIError
from sglang_omni.serve.speech_limits import MAX_REFERENCE_AUDIO_BYTES
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.speech_fakes import FixedSpeechClient


@pytest.mark.parametrize(
    "stream, modality, reference, destinations",
    [
        (True, "text", b"voice", ["thinker"]),
        (False, "audio", None, ["thinker"]),
        (True, "audio", None, ["thinker", "code2wav"]),
        (True, "audio", b"voice", ["thinker", "reference"]),
    ],
)
def test_only_streaming_speech_routes_to_code2wav_stream(
    stream: bool,
    modality: str,
    reference: bytes | None,
    destinations: list[str],
) -> None:
    """Streaming speech opens Talker->Code2Wav streaming and routes reference preparation in parallel."""
    config = MiniCPMOSpeechPipelineConfig(model_path="unused")
    stages = {stage.name: stage for stage in config.stages}
    request = OmniRequest(
        inputs="hello",
        params={"stream": stream, "ref_audio": reference},
        metadata={"output_modalities": [modality]},
    )
    payload = StagePayload("speech", request, {})
    route = import_string(stages["preprocessing"].route_fn)
    assert route("speech", payload) == destinations
    terminals = ["decode", "code2wav"] if modality == "audio" else ["decode"]
    assert import_string(config.terminal_stages_fn)(request) == terminals
    streaming_speech = stream and modality == "audio"
    talker_stage = stages["talker"]
    expected_talker_targets = ["code2wav"] if streaming_speech else []
    assert (
        import_string(talker_stage.stream_done_to_fn)("speech", payload)
        == expected_talker_targets
    )
    for target in expected_talker_targets:
        assert target in talker_stage.stream_to
        assert stages[target].can_accept_stream_before_payload


@pytest.mark.parametrize("source", ["preprocessing", "reference"])
def test_reference_and_commit_reach_code2wav_independently(source: str) -> None:
    config = MiniCPMOSpeechPipelineConfig(model_path="unused")
    stages = {stage.name: stage for stage in config.stages}
    stage = stages["code2wav"]
    fan_in = AggregatedInput(
        set(stage.wait_for),
        import_string(stage.merge_fn),
        expected_sources_fn=import_string(stage.wait_for_fn),
    )
    reference = b"voice" if source == "reference" else None
    request = OmniRequest(
        inputs="hello", params={"stream": True, "ref_audio": reference}
    )
    raw = StagePayload("speech", request, {"prompt": {"input_ids": [1, 2]}})
    target = "reference" if reference else "code2wav"
    project = import_string(stages["preprocessing"].project_payload[target])
    seed = project(raw)
    assert seed.data == {} and seed.request.params["ref_audio"] == reference
    features = {"prompt_mel": torch.ones(1)}
    if reference:
        seed.data["reference_features"] = features
    commit = SpeechCommit(
        codec_count=2,
        speech_input_tokens=3,
        finish_reason="stop",
        spec_tokens_details=None,
    )
    raw.data["engine_outputs"] = {"talker": commit}
    project = import_string(stages["talker"].project_payload["code2wav"])
    terminal = project(raw)
    branches = [(source, seed), ("talker", terminal)]
    if reference:
        branches.reverse()
    for sender, payload in branches:
        delivered = fan_in.receive("speech", sender, payload)
        assert delivered is not None and delivered.request_id == "speech"
        if sender == "talker":
            assert delivered.data == {"engine_outputs": {"talker": commit}}
        elif sender == "reference":
            assert delivered.data == {"reference_features": features}
        else:
            assert delivered.data == {}
    assert not fan_in.pending


def make_pcm_wav_bytes(num_samples: int, sample_rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * num_samples)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("sample_rate", "samples", "minimum"),
    [(16000, 1, 720), (16000, 300, 720), (16000, 719, 720), (24000, 1078, 1079)],
)
def test_short_speaker_reference_rejected_before_generation(
    sample_rate: int, samples: int, minimum: int
) -> None:
    """Short inputs failed during padding or produced a non-finite speaker embedding."""

    def reference(sample_count: int) -> str:
        wav = make_pcm_wav_bytes(sample_count, sample_rate)
        return "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")

    speech = FixedSpeechClient(np.zeros(480, dtype=np.float32))
    client = TestClient(
        create_app(
            speech,
            model_name="minicpm-o",
            speech_request_validator_cls=MiniCPMOSpeechValidator,
        )
    )
    short = reference(samples)
    response = client.post(
        "/v1/audio/speech",
        json={"input": "hello", "ref_audio": short, "stream": True},
    )
    assert response.status_code == 400
    assert not speech.requests
    assert response.json()["error"]["param"] == "ref_audio"
    with client.websocket_connect("/v1/audio/speech/stream") as websocket:
        websocket.send_json(
            {
                "type": "session.config",
                "stage_params": {"code2wav": {"prompt_wav": short}},
            }
        )
        reply = websocket.receive_json()
        assert reply["type"] == "error" and reply["code"] == 400
        assert "speaker reference" in reply["message"]
    MiniCPMOSpeechValidator(default_model="minicpm-o").prepare_generation_request(
        CreateSpeechRequest(input="hello", ref_audio=reference(minimum))
    )


def test_large_stage_override_and_chat_reference_allowed_while_top_level_ref_audio_keeps_base_limit() -> (
    None
):
    """Only top-level ref_audio applies MAX_REFERENCE_AUDIO_BYTES to these fields."""
    large_wav = make_pcm_wav_bytes(MAX_REFERENCE_AUDIO_BYTES // 2 + 1024)
    assert len(large_wav) > MAX_REFERENCE_AUDIO_BYTES
    large_uri = "data:audio/wav;base64," + base64.b64encode(large_wav).decode("ascii")

    chat_payload = StagePayload(
        request_id="large-chat-ref",
        request=OmniRequest(
            inputs="hello",
            params={"stream": False},
            metadata={"audio_config": {"ref_audio": large_wav}},
        ),
        data={},
    )
    assert code2wav_reference_audio(chat_payload) == large_wav

    validator = MiniCPMOSpeechValidator(default_model="minicpm-o")
    for stream in (False, True):
        for field in ("ref_audio", "prompt_wav"):
            prepared = validator.prepare_generation_request(
                CreateSpeechRequest(
                    input="hello",
                    stream=stream,
                    stage_params={"code2wav": {field: large_uri}},
                )
            )
            assert prepared.request.stage_params == {"code2wav": {field: large_uri}}

    with pytest.raises(SpeechAPIError) as top_level_exc:
        validator.prepare_generation_request(
            CreateSpeechRequest(input="hello", ref_audio=large_uri)
        )
    assert top_level_exc.value.status_code == 400
    assert top_level_exc.value.param == "ref_audio"


def test_minicpmo_batch_reference_validation_runs_off_event_loop_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch reference decoding runs off the event loop and shares one decode per identical effective reference."""
    valid_wav = make_pcm_wav_bytes(1200)
    valid_uri = "data:audio/wav;base64," + base64.b64encode(valid_wav).decode("ascii")
    bad_uri = "data:audio/wav;base64," + base64.b64encode(b"not-audio").decode("ascii")
    real_loader = speech_validation.load_with_torchaudio
    call_threads: list[int] = []

    def spy_loader(
        source: bytes | str, *, source_name: str
    ) -> tuple[torch.Tensor, int]:
        call_threads.append(threading.get_ident())
        return real_loader(source, source_name=source_name)

    monkeypatch.setattr(speech_validation, "load_with_torchaudio", spy_loader)
    validator = MiniCPMOSpeechValidator(default_model="minicpm-o")

    async def run_batch_prep() -> None:
        loop_thread = threading.get_ident()
        reference_tasks: dict[object, asyncio.Task[object]] = {}
        reference_task_lock = asyncio.Lock()

        # Three items sharing one top-level ref_audio decode once off the event loop.
        await asyncio.gather(
            *(
                validator.prepare_batch_item_request(
                    CreateSpeechRequest(input=f"top-{idx}", ref_audio=valid_uri),
                    reference_tasks=reference_tasks,
                    reference_task_lock=reference_task_lock,
                )
                for idx in range(3)
            )
        )
        assert len(call_threads) == 1
        assert call_threads[0] != loop_thread

        # Three items sharing one stage_params.code2wav.ref_audio also decode once off-thread.
        await asyncio.gather(
            *(
                validator.prepare_batch_item_request(
                    CreateSpeechRequest(
                        input=f"stage-{idx}",
                        stage_params={"code2wav": {"ref_audio": valid_uri}},
                    ),
                    reference_tasks=reference_tasks,
                    reference_task_lock=reference_task_lock,
                )
                for idx in range(3)
            )
        )
        assert len(call_threads) == 2
        assert call_threads[1] != loop_thread

        # Distinct stage overrides validate independently instead of colliding on the empty base key.
        with pytest.raises(SpeechAPIError) as bad_exc:
            await validator.prepare_batch_item_request(
                CreateSpeechRequest(
                    input="stage-bad",
                    stage_params={"code2wav": {"ref_audio": bad_uri}},
                ),
                reference_tasks=reference_tasks,
                reference_task_lock=reference_task_lock,
            )
        assert bad_exc.value.status_code == 400
        assert bad_exc.value.param == "stage_params"
        assert len(call_threads) == 3
        assert call_threads[2] != loop_thread

        # Malformed list [["data", b64]] must never collide with valid dict {"data": b64} in either order.
        valid_b64 = base64.b64encode(valid_wav).decode("ascii")
        for bad_first in (True, False):
            pair_tasks: dict[object, asyncio.Task[object]] = {}
            pair_lock = asyncio.Lock()
            bad_req = CreateSpeechRequest(
                input="list-ref",
                stage_params={"code2wav": {"ref_audio": [["data", valid_b64]]}},
            )
            good_req = CreateSpeechRequest(
                input="dict-ref",
                stage_params={"code2wav": {"ref_audio": {"data": valid_b64}}},
            )
            if bad_first:
                with pytest.raises(SpeechAPIError) as list_exc:
                    await validator.prepare_batch_item_request(
                        bad_req,
                        reference_tasks=pair_tasks,
                        reference_task_lock=pair_lock,
                    )
                assert list_exc.value.status_code == 400
                prepared_good = await validator.prepare_batch_item_request(
                    good_req, reference_tasks=pair_tasks, reference_task_lock=pair_lock
                )
                assert prepared_good.request.input == "dict-ref"
            else:
                prepared_good = await validator.prepare_batch_item_request(
                    good_req, reference_tasks=pair_tasks, reference_task_lock=pair_lock
                )
                assert prepared_good.request.input == "dict-ref"
                with pytest.raises(SpeechAPIError) as list_exc:
                    await validator.prepare_batch_item_request(
                        bad_req,
                        reference_tasks=pair_tasks,
                        reference_task_lock=pair_lock,
                    )
                assert list_exc.value.status_code == 400

    asyncio.run(run_batch_prep())


def test_code2wav_factory_args_rejects_invalid_stream_batch_and_negative_graphs() -> (
    None
):
    """Typed Code2Wav config rejects non-positive stream batch size and negative chunk graph count before weight load."""
    from pydantic import ValidationError

    from sglang_omni.models.minicpm_o.config import MiniCPMOCode2WavFactoryArgs

    with pytest.raises(ValidationError):
        MiniCPMOCode2WavFactoryArgs(max_stream_batch_size=0)
    with pytest.raises(ValidationError):
        MiniCPMOCode2WavFactoryArgs(stream_chunk_graph_max_streams=-1)
    with pytest.raises(ValidationError):
        MiniCPMOCode2WavFactoryArgs(stream_base_cache_capacity=-1)
    from sglang_omni.config.runtime import resolve_stage_typed_kwargs

    with pytest.raises(ValidationError):
        MiniCPMOCode2WavFactoryArgs(stream_forward_cache_budget_bytes=-1)
    disabled = MiniCPMOCode2WavFactoryArgs(
        stream_chunk_graph_max_streams=0,
        stream_base_cache_capacity=0,
        stream_forward_cache_budget_bytes=0,
    )
    config = MiniCPMOSpeechPipelineConfig(model_path="unused")
    code2wav_stage_cfg = next(s for s in config.stages if s.name == "code2wav")
    code2wav_stage_cfg.factory = disabled
    exported = resolve_stage_typed_kwargs(code2wav_stage_cfg)
    assert exported["stream_chunk_graph_max_streams"] == 0
    assert exported["stream_base_cache_capacity"] == 0
    assert exported["stream_forward_cache_budget_bytes"] == 0
