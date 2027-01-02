# SPDX-License-Identifier: Apache-2.0
"""Check checkpoint discovery and speech API lowering for IndexTTS-2."""

import base64
import io
import sys
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from pathlib import Path

import pytest
import torch

from sglang_omni.client import Client
from sglang_omni.comm.stage_io import payload_has_cuda_tensor
from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.models.indextts2 import stages
from sglang_omni.models.indextts2.config import IndexTTS2PipelineConfig
from sglang_omni.models.indextts2.reference import IndexSpeech, speech_inputs
from sglang_omni.models.indextts2.request import IndexTTS2SpeechRequestValidator
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.pipeline_state import load_state, store_state
from sglang_omni.serve.speech_errors import SpeechAPIError
from tests.unit_test.fixtures.accelerator import require_cuda

MODEL = "IndexTeam/IndexTTS-2"


def test_checkpoint_resolution(tmp_path: Path) -> None:
    (tmp_path / "qwen0.6bemo4-merge").mkdir()
    for filename in (
        "config.yaml",
        "gpt.pth",
        "s2mel.pth",
        "bpe.model",
        "qwen0.6bemo4-merge/config.json",
    ):
        (tmp_path / filename).touch()
    for model_path in (MODEL, str(tmp_path)):
        assert resolve_config_cls_for_model_path(model_path) is IndexTTS2PipelineConfig


@pytest.fixture
def validator() -> IndexTTS2SpeechRequestValidator:
    pipeline = IndexTTS2PipelineConfig(model_path=MODEL)
    return IndexTTS2SpeechRequestValidator(
        default_model=MODEL,
        required_speech_reference_count=pipeline.required_speech_reference_count,
        supported_speech_fields=pipeline.supported_speech_fields,
    )


def test_untranscribed_reference(validator: IndexTTS2SpeechRequestValidator) -> None:
    reference = io.BytesIO()
    with wave.open(reference, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x40" * 16000)
    request = validator.parse_request(
        {
            "input": "Hello!",
            "ref_audio": "data:audio/wav;base64,"
            + base64.b64encode(reference.getvalue()).decode(),
        }
    )
    lowered = Client.build_omni_request(validator.build_generate_request(request))
    payload = StagePayload(request_id="example", request=lowered, data={})
    text, waveform, sample_rate = speech_inputs(payload)
    assert text == "Hello!"
    assert sample_rate == 16000
    torch.testing.assert_close(waveform, torch.full((16000,), 0.5))


def test_reject_missing_reference(validator: IndexTTS2SpeechRequestValidator) -> None:
    with pytest.raises(SpeechAPIError, match="exactly one"):
        validator.parse_generation_request({"input": "Hello!"})


def test_shutdown_during_decoder_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INDEXTTS_PYTHON", sys.executable)
    monkeypatch.setattr(stages, "__file__", str(tmp_path / "stages.py"))
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import sys\n"
        "from multiprocessing.connection import Connection\n"
        "Connection(int(sys.argv[2])).send_bytes(b'ready')\n"
    )
    decoder = stages.IndexDecoder(str(tmp_path), torch.device("cuda:0"))
    decoder.process.wait(timeout=5)
    worker.write_text("import time\ntime.sleep(10)\n")
    restarting = threading.Event()
    poll = Connection.poll

    def wait_for_ready(channel: Connection, timeout: float) -> bool:
        restarting.set()
        return poll(channel, timeout)

    monkeypatch.setattr(Connection, "poll", wait_for_ready)
    payload = StagePayload(
        request_id="restart", request=OmniRequest(inputs={}), data={}
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(decoder, payload)
        try:
            assert restarting.wait(timeout=5)
        finally:
            decoder.close()
        with pytest.raises((EOFError, OSError)):
            pending.result(timeout=2)
    assert decoder.process.poll() is not None
    with pytest.raises(RuntimeError, match="stopped"):
        decoder(payload)


@pytest.mark.accelerator
def test_reference_features_do_not_require_shared_cuda_ordinals() -> None:
    require_cuda()
    semantic = torch.arange(8, dtype=torch.float32, device="cuda").view(1, 2, 4)
    emotion = semantic + 1
    payload = StagePayload(
        request_id="reference", request=OmniRequest(inputs={}), data={}
    )
    store_state(payload, IndexSpeech(semantic=semantic, emotion=emotion))
    assert not payload_has_cuda_tensor(payload)
    restored = load_state(payload, IndexSpeech)
    torch.testing.assert_close(restored.semantic, semantic.cpu())
    torch.testing.assert_close(restored.emotion, emotion.cpu())
