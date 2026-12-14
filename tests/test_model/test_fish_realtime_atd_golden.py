# SPDX-License-Identifier: Apache-2.0
"""Opt-in GPU replay against the reference labels in a trusted local Fish ATD checkpoint."""

import json
import os
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang_omni.models.fish_realtime.atd import create_scheduler
from sglang_omni.proto import OmniRequest
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import PCM16, control_type
from sglang_omni.scheduling.session import SessionContext


@pytest.mark.accelerator
@pytest.mark.skipif(
    os.environ.get("FISH_ATD_TRUST_CHECKPOINT_CODE") != "1"
    or not os.environ.get("FISH_ATD_CHECKPOINT_DIR"),
    reason="requires an explicitly trusted local Fish ATD checkpoint and a CUDA GPU",
)
def test_real_atd_reference_events():
    path = Path(os.environ["FISH_ATD_CHECKPOINT_DIR"]).resolve(strict=True)
    reference = [
        json.loads(line)
        for line in (path / "examples/reference_chunks_preroll4.jsonl")
        .read_text()
        .splitlines()
    ]
    with wave.open(str(path / "examples/sample_speech.wav"), "rb") as source:
        assert (
            source.getframerate(),
            source.getnchannels(),
            source.getsampwidth(),
        ) == (16000, 1, 2)
        pcm = source.readframes(source.getnframes())
    assert reference and all(row["state"] == "<|asst_idle|>" for row in reference)
    detector = create_scheduler(
        checkpoint_dir=str(path), trust_checkpoint_code=True
    ).session_hooks
    identity = SessionIdentity("golden", 0)
    outputs = []
    context = SessionContext(
        session_identity=identity, cancelled=threading.Event(), emit=outputs.append
    )
    detector.open(identity, OmniRequest(inputs=None))
    try:
        for sequence, offset in enumerate(range(0, len(pcm), 1280)):
            part = pcm[offset : offset + 1280]
            detector.append(
                TimedChunk(
                    "audio",
                    offset / 32,
                    len(part) / 32,
                    sequence,
                    part,
                    format=PCM16,
                    eos=offset + len(part) == len(pcm),
                ),
                SimpleNamespace(),
                context,
            )
        decisions = [
            chunk.payload for chunk in outputs if control_type(chunk) == "fish.atd"
        ]
        assert [event["token"] for event in decisions] == [
            row["decoded"] for row in reference
        ]
        assert [event["t_ms"] for event in decisions] == pytest.approx(
            [row["t_end_s"] * 1000 for row in reference]
        )
        assert (
            b"".join(chunk.payload for chunk in outputs if chunk.format == PCM16) == pcm
        )
    finally:
        detector.close(identity)
