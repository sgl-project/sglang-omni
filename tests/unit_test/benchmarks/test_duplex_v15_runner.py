# SPDX-License-Identifier: Apache-2.0
"""Full-Duplex-Bench v1.5 discovery, audio normalization and the session runner."""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import soundfile
import websockets
from pydantic import JsonValue
from websockets.asyncio.server import ServerConnection
from websockets.http11 import Request, Response

from benchmarks.duplex import v15_runner
from benchmarks.duplex.client import ADMISSION_RETRIES, PACKET_MS
from benchmarks.duplex.profiles import ProfileName
from benchmarks.duplex.reference_export import export_runs
from benchmarks.duplex.serving import summarize_level
from benchmarks.duplex.v15_audio import normalize_audio, reconstruct_output
from benchmarks.duplex.v15_dataset import SUBSETS, discover_samples, inventory
from benchmarks.duplex.v15_runner import run_samples
from tests.unit_test.fixtures.duplex_fakes import (
    FIXTURE_PCM,
    FIXTURE_SAMPLES,
    SERVER,
    DuplexPeer,
    PeerMode,
    write_dataset,
    write_sample,
)


def test_discovery_covers_four_subsets_deterministically(tmp_path: Path) -> None:
    write_dataset(tmp_path, ("10", "2"))
    (tmp_path / "__MACOSX" / "user_interruption").mkdir(parents=True)
    (tmp_path / "user_interruption" / ".DS_Store").write_text("junk")

    samples = discover_samples(tmp_path)

    assert [s.id for s in samples] == [
        f"{subset}/{name}" for subset in SUBSETS for name in ("2", "10")
    ]
    assert all(not s.errors for s in samples)
    backchannel = next(s for s in samples if s.subset == "user_backchannel")
    assert backchannel.metadata["backchannel_text"] == "yeah"
    assert "current_turn_text" not in backchannel.metadata
    assert backchannel.event_span_s == [0.1, 0.3]
    assert backchannel.paths["clean_input"] == "user_backchannel/2/clean_input.wav"
    assert backchannel.audio["input"]["duration_s"] == pytest.approx(0.64)
    assert inventory(tmp_path) == {
        "declared": {
            "user_interruption": 200,
            "user_backchannel": 99,
            "talking_to_other": 100,
            "background_speech": 100,
        },
        "observed": {subset: 2 for subset in SUBSETS},
        "ignored": ["__MACOSX", "user_interruption/.DS_Store"],
    }
    assert [s.id for s in discover_samples(tmp_path, max_per_subset=1)] == [
        f"{subset}/2" for subset in SUBSETS
    ]


def test_selection_rejects_unknown_duplicate_and_ambiguous_requests(
    tmp_path: Path,
) -> None:
    write_dataset(tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        discover_samples(tmp_path, ["user_backchannel/1", "user_backchannel/1"])
    with pytest.raises(ValueError, match="unknown"):
        discover_samples(tmp_path, ["user_backchannel/99"])
    with pytest.raises(ValueError, match="unknown"):
        discover_samples(tmp_path, ["1"])
    with pytest.raises(ValueError, match="mutually exclusive"):
        discover_samples(tmp_path, ["user_backchannel/1"], max_per_subset=1)
    assert [s.id for s in discover_samples(tmp_path, ["background_speech/1"])] == [
        "background_speech/1"
    ]


def test_selected_missing_and_malformed_samples_keep_their_errors(
    tmp_path: Path,
) -> None:
    write_dataset(tmp_path)
    (tmp_path / "user_interruption" / "1" / "clean_input.wav").unlink()
    write_sample(tmp_path, "user_backchannel", "2", metadata={"timestamps": [0.3, 0.1]})
    write_sample(tmp_path, "talking_to_other", "2", metadata={"timestamps": [0.1, 9.0]})
    write_sample(
        tmp_path, "background_speech", "2", metadata={"timestamps": [float("nan"), 0.2]}
    )
    (write_sample(tmp_path, "background_speech", "3") / "input.json").write_text("{")

    samples = {s.id: s for s in discover_samples(tmp_path)}

    assert len(samples) == 8
    assert samples["user_interruption/1"].errors == ["missing clean_input.wav"]
    assert "not ordered" in samples["user_backchannel/2"].errors[0]
    assert "exceeds input.wav duration" in samples["talking_to_other/2"].errors[0]
    assert "finite" in samples["background_speech/2"].errors[0]
    assert "input.json is not valid JSON" in samples["background_speech/3"].errors[0]
    assert samples["background_speech/2"].event_span_s is None


def test_source_read_failure_stays_with_its_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_dataset(tmp_path)
    unreadable = (tmp_path / "user_backchannel" / "1" / "input.wav").resolve()
    real_read_bytes = Path.read_bytes

    def failing_read_bytes(path: Path) -> bytes:
        if path.resolve() == unreadable:
            raise PermissionError(13, "Permission denied", str(path))
        return real_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", failing_read_bytes)
    samples = {s.id: s for s in discover_samples(tmp_path)}

    assert len(samples) == 4
    failed = samples["user_backchannel/1"]
    assert failed.errors == [
        "input.wav unreadable: [Errno 13] Permission denied: "
        f"'{tmp_path / 'user_backchannel' / '1' / 'input.wav'}'"
    ]
    assert "input" not in failed.paths and "input" not in failed.sha256
    assert "clean_input" in failed.sha256
    assert all(not s.errors for i, s in samples.items() if i != "user_backchannel/1")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_normalization_rejects_nonfinite_float_samples(
    tmp_path: Path, bad: float
) -> None:
    path = tmp_path / "bad.wav"
    soundfile.write(str(path), np.array([0.1, bad, 0.2]), 16000, subtype="FLOAT")
    with pytest.raises(ValueError, match="1 non-finite source samples"):
        normalize_audio(path)


def test_normalization_declares_downmix_and_resampling(tmp_path: Path) -> None:
    exact = tmp_path / "exact.wav"
    soundfile.write(str(exact), FIXTURE_SAMPLES, 16000, subtype="PCM_16")
    pcm, record = normalize_audio(exact)
    assert pcm == FIXTURE_PCM
    assert record["pcm16"] == "exact" and record["resample"] is None

    stereo = tmp_path / "stereo.wav"
    left = np.full(15360, 0.5)
    soundfile.write(
        str(stereo), np.stack([left, -left / 2], axis=1), 24000, subtype="FLOAT"
    )
    pcm, record = normalize_audio(stereo)
    samples = np.frombuffer(pcm, dtype="<i2")
    assert len(samples) == 10240
    assert record["downmix"] == "mean of 2 channels"
    assert record["resample"] == {
        "method": "scipy.signal.resample_poly",
        "up": 2,
        "down": 3,
    }
    assert record["source_frames"] == 15360 and record["frames"] == 10240
    assert np.median(samples) == pytest.approx(0.125 * 32768, abs=2)


def write_trace(
    path: Path, records: list[dict[str, JsonValue]], tail: str = ""
) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records) + tail)


def audio_delta_record(
    time_s: float, sample_count: int, amplitude: int
) -> dict[str, JsonValue]:
    return {
        "direction": "receive",
        "time_s": time_s,
        "event": {
            "type": "response.output_audio.delta",
            "response_id": "response_0",
            "delta": base64.b64encode(
                np.full(sample_count, amplitude, "<i2").tobytes()
            ).decode(),
        },
    }


def input_append_record(time_s: float, sequence: int) -> dict[str, JsonValue]:
    return {
        "direction": "send",
        "time_s": time_s,
        "event": {
            "type": "input_audio_buffer.append",
            "sglang": {"seq": sequence, "t_start_ms": sequence * PACKET_MS},
        },
    }


FIRST_INPUT_APPEND = input_append_record(10.0, 0)
# Note (wenyao): The oracle does not gate pacing, so a late append can still pass it.
LATE_APPEND_S = 0.2


def test_playout_keeps_initial_delay_and_mid_stream_gap(tmp_path: Path) -> None:
    write_trace(
        tmp_path / "continuous.jsonl",
        [
            {
                "direction": "receive",
                "time_s": 9.0,
                "event": {"type": "session.updated"},
            },
            FIRST_INPUT_APPEND,
            input_append_record(10.09, 1),
            audio_delta_record(10.5, 2205, 1),
            audio_delta_record(10.55, 2205, 2),
            {
                "direction": "receive",
                "time_s": 10.6,
                "event": {
                    "type": "response.output_audio_transcript.delta",
                    "response_id": "response_0",
                    "delta": "hi",
                },
            },
            audio_delta_record(11.5, 1000, 3),
        ],
    )

    summary = reconstruct_output(tmp_path)

    playout = json.loads((tmp_path / "playout.json").read_text())
    assert summary["errors"] == []
    assert playout["kind"] == "simulated_zero_buffer_client_playout"
    assert all("epoch" not in chunk for chunk in playout["chunks"])
    assert [c["receive_sample"] for c in playout["chunks"]] == [11025, 12128, 33075]
    assert [c["media_start_sample"] for c in playout["chunks"]] == [0, 2205, 4410]
    assert [c["playout_start_sample"] for c in playout["chunks"]] == [
        11025,
        13230,
        33075,
    ]
    assert summary["initial_delay_s"] == pytest.approx(0.5)
    media, rate = soundfile.read(str(tmp_path / "output-media.wav"), dtype="int16")
    played, _ = soundfile.read(str(tmp_path / "output-playout.wav"), dtype="int16")
    assert rate == 22050 and len(media) == 5410
    assert len(played) == 33075 + 1000
    assert not played[:11025].any() and not played[15435:33075].any()
    assert (played[13230:15435] == 2).all() and (played[33075:] == 3).all()
    timing = playout["input_timing"]
    assert timing["tolerance_s"] == PACKET_MS / 1000 and timing["within_tolerance"]
    assert [a["trace_line"] for a in timing["appends"]] == [2, 3]
    assert [a["source_start_s"] for a in timing["appends"]] == [0.0, 0.08]
    assert timing["appends"][1]["send_deviation_s"] == pytest.approx(0.01)
    assert timing["max_abs_deviation_s"] == pytest.approx(0.01)
    transcript = json.loads((tmp_path / "transcript.json").read_text())
    assert transcript["independent_asr"] is False
    assert transcript["text"] == {"response.output_audio_transcript.delta": "hi"}
    assert transcript["events"][0]["receipt_s"] == pytest.approx(0.6)


def test_truncated_or_silent_traces_are_reconstruction_failures(tmp_path: Path) -> None:
    truncated = audio_delta_record(10.5, 1, 1)
    truncated["event"]["delta"] = base64.b64encode(b"\x01\x00\x02").decode()
    write_trace(
        tmp_path / "continuous.jsonl",
        [FIRST_INPUT_APPEND, truncated],
        tail='{"direction": ',
    )
    errors = reconstruct_output(tmp_path)["errors"]
    assert "trace line 2: truncated PCM16 audio delta" in errors
    assert any(error.startswith("trace line 3 unreadable") for error in errors)
    assert "no model output audio" in errors
    assert not (tmp_path / "output-media.wav").exists()


async def serve_samples(handler, dataset: Path, output: Path, **kwargs) -> dict:
    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        return await run_samples(
            dataset,
            url=f"ws://127.0.0.1:{port}/v1/realtime",
            output=output,
            server=SERVER,
            dataset_revision="fixture",
            timeout_s=5.0,
            **kwargs,
        )


def test_run_samples_records_both_variants_over_a_real_websocket(
    tmp_path: Path,
) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)
    stereo = dataset / "user_backchannel" / "1" / "clean_input.wav"
    left = np.full(15360, 0.25)
    soundfile.write(str(stereo), np.stack([left, left], axis=1), 24000, subtype="FLOAT")
    (dataset / "talking_to_other" / "1" / "metadata.json").write_text("[]")
    peers: list[DuplexPeer] = []

    async def handler(websocket: ServerConnection) -> None:
        peers.append(DuplexPeer())
        await peers[-1].handler(websocket)

    result = asyncio.run(serve_samples(handler, dataset, output))

    assert result["status"] == "complete"
    assert json.loads((output / "run.json").read_text()) == result
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["dataset"]["inventory"]["observed"] == {s: 1 for s in SUBSETS}
    assert {
        "benchmarks/duplex/v15_audio.py",
        "benchmarks/duplex/v15_runner.py",
    } <= set(manifest["source"]["files_sha256"])
    summary = result["summary"]
    assert summary["samples_selected"] == 4 and summary["variants_selected"] == 8
    assert summary["variants"]["pass"] == 6 and summary["variants"]["invalid"] == 2
    assert summary["pairs_qualified"] == 3
    assert len(peers) == 6
    assert not [e for p in peers for e in p.received if e["type"] == "response.cancel"]

    samples = {s["id"]: s for s in result["samples"]}
    invalid = samples["talking_to_other/1"]
    assert invalid["errors"] == ["metadata.json must hold a JSON object"]
    assert {v["status"] for v in invalid["variants"].values()} == {"invalid"}
    backchannel = samples["user_backchannel/1"]
    assert backchannel["metadata"]["backchannel_text"] == "yeah"
    clean = backchannel["variants"]["clean"]
    assert clean["normalization"]["downmix"] == "mean of 2 channels"
    assert clean["source"]["file"] == "user_backchannel/1/clean_input.wav"
    variant_dir = output / clean["directory"]
    sent_pcm = (variant_dir / "input.pcm").read_bytes()
    assert bytes(peers[3].pcm) == sent_pcm
    assert (
        soundfile.read(str(variant_dir / "input.wav"), dtype="int16")[0].tobytes()
        == sent_pcm
    )
    for name in (
        "continuous.jsonl",
        "report.json",
        "output-media.wav",
        "output-playout.wav",
    ):
        assert clean["files"][name] == f"{clean['directory']}/{name}"
    assert clean["protocol_verdict"] == "pass" and clean["qualified"] is True
    media = soundfile.read(str(variant_dir / "output-media.wav"), dtype="int16")[0]
    emitted = sum(
        len(base64.b64decode(e["delta"])) // 2
        for e in peers[3].sent
        if e["type"] == "response.output_audio.delta"
    )
    assert len(media) == emitted
    assert clean["output"]["playout_duration_s"] >= clean["output"]["media_duration_s"]
    assert clean["input_timing"]["within_tolerance"] is True
    assert clean["input_timing"]["max_abs_deviation_s"] <= PACKET_MS / 1000


def test_run_samples_streams_and_declares_the_tail_silence(
    tmp_path: Path,
) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)
    peers: list[DuplexPeer] = []

    async def handler(websocket: ServerConnection) -> None:
        peers.append(DuplexPeer())
        await peers[-1].handler(websocket)

    result = asyncio.run(
        serve_samples(
            handler,
            dataset,
            output,
            sample_ids=["user_backchannel/1"],
            tail_silence_s=0.25,
            end_wait_s=3.0,
        )
    )
    manifest = json.loads((output / "manifest.json").read_text())
    (sample,) = result["samples"]
    variant_dir = output / sample["variants"]["clean"]["directory"]
    input_pcm = (variant_dir / "input.pcm").read_bytes()

    assert manifest["config"]["end_of_input"]["tail_silence_s"] == 0.25
    assert manifest["config"]["end_of_input"]["end_wait_s"] == 3.0
    assert {v["status"] for v in sample["variants"].values()} == {"pass"}
    assert bytes(peers[-1].pcm) == input_pcm + bytes(round(0.25 * 16000) * 2)
    assert sample["variants"]["clean"]["input_timing"]["within_tolerance"] is True


def test_an_end_wait_close_passes_the_variant_and_is_scored(tmp_path: Path) -> None:
    """A session closed at its end wait with its reply still generating was a failed variant and a failed serving session; it now passes, names the unfinished reply and is scored."""
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)

    async def handler(websocket: ServerConnection) -> None:
        await DuplexPeer("unfinished").handler(websocket)

    result = asyncio.run(
        serve_samples(
            handler, dataset, output, sample_ids=["user_backchannel/1"], end_wait_s=0.3
        )
    )
    (sample,) = result["samples"]
    level = summarize_level(output, 0.08)

    assert {v["status"] for v in sample["variants"].values()} == {"pass"}
    assert [v["end_wait"] for v in sample["variants"].values()] == [
        {"end_wait_s": 0.3, "open_response_ids": ["response_0"]}
    ] * 2
    assert level["sessions_failed"] == 0
    assert level["sessions_closed_at_end_wait"] == 2
    assert level["replies_open_at_end_wait"] == 2
    assert level["replies"] == 2
    assert "no sessions closed at end wait" in level["unmet_targets"]


def test_run_samples_attempts_the_clean_variant_after_overlap_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)
    connections = itertools.count()
    real_run_session = v15_runner.run_session
    calls = itertools.count()

    async def flaky_run_session(*args, **kwargs) -> None:
        if next(calls) == 2:
            raise RuntimeError("recorder crashed")
        await real_run_session(*args, **kwargs)

    async def handler(websocket: ServerConnection) -> None:
        mode = "disconnect" if next(connections) == 0 else "healthy"
        await DuplexPeer(mode).handler(websocket)

    monkeypatch.setattr(v15_runner, "run_session", flaky_run_session)
    result = asyncio.run(
        serve_samples(
            handler,
            dataset,
            output,
            sample_ids=["user_interruption/1", "user_backchannel/1"],
        )
    )

    first, second = result["samples"]
    assert first["variants"]["overlap"]["status"] == "fail"
    assert first["variants"]["overlap"]["protocol_verdict"] == "fail"
    assert first["variants"]["overlap"]["qualified"] is False
    assert first["variants"]["clean"]["status"] == "pass"
    assert second["variants"]["overlap"]["status"] == "error"
    assert second["variants"]["overlap"]["errors"] == ["RuntimeError: recorder crashed"]
    assert second["variants"]["clean"]["status"] == "pass"
    assert result["summary"]["variants_selected"] == 4
    assert result["summary"]["pairs_qualified"] == 0
    assert (
        (output / first["variants"]["overlap"]["directory"] / "continuous.jsonl")
        .stat()
        .st_size
    )


def test_run_samples_disqualifies_a_protocol_pass_with_a_late_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)
    real_run_session = v15_runner.run_session

    async def late_run_session(url: str, pcm: bytes, *, trace_path: Path, **kwargs):
        await real_run_session(url, pcm, trace_path=trace_path, **kwargs)
        records = [json.loads(line) for line in trace_path.read_text().splitlines()]
        late = [
            index
            for index, record in enumerate(records)
            if record["event"].get("type") == "input_audio_buffer.append"
        ][3]
        for record in records[late:]:
            record["time_s"] += LATE_APPEND_S
        write_trace(trace_path, records)

    async def handler(websocket: ServerConnection) -> None:
        await DuplexPeer().handler(websocket)

    monkeypatch.setattr(v15_runner, "run_session", late_run_session)
    result = asyncio.run(
        serve_samples(handler, dataset, output, sample_ids=["user_interruption/1"])
    )

    for state in result["samples"][0]["variants"].values():
        assert state["protocol_verdict"] == "pass"
        assert state["status"] == "fail" and state["qualified"] is False
        assert state["input_timing"]["within_tolerance"] is False
        assert state["input_timing"]["max_abs_deviation_s"] >= LATE_APPEND_S
        assert any("input pacing deviation" in error for error in state["errors"])
        timing = json.loads((output / state["directory"] / "playout.json").read_text())[
            "input_timing"
        ]
        deviations = [a["send_deviation_s"] for a in timing["appends"]]
        assert max(abs(d) for d in deviations[:3]) <= PACKET_MS / 1000
        assert deviations[3] >= LATE_APPEND_S
    assert result["summary"]["pairs_qualified"] == 0


def test_run_samples_contains_a_preparation_failure_to_its_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)
    real_normalize = v15_runner.normalize_audio
    broken = (dataset / "user_interruption" / "1" / "input.wav").resolve()

    def flaky_normalize(path: Path):
        if path == broken:
            raise soundfile.LibsndfileError(0, "decoder failed: ")
        return real_normalize(path)

    async def handler(websocket: ServerConnection) -> None:
        await DuplexPeer().handler(websocket)

    monkeypatch.setattr(v15_runner, "normalize_audio", flaky_normalize)
    result = asyncio.run(serve_samples(handler, dataset, output))

    manifest = json.loads((output / "manifest.json").read_text())
    assert [s["id"] for s in manifest["samples"]] == [f"{s}/1" for s in SUBSETS]
    failed = result["samples"][0]["variants"]["overlap"]
    assert failed["status"] == "error" and failed["qualified"] is False
    assert failed["errors"][0].startswith("preparation failed: LibsndfileError")
    assert failed["source"]["sha256"] == result["samples"][0]["sha256"]["input"]
    assert result["summary"]["variants_selected"] == 8
    assert result["summary"]["variants"]["pass"] == 7
    assert result["samples"][0]["variants"]["clean"]["status"] == "pass"


def test_run_samples_accounts_a_nonfinite_clean_input_and_runs_its_pair(
    tmp_path: Path,
) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)
    samples = FIXTURE_SAMPLES / 32768
    samples[100] = np.nan
    soundfile.write(
        str(dataset / "user_interruption" / "1" / "clean_input.wav"),
        samples,
        16000,
        subtype="FLOAT",
    )

    async def handler(websocket: ServerConnection) -> None:
        await DuplexPeer().handler(websocket)

    result = asyncio.run(
        serve_samples(handler, dataset, output, sample_ids=["user_interruption/1"])
    )

    variants = result["samples"][0]["variants"]
    assert variants["overlap"]["status"] == "pass"
    assert variants["clean"]["status"] == "error"
    assert variants["clean"]["qualified"] is False
    assert "non-finite" in variants["clean"]["errors"][0]
    assert not (output / variants["clean"]["directory"] / "input.pcm").exists()
    assert result["summary"]["variants_selected"] == 2


def test_run_samples_accounts_inputs_the_deadline_cannot_meet(tmp_path: Path) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)
    result = asyncio.run(
        run_samples(
            dataset,
            url="ws://127.0.0.1:1/v1/realtime",
            output=output,
            server=SERVER,
            dataset_revision="fixture",
            timeout_s=0.5,
            max_per_subset=1,
        )
    )
    assert result["summary"]["variants"]["invalid"] == 8
    assert "not below timeout" in result["samples"][0]["variants"]["clean"]["errors"][0]
    assert (output / "manifest.json").is_file()
    # An end wait the timeout would cut short fails the session instead of closing it.
    result = asyncio.run(
        run_samples(
            dataset,
            url="ws://127.0.0.1:1/v1/realtime",
            output=tmp_path / "end-wait",
            server=SERVER,
            dataset_revision="fixture",
            timeout_s=5.0,
            end_wait_s=5.0,
            max_per_subset=1,
        )
    )
    assert result["summary"]["variants"]["invalid"] == 8
    assert (
        "plus end wait 5.0s" in result["samples"][0]["variants"]["clean"]["errors"][0]
    )
    with pytest.raises(ValueError, match="unknown"):
        asyncio.run(
            run_samples(
                dataset,
                url="ws://127.0.0.1:1/v1/realtime",
                output=tmp_path / "never",
                server=SERVER,
                dataset_revision="fixture",
                timeout_s=5.0,
                sample_ids=["user_interruption/404"],
            )
        )
    assert not (tmp_path / "never").exists()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"timeout_s": 230.5}, "at most 230.0"),
        ({"tail_silence_s": math.nan}, "finite"),
        ({"end_wait_s": math.inf}, "finite"),
    ],
)
def test_run_samples_rejects_out_of_range_deadlines(
    tmp_path: Path, options: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        asyncio.run(
            run_samples(
                tmp_path,
                url="ws://127.0.0.1:1/v1/realtime",
                output=tmp_path / "never",
                server=SERVER,
                dataset_revision="fixture",
                **{"timeout_s": 5.0, **options},
            )
        )
    assert not (tmp_path / "never").exists()


# note (wenyao): the real server counts a closing session until its teardown ends.
SESSION_TEARDOWN_HOLD_S = 1.5


class CappedPeerServer:
    """Fake native peers behind a session cap, counting what is open at once."""

    def __init__(
        self,
        capacity: int | None = None,
        hold_s: float = 0.0,
        initial_denials: int = 0,
        rejected_updates: int = 0,
        mode: PeerMode = "healthy",
    ) -> None:
        self.capacity = capacity
        self.hold_s = hold_s
        self.initial_denials = initial_denials
        self.rejected_updates = rejected_updates
        self.mode = mode
        self.open_count = 0
        self.peak_open = 0
        self.denials = 0

    def process_request(
        self, connection: ServerConnection, request: Request
    ) -> Response | None:
        if self.denials < self.initial_denials or (
            self.capacity is not None and self.open_count >= self.capacity
        ):
            self.denials += 1
            return connection.respond(
                HTTPStatus.SERVICE_UNAVAILABLE, "connection capacity exhausted\n"
            )
        else:
            self.open_count += 1
            self.peak_open = max(self.peak_open, self.open_count)
            return None

    async def handler(self, websocket: ServerConnection) -> None:
        try:
            await DuplexPeer(self.mode, rejected_updates=self.rejected_updates).handler(
                websocket
            )
        finally:
            await asyncio.sleep(self.hold_s)
            self.open_count -= 1

    async def record(self, dataset: Path, output: Path, **kwargs) -> dict:
        async with websockets.serve(
            self.handler, "127.0.0.1", 0, process_request=self.process_request
        ) as server:
            port = server.sockets[0].getsockname()[1]
            return await run_samples(
                dataset,
                url=f"ws://127.0.0.1:{port}/v1/realtime",
                output=output,
                server=SERVER,
                dataset_revision="fixture",
                timeout_s=5.0,
                **kwargs,
            )


@pytest.mark.parametrize(
    ("rejected_updates", "mode", "final_rejections", "runtime_failures"),
    [(2, "healthy", 0, 0), (3, "healthy", 1, 0), (2, "server_error", 0, 2)],
)
def test_mixed_admission_outcomes_reach_reports_and_reference_export(
    tmp_path: Path,
    rejected_updates: int,
    mode: PeerMode,
    final_rejections: int,
    runtime_failures: int,
) -> None:
    """Recovery and clean exhaustion need consistent counts across both transports."""
    dataset, output = tmp_path / "dataset", tmp_path / "run"
    write_dataset(dataset)
    server = CappedPeerServer(
        initial_denials=1, rejected_updates=rejected_updates, mode=mode
    )
    run = asyncio.run(server.record(dataset, output, sample_ids=["user_backchannel/1"]))
    load = run["load"]
    assert load["variants_with_admission_denials"] == 1
    assert load["variants_with_admission_rejections"] == 2
    assert load["variants_with_admission_events"] == 2
    assert load["http_admission_denial_events"] == 1
    assert load["session_admission_rejection_events"] == 2 * rejected_updates
    assert load["admission_denial_events"] == 1 + 2 * rejected_updates
    assert load["variants_rejected"] == final_rejections
    assert load["variants_failed"] == runtime_failures
    level = summarize_level(output, 0.08)
    assert level["sessions_rejected"] == final_rejections
    assert level["sessions_failed"] == runtime_failures
    assert level["sessions_with_admission_events"] == 2
    assert level["http_admission_denial_events"] == 1
    assert level["session_admission_rejection_events"] == 2 * rejected_updates
    assert level["admission_denial_events"] == 1 + 2 * rejected_updates
    assert "no admission denials" in level["unmet_targets"]
    assert "no admission rejections" in level["unmet_targets"]
    for variant in run["samples"][0]["variants"].values():
        report = json.loads(
            (output / variant["directory"] / "report.json").read_text()
        )["cases"][0]
        assert report["failure_kind"] == variant["failure_kind"]
        if variant["failure_kind"] == "admission_rejected":
            assert report["artifact_errors"] == []
        else:
            pass
    exported = export_runs([output], tmp_path / "reference", "fixture")
    assert (
        exported["counts"]["eligible_variants"]
        == 2 - final_rejections - runtime_failures
    )


@pytest.mark.parametrize("transport", ["http", "session"])
def test_reconstruction_failure_preserves_admission_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transport: Literal["http", "session"],
) -> None:
    """Output reconstruction errors must not erase already observed rejections."""
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)

    def fail_reconstruction(
        variant_dir: Path, *, profile: ProfileName
    ) -> dict[str, JsonValue]:
        raise OSError(f"Cannot reconstruct {variant_dir} for {profile}")

    monkeypatch.setattr(v15_runner, "reconstruct_output", fail_reconstruction)
    server = CappedPeerServer(
        initial_denials=2 * (ADMISSION_RETRIES + 1) if transport == "http" else 0,
        rejected_updates=ADMISSION_RETRIES + 1 if transport == "session" else 0,
    )
    # The monkeypatch only reaches a post-processing thread, not a spawned worker process.
    with ThreadPoolExecutor(max_workers=1) as postprocess:
        run = asyncio.run(
            server.record(
                dataset,
                output,
                sample_ids=["user_backchannel/1"],
                postprocess=postprocess,
            )
        )
    load = run["load"]
    assert load["variants_failed"] == 2
    assert load["variants_rejected"] == 0
    assert load["variants_with_admission_events"] == 2
    assert load["admission_denial_events"] == 8
    assert load["http_admission_denial_events"] == (8 if transport == "http" else 0)
    assert load["session_admission_rejection_events"] == (
        8 if transport == "session" else 0
    )
    level = summarize_level(output, 0.08)
    assert level["sessions_failed"] == 2
    assert level["sessions_rejected"] == 0
    assert level["admission_denials"] == (2 if transport == "http" else 0)
    assert level["admission_denial_events"] == load["admission_denial_events"]
    assert (
        "no admission denials" if transport == "http" else "no admission rejections"
    ) in level["unmet_targets"]


def test_run_samples_keeps_at_most_concurrency_sessions_open(tmp_path: Path) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)
    peer_server = CappedPeerServer()

    result = asyncio.run(peer_server.record(dataset, output, concurrency=2))

    assert peer_server.peak_open == 2 and peer_server.denials == 0
    assert result["summary"]["variants"]["pass"] == 8
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["config"]["concurrency"] == 2
    sessions = [
        variant["session"]
        for sample in result["samples"]
        for variant in sample["variants"].values()
    ]
    assert {session["open_sessions_at_start"] for session in sessions} == {0, 1}
    assert all(session["finished_s"] > session["started_s"] for session in sessions)
    load = result["load"]
    assert load["concurrency"] == 2
    assert load["initial_delay_s"]["count"] == 8
    assert load["initial_delay_s"]["p50"] <= load["initial_delay_s"]["p90"]
    assert load["initial_delay_s"]["p90"] <= load["initial_delay_s"]["max"]
    assert load["input_pacing_violations"] == 0
    assert load["max_input_pacing_deviation_s"] <= PACKET_MS / 1000
    assert load["variants_with_admission_denials"] == 0
    assert load["variants_passed"] == 8
    assert load["recording_wall_s"] == max(
        session["finished_s"] for session in sessions
    )
    assert load["recording_wall_s"] < 4.5
    assert json.loads((output / "run.json").read_text()) == result


def test_slow_report_write_does_not_delay_another_sessions_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    sample_directory = write_sample(dataset, "user_interruption", "1")
    soundfile.write(
        str(sample_directory / "clean_input.wav"),
        np.tile(FIXTURE_SAMPLES, 2),
        16000,
        subtype="PCM_16",
    )
    write_json = v15_runner.write_json

    def slow_report_write(path: Path, value: JsonValue) -> None:
        if path.name == "report.json":
            time.sleep(0.25)
        else:
            pass
        write_json(path, value)

    monkeypatch.setattr(v15_runner, "write_json", slow_report_write)
    # note (edwingao28): A thread pool keeps the patched write in this process.
    with ThreadPoolExecutor(max_workers=1) as postprocess:
        result = asyncio.run(
            CappedPeerServer().record(
                dataset, output, concurrency=2, postprocess=postprocess
            )
        )

    assert result["load"]["input_pacing_violations"] == 0
    assert result["summary"]["variants"]["pass"] == 2
    for variant in result["samples"][0]["variants"].values():
        report = json.loads((output / variant["directory"] / "report.json").read_text())
        assert report["cases"][0]["status"] == "pass"
    assert json.loads((output / "run.json").read_text()) == result


GIL_HOLD_S = 1.5
# One sort of this many floats is one C call, which keeps the GIL for well over 80 ms,
# as parsing a whole trace or a full collection of a large heap does.
GIL_HOLD_SORT_ITEMS = 2_000_000


def test_post_processing_that_holds_the_gil_does_not_delay_another_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay in the recording process kept the GIL from the loop pacing open sessions."""
    dataset, output = tmp_path / "data", tmp_path / "run"
    sample_directory = write_sample(dataset, "user_interruption", "1")
    soundfile.write(
        str(sample_directory / "clean_input.wav"),
        np.tile(FIXTURE_SAMPLES, 6),
        16000,
        subtype="PCM_16",
    )
    replay_run = v15_runner.replay_run

    def gil_holding_replay_run(variant_dir: Path) -> dict[str, JsonValue]:
        values = np.random.default_rng(0).random(GIL_HOLD_SORT_ITEMS).tolist()
        deadline_s = time.perf_counter() + GIL_HOLD_S
        while time.perf_counter() < deadline_s:
            sorted(values)
        return replay_run(variant_dir)

    # note (edwingao28): The patch reaches only this process, so replay spins only here.
    monkeypatch.setattr(v15_runner, "replay_run", gil_holding_replay_run)
    result = asyncio.run(CappedPeerServer().record(dataset, output, concurrency=2))

    assert result["load"]["input_pacing_violations"] == 0
    assert result["load"]["client_loop"]["lags_over_tolerance"] == 0
    assert result["summary"]["variants"]["pass"] == 2


def test_run_samples_shuts_down_the_post_processing_pool_it_owns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_sample(dataset, "user_interruption", "1")
    pools: list[ProcessPoolExecutor] = []
    make_pool = v15_runner.postprocess_executor

    def tracked_pool(workers: int) -> ProcessPoolExecutor:
        pools.append(make_pool(workers))
        return pools[-1]

    monkeypatch.setattr(v15_runner, "postprocess_executor", tracked_pool)
    result = asyncio.run(CappedPeerServer().record(dataset, output, concurrency=2))

    assert len(pools) == 1
    with pytest.raises(RuntimeError, match="after shutdown"):
        pools[0].submit(os.getpid)
    assert result["summary"]["variants"]["pass"] == 2
    assert json.loads((output / "run.json").read_text()) == result


def test_run_samples_accounts_sessions_the_server_refuses_past_its_cap(
    tmp_path: Path,
) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)
    peer_server = CappedPeerServer(capacity=1, hold_s=SESSION_TEARDOWN_HOLD_S)

    result = asyncio.run(
        peer_server.record(
            dataset,
            output,
            sample_ids=["user_interruption/1", "user_backchannel/1"],
            concurrency=2,
        )
    )

    assert result["status"] == "complete"
    assert peer_server.peak_open == 1 and peer_server.denials >= 4
    variants = [
        variant
        for sample in result["samples"]
        for variant in sample["variants"].values()
    ]
    denied = [variant for variant in variants if variant["status"] == "fail"]
    assert denied and all(
        variant["failure_kind"] == "admission_rejected"
        and variant["output"]["admission_denials"] == ADMISSION_RETRIES + 1
        for variant in denied
    )
    assert all(
        variant["status"] == "pass" for variant in variants if variant not in denied
    )
    assert result["load"]["variants_with_admission_denials"] == len(denied)
    assert result["load"]["variants_passed"] == len(variants) - len(denied)
    assert result["load"]["input_pacing_violations"] == 0


def test_load_counts_a_recovered_variant_once_after_multiple_denials(
    tmp_path: Path,
) -> None:
    dataset, output = tmp_path / "data", tmp_path / "run"
    write_dataset(dataset)
    peer_server = CappedPeerServer(initial_denials=2)

    result = asyncio.run(
        peer_server.record(dataset, output, sample_ids=["user_interruption/1"])
    )

    variants = result["samples"][0]["variants"].values()
    assert [variant["output"]["admission_denials"] for variant in variants] == [2, 0]
    assert all(variant["status"] == "pass" for variant in variants)
    assert result["load"]["variants_with_admission_denials"] == 1
    assert result["load"]["variants_passed"] == 2
    assert result["load"]["input_pacing_violations"] == 0
    assert json.loads((output / "run.json").read_text()) == result


@pytest.mark.parametrize(
    "max_deviation_s,within_tolerance,expected_violations",
    [(None, False, 0), (0.0, True, 0), (0.1, False, 1)],
)
def test_load_counts_only_measured_pacing_violations(
    max_deviation_s: float | None,
    within_tolerance: bool,
    expected_violations: int,
) -> None:
    samples = [
        {
            "variants": {
                "overlap": {
                    "input_timing": {
                        "max_abs_deviation_s": max_deviation_s,
                        "within_tolerance": within_tolerance,
                    },
                    "output": None,
                    "session": None,
                    "errors": [],
                    "status": "fail",
                }
            }
        }
    ]

    assert (
        v15_runner.summarize_load(samples, 1)["input_pacing_violations"]
        == expected_violations
    )


def test_run_samples_rejects_a_concurrency_below_one(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="concurrency must be at least 1"):
        asyncio.run(
            run_samples(
                tmp_path,
                url="ws://127.0.0.1:1/v1/realtime",
                output=tmp_path / "never",
                server=SERVER,
                dataset_revision="fixture",
                timeout_s=5.0,
                concurrency=0,
            )
        )
    assert not (tmp_path / "never").exists()
