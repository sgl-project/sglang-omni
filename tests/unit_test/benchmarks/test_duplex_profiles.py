"""MiniCPM-o profile: protocol checks, 24 kHz reconstruction, capture and replay."""

import asyncio
import base64
import copy
import itertools
import json
import types
from pathlib import Path

import pytest
import soundfile
import websockets
from websockets.asyncio.server import ServerConnection

from benchmarks.duplex.artifacts import replay_run
from benchmarks.duplex.matched_replay import replay_peer
from benchmarks.duplex.oracle import evaluate_trace
from benchmarks.duplex.v15_audio import reconstruct_output
from benchmarks.duplex.v15_runner import run_samples
from benchmarks.duplex.v15_transcribe import transcribe_run
from tests.unit_test.fixtures.duplex_fakes import GRANTED, write_dataset

MINICPMO = "minicpmo-native-pr2377"


def test_minicpmo_audio_deployment_without_session_timeout() -> None:
    records = minicpmo_trace()
    grant = next(
        r["event"]["session"]["sglang"]["granted"]
        for r in records
        if r["event"]["type"] == "session.updated"
    )
    grant["output_modalities"] = ["audio"]
    grant["limits"].pop("session_timeout_s")
    assert evaluate_trace(records, profile=MINICPMO)["status"] == "pass"


def minicpmo_trace() -> list[dict]:
    records = []

    def add(time_s: float, direction: str, kind: str, **event: object) -> None:
        records.append(
            {
                "time_s": time_s,
                "direction": direction,
                "event": {"type": kind, "event_id": f"e{len(records)}", **event},
            }
        )

    grant = copy.deepcopy(GRANTED)
    grant.update(native_unit_ms=1000, first_unit_ms=1000)
    grant["output_audio_format"]["rate"] = 24000
    grant["output_modalities"] = ["audio", "text"]
    add(0, "receive", "session.created", session={"id": "session_A"})
    add(0.01, "send", "session.update", event_id="configure")
    add(
        0.02,
        "receive",
        "session.updated",
        client_event_id="configure",
        session={
            "id": "session_A",
            "sglang": {"granted": grant},
            "audio": {"output": {"format": {"type": "audio/pcm", "rate": 24000}}},
        },
    )
    for seq in range(51):
        add(
            0.1 + seq * 0.08,
            "send",
            "input_audio_buffer.append",
            event_id=f"input{seq}",
            audio=base64.b64encode(bytes(2560)).decode(),
            sglang={"seq": seq, "t_start_ms": seq * 80},
        )
        add(
            0.101 + seq * 0.08,
            "receive",
            "sglang.input_audio.accepted",
            seq=seq,
            accepted_end_ms=(seq + 1) * 80,
            client_event_id=f"input{seq}",
        )
    for index, (start, samples) in enumerate(((3.11, 7200), (4.12, 2400))):
        response_id = f"response{index}"
        add(
            start,
            "receive",
            "response.created",
            response={"id": response_id, "status": "in_progress"},
        )
        add(
            start + 0.01,
            "receive",
            "response.output_audio.delta",
            response_id=response_id,
            item_id=f"item{index}",
            output_index=0,
            content_index=0,
            delta=base64.b64encode(b"\x01\x00" * samples).decode(),
        )
        add(
            start + 0.02,
            "receive",
            "response.output_audio.done",
            response_id=response_id,
        )
        add(
            start + 0.03,
            "receive",
            "response.done",
            response={
                "id": response_id,
                "status": "completed",
                "status_details": {"reason": "stop"},
            },
        )
    add(4.18, "send", "sglang.input_audio.end", event_id="end")
    add(
        4.19,
        "receive",
        "sglang.input_audio.ended",
        client_event_id="end",
        accepted_end_ms=4080,
        tail_policy="pad",
    )
    for index, duration in enumerate((1000, 1000, 1000, 1000, 80)):
        add(
            min(1.11 + index, 4.20),
            "receive",
            "sglang.unit.done",
            unit_id=f"unit_{index}",
            sglang={
                "media_time": {"t_start_ms": index * 1000, "duration_ms": duration}
            },
        )
    add(
        4.21,
        "receive",
        "sglang.input_audio.drained",
        client_event_id="end",
        accepted_end_ms=4080,
        consumed_ms=4080,
        discarded_ms=0,
        padding_ms=920,
    )
    add(4.22, "send", "session.close", event_id="close")
    add(
        4.23,
        "receive",
        "session.closed",
        client_event_id="close",
        reason="client_closed",
    )
    return sorted(records, key=lambda record: record["time_s"])


def test_minicpmo_accepts_natural_turns_and_variable_audio() -> None:
    result = evaluate_trace(minicpmo_trace(), profile=MINICPMO)
    assert result["violations"] == []
    assert result["status"] == "pass"
    assert result["metrics"]["output_audio_s"] == pytest.approx(0.4)
    assert result["metrics"]["input_audio_s"] == pytest.approx(4.08)


@pytest.mark.parametrize(
    ("finish_mode", "status", "terminal_time_s", "violation"),
    [
        ("input_end", "incomplete", 4.20, None),
        ("input_end", "completed", 4.20, "contradicts reason"),
        ("input_end", "incomplete", 4.17, "without its client command"),
        ("input_end", "incomplete", 4.215, "after the drain receipt"),
        ("natural", "incomplete", 4.20, "unsupported response terminal reason"),
        (None, "incomplete", 4.20, "unsupported response terminal reason"),
    ],
)
def test_minicpmo_reply_cut_at_input_end(
    finish_mode: str | None, status: str, terminal_time_s: float, violation: str | None
) -> None:
    trace = minicpmo_trace()
    for record in trace:
        event = record["event"]
        if event["type"] == "session.updated" and finish_mode is not None:
            event["session"]["sglang"]["finish_mode"] = finish_mode
        elif (
            event["type"] == "response.done" and event["response"]["id"] == "response1"
        ):
            event["response"].update(
                status=status, status_details={"reason": "input_end"}
            )
            record["time_s"] = terminal_time_s
        else:
            pass
    trace.sort(key=lambda record: record["time_s"])
    result = evaluate_trace(trace, profile=MINICPMO)
    if violation is None:
        assert result["status"] == "pass", result["violations"]
    else:
        assert result["status"] == "fail"
        assert any(violation in item for item in result["violations"])


@pytest.mark.parametrize(
    "kind",
    [
        "sglang.input_audio.accepted",
        "sglang.unit.done",
        "response.done",
        "sglang.input_audio.drained",
    ],
)
def test_minicpmo_still_rejects_missing_protocol_receipts(kind: str) -> None:
    trace = minicpmo_trace()
    trace.pop(next(i for i, r in enumerate(trace) if r["event"]["type"] == kind))
    assert evaluate_trace(trace, profile=MINICPMO)["status"] == "fail"


def test_minicpmo_is_not_accepted_as_voicechat() -> None:
    assert evaluate_trace(minicpmo_trace())["status"] == "fail"


def test_minicpmo_silence_is_a_valid_protocol_observation() -> None:
    trace = [
        r for r in minicpmo_trace() if not r["event"]["type"].startswith("response.")
    ]
    result = evaluate_trace(trace, profile=MINICPMO)
    assert result["status"] == "pass"
    assert result["coverage"]["input_output_overlap"] is False


def test_minicpmo_reconstruction_uses_24khz(tmp_path: Path) -> None:
    (tmp_path / "continuous.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in minicpmo_trace())
    )
    result = reconstruct_output(tmp_path, profile=MINICPMO)
    audio, rate = soundfile.read(tmp_path / "output-media.wav")
    assert result["errors"] == []
    assert rate == 24000
    assert len(audio) / rate == pytest.approx(0.4)
    assert result["sample_rate"] == rate


def test_minicpmo_silence_reconstructs_the_input_window(tmp_path: Path) -> None:
    trace = [
        r for r in minicpmo_trace() if not r["event"]["type"].startswith("response.")
    ]
    (tmp_path / "continuous.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in trace)
    )
    result = reconstruct_output(tmp_path, profile=MINICPMO)
    assert result["errors"] == []
    assert soundfile.info(tmp_path / "output-media.wav").frames == 0
    audio, rate = soundfile.read(tmp_path / "output-playout.wav")
    assert rate == 24000
    assert len(audio) / rate == pytest.approx(4.08)
    assert not audio.any()


def test_minicpmo_pair_capture_and_replay(tmp_path: Path) -> None:
    async def exercise() -> None:
        async def handler(ws: ServerConnection) -> None:
            ids = itertools.count()

            async def send(kind: str, **payload: object) -> None:
                await ws.send(
                    json.dumps(
                        {"type": kind, "event_id": f"server{next(ids)}", **payload}
                    )
                )

            await send("session.created", session={"id": "mini"})
            total = 0
            async for raw in ws:
                event = json.loads(raw)
                if event["type"] == "session.update":
                    assert event["session"]["output_modalities"] == ["audio"]
                    grant = copy.deepcopy(GRANTED)
                    grant.update(
                        native_unit_ms=1000,
                        first_unit_ms=1000,
                        output_modalities=["audio", "text"],
                    )
                    grant["output_audio_format"]["rate"] = 24000
                    await send(
                        "session.updated",
                        client_event_id=event["event_id"],
                        session={"id": "mini", "sglang": {"granted": grant}},
                    )
                elif event["type"] == "input_audio_buffer.append":
                    total += len(base64.b64decode(event["audio"]))
                    await send(
                        "sglang.input_audio.accepted",
                        client_event_id=event["event_id"],
                        seq=event["sglang"]["seq"],
                        accepted_end_ms=total / 32,
                    )
                elif event["type"] == "sglang.input_audio.end":
                    await send(
                        "sglang.input_audio.ended",
                        client_event_id=event["event_id"],
                        accepted_end_ms=total / 32,
                        tail_policy="pad",
                    )
                    await send(
                        "response.created",
                        response={"id": "answer", "status": "in_progress"},
                    )
                    await send(
                        "response.output_audio.delta",
                        response_id="answer",
                        item_id="item",
                        content_index=0,
                        output_index=0,
                        delta=base64.b64encode(b"\x01\x00" * 480).decode(),
                    )
                    await send("response.output_audio.done", response_id="answer")
                    await send(
                        "response.done",
                        response={
                            "id": "answer",
                            "status": "completed",
                            "status_details": {"reason": "stop"},
                        },
                    )
                    await send(
                        "sglang.unit.done",
                        unit_id="unit_0",
                        sglang={
                            "media_time": {"t_start_ms": 0, "duration_ms": total / 32}
                        },
                    )
                    await send(
                        "sglang.input_audio.drained",
                        client_event_id=event["event_id"],
                        accepted_end_ms=total / 32,
                        consumed_ms=total / 32,
                        discarded_ms=0,
                        padding_ms=1000 - total / 32,
                    )
                elif event["type"] == "session.close":
                    await send(
                        "session.closed",
                        client_event_id=event["event_id"],
                        reason="client_closed",
                    )
                    await ws.close()

        dataset = tmp_path / "dataset"
        write_dataset(dataset)
        output = tmp_path / "recording"
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            result = await run_samples(
                dataset,
                url=f"ws://127.0.0.1:{port}",
                output=output,
                server={"revision": "a" * 40},
                dataset_revision="pinned",
                timeout_s=5,
                sample_ids=["user_interruption/1"],
                profile=MINICPMO,
            )
        assert result["summary"]["pairs_qualified"] == 1
        assert json.loads((output / "manifest.json").read_text())["profile"] == MINICPMO
        for variant in result["samples"][0]["variants"].values():
            directory = output / variant["directory"]
            assert replay_run(directory)["summary"]["passed"] == 1
            assert variant["output"]["media_duration_s"] == pytest.approx(0.02)
            assert soundfile.info(directory / "output-media.wav").samplerate == 24000
            records = [
                json.loads(line)
                for line in (directory / "continuous.jsonl").read_text().splitlines()
            ]
            appends = [
                r
                for r in records
                if r["direction"] == "send"
                and r["event"]["type"] == "input_audio_buffer.append"
            ]
            end = next(
                r
                for r in records
                if r["direction"] == "send"
                and r["event"]["type"] == "sglang.input_audio.end"
            )
            assert end["time_s"] - appends[0]["time_s"] >= 0.64
            receipts = json.loads((directory / "input-send-receipts.json").read_text())[
                "appends"
            ]
            assert [r["event_id"] for r in receipts] == [
                r["event"]["event_id"] for r in appends
            ]
            assert all(r["start_s"] <= r["completed_s"] for r in receipts)

    asyncio.run(exercise())
    samples = []

    def transcribe(audio, **options):
        samples.append(len(audio))
        return {"text": "", "segments": []}

    weights = tmp_path / "test-model.pt"
    weights.write_bytes(b"test weights")
    result = transcribe_run(
        tmp_path / "recording",
        output=tmp_path / "transcripts",
        model=types.SimpleNamespace(transcribe=transcribe),
        model_path=weights,
        device="cpu",
        timeline="media",
    )
    assert samples == [320, 320]
    assert all(v["status"] == "transcribed" for v in result["variants"])
    assert result["run"]["kind"] == "full-duplex-bench-v1.5-paired"


@pytest.mark.parametrize("mode", ["healthy", "cancelled", "missing", "text"])
def test_peer_must_send_partial_input_through_one_audio_unit(
    tmp_path: Path, mode: str
) -> None:
    pcm = bytes([42, 0]) * 1281
    session = {
        "model": "mini",
        "output_modalities": ["audio"],
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": 16000}},
            "output": {"format": {"type": "audio/pcm", "rate": 24000}},
        },
        "turn_detection": None,
        "playback_commit_policy": "ack_only",
        "overlap_policy": "listen_only",
    }
    sent = []

    async def handler(ws: ServerConnection) -> None:
        grant = json.loads(await ws.recv())["session"]
        grant["modalities"] = ["text" if mode == "text" else "audio"]
        await ws.send(json.dumps({"type": "session.updated", "session": grant}))
        async for frame in ws:
            event = json.loads(frame)
            if event["type"] == "session.close":
                await ws.send(
                    json.dumps({"type": "session.closed", "reason": "client_close"})
                )
                return
            else:
                sent.append(base64.b64decode(event["audio"]))
            end_ms = sum(map(len, sent)) // 32
            completed = end_ms == 1000 and mode != "missing"
            decision = "cancelled" if mode == "cancelled" else "listen"
            receipt = {
                "type": "input_audio_buffer.processed",
                "trigger": "input_audio_buffer.append",
                "input_index": len(sent),
                "audio_end_ms": end_ms,
                "unit_end_ms": 1000 if completed else 0,
                "units": [{"decision": decision, "end_ms": 1000}] if completed else [],
            }
            await ws.send(json.dumps(receipt))

    async def exercise() -> None:
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            await replay_peer(f"ws://127.0.0.1:{port}", tmp_path, pcm, session, 5)

    if mode == "healthy":
        asyncio.run(exercise())
        assert sent == [pcm[:2560], pcm[2560:], bytes(32000 - len(pcm))]
        receipts = json.loads((tmp_path / "input-send-receipts.json").read_text())
        assert len(receipts["appends"]) == 2
    else:
        with pytest.raises(ValueError, match="grant|processing failed"):
            asyncio.run(exercise())
