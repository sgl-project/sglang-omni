# SPDX-License-Identifier: Apache-2.0
"""Replay an immutable FDB v1.5 recording against a realtime duplex peer."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

import websockets
from pydantic import JsonValue

from benchmarks.duplex.artifacts import artifact_path, server_identity
from benchmarks.duplex.client import (
    MAX_MESSAGE_BYTES,
    PACKET_BYTES,
    PACKET_MS,
    SAMPLE_RATE,
    SEND_RECEIPTS_FILE,
    SERVER_EVENT_DECODER,
    TRACE_WRITER,
    SendReceipt,
    open_trace,
)
from benchmarks.duplex.profiles import PROFILES, Protocol
from benchmarks.duplex.reference_audio import sha_bytes
from benchmarks.duplex.reference_capture import PROTOCOL_FORMAT, read_trace
from benchmarks.duplex.reference_export import export_runs
from benchmarks.duplex.run_artifacts import create_output, file_sha256, load_run
from benchmarks.duplex.v15_audio import AUDIO_DELTA, write_json
from benchmarks.duplex.v15_runner import RUN_KIND, VARIANTS

UNIT_MS = PROFILES["minicpmo-native-pr2377"].native_unit_ms
UNIT_BYTES = UNIT_MS * SAMPLE_RATE * 2 // 1000


async def replay_peer(
    url: str,
    directory: Path,
    pcm: bytes,
    session: dict[str, JsonValue],
    timeout_s: float,
) -> None:
    """Send paced appends and acknowledge simulated playback through the input window."""
    receipts: list[SendReceipt] = []
    pending: deque[tuple[str, float, float]] = deque()
    played_s: dict[str, float] = defaultdict(float)
    processed = 0
    detection = session["turn_detection"]
    unit_end_ms = 0
    input_packets = -(-len(pcm) // PACKET_BYTES)
    padding = -len(pcm) % UNIT_BYTES if detection is None else 0
    rate = session["audio"]["output"]["format"]["rate"]
    async with (
        asyncio.timeout(timeout_s),
        open_trace(directory / "continuous.jsonl") as trace,
        websockets.connect(
            url, max_size=MAX_MESSAGE_BYTES, compression=None, ping_interval=None
        ) as connection,
    ):

        def record(
            direction: str, event: dict[str, JsonValue], observed_s: float
        ) -> None:
            row = {"direction": direction, "event": event, "time_s": observed_s}
            TRACE_WRITER.write_line(trace, json.dumps(row, allow_nan=False) + "\n")

        async def send(kind: str, **payload: JsonValue) -> float:
            event = {"type": kind, **payload}
            started_s = time.perf_counter()
            record("send", event, started_s)
            await connection.send(json.dumps(event))
            return started_s

        async def receive() -> dict[str, JsonValue]:
            nonlocal processed, unit_end_ms
            frame = await connection.recv()
            received_s = time.perf_counter()
            event = SERVER_EVENT_DECODER.decode(frame)
            event.pop("resume_token", None)
            record("receive", event, received_s)
            kind = event["type"]
            if kind == "error":
                raise ValueError(f"Server error: {event.get('error')}")
            elif kind == AUDIO_DELTA:
                samples = base64.b64decode(event["delta"], validate=True)
                if (event["format"], event["sample_rate_hz"]) != ("pcm16", rate):
                    raise ValueError("Unexpected output audio format")
                else:
                    start_s = max(received_s, pending[-1][2]) if pending else received_s
                    end_s = start_s + len(samples) / (2 * rate)
                    pending.append((event["response_id"], start_s, end_s))
            elif kind == "response.done":
                status = event["response"]["status"]
                if status == "failed":
                    raise ValueError(
                        f"Response failed: {event['response'].get('status_details')}"
                    )
                elif status == "cancelled" and detection:
                    pending.clear()
                else:
                    pass
            elif kind == "input_audio_buffer.processed":
                processed += 1
                end = min(processed * PACKET_BYTES, len(pcm))
                end += padding if processed > input_packets else 0
                end_ms = end * 1000 // (2 * SAMPLE_RATE)
                units = event["units"]
                expected = end_ms // UNIT_MS * UNIT_MS
                if (
                    event["trigger"] != "input_audio_buffer.append"
                    or event["input_index"] != processed
                    or processed > input_packets + bool(padding)
                    or event["audio_end_ms"] != end_ms
                    or event["unit_end_ms"] != expected
                    or event.get("decision") is not None
                    or [u["end_ms"] for u in units]
                    != ([expected] if unit_end_ms < expected else [])
                    or any(u["decision"] not in ("listen", "speak") for u in units)
                ):
                    raise ValueError(f"Input processing failed: {event}")
                else:
                    unit_end_ms = expected
            elif kind == "conversation.item.input_audio_transcription.failed":
                raise ValueError(f"Input transcription failed: {event.get('error')}")
            else:
                pass
            return event

        await send("session.update", session=session)
        while (event := await receive())["type"] != "session.updated":
            pass
        granted = event["session"]
        expected = ("model", "overlap_policy", "playback_commit_policy")
        formats = ("input", "output")
        actual = granted["turn_detection"]
        if (
            any(granted[key] != session[key] for key in expected)
            or "audio" not in granted["output_modalities"]
            or "audio" not in granted.get("modalities", granted["output_modalities"])
            or any(
                granted["audio"][key]["format"] != session["audio"][key]["format"]
                for key in formats
            )
            or (actual is None) != (detection is None)
            or any(actual.get(key) != value for key, value in (detection or {}).items())
        ):
            raise ValueError("Peer did not grant the requested session settings")
        else:
            pass

        for seq, offset in enumerate(range(0, len(pcm), PACKET_BYTES)):
            payload = pcm[offset : offset + PACKET_BYTES]
            event_id = f"append-{seq}"
            start_s = await send(
                "input_audio_buffer.append",
                event_id=event_id,
                sglang={"seq": seq, "t_start_ms": seq * PACKET_MS},
                audio=base64.b64encode(payload).decode("ascii"),
            )
            receipts.append(
                SendReceipt(
                    event_id=event_id,
                    seq=seq,
                    start_s=start_s,
                    completed_s=time.perf_counter(),
                )
            )
            deadline_s = receipts[0]["start_s"] + (offset + len(payload)) / (
                2 * SAMPLE_RATE
            )
            while time.perf_counter() < deadline_s:
                try:
                    async with asyncio.timeout(deadline_s - time.perf_counter()):
                        await receive()
                except TimeoutError:
                    break

            advanced: set[str] = set()
            while pending and pending[0][1] < deadline_s:
                response_id, start_s, end_s = pending.popleft()
                played_s[response_id] += min(deadline_s, end_s) - start_s
                advanced.add(response_id)
                if end_s > deadline_s:
                    pending.appendleft((response_id, deadline_s, end_s))
                else:
                    pass
            for response_id in sorted(advanced):
                position_ms = round(played_s[response_id] * 1000)
                await send(
                    "playback.ack",
                    response_id=response_id,
                    played_ms=position_ms,
                    committed_ms=position_ms,
                )

        TRACE_WRITER.write_receipts(trace, directory / SEND_RECEIPTS_FILE, receipts)
        if padding:
            event = {
                "type": "input_audio_buffer.append",
                "event_id": "padding",
                "audio": base64.b64encode(bytes(padding)).decode("ascii"),
            }
            # note (wenyao): Only original appends belong in the reference window and receipt ledger.
            record(
                "send",
                {"type": "benchmark.padding", "wire": event},
                time.perf_counter(),
            )
            await connection.send(json.dumps(event))
        else:
            pass
        while detection is None and processed < input_packets + bool(padding):
            await receive()
        await send("session.close")
        while (event := await receive())["type"] != "session.closed":
            pass
        if event["reason"] != "client_close":
            raise ValueError(f"Unexpected close: {event['reason']}")
        else:
            pass


def check_source(directory: Path, session: dict[str, JsonValue], size: int) -> None:
    with (directory / "continuous.jsonl").open() as trace:
        events = (
            r.row.event
            for r in read_trace(trace)
            if r.row and r.row.direction == "receive"
        )
        source = next(e["session"] for e in events if e["type"] == "session.updated")
        extension = source["sglang"]
        grant = extension["granted"]
        if (
            source["model"] != session["model"]
            or "audio" not in grant["output_modalities"]
        ):
            raise ValueError(
                "SGLang did not serve the requested model with audio output"
            )
        elif extension.get("sampling"):
            raise ValueError("Cannot match an explicit SGLang sampling override")
        elif session["turn_detection"] is not None:
            return
        else:
            drain = next(e for e in events if e["type"] == "sglang.input_audio.drained")
        duration_ms = size * 1000 / (2 * SAMPLE_RATE)
        if (
            grant["tail_policy"] != "pad"
            or grant["native_unit_ms"] != UNIT_MS
            or drain["accepted_end_ms"] != duration_ms
            or drain["consumed_ms"] != duration_ms
            or drain["discarded_ms"] != 0
            or drain["padding_ms"] != -duration_ms % UNIT_MS
        ):
            raise ValueError(f"Cannot match SGLang input drain: {drain}")
        else:
            pass


def record_peer(
    root: Path,
    peer: Path,
    url: str,
    session: dict[str, JsonValue],
    run: dict[str, JsonValue],
    timeout_s: float,
) -> None:
    root, peer = root.resolve(), peer.resolve()
    samples = []
    for sample in run["samples"]:
        variants = {}
        samples.append({"id": sample["id"], "variants": variants})
        for variant, original in sample["variants"].items():
            relative = original["directory"]
            source = artifact_path(root, relative)
            target = artifact_path(peer, relative)
            state = {
                "directory": relative,
                "input": original["input"],
                "status": "invalid",
                "protocol_verdict": None,
                "errors": [],
            }
            variants[variant] = state
            try:
                pcm = (source / "input.pcm").read_bytes()
                if sha_bytes(pcm) != (original["input"] or {}).get("sha256"):
                    raise ValueError("Source PCM changed")
                else:
                    check_source(source, session, len(pcm))
                target.mkdir(parents=True)
                (target / "input.pcm").write_bytes(pcm)
                state["status"] = state["protocol_verdict"] = "fail"
                asyncio.run(replay_peer(url, target, pcm, session, timeout_s))
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                StopIteration,
                websockets.WebSocketException,
            ) as exc:
                state["errors"].append(f"{type(exc).__name__}: {exc}")
            else:
                state["status"] = state["protocol_verdict"] = "pass"
        write_json(peer / "run.json", {"status": "running", "samples": samples})
    write_json(peer / "run.json", {"status": "complete", "samples": samples})


def write_replay_report(
    output: Path,
    runs: dict[str, Path],
    protocol: Protocol,
    report: dict[str, JsonValue],
) -> int:
    eligible: dict[str, dict[str, JsonValue]] = {}
    for engine, root in runs.items():
        capture = export_runs(
            [root], output / engine, engine, trace_format=PROTOCOL_FORMAT[protocol]
        )
        eligible[engine] = {}
        failures, skipped = {}, {}
        for row in capture["samples"]:
            sample = row["sample_id"]
            eligible[engine][sample] = row
            for variant, result in row["variants"].items():
                state = result["protocol_diagnostics"]
                statuses = result.get("lifecycle", {}).get("terminal_statuses", [])
                reasons = ["failed response"] if "failed" in statuses else []
                if state["status"] == "pass" and result["eligible"] and not reasons:
                    if engine == "target":
                        state["protocol_verdict"] = "peer_checks_only"
                    else:
                        pass
                    continue
                else:
                    issues = skipped if state["status"] == "invalid" else failures
                    reasons.extend(state["errors"] + state.get("violations", []))
                    reasons.extend(result["reasons"])
                    issues[f"{sample}/{variant}"] = reasons or [state["status"]]
                    eligible[engine].pop(sample, None)
        report[engine] = {
            "attempted_variants": capture["counts"]["selected_variants"] - len(skipped),
            "failed_variants": len(failures),
            "failures": failures,
            "unattempted": skipped,
        }
    common = sorted(eligible["source"].keys() & eligible["target"].keys())
    report["common_pairs"] = common
    for engine, rows in eligible.items():
        if common:
            directory = output / engine
            matched = {
                "source_sha256": file_sha256(directory / "reference-manifest.json"),
                "samples": [rows[sample] for sample in common],
            }
            write_json(directory / "matched.json", matched)
        else:
            pass
    write_json(output / "replay.json", report)
    print(json.dumps(report, indent=2))
    return 0 if common and len(common) == report["selected_pairs"] else 1


def replay(args: argparse.Namespace) -> int:
    manifest, run, digest = load_run(args.run)
    profile, config = manifest["profile"], manifest["config"]
    source = manifest["server"]
    if manifest["kind"] != RUN_KIND or run["status"] != "complete":
        raise ValueError("Expected a finished FDB v1.5 recording")
    elif profile not in ("turn-based", "minicpmo-native-pr2377"):
        raise ValueError("Use a Qwen3-Omni or MiniCPM-o recording")
    elif config["concurrency"] != 1 or config["packet_ms"] != PACKET_MS:
        raise ValueError("Expected a serial 80 ms recording")
    elif (config.get("end_of_input") or {}).get("tail_silence_s", 0):
        raise ValueError("Cannot replay a recording with tail padding")
    elif not args.hardware.strip() or not args.model_revision:
        raise ValueError("Declare shared hardware and a weight revision")
    elif (
        args.model != source["model"] or args.model_revision != source["model_revision"]
    ):
        raise ValueError(
            "Both servers must identify the same model and weight revision"
        )
    else:
        pass

    expected = Counter(
        f"{sample['id']}/{variant}"
        for sample in manifest["samples"]
        for variant in VARIANTS
    )
    recorded = Counter(
        f"{sample['id']}/{variant}"
        for sample in run["samples"]
        for variant in sample["variants"]
    )
    if (
        expected != recorded
        or any(n != 1 for n in expected.values())
        or any(row["variants"].keys() != VARIANTS.keys() for row in run["samples"])
    ):
        report = {
            "selected_pairs": len(manifest["samples"]),
            "common_pairs": [],
            "source": {
                "attempted_variants": None,
                "error": "Source archive does not contain exactly the selected pairs",
                "missing": sorted(expected - recorded),
                "unexpected": sorted(recorded - expected),
            },
            "target": {"attempted_variants": 0},
        }
        create_output(args.output, args.run)
        write_json(args.output / "replay.json", report)
        print(json.dumps(report, indent=2))
        return 1
    else:
        pass

    server = server_identity(
        args.url,
        revision=args.server_revision,
        model=args.model,
        model_revision=args.model_revision,
        runtime=args.runtime,
    )
    parts = urlsplit(args.url)
    query = dict(parse_qsl(parts.query))
    query.update(duplex="1", autostart="0", model=args.model)
    url = parts._replace(query=urlencode(query)).geturl()
    protocol = PROFILES[profile].protocol
    rate = PROFILES[profile].output_sample_rate
    native = protocol == "native"
    turns = config["turn_based"] or {}
    session = {
        "model": args.model,
        "output_modalities": ["audio"],
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}},
            "output": {"format": {"type": "audio/pcm", "rate": rate}},
        },
        "turn_detection": turns.get("turn_detection"),
        "overlap_policy": "listen_only" if native else "barge_in_on_speech",
        "playback_commit_policy": "ack_only",
        "extra_body": (
            {"auto_response": True, "clock": "input", "force_listen_count": 3}
            if native
            else {}
        ),
    }
    create_output(args.output, args.run)
    peer = args.output / "peer"
    peer.mkdir()
    peer_manifest = {
        "profile": profile,
        "server": server,
        "session": session,
        "validation_scope": "peer handshake, input processing and close",
        "source_manifest_sha256": digest,
        "script_sha256": file_sha256(Path(__file__)),
        "config": {"transport": {"input_send_receipts": SEND_RECEIPTS_FILE}},
    }
    write_json(peer / "manifest.json", peer_manifest)
    record_peer(args.run, peer, url, session, run, config["timeout_s"])
    report = {
        "selected_pairs": len(manifest["samples"]),
        "simulated_buffer_ms": 0,
        "shared_hardware_operator_supplied": args.hardware,
        "sampling": "stock session settings, server defaults unverified",
        "physical_playback": None,
        "source_input_drops": None,
        "source_playback_report": turns.get("playback_report"),
        "source_end_of_input": config.get("end_of_input"),
        "target_end_of_input": (
            "pad to SGLang drain and wait for unit receipts" if native else "window end"
        ),
        "scope": "paired waveforms before transcription and judging",
    }
    return write_replay_report(
        args.output, {"source": args.run, "target": peer}, protocol, report
    )
